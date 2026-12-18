"""Admin sub-account and RBAC permission management router."""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any, cast

import aiosqlite
from fastapi import APIRouter, Depends, Request

from app import schemas as S
from app.auth.crypto import hash_password
from app.auth.deps import (
    AuthPrincipal,
    db_fetch_all,
    parse_permissions_json,
    publish_event,
    require_permission,
)
from app.db.database import Database, utc_now_iso
from app.errors import AppError

router = APIRouter(prefix="/api/admin/users", tags=["users"])

def _norm_perms(raw: list[S.Permission]) -> list[S.Permission]:
    req = set(raw)
    return [p for p in S.ALL_PERMISSIONS if p in req]

async def _user_or_404(conn: aiosqlite.Connection, user_id: str) -> aiosqlite.Row:
    cur = await conn.execute("SELECT * FROM users WHERE id = ? LIMIT 1", (user_id,))
    row = await cur.fetchone()
    await cur.close()
    if row is None:
        raise AppError(404, "user_not_found", "账号不存在", error_type="not_found_error")
    return row

async def _revoke(conn: aiosqlite.Connection, now: str, uid: str, uname: str) -> None:
    await conn.execute(
        "UPDATE admin_sessions SET revoked_at = ? "
        "WHERE revoked_at IS NULL AND (user_id = ? OR username = ?)",
        (now, uid, uname),
    )

def _to_dto(row: aiosqlite.Row) -> S.UserDTO:
    role = cast(S.UserRole, str(row["role"]))
    return S.UserDTO(
        id=str(row["id"]), username=str(row["username"]),
        display_name=str(row["display_name"]) if row["display_name"] else None, role=role,
        permissions=parse_permissions_json(str(row["permissions_json"]), role=role),
        is_active=bool(row["is_active"]), created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
        last_login_at=str(row["last_login_at"]) if row["last_login_at"] else None,
    )

@router.get("", response_model=list[S.UserDTO])
async def list_users(
    request: Request, _: AuthPrincipal = Depends(require_permission("users:manage"))
) -> list[S.UserDTO]:
    """List all panel accounts without exposing password hashes (strictly read-only)."""
    rows = await db_fetch_all(
        cast(Database, request.app.state.db),
        "SELECT id, username, display_name, role, permissions_json, is_active, created_at, "
        "updated_at, last_login_at FROM users "
        "ORDER BY CASE WHEN role = 'owner' THEN 0 ELSE 1 END, created_at ASC",
    )
    return [_to_dto(row) for row in rows]

@router.post("", status_code=201, response_model=S.UserDTO)
async def create_user(
    body: S.UserCreateRequest, request: Request,
    principal: AuthPrincipal = Depends(require_permission("users:manage")),
) -> S.UserDTO:
    """Create a sub-account with role preset and granular permissions."""
    db = cast(Database, request.app.state.db)
    perms = (
        _norm_perms(body.permissions)
        if body.permissions is not None else list(S.ROLE_DEFAULT_PERMISSIONS[body.role])
    )
    if principal.role != "owner":
        if body.role in ("owner", "admin"):
            raise AppError(
                403, "permission_denied", "仅主账号（owner）可创建管理员账号",
                error_type="permission_error", param="role",
            )
        extra = set(perms) - set(principal.permissions)
        if extra:
            raise AppError(
                403, "permission_denied", "不能授予当前账号未持有的权限",
                error_type="permission_error", param="permissions",
            )
    uid, now_iso = f"usr_{uuid.uuid4().hex[:12]}", utc_now_iso()
    pw_hash = await asyncio.to_thread(hash_password, body.password)
    display = body.display_name.strip() if body.display_name else None
    async with db.write_transaction() as conn:
        cur = await conn.execute(
            "SELECT id FROM users WHERE username = ? LIMIT 1", (body.username,)
        )
        exists = await cur.fetchone() is not None
        await cur.close()
        if exists:
            raise AppError(
                409, "username_exists", f"用户名 '{body.username}' 已存在",
                error_type="conflict_error", param="username",
            )
        await conn.execute(
            "INSERT INTO users (id, username, display_name, password_hash, role, "
            "permissions_json, is_active, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)",
            (uid, body.username, display, pw_hash, body.role, json.dumps(perms), now_iso, now_iso),
        )
        row = await _user_or_404(conn, uid)
    await publish_event(
        request, "user.created",
        {"user_id": uid, "username": body.username, "role": body.role, "actor": principal.subject},
    )
    return _to_dto(row)

@router.patch("/{user_id}", response_model=S.UserDTO)
async def update_user(
    user_id: str, body: S.UserUpdateRequest, request: Request,
    principal: AuthPrincipal = Depends(require_permission("users:manage")),
) -> S.UserDTO:
    """Update a sub-account's role, permissions, active flag, or reset its password."""
    db, now_iso = cast(Database, request.app.state.db), utc_now_iso()
    next_pw_hashed = (
        await asyncio.to_thread(hash_password, body.new_password)
        if body.new_password is not None else None
    )
    async with db.write_transaction() as conn:
        row = await _user_or_404(conn, user_id)
        target_role, target_username = cast(S.UserRole, str(row["role"])), str(row["username"])
        if target_role == "owner":
            if principal.role != "owner":
                raise AppError(
                    403, "owner_protected", "仅主账号（owner）本人可修改主账号信息或密码",
                    error_type="permission_error",
                )
            if body.role is not None or body.is_active is False or body.permissions is not None:
                raise AppError(
                    403, "owner_protected", "主账号（owner）角色与权限受保护，不可降级或禁用",
                    error_type="permission_error",
                )
        if target_role == "admin" and principal.role != "owner" and user_id != principal.user_id:
            raise AppError(
                403, "permission_denied", "仅主账号（owner）可修改其他管理员账号",
                error_type="permission_error",
            )
        if user_id == principal.user_id and body.is_active is False:
            raise AppError(400, "cannot_disable_self", "不能禁用当前正在使用的登录账号")
        if user_id == principal.user_id and principal.role != "owner" and (
            body.role is not None or body.permissions is not None
        ):
            raise AppError(
                403, "permission_denied", "非主账号不可自行修改自身角色或权限",
                error_type="permission_error",
            )
        next_role: S.UserRole = body.role if body.role is not None else target_role
        if body.permissions is not None:
            next_perms = _norm_perms(body.permissions)
        elif body.role is not None and body.role != target_role:
            next_perms = list(S.ROLE_DEFAULT_PERMISSIONS[next_role])
        else:
            next_perms = parse_permissions_json(str(row["permissions_json"]), role=next_role)
        if principal.role != "owner":
            if body.role is not None and next_role in ("owner", "admin"):
                raise AppError(
                    403, "permission_denied", "仅主账号（owner）可授予管理员角色",
                    error_type="permission_error", param="role",
                )
            extra = set(next_perms) - set(principal.permissions)
            if extra:
                raise AppError(
                    403, "permission_denied", "不能授予当前账号未持有的权限",
                    error_type="permission_error", param="permissions",
                )
        if (
            user_id == principal.user_id
            and next_role != "owner"
            and "users:manage" not in next_perms
        ):
            raise AppError(
                400, "cannot_demote_self", "不能移除当前账号自身的账号管理权限 (users:manage)"
            )
        next_display = (
            (body.display_name.strip() or None) if body.display_name is not None
            else (str(row["display_name"]) if row["display_name"] else None)
        )
        next_active = int(body.is_active) if body.is_active is not None else int(row["is_active"])
        next_pw = next_pw_hashed if next_pw_hashed is not None else str(row["password_hash"])
        await conn.execute(
            "UPDATE users SET display_name = ?, password_hash = ?, role = ?, "
            "permissions_json = ?, is_active = ?, updated_at = ? WHERE id = ?",
            (next_display, next_pw, next_role, json.dumps(next_perms),
             next_active, now_iso, user_id),
        )
        if body.is_active is False or body.new_password is not None:
            await _revoke(conn, now_iso, user_id, target_username)
        updated_row = await _user_or_404(conn, user_id)
    await publish_event(
        request, "user.updated",
        {
            "user_id": user_id, "username": target_username, "role": next_role,
            "is_active": bool(next_active), "password_reset": body.new_password is not None,
        },
    )
    return _to_dto(updated_row)

@router.delete("/{user_id}")
async def delete_user(
    user_id: str, request: Request,
    principal: AuthPrincipal = Depends(require_permission("users:manage")),
) -> dict[str, Any]:
    """Delete a sub-account and revoke all its active sessions."""
    db, now_iso = cast(Database, request.app.state.db), utc_now_iso()
    async with db.write_transaction() as conn:
        row = await _user_or_404(conn, user_id)
        if str(row["role"]) == "owner":
            raise AppError(
                403, "owner_protected", "主账号（owner）不可删除", error_type="permission_error"
            )
        if str(row["role"]) == "admin" and principal.role != "owner":
            raise AppError(
                403, "permission_denied", "仅主账号（owner）可删除管理员账号",
                error_type="permission_error",
            )
        if user_id == principal.user_id:
            raise AppError(400, "cannot_delete_self", "不能删除当前正在登录的账号")
        target_username = str(row["username"])
        await _revoke(conn, now_iso, user_id, target_username)
        await conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
    await publish_event(
        request, "user.deleted",
        {"user_id": user_id, "username": target_username, "actor": principal.subject},
    )
    return {"ok": True, "deleted_user_id": user_id}
