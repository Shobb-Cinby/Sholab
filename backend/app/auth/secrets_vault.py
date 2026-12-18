"""Pure-stdlib encrypted runtime secret vault backed by settings_kv."""
from __future__ import annotations

import base64  # noqa: E401
import configparser
import contextlib
import hashlib
import hmac
import io
import json
import os
import re
from typing import Any

from app.auth.deps import db_fetch_one
from app.db.database import Database, utc_now_iso

RUNTIME_SECRETS_KEY = "runtime_secrets_v1"

def _derive_keys(secret: str, salt: bytes) -> tuple[bytes, bytes]:
    dk = hashlib.pbkdf2_hmac("sha256", secret.encode("utf-8"), salt, 100_000, dklen=64)
    return dk[:32], dk[32:]

def _xor_ctr(enc_key: bytes, nonce: bytes, data: bytes) -> bytes:
    out = bytearray(len(data))
    for off in range(0, len(data), 32):
        blk = hmac.new(enc_key, nonce + (off // 32).to_bytes(4, "big"), hashlib.sha256).digest()
        for i, b in enumerate(data[off : off + 32]):
            out[off + i] = b ^ blk[i]
    return bytes(out)

def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")

def _encrypt_payload(payload: dict[str, Any], secret: str) -> str:
    salt, nonce = os.urandom(16), os.urandom(16)
    enc_key, mac_key = _derive_keys(secret, salt)
    ct = _xor_ctr(enc_key, nonce, json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    mac = hmac.new(mac_key, b"v1" + salt + nonce + ct, hashlib.sha256).digest()
    return json.dumps(
        {"v": 1, "salt": _b64(salt), "nonce": _b64(nonce), "ct": _b64(ct), "mac": _b64(mac)},
        separators=(",", ":"),
    )

def _decrypt_payload(raw_json: str, secret: str) -> dict[str, Any] | None:
    try:
        env = json.loads(raw_json)
        if not isinstance(env, dict) or env.get("v") != 1:
            return None
        salt = base64.b64decode(env["salt"], validate=True)
        nonce = base64.b64decode(env["nonce"], validate=True)
        ct = base64.b64decode(env["ct"], validate=True)
        mac_tag = base64.b64decode(env["mac"], validate=True)
    except Exception:
        return None
    enc_key, mac_key = _derive_keys(secret, salt)
    expected = hmac.new(mac_key, b"v1" + salt + nonce + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(mac_tag, expected):
        return None
    try:
        decoded = json.loads(_xor_ctr(enc_key, nonce, ct).decode("utf-8"))
        return decoded if isinstance(decoded, dict) else None
    except Exception:
        return None

def mask_secret_token(token: str | None) -> str | None:
    """Return a masked representation of a secret token without exposing its full value."""
    if not token:
        return None
    return "*" * len(token) if len(token) <= 8 else f"{token[:4]}...{token[-4:]}"

_MAX_RCLONE_CONF_CHARS = 32_768
_SAFE_REMOTE_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")


_LEGACY_DEFAULT_CLIENT_ERR = (
    "Google Colab 平台会查杀任何运行中的 rclone 进程，系统已切换为纯 Python 官方 "
    "Google Drive REST API v3 直连（零 rclone / 零 FUSE）。仅含默认 OAuth Client 的令牌"
    "无法由纯 Python 刷新，请填入包含您自己的 Google Cloud `client_id` 与 `client_secret` "
    "的 OAuth 配置（INI 或 JSON），或 Google Service Account JSON；也可以清空此处配置，直接"
    "使用 Colab 官方原生冷仓库同步模式（同样支持本地 SSD 高速推理与 HF 多级分目录自动备份）。"
)


def _assert_no_json_control_chars(
    obj: Any, *, allow_newlines_keys: frozenset[str] = frozenset(), _top_key: str = ""
) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str) or any(
                ch in ("\r", "\n", "\x00") or ord(ch) < 32 or ord(ch) == 127 for ch in k
            ):
                raise ValueError("Google Drive 凭据 JSON 键名包含非法控制字符。")
            next_top = _top_key or k
            _assert_no_json_control_chars(
                v, allow_newlines_keys=allow_newlines_keys, _top_key=next_top
            )
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_json_control_chars(
                item, allow_newlines_keys=allow_newlines_keys, _top_key=_top_key
            )
    elif isinstance(obj, str):
        allow_nl = _top_key in allow_newlines_keys
        for ch in obj:
            if ch == "\x00":
                raise ValueError("Google Drive 凭据字段包含非法空字符 (NUL)。")
            if ch in ("\r", "\n") and not allow_nl:
                raise ValueError("Google Drive 凭据字段包含非法换行控制字符。")
            if (ord(ch) < 32 or ord(ch) == 127) and ch not in ("\r", "\n"):
                raise ValueError("Google Drive 凭据字段包含非法控制字符。")


def _serialize_ini_section(section: str, items: list[tuple[str, str]]) -> str:
    out_cp = configparser.ConfigParser(interpolation=None)
    out_cp.add_section(section)
    for k, v in items:
        if any(c in k or c in v for c in ("\r", "\n", "\x00")):
            raise ValueError("Google Drive 凭据配置包含非法换行或空字符。")
        out_cp.set(section, k, v)
    buf = io.StringIO()
    out_cp.write(buf)
    return buf.getvalue().strip() + "\n"


def parse_and_normalize_rclone_gdrive_conf(
    raw: str, *, require_direct_api: bool = True
) -> tuple[str, str, bool]:
    """Validate and normalize Google Drive API v3 credentials (INI, OAuth JSON, or SA JSON).

    Returns ``(normalized_ini, remote_name, direct_api_ready)``.
    Raises ``ValueError`` with an actionable Chinese error message if invalid.
    """
    text = raw.strip()
    if not text:
        raise ValueError("Google Drive 凭据配置不能为空。")
    if len(text) > _MAX_RCLONE_CONF_CHARS:
        raise ValueError("Google Drive 凭据配置过长（超过 32 KB）。")
    if "\x00" in text:
        raise ValueError("Google Drive 凭据配置包含非法空字符 (NUL)。")

    if text.startswith("{"):
        try:
            tok_obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"粘贴的 JSON 格式无效：{exc.msg}") from exc
        if not isinstance(tok_obj, dict):
            raise ValueError("Google Drive 凭据必须是 JSON 对象。")
        if str(tok_obj.get("type") or "").strip().lower() == "service_account":
            _assert_no_json_control_chars(
                tok_obj, allow_newlines_keys=frozenset({"private_key"})
            )
            if not tok_obj.get("client_email") or not tok_obj.get("private_key"):
                raise ValueError("Service Account JSON 缺少 `client_email` 或 `private_key`。")
            compact_sa = json.dumps(tok_obj, separators=(",", ":"), ensure_ascii=False)
            extra_root = str(tok_obj.get("root_folder_id") or "").strip()
            sa_items: list[tuple[str, str]] = [
                ("type", "drive"),
                ("scope", "drive"),
                ("service_account_credentials", compact_sa),
            ]
            if extra_root:
                sa_items.append(("root_folder_id", extra_root))
            return _serialize_ini_section("gdrive", sa_items), "gdrive", True

        _assert_no_json_control_chars(tok_obj)
        if not (tok_obj.get("refresh_token") or tok_obj.get("access_token")):
            raise ValueError(
                "OAuth JSON 缺少 `refresh_token` / `access_token`，请提供完整 OAuth 凭据。"
            )
        cid = str(tok_obj.get("client_id") or "").strip()
        csec = str(tok_obj.get("client_secret") or "").strip()
        has_custom = bool(cid and csec)
        if require_direct_api and not has_custom:
            raise ValueError(_LEGACY_DEFAULT_CLIENT_ERR)
        tok_only = {
            k: v
            for k, v in tok_obj.items()
            if k not in {"client_id", "client_secret", "root_folder_id", "team_drive"}
        }
        compact_tok = json.dumps(tok_only, separators=(",", ":"), ensure_ascii=False)
        oauth_items: list[tuple[str, str]] = [("type", "drive"), ("scope", "drive")]
        if cid:
            oauth_items.append(("client_id", cid))
        if csec:
            oauth_items.append(("client_secret", csec))
        if tok_obj.get("root_folder_id"):
            oauth_items.append(("root_folder_id", str(tok_obj["root_folder_id"]).strip()))
        if tok_obj.get("team_drive"):
            oauth_items.append(("team_drive", str(tok_obj["team_drive"]).strip()))
        oauth_items.append(("token", compact_tok))
        return _serialize_ini_section("gdrive", oauth_items), "gdrive", has_custom

    cp = configparser.ConfigParser(interpolation=None)
    try:
        cp.read_string(text)
    except configparser.Error as exc:
        raise ValueError(f"INI 配置格式解析失败：{exc}") from exc

    drive_sec: str | None = None
    for sec in cp.sections():
        if cp.get(sec, "type", fallback="").strip().lower() == "drive":
            drive_sec = sec
            break
    if drive_sec is None:
        raise ValueError(
            "未在配置中找到 `type = drive` 的 Google Drive 远端段落（例如 `[gdrive]`）。"
        )
    if not _SAFE_REMOTE_NAME_RE.fullmatch(drive_sec):
        raise ValueError(
            f"远端名称 `[{drive_sec}]` 包含非法字符，仅允许字母、数字及 `.` `_` `-`。"
        )

    sec_items = dict(cp.items(drive_sec))
    raw_token = sec_items.get("token", "").strip()
    has_sa = bool(
        sec_items.get("service_account_credentials", "").strip()
        or sec_items.get("service_account_file", "").strip()
    )
    if raw_token:
        try:
            tok_parsed = json.loads(raw_token)
        except json.JSONDecodeError as exc:
            raise ValueError(f"`[{drive_sec}]` 中的 `token` 字段不是有效 JSON：{exc.msg}") from exc
        if not isinstance(tok_parsed, dict) or not (
            tok_parsed.get("refresh_token") or tok_parsed.get("access_token")
        ):
            raise ValueError(f"`[{drive_sec}]` 的 `token` 缺少 refresh_token / access_token。")
    elif not has_sa:
        raise ValueError(
            f"`[{drive_sec}]` 缺少 `token`（OAuth 令牌）或 `service_account_credentials`。"
        )

    has_custom_oauth = bool(
        sec_items.get("client_id", "").strip() and sec_items.get("client_secret", "").strip()
    )
    direct_api_ready = has_sa or has_custom_oauth
    if require_direct_api and not direct_api_ready:
        raise ValueError(_LEGACY_DEFAULT_CLIENT_ERR)

    ini_items: list[tuple[str, str]] = []
    for k, v in sec_items.items():
        clean_val = v.strip()
        if k.lower() in {"token", "service_account_credentials"} and clean_val.startswith("{"):
            with contextlib.suppress(json.JSONDecodeError):
                clean_val = json.dumps(
                    json.loads(clean_val), separators=(",", ":"), ensure_ascii=False
                )
        ini_items.append((k, clean_val))
    return _serialize_ini_section(drive_sec, ini_items), drive_sec, direct_api_ready


def inspect_rclone_gdrive_conf(raw: str | None) -> dict[str, Any]:
    """Classify a stored Drive credential string without exposing sensitive values."""
    if not raw or not raw.strip():
        return {
            "configured": False,
            "auth_kind": "none",
            "direct_api_ready": False,
            "remote": None,
        }
    try:
        norm, remote, direct_ready = parse_and_normalize_rclone_gdrive_conf(
            raw, require_direct_api=False
        )
        cp = configparser.ConfigParser(interpolation=None)
        cp.read_string(norm)
        has_sa = bool(
            cp.get(remote, "service_account_credentials", fallback="").strip()
            or cp.get(remote, "service_account_file", fallback="").strip()
        )
        if has_sa:
            auth_kind = "service_account"
        elif direct_ready:
            auth_kind = "oauth_custom"
        else:
            auth_kind = "legacy_rclone_default"
        return {
            "configured": True,
            "auth_kind": auth_kind,
            "direct_api_ready": direct_ready,
            "remote": remote,
        }
    except Exception:
        return {
            "configured": True,
            "auth_kind": "invalid",
            "direct_api_ready": False,
            "remote": None,
        }


def mask_rclone_gdrive_conf(raw: str | None) -> tuple[str | None, str | None]:
    """Return ``(masked_summary, remote_name)`` without exposing tokens or client secrets."""
    if not raw or not raw.strip():
        return None, None
    try:
        norm, remote, direct_ready = parse_and_normalize_rclone_gdrive_conf(
            raw, require_direct_api=False
        )
        cp = configparser.ConfigParser(interpolation=None)
        cp.read_string(norm)
        raw_tok = cp.get(remote, "token", fallback="").strip()
        has_sa = bool(
            cp.get(remote, "service_account_credentials", fallback="").strip()
            or cp.get(remote, "service_account_file", fallback="").strip()
        )
        tok_hint = "ServiceAccount"
        if raw_tok:
            tok_obj = json.loads(raw_tok)
            ref = str(tok_obj.get("refresh_token") or tok_obj.get("access_token") or "")
            tok_hint = f"token={mask_secret_token(ref) or '***'}"
        if has_sa:
            return f"[{remote}] (Service Account · Drive API v3 直连就绪)", remote
        if direct_ready:
            return f"[{remote}] (自定义 OAuth Client · Drive API v3 直连就绪 · {tok_hint})", remote
        return (
            f"[{remote}] (旧版默认 OAuth Client · 无法直连 Drive API v3，启动将自动降级原生冷仓 · "
            f"{tok_hint})",
            remote,
        )
    except Exception:
        return "[gdrive] (已保存)", None


def _summary(payload: dict[str, Any] | None) -> dict[str, Any]:
    p = payload or {}
    hf = v if isinstance((v := p.get("hf_token")), str) and v else None
    civ = v if isinstance((v := p.get("civitai_token")), str) and v else None
    rc = v if isinstance((v := p.get("rclone_gdrive_conf")), str) and v else None
    rc_masked, rc_remote = mask_rclone_gdrive_conf(rc)
    rc_caps = inspect_rclone_gdrive_conf(rc)
    upd = p.get("updated_at")
    return {
        "hf_token_configured": hf is not None, "hf_token_masked": mask_secret_token(hf),
        "civitai_token_configured": civ is not None, "civitai_token_masked": mask_secret_token(civ),
        "rclone_gdrive_configured": rc is not None,
        "rclone_gdrive_masked": rc_masked,
        "rclone_gdrive_remote": rc_remote,
        "rclone_gdrive_api_ready": bool(rc_caps.get("direct_api_ready")),
        "rclone_gdrive_auth_kind": str(rc_caps.get("auth_kind") or "none"),
        "updated_at": upd if isinstance(upd, str) else None,
    }

async def _read_payload(db: Database, session_secret: str) -> dict[str, Any] | None:
    row = await db_fetch_one(
        db, "SELECT value_json FROM settings_kv WHERE key = ? LIMIT 1", (RUNTIME_SECRETS_KEY,)
    )
    return None if row is None else _decrypt_payload(str(row["value_json"]), session_secret)

async def load_runtime_secrets(db: Database, session_secret: str) -> dict[str, str]:
    """Load configured runtime tokens (read-only); returns {} if absent or invalid."""
    payload = await _read_payload(db, session_secret) or {}
    return {
        k: v
        for k in ("hf_token", "civitai_token", "rclone_gdrive_conf")
        if isinstance((v := payload.get(k)), str) and v
    }

async def get_runtime_secrets_summary(db: Database, session_secret: str) -> dict[str, Any]:
    """Return masked runtime secret status without writing to the database."""
    return _summary(await _read_payload(db, session_secret))

async def update_runtime_secrets(
    db: Database, session_secret: str, *,
    hf_token: str | None = None,
    civitai_token: str | None = None,
    rclone_gdrive_conf: str | None = None,
) -> dict[str, Any]:
    """Update runtime secrets atomically in settings_kv (None keeps existing, '' clears)."""
    parsed_rclone: str | None = None
    if rclone_gdrive_conf is not None and rclone_gdrive_conf.strip():
        parsed_rclone, _remote, _custom = parse_and_normalize_rclone_gdrive_conf(
            rclone_gdrive_conf
        )

    def _res(inc: str | None, cur: Any) -> str | None:
        return (
            (cur if isinstance(cur, str) and cur else None)
            if inc is None
            else (inc.strip() or None)
        )

    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        cur = await conn.execute(
            "SELECT value_json FROM settings_kv WHERE key = ? LIMIT 1",
            (RUNTIME_SECRETS_KEY,),
        )
        row = await cur.fetchone()
        await cur.close()
        existing = (
            (_decrypt_payload(str(row["value_json"]), session_secret) or {})
            if row is not None
            else {}
        )
        next_rclone: str | None
        if rclone_gdrive_conf is None:
            cur_rc = existing.get("rclone_gdrive_conf")
            next_rclone = cur_rc if isinstance(cur_rc, str) and cur_rc else None
        elif not rclone_gdrive_conf.strip():
            next_rclone = None
        else:
            next_rclone = parsed_rclone

        next_payload: dict[str, Any] = {
            "hf_token": _res(hf_token, existing.get("hf_token")),
            "civitai_token": _res(civitai_token, existing.get("civitai_token")),
            "rclone_gdrive_conf": next_rclone,
            "updated_at": now_iso,
        }
        encrypted = _encrypt_payload(next_payload, session_secret)
        await conn.execute(
            "INSERT INTO settings_kv (key, value_json, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, "
            "updated_at=excluded.updated_at",
            (RUNTIME_SECRETS_KEY, encrypted, now_iso),
        )
    return _summary(next_payload)
