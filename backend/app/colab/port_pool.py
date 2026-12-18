"""Loopback tunnel port pool backed by SQLite BEGIN IMMEDIATE + partial unique indexes."""

from __future__ import annotations

import aiosqlite

from app.db.database import Database
from app.errors import AppError
from app.schemas import ACTIVE_RUNTIME_STATUSES

_ACTIVE_PH = ",".join("?" for _ in ACTIVE_RUNTIME_STATUSES)


class PortPool:
    """Allocates unique local loopback ports in [port_start, port_end] for active runtimes."""

    def __init__(self, db: Database, *, port_start: int = 39200, port_end: int = 39249) -> None:
        if port_end < port_start:
            raise ValueError("port_end must be >= port_start")
        self._db = db
        self.port_start = port_start
        self.port_end = port_end

    async def get_in_use_ports_in_tx(
        self, conn: aiosqlite.Connection, *, exclude_runtime_id: str | None = None
    ) -> set[int]:
        if exclude_runtime_id is not None:
            cursor = await conn.execute(
                f"SELECT comfy_local_port, tts_local_port, llm_local_port "
                f"FROM runtimes WHERE status IN ({_ACTIVE_PH}) AND id != ?",
                (*ACTIVE_RUNTIME_STATUSES, exclude_runtime_id),
            )
        else:
            cursor = await conn.execute(
                f"SELECT comfy_local_port, tts_local_port, llm_local_port "
                f"FROM runtimes WHERE status IN ({_ACTIVE_PH})",
                ACTIVE_RUNTIME_STATUSES,
            )
        rows = await cursor.fetchall()
        await cursor.close()
        used: set[int] = set()
        for row in rows:
            for col in ("comfy_local_port", "tts_local_port", "llm_local_port"):
                if row[col] is not None:
                    used.add(int(row[col]))
        return used

    async def get_in_use_ports(self) -> set[int]:
        async with self._db.connection() as conn:
            return await self.get_in_use_ports_in_tx(conn)

    async def allocate_engine_ports_in_tx(
        self,
        conn: aiosqlite.Connection,
        *,
        need_comfy: bool,
        need_tts: bool,
        need_llm: bool = False,
        exclude_runtime_id: str | None = None,
    ) -> tuple[int | None, int | None, int | None]:
        used = await self.get_in_use_ports_in_tx(conn, exclude_runtime_id=exclude_runtime_id)
        needed = int(need_comfy) + int(need_tts) + int(need_llm)
        if needed == 0:
            return (None, None, None)
        chosen = [p for p in range(self.port_start, self.port_end + 1) if p not in used][:needed]
        if len(chosen) < needed:
            raise AppError(
                status_code=503,
                code="port_pool_exhausted",
                message=(
                    f"No available loopback tunnel ports in range "
                    f"{self.port_start}-{self.port_end}"
                ),
                error_type="server_error",
            )
        idx = 0
        comfy_port: int | None = None
        tts_port: int | None = None
        llm_port: int | None = None
        if need_comfy:
            comfy_port = chosen[idx]
            idx += 1
        if need_tts:
            tts_port = chosen[idx]
            idx += 1
        if need_llm:
            llm_port = chosen[idx]
        return (comfy_port, tts_port, llm_port)

    async def allocate_ports_in_tx(
        self, conn: aiosqlite.Connection, *, need_comfy: bool, need_tts: bool
    ) -> tuple[int | None, int | None]:
        comfy_port, tts_port, _ = await self.allocate_engine_ports_in_tx(
            conn, need_comfy=need_comfy, need_tts=need_tts, need_llm=False
        )
        return (comfy_port, tts_port)

    async def assign_ports_atomic(
        self, *, runtime_id: str, need_comfy: bool, need_tts: bool
    ) -> tuple[int | None, int | None]:
        async with self._db.write_transaction() as conn:
            comfy_port, tts_port, _ = await self.allocate_engine_ports_in_tx(
                conn, need_comfy=need_comfy, need_tts=need_tts, exclude_runtime_id=runtime_id
            )
            cursor = await conn.execute(
                f"UPDATE runtimes SET comfy_local_port = ?, tts_local_port = ? "
                f"WHERE id = ? AND status IN ({_ACTIVE_PH})",
                (comfy_port, tts_port, runtime_id, *ACTIVE_RUNTIME_STATUSES),
            )
            updated = cursor.rowcount
            await cursor.close()
            if updated == 0:
                raise AppError(
                    status_code=404,
                    code="runtime_not_found",
                    message=f"Active runtime '{runtime_id}' not found for port assignment",
                    error_type="not_found_error",
                )
            return (comfy_port, tts_port)

    async def assign_engine_ports_atomic(
        self,
        *,
        runtime_id: str,
        need_comfy: bool,
        need_tts: bool,
        need_llm: bool = False,
    ) -> tuple[int | None, int | None, int | None]:
        async with self._db.write_transaction() as conn:
            comfy_port, tts_port, llm_port = await self.allocate_engine_ports_in_tx(
                conn,
                need_comfy=need_comfy,
                need_tts=need_tts,
                need_llm=need_llm,
                exclude_runtime_id=runtime_id,
            )
            cursor = await conn.execute(
                f"UPDATE runtimes SET comfy_local_port = ?, tts_local_port = ?, "
                f"llm_local_port = ? WHERE id = ? AND status IN ({_ACTIVE_PH})",
                (comfy_port, tts_port, llm_port, runtime_id, *ACTIVE_RUNTIME_STATUSES),
            )
            updated = cursor.rowcount
            await cursor.close()
            if updated == 0:
                raise AppError(
                    status_code=404,
                    code="runtime_not_found",
                    message=f"Active runtime '{runtime_id}' not found for port assignment",
                    error_type="not_found_error",
                )
            return (comfy_port, tts_port, llm_port)

    async def ensure_engine_ports_atomic(
        self,
        *,
        runtime_id: str,
        add_comfy: bool = False,
        add_tts: bool = False,
        add_llm: bool = False,
    ) -> tuple[int | None, int | None, int | None]:
        """Allocate missing engine ports for active runtime without rotating existing ones."""
        async with self._db.write_transaction() as conn:
            cur = await conn.execute(
                f"SELECT comfy_local_port, tts_local_port, llm_local_port "
                f"FROM runtimes WHERE id = ? AND status IN ({_ACTIVE_PH}) LIMIT 1",
                (runtime_id, *ACTIVE_RUNTIME_STATUSES),
            )
            row = await cur.fetchone()
            await cur.close()
            if row is None:
                raise AppError(
                    status_code=404,
                    code="runtime_not_found",
                    message=f"Active runtime '{runtime_id}' not found for port update",
                    error_type="not_found_error",
                )
            cur_c = int(row["comfy_local_port"]) if row["comfy_local_port"] is not None else None
            cur_t = int(row["tts_local_port"]) if row["tts_local_port"] is not None else None
            cur_l = int(row["llm_local_port"]) if row["llm_local_port"] is not None else None
            need_c = bool(add_comfy and cur_c is None)
            need_t = bool(add_tts and cur_t is None)
            need_l = bool(add_llm and cur_l is None)
            if not (need_c or need_t or need_l):
                return (cur_c, cur_t, cur_l)
            new_c, new_t, new_l = await self.allocate_engine_ports_in_tx(
                conn, need_comfy=need_c, need_tts=need_t, need_llm=need_l
            )
            final_c = cur_c if cur_c is not None else new_c
            final_t = cur_t if cur_t is not None else new_t
            final_l = cur_l if cur_l is not None else new_l
            await conn.execute(
                "UPDATE runtimes SET comfy_local_port = ?, tts_local_port = ?, "
                "llm_local_port = ? WHERE id = ?",
                (final_c, final_t, final_l, runtime_id),
            )
            return (final_c, final_t, final_l)
