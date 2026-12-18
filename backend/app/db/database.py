"""Async aiosqlite database manager with persistent writer/reader pool and WAL support."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import aiosqlite
from aiosqlite.core import _STOP_RUNNING_SENTINEL

from app.db.migrations import run_migrations

logger = logging.getLogger("app.db.database")

_WRITER_PRAGMAS: tuple[str, ...] = (
    "PRAGMA foreign_keys=ON;", "PRAGMA busy_timeout=5000;", "PRAGMA synchronous=NORMAL;",
    "PRAGMA temp_store=MEMORY;", "PRAGMA mmap_size=268435456;",
)
_READER_PRAGMAS: tuple[str, ...] = (
    "PRAGMA query_only=ON;", "PRAGMA foreign_keys=ON;", "PRAGMA busy_timeout=5000;",
    "PRAGMA temp_store=MEMORY;", "PRAGMA mmap_size=268435456;", "PRAGMA cache_size=-32000;",
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format with Z suffix."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def is_iso_expired(expires_at: str | None, *, now: datetime | None = None) -> bool:
    """Return True when an optional ISO-8601 UTC timestamp is present and <= now."""
    if not expires_at:
        return False
    try:
        exp_dt = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
    except ValueError:
        return True
    if exp_dt.tzinfo is None:
        exp_dt = exp_dt.replace(tzinfo=UTC)
    ref = now if now is not None else datetime.now(UTC)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=UTC)
    return exp_dt <= ref


async def _apply_pragmas(conn: aiosqlite.Connection, pragmas: tuple[str, ...]) -> None:
    for stmt in pragmas:
        await conn.execute(stmt)


def _stop_conn_nowait(conn: aiosqlite.Connection | None) -> None:
    """Stop an aiosqlite worker thread without attaching an event-loop Future."""
    if conn is None:
        return
    with contextlib.suppress(Exception):
        tx = getattr(conn, "_tx", None)
        if tx is None or not callable(getattr(tx, "put_nowait", None)):
            conn.stop()
            return
        conn._running = False

        def _close_and_stop() -> object:
            raw_conn = getattr(conn, "_connection", None)
            if raw_conn is not None:
                with contextlib.suppress(Exception):
                    raw_conn.close()
                conn._connection = None
            return _STOP_RUNNING_SENTINEL

        tx.put_nowait((None, _close_and_stop))


def _stop_conns(conns: list[aiosqlite.Connection | None]) -> None:
    for conn in conns:
        _stop_conn_nowait(conn)


def _is_conn_broken(conn: aiosqlite.Connection | None) -> bool:
    if conn is None:
        return True
    return not bool(getattr(conn, "_running", True)) or getattr(conn, "_connection", True) is None


def _is_closed_db_error(exc: BaseException) -> bool:
    if isinstance(exc, (aiosqlite.ProgrammingError, RuntimeError)):
        return "closed" in str(exc).lower() or "not running" in str(exc).lower()
    if isinstance(exc, aiosqlite.OperationalError):
        msg = str(exc).lower()
        return "closed" in msg or "disk i/o error" in msg
    return False


class Database:
    """Instance-scoped async SQLite database manager (attach to app.state.db)."""

    def __init__(
        self,
        db_path: Path,
        *,
        reader_pool_size: int = 4,
        read_pool_size: int | None = None,
    ) -> None:
        self.db_path = db_path
        self._is_memory = str(db_path) == ":memory:"
        self._target: str | Path = (
            f"file:mem_{uuid.uuid4().hex}?mode=memory&cache=shared" if self._is_memory else db_path
        )
        pool_size = read_pool_size if read_pool_size is not None else reader_pool_size
        self._read_pool_size = max(1, int(pool_size))
        self._loop: asyncio.AbstractEventLoop | None = None
        self._init_lock: asyncio.Lock | None = None
        self._write_lock: asyncio.Lock | None = None
        self._read_pool: asyncio.Queue[aiosqlite.Connection] | None = None
        self._writer_conn: aiosqlite.Connection | None = None
        self._reader_conns: list[aiosqlite.Connection] = []
        self._initialized = False

    @property
    def _write_conn(self) -> aiosqlite.Connection | None:
        return self._writer_conn

    @_write_conn.setter
    def _write_conn(self, value: aiosqlite.Connection | None) -> None:
        self._writer_conn = value

    def __del__(self) -> None:
        writer = getattr(self, "_writer_conn", None)
        readers = getattr(self, "_reader_conns", ())
        _stop_conns([writer, *readers])
        self._writer_conn = None
        if isinstance(readers, list):
            readers.clear()

    def _reset_state(self) -> None:
        self._writer_conn = self._read_pool = self._write_lock = self._init_lock = self._loop = None
        self._reader_conns.clear()
        self._initialized = False

    def _ensure_loop_state(
        self,
    ) -> tuple[asyncio.Lock, asyncio.Lock, asyncio.Queue[aiosqlite.Connection]]:
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            if self._loop is not None:
                _stop_conns([self._writer_conn, *self._reader_conns])
            self._reset_state()
            self._loop = loop
            self._init_lock = asyncio.Lock()
            self._write_lock = asyncio.Lock()
            self._read_pool = asyncio.Queue(maxsize=self._read_pool_size)
        assert self._init_lock is not None and self._write_lock is not None
        assert self._read_pool is not None
        return self._init_lock, self._write_lock, self._read_pool

    async def _open_writer(self) -> aiosqlite.Connection:
        if not self._is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(self._target, uri=self._is_memory, isolation_level=None)
        try:
            conn.row_factory = aiosqlite.Row
            if not self._is_memory:
                await conn.execute("PRAGMA journal_mode=WAL;")
            await _apply_pragmas(conn, _WRITER_PRAGMAS)
            return conn
        except BaseException:
            with contextlib.suppress(Exception):
                await conn.close()
            raise

    async def _open_reader(self) -> aiosqlite.Connection:
        conn = await aiosqlite.connect(self._target, uri=self._is_memory, isolation_level=None)
        try:
            conn.row_factory = aiosqlite.Row
            await _apply_pragmas(conn, _READER_PRAGMAS)
            return conn
        except BaseException:
            with contextlib.suppress(Exception):
                await conn.close()
            raise

    async def _ensure_pool(self, *, migrate: bool = False) -> None:
        init_lock, _, read_pool = self._ensure_loop_state()
        async with init_lock:
            if self._writer_conn is None:
                self._writer_conn = await self._open_writer()
            if migrate and not self._initialized:
                await run_migrations(self._writer_conn)
                await self._writer_conn.commit()
                self._initialized = True
            while len(self._reader_conns) < self._read_pool_size:
                self._reader_conns.append(reader := await self._open_reader())
                read_pool.put_nowait(reader)

    async def initialize(self) -> None:
        """Create parent directory, enable WAL/FK pragmas, apply DDL, and warm connection pool."""
        await self._ensure_pool(migrate=True)

    async def _replenish_evicted_reader(
        self, pool: asyncio.Queue[aiosqlite.Connection]
    ) -> None:
        async def _do_replenish() -> None:
            init_lock = self._init_lock
            if init_lock is None or self._read_pool is not pool:
                return
            async with init_lock:
                while (
                    self._read_pool is pool
                    and len(self._reader_conns) < self._read_pool_size
                    and not pool.full()
                ):
                    last_exc: Exception | None = None
                    replacement: aiosqlite.Connection | None = None
                    for attempt in range(2):
                        try:
                            replacement = await self._open_reader()
                            break
                        except Exception as exc:
                            last_exc = exc
                            if attempt == 0:
                                await asyncio.sleep(0.02)
                    if replacement is None:
                        logger.warning(
                            "Failed to open replacement SQLite reader connection: %s",
                            last_exc,
                        )
                        return
                    if (
                        self._read_pool is pool
                        and len(self._reader_conns) < self._read_pool_size
                        and not pool.full()
                    ):
                        self._reader_conns.append(replacement)
                        pool.put_nowait(replacement)
                    else:
                        with contextlib.suppress(Exception):
                            await replacement.close()
                        return

        with contextlib.suppress(BaseException):
            await asyncio.shield(_do_replenish())

    async def _swap_broken_borrowed_reader(
        self, pool: asyncio.Queue[aiosqlite.Connection], broken: aiosqlite.Connection
    ) -> aiosqlite.Connection:
        if self._read_pool is pool and broken in self._reader_conns:
            self._reader_conns.remove(broken)
        _stop_conn_nowait(broken)
        fresh = await self._open_reader()
        if self._read_pool is pool:
            self._reader_conns.append(fresh)
        return fresh

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[aiosqlite.Connection]:
        """Yield a pooled read-only connection with query_only=ON and foreign keys enabled."""
        await self._ensure_pool()
        assert self._read_pool is not None
        pool = self._read_pool
        conn = await pool.get()
        healthy = not _is_conn_broken(conn)
        body_err: BaseException | None = None
        try:
            if not healthy:
                conn = await self._swap_broken_borrowed_reader(pool, conn)
                healthy = True
            yield conn
        except BaseException as exc:
            body_err = exc
            raise
        finally:
            try:
                if _is_conn_broken(conn) or (
                    body_err is not None and _is_closed_db_error(body_err)
                ):
                    healthy = False
                elif conn.in_transaction:
                    try:
                        await asyncio.shield(conn.rollback())
                    except BaseException:
                        healthy = False
                        if body_err is None:
                            raise
                elif isinstance(body_err, (aiosqlite.Error, RuntimeError)):
                    try:
                        probe = await asyncio.shield(conn.execute("SELECT 1;"))
                        await asyncio.shield(probe.close())
                    except BaseException:
                        healthy = False
            finally:
                if self._read_pool is pool and conn in self._reader_conns:
                    if healthy:
                        pool.put_nowait(conn)
                    else:
                        self._reader_conns.remove(conn)
                        _stop_conn_nowait(conn)
                        await self._replenish_evicted_reader(pool)

    async def _reconnect_writer_locked(
        self, broken: aiosqlite.Connection | None
    ) -> aiosqlite.Connection | None:
        if broken is not None:
            _stop_conn_nowait(broken)
        if self._writer_conn is broken:
            self._writer_conn = None
        if self._loop is None:
            return None
        try:
            reconnected = await asyncio.shield(self._open_writer())
        except BaseException:
            logger.warning("Failed to auto-reconnect SQLite writer connection", exc_info=True)
            return None
        if self._loop is None:
            _stop_conn_nowait(reconnected)
            return None
        self._writer_conn = reconnected
        return reconnected

    @asynccontextmanager
    async def write_transaction(self) -> AsyncIterator[aiosqlite.Connection]:
        """Yield the persistent writer wrapped in an atomic BEGIN IMMEDIATE transaction."""
        await self._ensure_pool()
        assert self._write_lock is not None
        async with self._write_lock:
            conn = self._writer_conn
            if conn is None or _is_conn_broken(conn):
                conn = await self._reconnect_writer_locked(conn)
                if conn is None:
                    conn = await self._open_writer()
                    self._writer_conn = conn
            if conn.in_transaction:
                try:
                    await asyncio.shield(conn.rollback())
                except BaseException:
                    conn = await self._reconnect_writer_locked(conn)
                    if conn is None:
                        conn = await self._open_writer()
                        self._writer_conn = conn
            try:
                await conn.execute("BEGIN IMMEDIATE;")
            except (aiosqlite.Error, RuntimeError) as exc:
                if _is_conn_broken(conn) or _is_closed_db_error(exc):
                    conn = await self._reconnect_writer_locked(conn)
                    if conn is None:
                        conn = await self._open_writer()
                        self._writer_conn = conn
                    await conn.execute("BEGIN IMMEDIATE;")
                else:
                    raise
            try:
                yield conn
            except BaseException as exc:
                if _is_conn_broken(conn) or _is_closed_db_error(exc):
                    await self._reconnect_writer_locked(conn)
                elif conn.in_transaction:
                    try:
                        await asyncio.shield(conn.rollback())
                    except BaseException:
                        await self._reconnect_writer_locked(conn)
                raise
            else:
                try:
                    await conn.execute("COMMIT;")
                except BaseException as exc:
                    if _is_conn_broken(conn) or _is_closed_db_error(exc):
                        await self._reconnect_writer_locked(conn)
                    elif conn.in_transaction:
                        try:
                            await asyncio.shield(conn.rollback())
                        except BaseException:
                            await self._reconnect_writer_locked(conn)
                    raise

    async def close(self) -> None:
        """Close the persistent writer and all pooled reader connections."""
        same_loop = self._loop is asyncio.get_running_loop()
        init_lock = self._init_lock if same_loop else None
        write_lock = self._write_lock if same_loop else None

        async def _drain() -> tuple[aiosqlite.Connection | None, list[aiosqlite.Connection]]:
            writer_c, readers_c = self._writer_conn, list(self._reader_conns)
            self._reset_state()
            return writer_c, readers_c

        if init_lock is not None and write_lock is not None:
            async with init_lock, write_lock:
                writer, readers = await _drain()
        else:
            writer, readers = await _drain()
        for conn in (writer, *readers):
            if conn is None:
                continue
            with contextlib.suppress(Exception):
                if same_loop:
                    await conn.close()
                else:
                    _stop_conn_nowait(conn)

    async def check_health(self) -> bool:
        """Execute a strictly read-only health query."""
        try:
            async with self.connection() as conn:
                cursor = await conn.execute("SELECT 1;")
                row = await cursor.fetchone()
                await cursor.close()
                return row is not None and int(row[0]) == 1
        except Exception:
            return False
