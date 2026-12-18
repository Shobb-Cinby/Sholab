"""App-scoped async EventBus backed by SQLite ring buffer for SSE replay."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import Any

from app.db.database import Database, utc_now_iso
from app.schemas import EventRecordDTO


def _enqueue_nonblocking(
    queue: asyncio.Queue[EventRecordDTO | None],
    item: EventRecordDTO | None,
) -> None:
    if queue.full():
        with contextlib.suppress(asyncio.QueueEmpty):
            queue.get_nowait()
    with contextlib.suppress(asyncio.QueueFull):
        queue.put_nowait(item)


class EventBus:
    """Instance-scoped async EventBus with SQLite persistence for Last-Event-ID replay."""

    def __init__(
        self,
        db: Database,
        ring_size: int = 1000,
        queue_maxsize: int = 256,
        max_subscribers: int = 128,
    ) -> None:
        self._db = db
        self._ring_size = ring_size
        self._queue_maxsize = queue_maxsize
        self._max_subscribers = max(8, int(max_subscribers))
        self._subscribers: set[asyncio.Queue[EventRecordDTO | None]] = set()
        self._publish_lock_loop: asyncio.AbstractEventLoop | None = None
        self._publish_lock: asyncio.Lock | None = None
        self._closed = False

    def _get_publish_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._publish_lock is None or self._publish_lock_loop is not loop:
            self._publish_lock_loop = loop
            self._publish_lock = asyncio.Lock()
        return self._publish_lock

    async def publish(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        runtime_id: str | None = None,
        job_id: str | None = None,
    ) -> EventRecordDTO:
        """Persist an event into SQLite ring buffer and fan out to live SSE subscribers."""
        created_at = utc_now_iso()
        payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        async with self._get_publish_lock():
            async with self._db.write_transaction() as conn:
                cursor = await conn.execute(
                    "INSERT INTO events (event_type, runtime_id, job_id, payload_json, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (event_type, runtime_id, job_id, payload_json, created_at),
                )
                event_id = int(cursor.lastrowid or 0)
                await cursor.close()
                if (cutoff := event_id - self._ring_size) > 0:
                    await conn.execute("DELETE FROM events WHERE id <= ?", (cutoff,))

            record = EventRecordDTO(
                id=event_id, event_type=event_type, runtime_id=runtime_id,
                job_id=job_id, payload=payload, created_at=created_at,
            )
            for queue in list(self._subscribers):
                _enqueue_nonblocking(queue, record)
            return record

    async def replay_since(self, last_event_id: int, *, limit: int = 200) -> list[EventRecordDTO]:
        """Read-only replay of persisted events strictly after last_event_id."""
        async with self._db.connection() as conn:
            cursor = await conn.execute(
                "SELECT id, event_type, runtime_id, job_id, payload_json, created_at "
                "FROM events WHERE id > ? ORDER BY id ASC LIMIT ?",
                (last_event_id, limit),
            )
            rows = await cursor.fetchall()
            await cursor.close()

        records: list[EventRecordDTO] = []
        for row in rows:
            try:
                parsed = json.loads(row["payload_json"])
                parsed_payload = parsed if isinstance(parsed, dict) else {"value": parsed}
            except json.JSONDecodeError:
                parsed_payload = {}
            records.append(EventRecordDTO(
                id=int(row["id"]), event_type=str(row["event_type"]),
                runtime_id=row["runtime_id"], job_id=row["job_id"],
                payload=parsed_payload, created_at=str(row["created_at"]),
            ))
        return records

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    @property
    def max_subscribers(self) -> int:
        return self._max_subscribers

    async def subscribe(
        self,
        *,
        last_event_id: int | None = None,
        on_idle: Callable[[], Awaitable[bool]] | None = None,
        idle_interval_sec: float = 15.0,
    ) -> AsyncGenerator[EventRecordDTO, None]:
        """Yield missed events (if last_event_id given) followed by live published events."""
        queue: asyncio.Queue[EventRecordDTO | None] = asyncio.Queue(maxsize=self._queue_maxsize)
        self._subscribers.add(queue)
        last_seen_id = last_event_id or 0
        try:
            if last_event_id is not None:
                for item in await self.replay_since(last_event_id):
                    if item.id > last_seen_id:
                        last_seen_id = item.id
                        yield item
            while not self._closed:
                if on_idle is not None:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=idle_interval_sec)
                    except TimeoutError:
                        if not await on_idle():
                            break
                        continue
                else:
                    event = await queue.get()
                if event is None:
                    break
                if event.id <= last_seen_id:
                    continue
                last_seen_id = event.id
                yield event
        finally:
            self._subscribers.discard(queue)

    async def close(self) -> None:
        """Close the bus and wake all active SSE subscribers for graceful shutdown."""
        self._closed = True
        for queue in list(self._subscribers):
            _enqueue_nonblocking(queue, None)
        self._subscribers.clear()
