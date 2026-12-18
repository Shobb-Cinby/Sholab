"""Instance-scoped sliding-window rate limiters for login and API key RPM."""
from __future__ import annotations

import math
import time
from collections import deque


class _SlidingWindowBase:
    def __init__(self, window_sec: int, *, max_buckets: int = 10_000) -> None:
        self.window_sec = window_sec
        self._max_buckets = max(64, int(max_buckets))
        self._buckets: dict[str, deque[float]] = {}

    def _prune(self, key: str, now: float | None) -> tuple[float, deque[float]]:
        current = time.monotonic() if now is None else now
        dq = self._buckets.get(key)
        if dq is None:
            return current, deque()
        cutoff = current - self.window_sec
        while dq and dq[0] <= cutoff:
            dq.popleft()
        if not dq:
            self._buckets.pop(key, None)
        return current, dq

    def _touch_bucket(self, key: str, dq: deque[float], current: float) -> deque[float]:
        if key in self._buckets:
            existing = self._buckets.pop(key)
            self._buckets[key] = existing
            return existing
        if len(self._buckets) >= self._max_buckets:
            cutoff = current - self.window_sec
            stale_keys = [k for k, v in self._buckets.items() if not v or v[-1] <= cutoff]
            for k in stale_keys:
                self._buckets.pop(k, None)
            while len(self._buckets) >= self._max_buckets:
                self._buckets.pop(next(iter(self._buckets)))
        self._buckets[key] = dq
        return dq

    def _retry_after(self, dq: deque[float], current: float) -> int:
        return max(1, math.ceil((dq[0] + self.window_sec) - current))

class LoginRateLimiter(_SlidingWindowBase):
    """Sliding-window login failure limiter keyed by client IP."""

    def __init__(
        self, max_failures: int = 5, window_sec: int = 900, *, max_buckets: int = 10_000
    ) -> None:
        super().__init__(window_sec, max_buckets=max_buckets)
        self.max_failures = max_failures

    def is_blocked(self, ip: str, now: float | None = None) -> tuple[bool, int]:
        """Return (blocked, retry_after_sec) for the given IP."""
        current, dq = self._prune(ip, now)
        if len(dq) >= self.max_failures:
            return True, self._retry_after(dq, current)
        return False, 0

    def record_failure(self, ip: str, now: float | None = None) -> int:
        """Record a failed login attempt and return the current failure count in window."""
        current, dq = self._prune(ip, now)
        target = self._touch_bucket(ip, dq, current)
        target.append(current)
        return len(target)

    def reset(self, ip: str) -> None:
        """Clear recorded failures for an IP after successful login."""
        self._buckets.pop(ip, None)

class KeyRpmLimiter(_SlidingWindowBase):
    """Sliding-window requests-per-minute limiter keyed by API key ID."""

    def __init__(self, window_sec: int = 60, *, max_buckets: int = 10_000) -> None:
        super().__init__(window_sec, max_buckets=max_buckets)

    def check_and_consume(
        self, key_id: str, rpm_limit: int, now: float | None = None
    ) -> tuple[bool, int]:
        """Consume one request slot if under rpm_limit, else return (False, retry_after_sec)."""
        if rpm_limit <= 0:
            return False, max(1, self.window_sec)
        current, dq = self._prune(key_id, now)
        if len(dq) >= rpm_limit:
            return False, self._retry_after(dq, current)
        target = self._touch_bucket(key_id, dq, current)
        target.append(current)
        return True, 0
