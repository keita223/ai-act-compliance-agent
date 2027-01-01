"""Limits of the public demo: audits per IP, audits per day, audits at once.

Counters live in memory (decision 6.2-1a): right with ONE Cloud Run instance
(max-instances=1). They reset when the instance restarts; the last safety net
is a free-tier LLM key without billing. In production, use a shared store
(e.g. Redis).

Limits are read from the environment (see .env.example):
    DEMO_AUDITS_PER_IP_PER_HOUR (default 3)
    DEMO_AUDITS_PER_DAY         (default 100)
    DEMO_MAX_CONCURRENT_AUDITS  (default 2)
"""

import math
import os
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

HOUR_S = 3600.0
DAY_S = 24 * HOUR_S
ALL = "all"  # the key of the global (daily) counter


@dataclass(frozen=True)
class Refusal:
    """Why a request is refused, for the HTTP answer."""

    status_code: int  # 429 (limit reached) or 503 (busy)
    message: str
    retry_after_s: int  # for the Retry-After header


class SlidingWindow:
    """At most `limit` events per key in any window of `window_s` seconds.

    Not thread-safe on its own: DemoLimits holds the lock.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        self.limit = limit
        self.window_s = window_s
        self.events: dict[str, list[float]] = defaultdict(list)

    def retry_after(self, key: str, now: float) -> float | None:
        """None if one more event is allowed now, else the seconds to wait
        until the oldest event leaves the window."""
        recent = [t for t in self.events.get(key, []) if now - t < self.window_s]
        if recent:
            self.events[key] = recent
        else:  # forget idle keys: one entry per visitor IP would pile up
            self.events.pop(key, None)
        if len(recent) < self.limit:
            return None
        return recent[0] + self.window_s - now  # events are in time order

    def record(self, key: str, now: float) -> None:
        """Count one event for this key at `now`."""
        self.events[key].append(now)


class DemoLimits:
    """Per-IP window + global daily window + a cap on concurrent audits."""

    def __init__(
        self,
        per_ip_per_hour: int = 3,
        per_day: int = 100,
        max_concurrent: int = 2,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.per_ip = SlidingWindow(per_ip_per_hour, HOUR_S)
        self.daily = SlidingWindow(per_day, DAY_S)
        self.running = threading.BoundedSemaphore(max_concurrent)
        self.lock = threading.Lock()  # path operations run in several threads
        self.clock = clock

    def admit(self, ip: str) -> Refusal | None:
        """Count one audit for `ip` if BOTH windows allow it, else refuse.

        Check both windows first, then record in both, all under the lock:
        a refusal must not use a place in the other window.
        Per-IP refusal: 429 "You reached ... audits per hour ...".
        Daily refusal: 429 "The demo reached its daily limit ...".
        retry_after_s: rounded UP (math.ceil), at least 1.
        """
        with self.lock:
            now = self.clock()
            wait_ip = self.per_ip.retry_after(ip, now)
            if wait_ip is not None:
                return Refusal(
                    429,
                    f"You reached {self.per_ip.limit} audits per hour. "
                    "Please retry later.",
                    max(1, math.ceil(wait_ip)),
                )
            wait_all = self.daily.retry_after(ALL, now)
            if wait_all is not None:
                return Refusal(
                    429,
                    "The demo reached its daily limit. Please retry tomorrow.",
                    max(1, math.ceil(wait_all)),
                )
            # Both allow it: only now take a place in each.
            self.per_ip.record(ip, now)
            self.daily.record(ALL, now)
            return None

    def try_start(self) -> bool:
        """Take a place among the running audits without waiting.

        False if `max_concurrent` audits are already running.
        """
        return self.running.acquire(blocking=False)

    def finish(self) -> None:
        """Give the place back (call it in a `finally`)."""
        self.running.release()


BUSY = Refusal(503, "The demo is busy. Please retry in a minute.", 60)


def limits_from_env() -> DemoLimits:
    """DemoLimits with the values of the environment, or the defaults."""
    return DemoLimits(
        per_ip_per_hour=int(os.getenv("DEMO_AUDITS_PER_IP_PER_HOUR", "3")),
        per_day=int(os.getenv("DEMO_AUDITS_PER_DAY", "100")),
        max_concurrent=int(os.getenv("DEMO_MAX_CONCURRENT_AUDITS", "2")),
    )


def client_ip(forwarded_for: str | None, peer: str | None) -> str:
    """The IP to rate-limit.

    Behind Cloud Run the peer may be Google's proxy and the visitor's IP is in
    X-Forwarded-For. TO CHECK at deployment (6.7), in the Cloud Run docs and
    with a real request: which value of the header the proxy adds. Until then:
    the peer address, or "unknown". Kept in one function on purpose.
    """
    return peer or "unknown"
