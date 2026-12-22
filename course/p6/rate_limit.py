"""Thread-safe per-IP sliding-window rate limiter and concurrency guard.

Protects the local Qwen2.5-3B llama-server (--parallel 1) when exposed publicly.
"""

from collections import deque
import threading
import time


class SlidingWindowRateLimiter:
    def __init__(self, max_requests=20, window_seconds=60.0, clock=time.monotonic):
        if max_requests <= 0 or window_seconds <= 0:
            raise ValueError("max_requests and window_seconds must be positive")
        self.max_requests = int(max_requests)
        self.window_seconds = float(window_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets = {}

    def allow(self, key):
        now = self._clock()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = deque()
                self._buckets[key] = bucket
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1.0, self.window_seconds - (now - bucket[0]))
                return False, {
                    "limit": self.max_requests,
                    "remaining": 0,
                    "retry_after_seconds": round(retry_after, 1),
                }
            bucket.append(now)
            # Periodic cleanup to prevent unbounded key growth under public traffic
            if len(self._buckets) > 4096:
                stale = [k for k, q in self._buckets.items() if not q or q[-1] <= cutoff]
                for k in stale:
                    del self._buckets[k]
            return True, {
                "limit": self.max_requests,
                "remaining": self.max_requests - len(bucket),
                "retry_after_seconds": 0.0,
            }


class ConcurrencyGuard:
    """Caps concurrent heavy LLM generation requests with fast-fail timeout."""

    def __init__(self, max_concurrent=2, acquire_timeout=15.0):
        if max_concurrent <= 0:
            raise ValueError("max_concurrent must be positive")
        self.max_concurrent = int(max_concurrent)
        self.acquire_timeout = float(acquire_timeout)
        self._semaphore = threading.BoundedSemaphore(self.max_concurrent)

    def acquire(self):
        return self._semaphore.acquire(timeout=self.acquire_timeout)

    def release(self):
        self._semaphore.release()
