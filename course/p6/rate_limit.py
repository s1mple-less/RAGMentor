"""[P6] 用线程安全的滑动时间窗口限制单个地址的请求频率，再限制同时运行的推理任务数，保护单并发模型服务。"""

from collections import deque
import threading
import time


class SlidingWindowRateLimiter:
    # 每个来源在 window_seconds 秒内最多放行 max_requests 次。clock 提供当前时间，测试时可替换为模拟时钟。
    def __init__(self, max_requests=20, window_seconds=60.0, clock=time.monotonic):
        if max_requests <= 0 or window_seconds <= 0:
            raise ValueError("max_requests and window_seconds must be positive")
        self.max_requests = int(max_requests)
        self.window_seconds = float(window_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets = {}

    # 按 key 区分访问来源，移除过期请求后判断是否放行。返回布尔值以及剩余次数、建议等待秒数。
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
            # 定期移除过期记录，防止长期运行时不断积累不再访问的地址。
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
    """用信号量限制并发推理数量，等待超过指定时长便返回失败。"""

    # 用信号量限制同时推理的请求数 max_concurrent，acquire_timeout 是等待空位的最长秒数。
    def __init__(self, max_concurrent=2, acquire_timeout=15.0):
        if max_concurrent <= 0:
            raise ValueError("max_concurrent must be positive")
        self.max_concurrent = int(max_concurrent)
        self.acquire_timeout = float(acquire_timeout)
        self._semaphore = threading.BoundedSemaphore(self.max_concurrent)

    # 尝试占用一个推理名额，返回是否成功。成功后需配对调用 release。
    def acquire(self):
        return self._semaphore.acquire(timeout=self.acquire_timeout)

    # 请求结束时归还名额，让等待中的其他请求可以进入。
    def release(self):
        self._semaphore.release()
