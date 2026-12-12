from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict, deque
from typing import Any

from .config import settings


class DualTierCache:
    """
    Redis + 进程内 LRU TTL 双轨热缓存与滑动窗口限流器：
    - 生产环境配置 REDIS_URL 且安装 redis 驱动时，优先走 Redis（支持多实例共享缓存与原子 INCR 限流）；
    - 本地开发或 Redis 临时不可达时，自动降级至线程安全进程内 LRU 缓存与内存滑动窗口，保证核心服务可用。
    """

    def __init__(self, redis_url: str = "", max_mem_items: int = 1024) -> None:
        self._lock = threading.Lock()
        self._mem: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._max_mem_items = max_mem_items
        self._rate_windows: dict[str, deque[float]] = {}
        self._redis = None
        if redis_url:
            try:
                import redis  # type: ignore
                client = redis.Redis.from_url(redis_url, decode_responses=True, socket_timeout=1.5)
                client.ping()
                self._redis = client
            except Exception:
                self._redis = None

    @property
    def backend_name(self) -> str:
        return "redis" if self._redis is not None else "memory_lru"

    def get_json(self, key: str) -> Any | None:
        if self._redis is not None:
            try:
                raw = self._redis.get(key)
                return json.loads(raw) if raw else None
            except Exception:
                pass
        now = time.monotonic()
        with self._lock:
            item = self._mem.get(key)
            if not item:
                return None
            exp, payload = item
            if exp < now:
                self._mem.pop(key, None)
                return None
            self._mem.move_to_end(key)
            return json.loads(payload)

    def set_json(self, key: str, value: Any, ttl_sec: int = 86400 * 7) -> None:
        payload = json.dumps(value, ensure_ascii=False)
        if self._redis is not None:
            try:
                self._redis.setex(key, ttl_sec, payload)
                return
            except Exception:
                pass
        exp = time.monotonic() + ttl_sec
        with self._lock:
            self._mem[key] = (exp, payload)
            self._mem.move_to_end(key)
            while len(self._mem) > self._max_mem_items:
                self._mem.popitem(last=False)

    def delete(self, key: str) -> None:
        if self._redis is not None:
            try:
                self._redis.delete(key)
            except Exception:
                pass
        with self._lock:
            self._mem.pop(key, None)

    def check_rate_limit(self, bucket: str, limit: int, window_sec: int = 60) -> tuple[bool, int]:
        """滑动窗口限流：返回 (是否放行, 剩余额度)。"""
        if self._redis is not None:
            try:
                now_ms = int(time.time() * 1000)
                cutoff = now_ms - window_sec * 1000
                rkey = f"rl:{bucket}"
                pipe = self._redis.pipeline()
                pipe.zremrangebyscore(rkey, 0, cutoff)
                pipe.zcard(rkey)
                _, current_count = pipe.execute()
                if current_count >= limit:
                    return False, 0
                pipe2 = self._redis.pipeline()
                pipe2.zadd(rkey, {f"{now_ms}-{time.monotonic_ns()}": now_ms})
                pipe2.expire(rkey, window_sec + 5)
                pipe2.execute()
                return True, max(0, limit - current_count - 1)
            except Exception:
                pass

        now = time.monotonic()
        cutoff = now - window_sec
        with self._lock:
            q = self._rate_windows.setdefault(bucket, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                return False, 0
            q.append(now)
            return True, max(0, limit - len(q))


cache = DualTierCache(redis_url=settings.redis_url)
