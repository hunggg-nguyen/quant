"""Redis leader lease with fencing tokens (multi-host). Drop-in for the SQLite `Lease`.

Acquire/renew/takeover are one atomic Lua script: the holder key carries a TTL (so a dead leader's lease
expires on its own) and a separate counter is INCR'd on every change of leader — that monotone counter is
the fencing epoch downstream consumers use to reject a stale leader's messages."""
from __future__ import annotations

import redis

_ACQUIRE = """
local cur = redis.call('GET', KEYS[1])
if cur == ARGV[1] then
  redis.call('PEXPIRE', KEYS[1], ARGV[2])
  return tonumber(redis.call('GET', KEYS[2]) or '1')
end
if cur == false then
  redis.call('SET', KEYS[1], ARGV[1], 'PX', ARGV[2])
  return redis.call('INCR', KEYS[2])
end
return -1
"""
_RELEASE = """
if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) end
return 0
"""


class RedisLease:
    def __init__(self, url: str, name: str, ttl: float = 6.0) -> None:
        self.r = redis.Redis.from_url(url, socket_timeout=3, socket_connect_timeout=3)
        self.name, self.ttl = name, ttl
        self._holder_key, self._epoch_key = f"lease:{name}:holder", f"lease:{name}:epoch"
        self._acquire, self._release = self.r.register_script(_ACQUIRE), self.r.register_script(_RELEASE)

    def acquire(self, holder: str, now: float | None = None) -> int | None:
        """Epoch if `holder` is leader (acquired or renewed), else None. `now` is ignored: Redis owns the clock,
        so hosts with skewed clocks can't both believe they lead."""
        try:
            epoch = int(self._acquire(keys=[self._holder_key, self._epoch_key], args=[holder, int(self.ttl * 1000)]))
        except redis.RedisError:
            return None                                 # can't prove leadership => don't lead
        return None if epoch < 0 else epoch

    def release(self, holder: str) -> None:
        try:
            self._release(keys=[self._holder_key], args=[holder])
        except redis.RedisError:
            pass


def open_lease(target: str, name: str, ttl: float = 6.0):  # type: ignore[no-untyped-def]
    """`redis://...` -> RedisLease; anything else is a SQLite file path (single host)."""
    if target.startswith(("redis://", "rediss://")):
        return RedisLease(target, name, ttl)
    from lab.stream.lease import Lease
    return Lease(target, name, ttl)

