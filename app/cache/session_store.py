"""Redis-backed shared session state.

Redis is the source of truth for anything another replica or a background worker may need:
call state, generation/turn ids, the (redacted) transcript, caller context, extracted facts,
and cross-replica commands. A replica keeps only non-serializable live handles (WebSocket,
asyncio tasks/queues) for the calls whose media stream it owns.

Key layout (all keys expire after ``session_ttl_s``)::

    call:{id}:session      HASH   state, ids, language, customer_id, timestamps, end reason
    call:{id}:transcript   LIST   JSON segments (redacted), append-only
    call:{id}:context      STRING JSON caller context (tickets, memory) loaded at call start
    call:{id}:facts        HASH   label -> masked value
    call:{id}:commands     PUBSUB channel for cross-replica commands (transfer results, hangup)
    conn:{connection_id}   STRING call id for an ACS callConnectionId
    customer:{id}:memory   STRING JSON long-term memory (``memory_ttl_s``)
    idem:{scope}:{key}     STRING idempotency marker (SET NX)
    outbox:events          LIST   events whose publication failed, retried by the reconciler
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import AsyncIterator, Mapping
from typing import Any, cast

import redis.asyncio as redis

logger = logging.getLogger(__name__)

# Atomic compare-and-set for the generation id: only advance, never go backwards (a delayed
# write from an old generation must not overwrite a newer one).
_ADVANCE_GENERATION = """
local current = tonumber(redis.call('HGET', KEYS[1], 'generation_id') or '0')
local proposed = tonumber(ARGV[1])
if proposed > current then
  redis.call('HSET', KEYS[1], 'generation_id', ARGV[1], 'state', ARGV[2], 'state_at', ARGV[3])
  redis.call('EXPIRE', KEYS[1], ARGV[4])
  return 1
end
if proposed == current then
  redis.call('HSET', KEYS[1], 'state', ARGV[2], 'state_at', ARGV[3])
  return 1
end
return 0
"""


class SessionStore:
    def __init__(self, client: redis.Redis, session_ttl_s: int, memory_ttl_s: int) -> None:
        self._r = client
        self._ttl = session_ttl_s
        self._memory_ttl = memory_ttl_s
        self._advance = client.register_script(_ADVANCE_GENERATION)

    @staticmethod
    def _k(call_id: str, suffix: str) -> str:
        return f"call:{call_id}:{suffix}"

    async def ping(self) -> bool:
        return bool(await self._r.ping())

    # ---------------------------------------------------------------- session hash

    async def create_session(self, call_id: str, fields: Mapping[str, str | int | float]) -> None:
        key = self._k(call_id, "session")
        async with self._r.pipeline(transaction=True) as pipe:
            pipe.hset(key, mapping={k: str(v) for k, v in fields.items()})
            pipe.expire(key, self._ttl)
            if "call_connection_id" in fields:
                pipe.set(f"conn:{fields['call_connection_id']}", call_id, ex=self._ttl)
            await pipe.execute()

    async def update_session(self, call_id: str, fields: Mapping[str, str | int | float]) -> None:
        key = self._k(call_id, "session")
        async with self._r.pipeline(transaction=True) as pipe:
            pipe.hset(key, mapping={k: str(v) for k, v in fields.items()})
            pipe.expire(key, self._ttl)
            await pipe.execute()

    async def get_session(self, call_id: str) -> dict[str, str]:
        return cast(dict[str, str], await self._r.hgetall(self._k(call_id, "session")))

    async def mirror_state(self, call_id: str, state: str, generation_id: int) -> bool:
        res = await self._advance(
            keys=[self._k(call_id, "session")], args=[generation_id, state, f"{time.time():.3f}", self._ttl]
        )
        return bool(res)

    async def call_id_for_connection(self, call_connection_id: str) -> str | None:
        return cast(str | None, await self._r.get(f"conn:{call_connection_id}"))

    async def map_connection(self, call_connection_id: str, call_id: str) -> None:
        await self._r.set(f"conn:{call_connection_id}", call_id, ex=self._ttl)

    # ---------------------------------------------------------------- transcript

    async def append_transcript(self, call_id: str, segment: Mapping[str, Any]) -> int:
        key = self._k(call_id, "transcript")
        async with self._r.pipeline(transaction=True) as pipe:
            pipe.rpush(key, json.dumps(segment, ensure_ascii=False))
            pipe.expire(key, self._ttl)
            result = await pipe.execute()
        return int(result[0])

    async def get_transcript(self, call_id: str) -> list[dict[str, Any]]:
        raw = cast(list[str], await self._r.lrange(self._k(call_id, "transcript"), 0, -1))
        return [json.loads(item) for item in raw]

    # ---------------------------------------------------------------- context + facts

    async def set_context(self, call_id: str, context: Mapping[str, Any]) -> None:
        await self._r.set(
            self._k(call_id, "context"), json.dumps(context, ensure_ascii=False, default=str), ex=self._ttl
        )

    async def get_context(self, call_id: str) -> dict[str, Any] | None:
        raw = cast(str | None, await self._r.get(self._k(call_id, "context")))
        return json.loads(raw) if raw else None

    async def set_facts(self, call_id: str, facts: Mapping[str, str]) -> None:
        if not facts:
            return
        key = self._k(call_id, "facts")
        async with self._r.pipeline(transaction=True) as pipe:
            pipe.hset(key, mapping=cast(Any, dict(facts)))
            pipe.expire(key, self._ttl)
            await pipe.execute()

    async def get_facts(self, call_id: str) -> dict[str, str]:
        return cast(dict[str, str], await self._r.hgetall(self._k(call_id, "facts")))

    # ---------------------------------------------------------------- long-term memory

    async def get_customer_memory(self, customer_id: str) -> dict[str, Any] | None:
        raw = cast(str | None, await self._r.get(f"customer:{customer_id}:memory"))
        return json.loads(raw) if raw else None

    async def set_customer_memory(self, customer_id: str, memory: Mapping[str, Any]) -> None:
        await self._r.set(f"customer:{customer_id}:memory", json.dumps(memory, ensure_ascii=False), ex=self._memory_ttl)

    # ---------------------------------------------------------------- idempotency

    async def claim_once(self, scope: str, key: str, ttl_s: int = 86400) -> bool:
        """True exactly once per (scope, key) within ``ttl_s`` (duplicate-delivery guard)."""
        return bool(await self._r.set(f"idem:{scope}:{key}", "1", nx=True, ex=ttl_s))

    async def release_claim(self, scope: str, key: str) -> None:
        await self._r.delete(f"idem:{scope}:{key}")

    # ---------------------------------------------------------------- cross-replica commands

    async def publish_command(self, call_id: str, command: Mapping[str, Any]) -> int:
        receivers: int = await self._r.publish(self._k(call_id, "commands"), json.dumps(command))
        return receivers

    async def subscribe_commands(self, call_id: str) -> AsyncIterator[dict[str, Any]]:
        pubsub = self._r.pubsub(ignore_subscribe_messages=True)
        await pubsub.subscribe(self._k(call_id, "commands"))
        try:
            while True:
                message = await pubsub.get_message(timeout=5.0)
                if message is None:
                    continue
                try:
                    yield json.loads(message["data"])
                except (json.JSONDecodeError, TypeError):
                    logger.warning("ignoring malformed session command")
        finally:
            await pubsub.unsubscribe()
            await pubsub.aclose()  # type: ignore[no-untyped-call]

    # ---------------------------------------------------------------- outbox

    async def push_outbox(self, event: Mapping[str, Any]) -> None:
        await self._r.rpush("outbox:events", json.dumps(event, default=str))

    async def pop_outbox(self) -> dict[str, Any] | None:
        raw: str | None = await self._r.lpop("outbox:events")  # type: ignore[assignment]
        return json.loads(raw) if raw else None

    async def requeue_outbox(self, event: Mapping[str, Any]) -> None:
        await self._r.lpush("outbox:events", json.dumps(event, default=str))


    # ---------------------------------------------------------------- demo page limits

    async def hit_rate_limit(self, scope: str, key: str, limit: int, window_s: int) -> bool:
        """Fixed-window counter: True while ``key`` is within ``limit`` hits per ``window_s``."""
        k = f"rl:{scope}:{key}"
        count = int(cast(Any, await self._r.incr(k)))
        if count == 1 or int(cast(Any, await self._r.ttl(k))) < 0:
            await self._r.expire(k, window_s)
        return count <= limit

    async def counter_get(self, key: str) -> int:
        raw = cast(str | None, await self._r.get(key))
        return int(raw) if raw else 0

    async def counter_incr(self, key: str, ttl_s: int) -> int:
        count = int(cast(Any, await self._r.incr(key)))
        if count == 1 or int(cast(Any, await self._r.ttl(key))) < 0:
            await self._r.expire(key, ttl_s)
        return count

    @staticmethod
    def _demo_identity_key(raw_id: str) -> str:
        # ACS may spell the same identity with a different case or a different "8:" / "8:acs:"
        # prefix between the token API and the IncomingCall event: compare the id part only.
        core = raw_id.strip().lower().rsplit(":", 1)[-1]
        return "demo:id:" + hashlib.sha256(core.encode()).hexdigest()[:40]

    async def register_demo_identity(self, raw_id: str, ttl_s: int) -> None:
        await self._r.set(self._demo_identity_key(raw_id), "1", ex=ttl_s)

    async def is_demo_identity(self, raw_id: str) -> bool:
        return bool(await self._r.exists(self._demo_identity_key(raw_id)))