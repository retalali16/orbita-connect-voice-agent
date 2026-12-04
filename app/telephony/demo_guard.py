"""Limits for calls that come from the public demo page (/call).

The browser identity is registered in Redis when its token is issued. When an IncomingCall from
that identity arrives we count it against the daily cap and schedule the server-side hang-up.
Any other call (tunnel, phone, /dev/webcall) is untouched. Redis problems here never block a call.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)

_DAY_TTL_S = 172800


def day_key(now: datetime | None = None) -> str:
    return "demo:calls:" + (now or datetime.now(UTC)).strftime("%Y%m%d")


async def _hang_up_later(c: Any, call_id: str, call_connection_id: str, delay_s: float, reason: str) -> None:
    await asyncio.sleep(delay_s)
    try:
        await c.store.update_session(call_id, {"end_reason": reason})
        await c.acs.hang_up(call_connection_id)
        logger.info("demo call ended by server", extra={"call_id": call_id, "reason": reason})
    except Exception:  # noqa: BLE001 - the call may already be over; never raise from a timer
        logger.warning("demo hang-up skipped", extra={"call_id": call_id, "reason": reason}, exc_info=True)


async def apply_demo_limits(
    c: Any, caller_raw_id: str | None, call_id: str, call_connection_id: str, spawn: Callable[[Any, str], Any]
) -> bool:
    """True when the call came from the demo page. Call right after the call is answered."""
    s = c.settings
    if not s.demo_webcall_enabled or not caller_raw_id:
        return False
    try:
        if not await c.store.is_demo_identity(caller_raw_id):
            logger.info("incoming call is not from the demo page", extra={"call_id": call_id})
            return False
        used = await c.store.counter_incr(day_key(), _DAY_TTL_S)
    except Exception:  # noqa: BLE001 - fail open for the call itself; the token endpoint fails closed
        logger.warning("demo limit check failed", exc_info=True)
        return False
    logger.info("demo call", extra={"call_id": call_id, "calls_today": used})
    if used > s.demo_max_calls_per_day:
        spawn(_hang_up_later(c, call_id, call_connection_id, 1, "demo_daily_limit"), "demo-limit")
    elif s.max_call_duration_s > 0:
        spawn(_hang_up_later(c, call_id, call_connection_id, s.max_call_duration_s, "max_duration"), "demo-duration")
    return True