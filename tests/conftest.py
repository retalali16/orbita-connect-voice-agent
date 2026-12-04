from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import pytest

os.environ.setdefault("ENVIRONMENT", "testing")
os.environ.setdefault("LOG_JSON", "false")

from app.core.config import Settings
from app.core.telemetry import metrics
from app.orchestrator.engine import CallInfo, CallSession, SessionDeps
from app.orchestrator.state_machine import CallState
from app.telephony.call_transfer import TransferCoordinator, TransferWaiters
from app.tools import build_default_registry
from tests.fixtures.fakes import CallerSimulator, FakeTransport, FakeTts, ScriptedLlm, ScriptedStt


def make_settings(**overrides: Any) -> Settings:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    settings.audio.no_input_timeout_ms = overrides.pop("no_input_timeout_ms", 60_000)
    for key, value in overrides.items():
        group, _, field = key.partition("__")
        setattr(getattr(settings, group), field, value)
    return settings


async def wait_for(predicate: Callable[[], bool], timeout: float = 5.0, interval: float = 0.01) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition not met within timeout")
        await asyncio.sleep(interval)


@dataclass
class Harness:
    session: CallSession
    transport: FakeTransport
    caller: CallerSimulator
    stt: ScriptedStt
    tts: FakeTts
    llm: ScriptedLlm
    task: asyncio.Task[None]

    @property
    def state(self) -> CallState:
        return self.session.state.state

    async def wait_listening(self, timeout: float = 8.0) -> None:
        await wait_for(lambda: self.state is CallState.LISTENING and self.session.playback.queued_frames == 0, timeout)

    async def wait_speaking(self, min_frames: int = 1, timeout: float = 8.0) -> None:
        base = len(self.transport.audio_times())
        await wait_for(
            lambda: self.state is CallState.SPEAKING and len(self.transport.audio_times()) - base >= min_frames, timeout
        )

    async def hang_up(self) -> None:
        self.transport.disconnect()
        await asyncio.wait_for(self.task, 10)
        await self.caller.stop()


@pytest.fixture
def harness_factory() -> Callable[..., Any]:
    created: list[Harness] = []

    async def factory(
        stt_script: list[str],
        llm_responses: list[Any],
        settings: Settings | None = None,
        llm_first_token_s: float = 0.25,
        caller_kwargs: dict[str, Any] | None = None,
        deps_overrides: dict[str, Any] | None = None,
        stt_kwargs: dict[str, Any] | None = None,
        tts_kwargs: dict[str, Any] | None = None,
    ) -> Harness:
        settings = settings or make_settings()
        transport = FakeTransport()
        stt = ScriptedStt(stt_script, **(stt_kwargs or {}))
        tts = FakeTts(**(tts_kwargs or {}))
        llm = ScriptedLlm(llm_responses, first_token_delay_s=llm_first_token_s)
        deps = SessionDeps(
            settings=settings,
            store=None,
            stt_factory=lambda: stt,
            tts_factory=lambda: tts,
            llm=llm,
            tools=build_default_registry(),
            transfer=TransferCoordinator(None, TransferWaiters(), 2.0),
            **(deps_overrides or {}),
        )
        info = CallInfo(
            call_id=f"call-{len(created) + 1}",
            call_connection_id="conn-1",
            correlation_id="corr-1",
            caller_id_hash=None,
            caller_phone_hash="h" * 64,
            caller_phone_masked="+***0000",
            started_at=datetime.now(UTC),
        )
        session = CallSession(info, deps, transport)
        caller = CallerSimulator(transport, **(caller_kwargs or {}))
        caller.start()
        task = asyncio.create_task(session.run())
        h = Harness(session, transport, caller, stt, tts, llm, task)
        created.append(h)
        return h

    return factory


@pytest.fixture(autouse=True)
def _reset_metrics() -> AsyncIterator[None]:
    metrics.reset()
    yield
