"""Public demo web-call page: off by default, limited, fails closed, and /dev/webcall stays hidden."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from pydantic import SecretStr

from app.api.routes import demo_call, webcall
from app.core.config import AcsSettings, Environment, Settings
from app.telephony import demo_guard


class FakeStore:
    def __init__(self, allow: bool = True, calls_today: int = 0, fail: bool = False) -> None:
        self.allow, self.calls_today, self.fail = allow, calls_today, fail
        self.identities: set[str] = set()
        self.sessions: dict[str, dict[str, object]] = {}

    async def hit_rate_limit(self, scope: str, key: str, limit: int, window_s: int) -> bool:
        if self.fail:
            raise RuntimeError("redis down")
        return self.allow

    async def counter_get(self, key: str) -> int:
        return self.calls_today

    async def counter_incr(self, key: str, ttl_s: int) -> int:
        if self.fail:
            raise RuntimeError("redis down")
        self.calls_today += 1
        return self.calls_today

    async def register_demo_identity(self, raw_id: str, ttl_s: int) -> None:
        self.identities.add(raw_id)

    async def is_demo_identity(self, raw_id: str) -> bool:
        if self.fail:
            raise RuntimeError("redis down")
        return raw_id in self.identities

    async def update_session(self, call_id: str, fields: dict[str, object]) -> None:
        self.sessions[call_id] = fields


class FakeAcs:
    def __init__(self) -> None:
        self.hung: list[str] = []

    async def hang_up(self, call_connection_id: str) -> None:
        self.hung.append(call_connection_id)


def _container(store: FakeStore, *, enabled: bool = True, environment: Environment = Environment.STAGING, **extra: object):  # type: ignore[no-untyped-def]
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        environment=environment,
        demo_webcall_enabled=enabled,
        acs=AcsSettings(connection_string=SecretStr("endpoint=https://x.communication.azure.com/;accesskey=topsecret")),
        **extra,
    )
    return SimpleNamespace(settings=settings, store=store, acs=FakeAcs(), missing={})


def _request(container: object, headers: dict[str, str] | None = None, host: str = "10.0.0.1") -> SimpleNamespace:
    return SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(container=container)),
        client=SimpleNamespace(host=host),
        headers=headers or {},
    )


async def test_everything_is_404_when_disabled() -> None:
    request = _request(_container(FakeStore(), enabled=False))
    for route in (demo_call.page, demo_call.calling_bundle, demo_call.session):
        with pytest.raises(HTTPException) as exc:
            await route(request)  # type: ignore[arg-type]
        assert exc.value.status_code == 404


async def test_page_uses_public_paths_without_demo_content() -> None:
    resp = await demo_call.page(_request(_container(FakeStore())))  # type: ignore[arg-type]
    html = resp.body.decode("utf-8")

    assert "/call/session" in html and "/call/calling.js" in html
    assert "/dev/webcall/" not in html

    assert "مكالمة تجريبية" not in html
    assert "حسابات التجربة" not in html
    assert "شركة وهمية" not in html
    assert "استخدم سماعة للحصول على أفضل جودة" not in html


async def test_session_issues_token_registers_identity_and_hides_the_connection_string(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = FakeStore()

    async def fake_issue(connection_string: str) -> tuple[str, str, str, str]:
        return "8:acs:user-1", "tok", "2026-11-18T10:00:00+00:00", "8:acs:agent-1"

    monkeypatch.setattr(demo_call, "_issue_identity", fake_issue)
    out = await demo_call.session(_request(_container(store, max_call_duration_s=1200)))  # type: ignore[arg-type]
    assert out["user_id"] == "8:acs:user-1" and out["agent_id"] == "8:acs:agent-1"
    assert out["max_duration_s"] == 1200
    assert "8:acs:user-1" in store.identities
    assert "topsecret" not in str(out)


async def test_session_rate_limited_returns_429() -> None:
    with pytest.raises(HTTPException) as exc:
        await demo_call.session(_request(_container(FakeStore(allow=False))))  # type: ignore[arg-type]
    assert exc.value.status_code == 429


async def test_session_daily_cap_returns_429() -> None:
    store = FakeStore(calls_today=100)
    with pytest.raises(HTTPException) as exc:
        await demo_call.session(_request(_container(store, demo_max_calls_per_day=100)))  # type: ignore[arg-type]
    assert exc.value.status_code == 429


async def test_session_fails_closed_when_redis_is_down() -> None:
    with pytest.raises(HTTPException) as exc:
        await demo_call.session(_request(_container(FakeStore(fail=True))))  # type: ignore[arg-type]
    assert exc.value.status_code == 503


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("203.0.113.7:5000", "203.0.113.7"),
        ("1.1.1.1, 203.0.113.7", "203.0.113.7"),
        ("[2001:db8::1]:443", "2001:db8::1"),
        ("2001:db8::1", "2001:db8::1"),
    ],
)
def test_client_ip_uses_the_last_forwarded_entry_without_port(header: str, expected: str) -> None:
    assert demo_call._client_ip(_request(None, {"x-forwarded-for": header})) == expected  # type: ignore[arg-type]
    assert demo_call._client_ip(_request(None, host="10.9.9.9")) == "10.9.9.9"  # type: ignore[arg-type]


async def test_dev_webcall_stays_hidden_on_staging_even_when_the_demo_is_enabled() -> None:
    request = _request(_container(FakeStore()), host="127.0.0.1")
    for route in (webcall.page, webcall.calling_bundle, webcall.session):
        with pytest.raises(HTTPException) as exc:
            await route(request)  # type: ignore[arg-type]
        assert exc.value.status_code == 404


def _spawner() -> tuple[list[str], object]:
    names: list[str] = []

    def spawn(coro: object, name: str) -> None:
        names.append(name)
        coro.close()  # type: ignore[attr-defined]

    return names, spawn


async def test_guard_ignores_calls_not_from_the_demo_page() -> None:
    names, spawn = _spawner()
    c = _container(FakeStore())
    assert not await demo_guard.apply_demo_limits(c, "8:acs:other", "call-1", "conn-1", spawn)  # type: ignore[arg-type]
    assert names == []


async def test_guard_counts_demo_calls_and_schedules_the_duration_hangup() -> None:
    names, spawn = _spawner()
    store = FakeStore()
    store.identities.add("8:acs:user-1")
    c = _container(store, max_call_duration_s=1200)
    assert await demo_guard.apply_demo_limits(c, "8:acs:user-1", "call-1", "conn-1", spawn)  # type: ignore[arg-type]
    assert store.calls_today == 1 and names == ["demo-duration"]


async def test_guard_hangs_up_calls_over_the_daily_cap() -> None:
    names, spawn = _spawner()
    store = FakeStore(calls_today=2)
    store.identities.add("8:acs:user-1")
    c = _container(store, demo_max_calls_per_day=2, max_call_duration_s=1200)
    await demo_guard.apply_demo_limits(c, "8:acs:user-1", "call-1", "conn-1", spawn)  # type: ignore[arg-type]
    assert names == ["demo-limit"]


async def test_guard_is_a_no_op_when_disabled_or_redis_fails() -> None:
    names, spawn = _spawner()
    assert not await demo_guard.apply_demo_limits(_container(FakeStore(), enabled=False), "x", "c", "k", spawn)  # type: ignore[arg-type]
    assert not await demo_guard.apply_demo_limits(_container(FakeStore(fail=True)), "x", "c", "k", spawn)  # type: ignore[arg-type]
    assert names == []


async def test_server_hangup_records_the_reason_and_closes_the_call() -> None:
    c = _container(FakeStore())
    await demo_guard._hang_up_later(c, "call-1", "conn-1", 0, "max_duration")
    assert c.acs.hung == ["conn-1"]
    assert c.store.sessions["call-1"] == {"end_reason": "max_duration"}