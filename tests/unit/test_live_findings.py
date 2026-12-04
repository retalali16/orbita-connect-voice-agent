"""Regressions for defects found in live Azure runs and voice-console test calls (2026-11-07/08)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import SearchSettings, Settings
from app.retrieval.text_normalization import strip_diacritics


def test_settings_sections_read_the_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Before the fix only top-level fields came from .env; every SPEECH_/SEARCH_/AZURE_OPENAI_ value
    # in .env was silently ignored.
    for var in ("SPEECH_REGION", "SEARCH_ENDPOINT", "AZURE_OPENAI_CHAT_DEPLOYMENT"):
        monkeypatch.delenv(var, raising=False)
    env = tmp_path / ".env"
    env.write_text(
        "SPEECH_REGION=eastus\nSEARCH_ENDPOINT=https://x.search.windows.net\nAZURE_OPENAI_CHAT_DEPLOYMENT=chat\n",
        encoding="utf-8",
    )
    s = Settings(_env_file=env)  # type: ignore[call-arg]
    assert s.speech.region == "eastus"
    assert s.search.endpoint == "https://x.search.windows.net"
    assert s.openai.chat_deployment == "chat"


def test_settings_without_env_file_stay_isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPEECH_REGION", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("SPEECH_REGION=eastus\n", encoding="utf-8")
    assert Settings(_env_file=None).speech.region is None  # type: ignore[call-arg]


def test_explicit_section_is_not_replaced() -> None:
    s = Settings(_env_file=None, search=SearchSettings(endpoint="https://y"))  # type: ignore[call-arg]
    assert s.search.endpoint == "https://y"


def test_semantic_max_wait_accepted_by_azure() -> None:
    # Azure AI Search: "The 'semanticMaxWaitInMilliseconds' parameter needs to be larger than 750."
    assert SearchSettings().semantic_max_wait_ms > 750
    with pytest.raises(ValidationError):
        SearchSettings(semantic_max_wait_ms=750)


def test_unsourced_money_amounts_are_blocked() -> None:
    # Live finding: "يعني هتدفع 450 جنيه" had no policy word, so a total the model computed itself
    # was never checked. Amounts are speakable only when the evidence or the caller's records have them.
    from app.llm.output_validator import OutputValidator

    v = OutputValidator()
    v.grounding.add_evidence("early termination fee of EGP 50 for each remaining month, maximum EGP 500", "kb")
    v.grounding.register_context("SYN-TCK-100014 cancellation: العميل عايز يلغي النت وفاضل 9 شهر في العقد")
    assert v.check("يعني هتدفع 450 جنيه.").blocked
    assert v.check("رصيد حضرتك مية جنيه.").blocked
    assert not v.check("فاضل في عقد حضرتك 9 شهور، والرسوم 50 جنيه عن كل شهر بحد أقصى 500 جنيه.").blocked


TAREK_VERIFY_RESULT = json.dumps(
    {
        "status": "verified",
        "customer_name": "طارق",
        "open_tickets": [
            {
                "ticket_ref": "SYN-TCK-100017",
                "status": "open",
                "category": "billing",
                "summary": "الخدمة اتوقفت لعدم دفع فاتورة باقة Home 250 وعليها غرامة تأخير",
            }
        ],
    },
    ensure_ascii=False,
)


def test_caller_record_facts_are_not_blocked_as_policy() -> None:
    # Live call 2026-11-08: Tarek asked three times why his internet was cut. Every answer restating
    # his own ticket ("suspended for the unpaid Home 250 bill") was blocked as an unsupported policy
    # claim, and he only heard "I can't confirm this from the company policies".
    from app.llm.grounding import is_policy_claim
    from app.llm.output_validator import OutputValidator

    v = OutputValidator()
    v.grounding.register_context(TAREK_VERIFY_RESULT)
    fact = "الخدمة عندك موقوفة علشان فاتورة باقة Home 250 مش مدفوعة وعليها غرامة تأخير."
    assert is_policy_claim(fact)  # the guard does look at it
    assert not v.check(fact).blocked
    # Anything beyond the record still needs the knowledge base:
    assert v.check("غرامة التأخير 250 جنيه.").blocked  # 250 is the package, not an amount in the record
    assert v.check("لازم تدفع الفاتورة خلال 3 أيام علشان الخدمة ترجع.").blocked
    # What the caller claims is not a record fact.
    v.grounding.register_context("انتو قلتولي إن غرامة التأخير 100 جنيه", kind="caller")
    assert v.check("غرامة التأخير 100 جنيه.").blocked


def test_heard_text_includes_the_words_played_of_a_cut_sentence() -> None:
    # Live call: "ممكن أسجل شكوى؟" was cut near its end by "اه"; history kept only "يا أستاذ طارق،",
    # so the model never saw its question and asked it again three times.
    from app.orchestrator.turn_manager import Generation

    g = Generation(id=1, turn_id=1)
    g.sentences = ["يا أستاذ طارق،", "مفيش موظفين متاحين دلوقتي، ممكن أسجل شكوى علشان زميل يكلم حضرتك؟"]
    g.spoken_count = 1
    g.frames_total[1] = 200
    g.frames_sent[1] = 10 + 190  # 10 frames are the 200 ms lead still buffered at ACS
    heard = g.heard_text(frame_ms=20, lead_ms=200)
    assert heard.startswith("يا أستاذ طارق، مفيش موظفين متاحين دلوقتي، ممكن أسجل شكوى")
    g.frames_sent[1] = 10 + 40  # ~20 %
    assert g.heard_text(20, 200) == "يا أستاذ طارق، مفيش موظفين..."
    g.frames_sent[1] = 5  # still inside the lead: nothing of it was heard
    assert g.heard_text(20, 200) == "يا أستاذ طارق،"


async def test_incomplete_number_does_not_use_an_attempt() -> None:
    # Live call: STT split "صفر صفر صفر ستة" into "00" + "زر ستة"; "006" used one of three attempts.
    from tests.unit.test_identity import HANI, make_ctx, run

    ctx, _ = make_ctx(caller=HANI)
    payload = await run(ctx, "verify_customer", account_digits="006")
    assert payload["status"] == "incomplete_number" and ctx.verify_attempts == 0
    assert (await run(ctx, "verify_customer", account_digits="0006"))["status"] == "verified"


class _Tickets:
    def __init__(self) -> None:
        self.created: list[str] = []

    async def create_idempotent(self, **kw: object) -> object:
        from types import SimpleNamespace

        from tests.unit.test_identity import NOW

        self.created.append(str(kw["summary"]))
        view = SimpleNamespace(
            ticket_ref=f"TCK-{len(self.created)}",
            category=kw["category"],
            summary=kw["summary"],
            status="open",
            created_at=NOW,
            updated_at=NOW,
        )
        return SimpleNamespace(created=True, ticket=view)


async def test_no_second_ticket_for_an_issue_with_an_open_ticket() -> None:
    # Live call 2026-11-08: Tarek's suspension already had SYN-TCK-100017 open; the model called
    # create_ticket directly (no match_ticket) and opened TCK-3227370 for the same problem.
    from app.database.repositories.tickets import TicketView
    from tests.unit.test_identity import HANI, NOW, make_ctx, run

    suspended = TicketView(
        "SYN-TCK-100017",
        "billing",
        "الخدمة اتوقفت لعدم دفع فاتورة باقة Home 250 وعليها غرامة تأخير",
        "open",
        NOW,
        NOW,
        "c0",
    )
    tickets = _Tickets()
    ctx, _ = make_ctx(caller=HANI)
    ctx.identity_verified, ctx.tickets, ctx.known_tickets = True, tickets, [suspended]  # type: ignore[assignment]
    live_summary = "طلب مساعدة في دفع فاتورة باقة Home 250 لإعادة الخدمة بعد التوقف بسبب عدم الدفع والغرامة"
    payload = await run(ctx, "create_ticket", category="billing", issue_summary=live_summary)
    assert payload["status"] == "open_ticket_exists" and payload["ticket_ref"] == "SYN-TCK-100017"
    assert tickets.created == []
    # A different problem is still ticketed...
    other = await run(ctx, "create_ticket", category="technical", issue_summary="الراوتر بيفصل كل شوية والواي فاي ضعيف")
    assert other["status"] == "created"
    # ...and so is the same category once the caller confirms it is something else.
    confirmed = await run(
        ctx, "create_ticket", category="billing", issue_summary=live_summary, confirmed_new_issue=True
    )
    assert confirmed["status"] == "created" and len(tickets.created) == 2


def test_near_identical_final_keeps_the_early_answer_but_numbers_must_match() -> None:
    # Live call 2026-11-08: most early (speculative) answers were thrown away because the final
    # transcript differed from the partial by a letter or punctuation.
    from app.intelligence.lexicon import same_utterance

    assert same_utterance("النت فاصل عندي", "النت فاصل عندي.")
    assert same_utterance("عايز اعرف الفاتوره بتاعتي", "عايز أعرف الفاتورة بتاعتي؟")
    assert same_utterance("ممكن تسجلي الطلب", "ممكن تسجلى الطلب")
    assert not same_utterance("آخر أربع أرقام 0006", "آخر أربع أرقام 0008")  # digits never "close enough"
    assert not same_utterance("عايز ألغي النت", "عايز أغير الباقة")


async def test_speech_connection_opens_while_the_cached_greeting_plays(harness_factory) -> None:
    # Live measurement 2026-11-09: the first answer of each call waited for the Speech connection
    # (first audio 1.3-1.6 s cold vs ~0.5 s pre-opened), because the cached greeting needs no synthesis.
    from tests.conftest import wait_for

    h = await harness_factory([], [], deps_overrides={"greeting_audio": {"ar": b"\x00" * 6400}})
    await wait_for(lambda: h.tts.warm_ups == 1, 3)
    assert h.tts.requests == []  # opened before any sentence was synthesized
    await h.hang_up()


def test_strip_diacritics_keeps_letters() -> None:
    vocalized = "إِلْغَاءُ الطَّلَبِ بَعْدَ التَّأْكِيدِ"
    assert strip_diacritics(vocalized) == "إلغاء الطلب بعد التأكيد"  # hamza forms kept
    assert strip_diacritics("early termination fee") == "early termination fee"
    assert strip_diacritics("") == ""
