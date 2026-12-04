"""Account / phone numbers dictated in the ways callers actually say them."""

import pytest

from app.intelligence import lexicon
from app.intelligence.spoken_numbers import digits_from_speech


@pytest.mark.parametrize(
    ("said", "digits"),
    [
        ("تسعة مليون وتمانية", "9000008"),  # requested 2026-11-09
        ("9 مليون و 8", "9000008"),
        ("تسعة خمس أصفار تمانية", "9000008"),
        ("9 خمسة اصفار 8", "9000008"),
        ("تسعة، صفر صفر صفر صفر صفر، تمانية", "9000008"),
        ("تسعى 00008", "900008"),  # live STT output: what was heard, nothing invented
        ("رقم الحساب 9,000,008", "9000008"),
        ("nine zero zero zero zero zero eight", "9000008"),
        ("صفر صفر صفر ستة", "0006"),
        ("تسعة صفرين تلاتة", "9003"),
        ("تسعمية ألف وخمسة", "900005"),
        ("مليونين وتلتمية", "2000300"),
        # Asked 2026-11-09: Egyptian says the unit before the tens ("تمانية وعشرين" = 28).
        ("9 اربع تصفار تمانية وعشرين", "9000028"),
        ("تسعة أربع أصفار تمانية وعشرين", "9000028"),
        ("تسعة مليون وتمانية وعشرين", "9000028"),
        ("9 4 اصفار 8 و 20", "9000028"),
        ("تسعة صفر صفر صفر صفر واحد وتلاتين", "9000031"),
        # Live 2026-11-09 STT output for "تسعة مليون وتمانية وعشرين" / "تسعة أربع أصفار تمانية وعشرين".
        ("رقم الحساب 9,000,000. 28", "9000028"),
        ("9,000,000. و28.", "9000028"),
        ("94 أصفار 28.", "9000028"),
        ("9 مليون 28", "9000028"),
    ],
)
def test_spoken_number_to_digits(said: str, digits: str) -> None:
    assert digits_from_speech(said) == digits


def test_no_number_is_none() -> None:
    assert digits_from_speech("النت فاصل من امبارح") is None
    assert digits_from_speech("") is None


def test_model_gets_the_digits_and_the_vault_keeps_a_spoken_mobile() -> None:
    from types import SimpleNamespace

    from app.core.security import SecureVault
    from app.orchestrator.conversation_manager import ConversationManager

    vault = SecureVault()
    tool_ctx = SimpleNamespace(heard_number=None)
    me = SimpleNamespace(
        s=SimpleNamespace(endpointing=SimpleNamespace(expecting_digits=True), vault=vault, tool_ctx=tool_ctx),
        _number_pieces="",
        _number_open=False,
    )
    for_llm = ConversationManager._for_llm
    assert for_llm(me, "تسعة مليون وتمانية") == "تسعة مليون وتمانية (digits heard: 9000008)"  # type: ignore[arg-type]
    assert tool_ctx.heard_number == "9000008"  # what verify_customer will check
    # A mobile said as words: redacted for the model, but the registration tool can still read it.
    mobile = "صفر واحد صفر واحد اتنين تلاتة اربعة خمسة ستة سبعة تمانية"
    assert for_llm(me, mobile) == f"{mobile} (digits heard: [REDACTED_PHONE_NUMBER])"  # type: ignore[arg-type]
    assert vault.latest("PHONE_NUMBER") == "01012345678"
    # Live 2026-11-09: "تسعة." then "صفر صفر صفر" then "صفر صفر تمانية" in separate turns - one number.
    for piece, so_far in (("تسعة.", "9"), ("صفر صفر صفر", "9000"), ("صفر اتنين تمانية", "9000028")):
        for_llm(me, piece)  # type: ignore[arg-type]
        assert tool_ctx.heard_number == so_far, piece
    # A speculative pass over the same words must not join them twice.
    for_llm(me, "تسعة", commit=False)  # type: ignore[arg-type]
    assert tool_ctx.heard_number == "9000028"
    # Nothing was asked and no "رقم" said: ordinary words are left alone.
    me.s.endpointing.expecting_digits = False
    assert for_llm(me, "عندي خمس أسئلة") == "عندي خمس أسئلة"  # type: ignore[arg-type]


def test_pauses_inside_a_quantity_are_waited_out() -> None:
    for piece in ("تسعة مليون", "وتمانية", "خمس أصفار", "9 مليون و"):
        assert lexicon.is_digit_fragment(piece), piece
    assert not lexicon.is_digit_fragment("و")
