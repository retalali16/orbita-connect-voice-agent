"""Long numbers are spelled digit by digit for TTS; amounts and dates are not."""

from app.speech.spoken_text import speakable


def test_identifiers_are_spelled_digit_by_digit() -> None:
    # Live 2026-11-09: the voice read "9000008" as a garbled amount during the account read-back.
    assert speakable("تمام، 9000008، صح كده؟", "ar-EG") == "تمام، تسعة صفر صفر صفر صفر صفر تمانية، صح كده؟"
    assert speakable("آخر أرقام 0006", "ar-EG") == "آخر أرقام صفر صفر صفر ستة"
    assert speakable("Ticket SYN-TCK-100017 is open.", "en-US") == (
        "Ticket SYN-TCK- one zero zero zero one seven is open."
    )


def test_redaction_markers_are_never_read_aloud() -> None:
    assert speakable("[REDACTED_ACCOUNT_NUMBER]، صح كده؟", "ar-EG") == "الرقم ده، صح كده؟"
    assert speakable("Is [REDACTED_PHONE_NUMBER] right?", "en-US") == "Is that number right?"


def test_amounts_and_dates_are_unchanged() -> None:
    for text in (
        "الغرامة 50 جنيه بتضاف يوم 16",
        "باقة Home 250",
        "سنة 2026",
        "المبلغ 1,500 جنيه",
        "12.5 جيجا",
        "المبلغ 12500.75 جنيه",
    ):
        assert speakable(text, "ar-EG") == text, text
