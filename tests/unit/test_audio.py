"""VAD, endpointing and audio framing on synthetic telephony audio."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from app.audio.audio_processor import GapDetector, Reframer
from app.audio.endpointing import EndpointConfig, EndpointingEngine, TurnEventType
from app.audio.vad import AdaptiveVad, VadConfig, VadEvent
from tests.fixtures import audio_synth as s


def run_vad(signal):
    vad = AdaptiveVad(VadConfig())
    return [vad.process(f) for f in s.frames(signal)]


@pytest.mark.parametrize(
    ("name", "signal"),
    [
        ("silence", s.silence(2)),
        ("white noise -30 dBFS", s.white_noise(3, -30)),
        ("fan noise -25 dBFS", s.fan_noise(3, -25)),
        ("mains hum -30 dBFS", s.hum(3)),
        ("AC switching on", s.concat(s.silence(1), s.fan_noise(4, -30))),
        ("door knock", s.concat(s.silence(0.5), s.click(), s.silence(0.5))),
    ],
)
def test_vad_rejects_noise(name: str, signal) -> None:
    assert not any(r.is_speech for r in run_vad(signal)), name


@pytest.mark.parametrize(
    ("name", "signal", "start"),
    [
        ("normal voice", s.concat(s.silence(0.5), s.speech(1.0), s.silence(1)), 25),
        ("low voice", s.concat(s.silence(0.5), s.speech(1.0, f0=95), s.silence(1)), 25),
        ("quiet voice", s.concat(s.silence(0.5), s.speech(1.0, -35), s.silence(1)), 25),
        ("speech in fan noise", s.mix(s.fan_noise(4), s.concat(s.silence(1.5), s.speech(1.5), s.silence(1))), 75),
        (
            "speech in white noise",
            s.mix(s.white_noise(4, -35), s.concat(s.silence(1.5), s.speech(1.5), s.silence(1))),
            75,
        ),
    ],
)
def test_vad_detects_speech_quickly(name: str, signal, start: int) -> None:
    results = run_vad(signal)
    starts = [i for i, r in enumerate(results) if r.event is VadEvent.SPEECH_START]
    ends = [i for i, r in enumerate(results) if r.event is VadEvent.SPEECH_END]
    assert len(starts) == 1 and len(ends) == 1, name
    assert 0 <= starts[0] - start <= 4, f"{name}: onset latency {starts[0] - start} frames"
    onset = results[starts[0]]
    assert starts[0] - onset.event_offset_frames <= start + 1  # offset points back to true onset


def test_vad_threshold_boost_reduces_sensitivity() -> None:
    vad = AdaptiveVad(VadConfig())
    vad.threshold_boost = 0.35
    results = [vad.process(f) for f in s.frames(s.concat(s.silence(0.5), s.speech(1.0, -38), s.silence(0.5)))]
    normal = run_vad(s.concat(s.silence(0.5), s.speech(1.0, -38), s.silence(0.5)))
    assert sum(r.is_speech for r in results) <= sum(r.is_speech for r in normal)


def test_reframer_exact_and_partial_frames() -> None:
    r = Reframer(640)
    assert r.push(b"\x01" * 640) == [b"\x01" * 640]
    assert r.push(b"\x02" * 1000) == [b"\x02" * 640]
    assert r.push(b"\x03" * 300) == [b"\x02" * 360 + b"\x03" * 280]
    tail = r.flush(pad=True)
    assert tail is not None and len(tail) == 640


def test_gap_detector() -> None:
    g = GapDetector(20)
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    assert g.missing_frames(t0) == 0
    assert g.missing_frames(t0 + timedelta(milliseconds=20)) == 0
    assert g.missing_frames(t0 + timedelta(milliseconds=100)) == 3
    assert g.missing_frames(t0 + timedelta(milliseconds=80)) == 0  # out of order: ignored
    assert g.missing_frames(t0 + timedelta(seconds=30)) == 50  # capped


class _Driver:
    """Drives EndpointingEngine with VAD results from synthetic audio on the audio clock."""

    def __init__(self, **cfg) -> None:
        self.vad = AdaptiveVad(VadConfig())
        self.ep = EndpointingEngine(EndpointConfig(**cfg))
        self.t = 0
        self.events = []

    def audio(self, signal) -> None:
        for f in s.frames(signal):
            self.t += 20
            self.events += self.ep.on_frame(self.vad.process(f), self.t)

    def silence(self, seconds: float) -> None:
        self.audio(s.silence(seconds))

    def types(self) -> list[TurnEventType]:
        return [e.type for e in self.events]


def test_endpoint_complete_sentence() -> None:
    d = _Driver()
    d.audio(s.speech(1.0))
    d.events += d.ep.on_final("I want to check my balance.", d.t)
    d.silence(1.0)
    eot = [e for e in d.events if e.type is TurnEventType.END_OF_TURN]
    assert len(eot) == 1 and eot[0].text == "I want to check my balance." and not eot[0].incomplete
    assert eot[0].at_ms - eot[0].speech_end_ms <= 560


def test_endpoint_waits_longer_after_continuation_word() -> None:
    d = _Driver()
    d.audio(s.speech(1.0))
    d.events += d.ep.on_final("عايز ألغي الاشتراك عشان", d.t)
    d.silence(1.0)
    assert TurnEventType.END_OF_TURN not in d.types()  # still waiting (max 1400 ms)
    d.audio(s.speech(0.6, seed=2))
    d.events += d.ep.on_final("السعر غالي", d.t)
    d.silence(1.0)
    eot = [e for e in d.events if e.type is TurnEventType.END_OF_TURN]
    assert len(eot) == 1 and eot[0].text == "عايز ألغي الاشتراك عشان السعر غالي"


def test_endpoint_incomplete_sentence_eventually_ends_flagged() -> None:
    d = _Driver()
    d.audio(s.speech(0.6))
    d.events += d.ep.on_final("أنا عايز", d.t)
    d.silence(2.0)
    eot = [e for e in d.events if e.type is TurnEventType.END_OF_TURN]
    assert len(eot) == 1 and eot[0].incomplete


def test_endpoint_uses_partial_when_final_is_late() -> None:
    d = _Driver(stt_final_grace_ms=200)
    d.audio(s.speech(1.0))
    d.events += d.ep.on_partial("محتاج أدفع الفاتورة", d.t)
    d.silence(1.2)
    eot = [e for e in d.events if e.type is TurnEventType.END_OF_TURN]
    assert len(eot) == 1 and eot[0].from_partial
    assert d.ep.on_final("محتاج أدفع الفاتورة", d.t) == []  # late final is swallowed


def test_short_cough_without_transcript_is_noise() -> None:
    d = _Driver()
    d.audio(s.speech(0.1))
    d.silence(1.5)
    assert d.types() == [TurnEventType.SPEECH_STARTED, TurnEventType.NOISE_DISCARDED]


def test_barge_in_requires_sustained_speech_or_words() -> None:
    d = _Driver()
    d.ep.agent_has_floor = True
    d.audio(s.speech(0.2))  # 200 ms < 320 ms
    assert TurnEventType.BARGE_IN not in d.types()
    d.events += d.ep.on_partial("آه", d.t)  # backchannel text does not qualify
    assert TurnEventType.BARGE_IN not in d.types()
    d.silence(1.0)
    assert TurnEventType.BACKCHANNEL in d.types()

    d2 = _Driver()
    d2.ep.agent_has_floor = True
    d2.audio(s.speech(0.2))
    d2.events += d2.ep.on_partial("استنى", d2.t)  # real words interrupt immediately
    assert TurnEventType.BARGE_IN in d2.types()

    # Voice without recognised words: 0.5 s is a backchannel / cough (live test 2026-11-08: stopping
    # there made every "آه" cut the agent off); speech that goes on interrupts.
    d3 = _Driver()
    d3.ep.agent_has_floor = True
    d3.audio(s.speech(0.5))
    assert TurnEventType.BARGE_IN not in d3.types()
    d3.audio(s.speech(0.4, seed=2))
    barge = [e for e in d3.events if e.type is TurnEventType.BARGE_IN]
    assert len(barge) == 1 and barge[0].voiced_ms >= 700


def test_backchannels_never_interrupt_the_agent() -> None:
    for heard in (["تما", "تمام"], ["اه", "اه فهمت"], ["ماشي"]):
        d = _Driver()
        d.ep.agent_has_floor = True
        d.audio(s.speech(0.3))
        for partial in heard:  # partials grow word by word
            d.events += d.ep.on_partial(partial, d.t)
        d.audio(s.speech(0.7, seed=3))  # long "آآآه تمام" - still feedback
        d.events += d.ep.on_final(heard[-1], d.t)
        d.silence(1.0)
        assert TurnEventType.BARGE_IN not in d.types(), heard
        assert TurnEventType.BACKCHANNEL in d.types()


def test_backchannel_over_the_end_of_a_question_is_an_answer() -> None:
    d = _Driver()
    d.ep.agent_has_floor = True  # "... تحب أسجلك طلب؟" is still playing
    d.audio(s.speech(0.4))
    d.events += d.ep.on_final("اه", d.t)
    d.ep.agent_has_floor = False  # the question finished while the caller said "اه"
    d.silence(1.0)
    eot = [e for e in d.events if e.type is TurnEventType.END_OF_TURN]
    assert len(eot) == 1 and eot[0].text == "اه"
    assert TurnEventType.BACKCHANNEL not in d.types()


def test_short_answer_after_question_ends_fast() -> None:
    d = _Driver()
    d.ep.expecting_short_answer = True
    d.audio(s.speech(0.4))
    d.events += d.ep.on_final("أيوه", d.t)
    d.silence(0.6)
    eot = [e for e in d.events if e.type is TurnEventType.END_OF_TURN]
    assert eot and eot[0].at_ms - eot[0].speech_end_ms <= 320


def test_dictated_number_pieces_form_one_turn() -> None:
    # Live 2026-11-09: "تسعة" ... "صفر" ... "صفر" each became its own turn and the agent asked for the
    # number again after every digit. After "ممكن رقم الحساب؟" the pauses between digits are waited out.
    from app.intelligence import lexicon

    assert lexicon.asks_for_number("عشان أقدر أساعد حضرتك، ممكن رقم الحساب؟")
    assert not lexicon.asks_for_number("تمام يا فندم، أقدر أساعدك في إيه؟")
    for piece in ("تسعة.", "0.", "95. أصفار، ثمانية.", "Zero.", "صفر صفر"):
        assert lexicon.is_digit_fragment(piece), piece
    for other in ("النت فاصل", "No.", "اه", "و"):
        assert not lexicon.is_digit_fragment(other), other

    d = _Driver()
    d.ep.expecting_digits = True
    d.audio(s.speech(0.5))
    d.events += d.ep.on_final("تسعة.", d.t)
    d.silence(1.2)
    assert TurnEventType.END_OF_TURN not in d.types() and TurnEventType.PROVISIONAL_END not in d.types()
    d.audio(s.speech(0.5, seed=2))
    d.events += d.ep.on_final("صفر صفر", d.t)
    d.silence(2.0)
    eot = [e for e in d.events if e.type is TurnEventType.END_OF_TURN]
    assert len(eot) == 1 and eot[0].text == "تسعة. صفر صفر"

    # Not dictating (no number was asked for): a single word still ends the turn quickly.
    d2 = _Driver()
    d2.audio(s.speech(0.5))
    d2.events += d2.ep.on_final("تسعة.", d2.t)
    d2.silence(1.2)
    assert TurnEventType.END_OF_TURN in d2.types()


def test_no_input_timer() -> None:
    d = _Driver(no_input_timeout_ms=1000)
    d.ep.arm_no_input(0)
    d.silence(1.1)
    assert d.types() == [TurnEventType.NO_INPUT]


def test_long_continuous_speech_is_not_cut_off() -> None:
    d = _Driver()
    d.audio(s.speech(4.0))
    assert TurnEventType.NOISE_DISCARDED not in d.types() and TurnEventType.END_OF_TURN not in d.types()
    assert d.vad.is_speech


def test_max_utterance_forces_end() -> None:
    d = _Driver(max_utterance_ms=2000)
    d.audio(s.speech(0.1))
    d.events += d.ep.on_partial("كلام طويل جدا", d.t)
    d.audio(s.speech(2.5))
    assert any(e.type is TurnEventType.END_OF_TURN and e.reason == "max_duration" for e in d.events)
