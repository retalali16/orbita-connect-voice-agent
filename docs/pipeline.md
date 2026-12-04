# Real-time pipeline

## Audio in

ACS sends JSON messages on the media WebSocket (Microsoft Learn, *Audio streaming quickstart*):
`AudioMetadata` (first message: `encoding`, `sampleRate`, `channels`, `length`), then one
`AudioData` every 20 ms (`data` = base64 PCM16 LE mono, 640 bytes at 16 kHz / 960 at 24 kHz,
`timestamp`, `participantRawID`, `silent`), and `DtmfData` when enabled.

`media-reader` validates metadata against `AUDIO_SAMPLE_RATE` (mismatch -> hang up rather than
mis-hear), filters to the caller's channel in unmixed mode (HMAC-compared participant ids),
fills timestamp gaps with silence (bounded), and enqueues frames into a bounded queue
(drop-oldest on overflow). Frames go to Azure Speech continuous recognition (push stream) and
to the VAD in parallel; STT never waits for endpointing.

## VAD (`app/audio/vad.py`)

Per 20 ms frame, on a 40 ms Hann window:

* band SNR against an adaptive per-band noise floor (fast adaptation on noise-like frames,
  **no upward adaptation during speech** – a slow rise was measured to cut off callers after
  ~2.5 s of continuous speech);
* harmonicity (window-corrected autocorrelation at 70–400 Hz pitch lags) – rejects fans,
  traffic, hiss, which spectral flatness did not;
* band coverage and an absolute level floor;
* stationarity guard (energy std < 1.2 dB over 1.2 s while "speaking" -> treat as noise).

Hysteresis: onset after 3 voiced frames (60 ms), offset after 8 non-voiced frames. Each result
carries `voiced` (raw frame decision) separately from `is_speech` (smoothed), so hangover frames
never count as speech for barge-in decisions.

Verified on synthetic signals: no false speech on silence, white noise (-45/-30 dBFS), fan noise
(-38/-25 dBFS), mains hum, a sudden noise onset, knocks; speech detected within 60 ms for normal,
low-pitched, quiet voices and speech mixed with fan or white noise.

## End of turn (`app/audio/endpointing.py`)

VAD says "speech in this frame"; endpointing decides "the caller finished the turn". It runs on
the audio clock (frames received), so it is deterministic and immune to scheduling jitter.

| Situation | Required silence |
|---|---|
| Answer after a yes/no question ("أيوه", "no") | 300 ms (`AUDIO_ENDPOINT_MIN_SILENCE_MS`) |
| Ends with "?" / "؟" | 300 ms |
| Backchannel-only text ("آه", "تمام", "ok") | 350 ms |
| Complete sentence (≥ 4 words, final with ".") | 450 ms |
| Default | 550 ms (`AUDIO_ENDPOINT_BASE_SILENCE_MS`) |
| No transcript yet | 700 ms |
| Ends with a continuation word ("و", "عشان", "عايز", "because", "and", "um") | 1400 ms (`..._MAX_SILENCE_MS`) |

After the silence: if only a partial transcript exists, wait up to `AUDIO_STT_FINAL_GRACE_MS`
(350 ms) for the final, else use the partial (a late final is then swallowed). Speech shorter
than `AUDIO_MIN_UTTERANCE_MS` with no transcript is discarded as noise; speech with no
transcript after the grace period is discarded (`NOISE_DISCARDED`), and a final that arrives
later is accepted as a turn (`late_recognition`). Monologues end at `AUDIO_MAX_UTTERANCE_MS`.
After the agent finishes speaking, silence for `AUDIO_NO_INPUT_TIMEOUT_MS` triggers a reprompt
(twice), then a polite goodbye and hang-up.

A short incomplete turn ("أنا عايز ...") makes the agent say "Please go on" and keeps the words
pending; the next utterance is merged into one request.

## Speculative generation

At `AUDIO_SPECULATIVE_AFTER_MS` (250 ms) of silence, if the text looks complete and has been
stable for 150 ms, endpointing emits `PROVISIONAL_END`. The conversation manager starts the
LLM + TTS immediately but **holds all audio**. On `END_OF_TURN` with the same normalized text,
the audio is released at once (the LLM latency overlapped the silence window). If the caller
resumes (`SPEECH_RESUMED`), the turn is discarded, or the final text differs, the speculation is
cancelled and its provisional user message rolled back. Side-effect tools (create_ticket,
handoff) never execute speculatively – they wait for promotion.

## Barge-in

While the agent holds the floor (THINKING or SPEAKING) caller speech becomes a *candidate*:

* confirmed as soon as a partial/final contains words that are not a backchannel ("استنى",
  "لأ", "wait") after at least `AUDIO_BARGE_IN_MIN_SPEECH_MS` (320 ms) of voice; a growing
  partial that may still become a backchannel ("تما" -> "تمام") does not count yet;
* voice with no recognised words interrupts after `AUDIO_BARGE_IN_CONFIRM_SPEECH_MS` (700 ms; the longest backchannel measured on a live ACS call was 540 ms);
  "آه", "تمام", "فهمت" and coughs never interrupt (live test 2026-11-08: stopping after 300 ms
  of any voice made every "آه" cut the agent off and restart its sentence);
* a backchannel said over the end of the agent's question, finishing after the agent stopped
  talking, is the caller's answer and becomes a normal turn;
* short backchannels ("آه", "mm-hmm", "تمام") that never qualify end as `BACKCHANNEL` – the
  agent keeps talking; the VAD threshold is also raised by `AUDIO_BARGE_IN_THRESHOLD_BOOST`
  while speaking to resist line echo.

On confirmation the interruption runs as described in `architecture.md` (generation
invalidation, local flush, `StopAudio`, history reconciliation). A new complete turn while
THINKING (the caller added information before the answer) is merged with the unanswered
message instead of producing two answers.

## Response streaming

LLM tokens -> `SentenceChunker` (sentence terminators incl. Arabic "؟ ، ؛"; never splits numbers
or abbreviations; first chunk may cut at a clause boundary for latency) -> `OutputValidator`
(grounding + PII + markdown) -> bounded sentence queue -> TTS worker (one sentence at a time,
chunks re-framed to 20 ms) -> `PlaybackController` (≤ `AUDIO_PLAYBACK_LEAD_MS` ahead of real
time). A 20 ms silence frame closes each sentence and marks it "heard".

## Measured latency (performance test)

12 concurrent calls, 48 turns, 12 barge-ins; real pipeline with *simulated* Azure service
latency (STT partial ~150 ms + 200 ms cadence, LLM first token 300–700 ms, TTS first chunk
60–150 ms). Pipeline overhead is the difference between these numbers and the simulated inputs.

| Metric | p50 | p95 | p99 |
|---|---|---|---|
| VAD speech onset | 40 ms | 40 ms | 40 ms |
| End-of-turn silence (default text) | 560 ms | 560 ms | 560 ms |
| STT partial (simulated) | 336 ms | 354 ms | 359 ms |
| STT final (simulated) | 426 ms | 442 ms | 442 ms |
| LLM first token (simulated) | 488 ms | 685 ms | 699 ms |
| TTS first audio (simulated) | 127 ms | 157 ms | 159 ms |
| LLM first token -> first audio | 232 ms | 281 ms | 282 ms |
| **First audible response after end of turn** | **514 ms** | **787 ms** | **847 ms** |
| **Barge-in (speech onset -> StopAudio sent)** | **300 ms** | **303 ms** | **303 ms** |
| **Playback cancellation (local)** | **0.5 ms** | **2.9 ms** | **2.9 ms** |
| Event-loop lag | 5.6 ms | 8.0 ms | 12.3 ms |

Speculation: 36 started, 36 promoted, 0 discarded. Without speculation the first audible
response was 702 / 949 / 985 ms (p50/p95/p99). VAD CPU: ~100–180 µs per 20 ms frame
(≈100–200 concurrent calls per core for VAD alone).

Live Azure latency is exported under the same metric names to Application Insights and
`GET /admin/metrics`; these numbers must be re-measured against the real services.
