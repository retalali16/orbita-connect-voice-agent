"""Talk to the agent with your microphone - a local stand-in for an ACS phone call.

    python -m scripts.voice_console                         # anonymous caller
    python -m scripts.voice_console --phone +999000000003   # be a seeded synthetic customer
    python -m scripts.voice_console --list-devices
    python -m scripts.voice_console --half-duplex           # no headset: mute the mic while the agent talks

What it does - exactly what Azure Communication Services does for a real call, nothing more:

1. creates the call session in Redis (same fields as ``CallControl.answer_incoming``) and, when
   SQL is configured, the ``calls`` row;
2. signs the media URL with SECURITY_URL_SIGNING_KEY and opens ``/ws/media/<call_id>``;
3. sends ``AudioMetadata`` and then 20 ms PCM16 ``AudioData`` frames from the microphone;
4. plays the agent's ``AudioData`` and flushes the speaker buffer on ``StopAudio`` (barge-in).

Everything after the WebSocket - VAD, endpointing, Azure Speech STT/TTS, Azure OpenAI, search_kb,
tickets, grounding - is the real application. Not covered: the phone network, ACS call events and
the transfer to a human (no ACS), which therefore fails politely when requested.

Requirements: the app running locally (``uvicorn app.main:app --port 8000 --ws websockets``) with the
same ``.env``; Redis (``docker compose up -d redis``); ``ACS_VALIDATE_CALLBACK_JWT=false`` (the console
cannot produce an ACS-signed JWT); a headset is strongly recommended (otherwise the agent hears
itself through the speaker and interrupts itself - or use ``--half-duplex``). Development only.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
import sys
import threading
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

FRAME_MS = 20


class Speaker:
    """Thread-safe playback buffer fed by the WebSocket, drained by the audio callback."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._lock = threading.Lock()
        self.playing = False

    def feed(self, pcm: bytes) -> None:
        with self._lock:
            self._buf.extend(pcm)

    def flush(self) -> None:
        with self._lock:
            self._buf.clear()

    def pull(self, nbytes: int) -> bytes:
        with self._lock:
            chunk = bytes(self._buf[:nbytes])
            del self._buf[:nbytes]
            self.playing = bool(chunk) or bool(self._buf)
        return chunk + b"\x00" * (nbytes - len(chunk))


async def prepare_call(phone: str | None) -> tuple[str, str | None]:
    """Create the session exactly like an answered IncomingCall; returns (call_id, url token)."""
    from app.cache.redis_client import build_redis
    from app.cache.session_store import SessionStore
    from app.core.config import get_settings
    from app.core.pii_crypto import pii_encryptor
    from app.core.security import sign_token
    from app.database.repositories.calls import hash_identifier, hash_phone, mask_phone

    s = get_settings()
    if s.is_production:
        raise SystemExit("voice_console is a development tool; refusing to run with ENVIRONMENT=production/staging")
    # No ACS JWT here: the server accepts this WebSocket without one only in development and only
    # when it comes straight from this machine (app/api/dependencies.is_local_dev_request).
    if s.environment.value != "development":
        raise SystemExit("voice_console needs ENVIRONMENT=development (the server skips the ACS JWT only there)")
    pepper = s.security.phone_hash_pepper.get_secret_value().encode() if s.security.phone_hash_pepper else b""
    if phone and not pepper:
        print("warning: SECURITY_PHONE_HASH_PEPPER is not set - the caller cannot be matched to a customer")
    call_id = str(uuid.uuid4())
    started = datetime.now(UTC)
    phone_hash = hash_phone(phone, pepper) if phone and pepper else ""
    encrypt = pii_encryptor(s.security.pii_encryption_key)
    redis = build_redis(s.redis)
    try:
        store = SessionStore(redis, s.redis.session_ttl_s, s.redis.memory_ttl_s)
        await store.create_session(
            call_id,
            {
                "state": "idle",
                "status": "answered",
                "started_at": started.isoformat(),
                "correlation_id": f"console-{call_id[:8]}",
                "server_call_id": "",
                "call_connection_id": f"console-{call_id[:8]}",
                "caller_id_hash": hash_identifier(f"4:{phone}", pepper) if phone and pepper else "",
                "caller_phone_hash": phone_hash,
                "caller_phone_masked": mask_phone(phone) if phone else "",
                "caller_phone_enc": encrypt(phone, "contact_phone") if encrypt and phone else "",
            },
        )
    finally:
        await redis.aclose()
    if s.sql.url:
        from app.database.connection import Database
        from app.database.models import Call
        from app.database.repositories.calls import CallRepository

        db = Database(s.sql)
        await db.start()
        try:
            if s.sql.url.startswith("sqlite"):
                await db.create_all()
            await CallRepository(db).create(
                Call(
                    id=call_id,
                    correlation_id=f"console-{call_id[:8]}",
                    caller_phone_hash=phone_hash or None,
                    caller_phone_masked=mask_phone(phone) if phone else None,
                    started_at=started,
                )
            )
        finally:
            await db.close()
    key = s.security.url_signing_key
    token = sign_token(key.get_secret_value().encode(), call_id, 3600) if key else None
    return call_id, token


async def run(args: argparse.Namespace) -> int:
    import sounddevice as sd
    from websockets.asyncio.client import connect

    call_id, token = await prepare_call(args.phone)
    url = f"{args.server.rstrip('/')}/ws/media/{call_id}" + (f"?token={token}" if token else "")
    rate = args.sample_rate
    frame_samples = rate * FRAME_MS // 1000
    loop = asyncio.get_running_loop()
    mic: asyncio.Queue[bytes] = asyncio.Queue(maxsize=200)
    speaker = Speaker()
    stats = {"sent": 0, "received": 0, "stops": 0}

    def on_mic(indata: Any, frames: int, time_info: Any, status: Any) -> None:
        data = bytes(indata)
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(_offer, data)

    def _offer(data: bytes) -> None:
        if mic.full():
            mic.get_nowait()  # never let latency build up
        mic.put_nowait(data)

    def on_speaker(outdata: Any, frames: int, time_info: Any, status: Any) -> None:
        outdata[:] = speaker.pull(len(outdata))

    print(f"call {call_id}  caller={args.phone or 'anonymous'}  connecting to {args.server} ...")
    async with connect(url, max_size=None, ping_interval=20) as ws:
        await ws.send(
            json.dumps(
                {
                    "kind": "AudioMetadata",
                    "audioMetadata": {
                        "subscriptionId": f"console-{call_id[:8]}",
                        "encoding": "PCM",
                        "sampleRate": rate,
                        "channels": 1,
                        "length": frame_samples * 2,
                    },
                }
            )
        )
        participant = f"4:{args.phone}" if args.phone else "4:+999000000000"
        t0 = datetime.now(UTC)

        async def send_mic() -> None:
            n = 0
            while True:
                pcm = await mic.get()
                silent = args.half_duplex and speaker.playing
                if silent:
                    pcm = b"\x00" * len(pcm)
                await ws.send(
                    json.dumps(
                        {
                            "kind": "AudioData",
                            "audioData": {
                                "timestamp": (t0 + timedelta(milliseconds=FRAME_MS * n))
                                .isoformat()
                                .replace("+00:00", "Z"),
                                "participantRawID": participant,
                                "data": base64.b64encode(pcm).decode(),
                                "silent": silent,
                            },
                        }
                    )
                )
                n += 1
                stats["sent"] += 1

        async def receive() -> None:
            async for raw in ws:
                msg = json.loads(raw)
                kind = msg.get("Kind") or msg.get("kind")
                if kind == "AudioData":
                    body = msg.get("AudioData") or msg.get("audioData") or {}
                    speaker.feed(base64.b64decode(body.get("Data") or body.get("data") or ""))
                    stats["received"] += 1
                elif kind == "StopAudio":
                    speaker.flush()
                    stats["stops"] += 1
                    print("  [barge-in] agent audio stopped")

        with (
            sd.RawInputStream(
                samplerate=rate,
                channels=1,
                dtype="int16",
                blocksize=frame_samples,
                device=args.input_device,
                callback=on_mic,
            ),
            sd.RawOutputStream(
                samplerate=rate,
                channels=1,
                dtype="int16",
                blocksize=frame_samples,
                device=args.output_device,
                callback=on_speaker,
            ),
        ):
            print("connected - speak now (Ctrl+C to hang up). Watch the server log for transcripts.")
            tasks = [asyncio.create_task(send_mic()), asyncio.create_task(receive())]
            try:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for t in done:
                    exc = t.exception()
                    if exc is not None:
                        code = getattr(getattr(exc, "rcvd", None), "code", None)
                        reason = {
                            1008: "rejected: URL token / JWT (same SECURITY_URL_SIGNING_KEY? "
                            "ACS_VALIDATE_CALLBACK_JWT=false?)",
                            1011: "the server could not start the call - usually Azure Speech or Azure OpenAI is not "
                            "configured; see the server log line 'media session could not run'",
                            1013: "the server is at call capacity",
                        }.get(code, repr(exc))
                        print(f"connection ended ({code}): {reason}")
            finally:
                for t in tasks:
                    t.cancel()
    print(f"hung up. frames sent={stats['sent']} audio chunks received={stats['received']} stops={stats['stops']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", default="ws://localhost:8000", help="app base URL (ws:// or wss://)")
    parser.add_argument("--phone", help="caller number to present, e.g. a seeded +999000000003")
    parser.add_argument(
        "--sample-rate", type=int, default=16000, choices=[16000, 24000], help="must equal AUDIO_SAMPLE_RATE of the app"
    )
    parser.add_argument("--input-device", type=int, default=None)
    parser.add_argument("--output-device", type=int, default=None)
    parser.add_argument("--half-duplex", action="store_true", help="send silence while the agent is speaking")
    parser.add_argument("--list-devices", action="store_true")
    args = parser.parse_args()
    if args.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        return 0
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        print("\nhung up.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
