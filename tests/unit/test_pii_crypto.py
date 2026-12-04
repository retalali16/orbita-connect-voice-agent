"""Field-level encryption of registration contact details."""

from __future__ import annotations

import base64

import pytest
from pydantic import SecretStr, ValidationError

from app.core.config import SecuritySettings, Settings
from app.core.pii_crypto import PiiCipher, PiiDecryptionError, pii_encryptor

KEY = base64.b64encode(b"\x01" * 32).decode()


def test_round_trip_is_randomized_and_versioned() -> None:
    c = PiiCipher.from_secret(SecretStr(KEY))
    assert c is not None
    a, b = c.encrypt("+201012345678", "contact_phone"), c.encrypt("+201012345678", "contact_phone")
    assert a != b and a.startswith("v1:") and "201012345678" not in a
    assert c.decrypt(a, "contact_phone") == "+201012345678"
    assert c.decrypt(c.encrypt("شارع التحرير عمارة 5", "address"), "address") == "شارع التحرير عمارة 5"


def test_tampering_wrong_field_and_wrong_key_fail() -> None:
    c = PiiCipher(b"\x01" * 32)
    token = c.encrypt("+201012345678", "contact_phone")
    with pytest.raises(PiiDecryptionError):
        c.decrypt(token, "address")  # a phone ciphertext cannot be read as an address
    with pytest.raises(PiiDecryptionError):
        PiiCipher(b"\x02" * 32).decrypt(token, "contact_phone")
    # Flip one real byte (editing a base64 character can touch only ignored padding bits: flaky).
    import base64

    raw = bytearray(base64.urlsafe_b64decode(token[3:]))
    raw[20] ^= 0x01
    flipped = "v1:" + base64.urlsafe_b64encode(bytes(raw)).decode()
    with pytest.raises(PiiDecryptionError):
        c.decrypt(flipped, "contact_phone")
    with pytest.raises(PiiDecryptionError):
        c.decrypt("v9:" + token[3:], "contact_phone")


def test_key_is_validated_at_startup() -> None:
    assert pii_encryptor(None) is None
    with pytest.raises(ValidationError):
        SecuritySettings(pii_encryption_key=SecretStr("not base64!"))
    with pytest.raises(ValidationError):
        SecuritySettings(pii_encryption_key=SecretStr(base64.b64encode(b"short").decode()))
    assert SecuritySettings(pii_encryption_key=SecretStr(KEY)).pii_encryption_key is not None


def test_production_requires_the_key() -> None:
    security = {
        "url_signing_key": SecretStr("s" * 32),
        "phone_hash_pepper": SecretStr("p" * 32),
    }
    with pytest.raises(ValidationError, match="SECURITY_PII_ENCRYPTION_KEY"):
        Settings(_env_file=None, environment="production", security=SecuritySettings(**security))  # type: ignore[call-arg]
