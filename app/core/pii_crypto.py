"""Field-level encryption for customer contact details (AES-256-GCM).

Phone numbers are otherwise stored only as an HMAC (lookup key) plus a masked form. A customer
registered by the agent also needs a number staff can call back and, for installations or
deliveries, an address: those two fields are stored encrypted.

* Key: ``SECURITY_PII_ENCRYPTION_KEY`` (Key Vault secret ``pii-encryption-key``), 32 random
  bytes, base64. Generate one with
  ``python -c "import base64,os; print(base64.b64encode(os.urandom(32)).decode())"``.
* Token format: ``v1:<base64url(nonce || ciphertext || tag)>``. ``v1`` is the key version, so a
  future rotation can decrypt old rows with the old key while writing with the new one.
* The field name is bound as associated data: a phone ciphertext cannot be swapped into the
  address column (or the reverse) without failing authentication.
* Ciphertexts travel through Redis (caller ID of the current call) and SQL; plaintext never
  reaches logs, the LLM, transcripts or blobs.
"""

from __future__ import annotations

import base64
import binascii
import os
from collections.abc import Callable

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from pydantic import SecretStr

KEY_VERSION = "v1"
_NONCE_BYTES = 12


class PiiDecryptionError(ValueError):
    pass


class PiiCipher:
    def __init__(self, key: bytes, version: str = KEY_VERSION) -> None:
        if len(key) != 32:
            raise ValueError("the PII encryption key must be 32 bytes (AES-256)")
        self._aead = AESGCM(key)
        self.version = version

    @classmethod
    def from_secret(cls, secret: SecretStr | None) -> PiiCipher | None:
        if secret is None or not secret.get_secret_value().strip():
            return None
        try:
            key = base64.b64decode(secret.get_secret_value().strip(), validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("SECURITY_PII_ENCRYPTION_KEY must be base64 (32 random bytes)") from exc
        return cls(key)

    def encrypt(self, plaintext: str, field: str) -> str:
        nonce = os.urandom(_NONCE_BYTES)
        sealed = self._aead.encrypt(nonce, plaintext.encode("utf-8"), field.encode())
        return f"{self.version}:{base64.urlsafe_b64encode(nonce + sealed).decode()}"

    def decrypt(self, token: str, field: str) -> str:
        version, _, body = token.partition(":")
        if version != self.version or not body:
            raise PiiDecryptionError(f"unsupported PII token version {version!r}")
        try:
            raw = base64.urlsafe_b64decode(body.encode())
            plain = self._aead.decrypt(raw[:_NONCE_BYTES], raw[_NONCE_BYTES:], field.encode())
        except (InvalidTag, binascii.Error, ValueError) as exc:
            raise PiiDecryptionError("PII token failed authentication") from exc
        return plain.decode("utf-8")


def pii_encryptor(secret: SecretStr | None) -> Callable[[str, str], str] | None:
    """``(plaintext, field) -> ciphertext`` for the configured key, or None when no key is set."""
    cipher = PiiCipher.from_secret(secret)
    return cipher.encrypt if cipher is not None else None
