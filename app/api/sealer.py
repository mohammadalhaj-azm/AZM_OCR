"""Optional app-level encryption for what the job store persists (uploads, results, file names, caller metadata).

With RESULT_ENCRYPTION_KEY (base64 of 32 random bytes) set, blobs are AES-256-GCM encrypted, bound to their job id,
so database dumps, backups and WAL never hold document content in plaintext. Without a key they are stored as is.

    uv run python -c "import os, base64; print(base64.b64encode(os.urandom(32)).decode())"

Key rotation: set the new key as RESULT_ENCRYPTION_KEY and the previous one(s) in RESULT_ENCRYPTION_OLD_KEYS
(comma-separated). New data is sealed with the new key; stored data opens with whichever key fits (AES-GCM checks
the key). `uv run python -m app.cli reseal` re-encrypts what is stored with the new key; then drop the old keys.
"""

import base64
import binascii
import os

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

PLAIN, AES_GCM = b"\x00", b"\x01"
NONCE = 12


class SealError(RuntimeError):
    pass


def _aes(key_b64: str, name: str) -> AESGCM:
    try:
        key = base64.b64decode(key_b64.strip(), validate=True)
    except binascii.Error as e:
        raise SealError(f"{name} is not valid base64") from e
    if len(key) != 32:
        raise SealError(f"{name} must decode to 32 bytes")
    return AESGCM(key)


class Sealer:
    def __init__(self, key_b64: str = "", old_keys_b64: str = ""):
        self._aes = _aes(key_b64, "RESULT_ENCRYPTION_KEY") if key_b64 else None
        self._old = [_aes(k, "RESULT_ENCRYPTION_OLD_KEYS") for k in old_keys_b64.split(",") if k.strip()]

    @property
    def encrypting(self) -> bool:
        return self._aes is not None

    def seal(self, data: bytes, aad: str) -> bytes:
        if self._aes is None:
            return PLAIN + data
        nonce = os.urandom(NONCE)
        return AES_GCM + nonce + self._aes.encrypt(nonce, data, aad.encode())

    def open(self, blob: bytes, aad: str) -> bytes:
        blob = bytes(blob)
        kind, rest = blob[:1], blob[1:]
        if kind == PLAIN:
            return rest
        if kind == AES_GCM:
            keys = ([self._aes] if self._aes is not None else []) + self._old
            if not keys:
                raise SealError("stored data is encrypted but RESULT_ENCRYPTION_KEY is not set")
            for aes in keys:  # the current key first, then the old ones (rotation)
                try:
                    return aes.decrypt(rest[:NONCE], rest[NONCE:], aad.encode())
                except Exception:  # noqa: BLE001 - wrong key or tampered data: try the next key
                    continue
            raise SealError("stored data could not be decrypted (wrong RESULT_ENCRYPTION_KEY?)")
        raise SealError("unknown stored data format")

    def reseal(self, blob: bytes, aad: str) -> bytes | None:
        """`blob` sealed with the current key, or None if it already is (or no key is set). SealError if it can't be
        opened with any key."""
        blob = bytes(blob)
        if self._aes is None:
            return None
        if blob[:1] == AES_GCM:
            try:
                self._aes.decrypt(blob[1:1 + NONCE], blob[1 + NONCE:], aad.encode())
                return None  # already the current key
            except Exception:  # noqa: BLE001 - an old key (or plain data): re-encrypt below
                pass
        return self.seal(self.open(blob, aad), aad)
