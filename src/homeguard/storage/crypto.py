"""Encrypt embeddings at rest. A face embedding is biometric data: if the database file leaks, the
vectors must be useless without the key, which lives only in .env on the home machine.

Fernet (from the `cryptography` package) = AES-128 in CBC mode + an HMAC-SHA256 tag, with a
timestamp and random IV per message. The tag means a tampered or wrong-key ciphertext is REJECTED
instead of silently decrypting to garbage.

    uv run python -m homeguard.storage.crypto --new-key     # print a new key for .env
"""

from __future__ import annotations

import argparse
import os

import numpy as np
from cryptography.fernet import Fernet, InvalidToken

KEY_ENV = "HG_EMBEDDING_KEY"


class KeyMissing(RuntimeError):
    pass


class EmbeddingCipher:
    def __init__(self, key: str | bytes) -> None:
        self._fernet = Fernet(key)

    @classmethod
    def from_env(cls) -> EmbeddingCipher:
        from dotenv import load_dotenv

        from homeguard.config import REPO_ROOT
        load_dotenv(REPO_ROOT / ".env", override=False)
        key = os.environ.get(KEY_ENV)
        if not key:
            raise KeyMissing(f"{KEY_ENV} is not set: embeddings are never stored unencrypted "
                             "(make a key with `python -m homeguard.storage.crypto --new-key`)")
        return cls(key)

    def encrypt(self, vector: np.ndarray) -> bytes:
        return self._fernet.encrypt(np.asarray(vector, np.float32).tobytes())

    def decrypt(self, token: bytes) -> np.ndarray:
        try:
            return np.frombuffer(self._fernet.decrypt(token), np.float32).copy()
        except InvalidToken as e:
            raise ValueError("embedding could not be decrypted: wrong key or damaged data") from e


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--new-key", action="store_true")
    args = parser.parse_args()
    if args.new_key:
        print(Fernet.generate_key().decode())


if __name__ == "__main__":
    main()
