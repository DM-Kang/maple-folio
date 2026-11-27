"""Authenticated encryption and canonical proposal fingerprinting utilities."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken


class CredentialCipher:
    """Encrypts and decrypts broker/API credential dictionaries using Fernet."""

    def __init__(self, key_dir: Path) -> None:
        self.key_file = key_dir / ".connection.key"
        self._fernet = Fernet(self._load_or_create_key())

    def _load_or_create_key(self) -> bytes:
        env_key = os.environ.get("MAPLE_CREDENTIAL_KEY", "").strip()
        if env_key:
            return env_key.encode("utf-8")
        if self.key_file.exists():
            return self.key_file.read_bytes().strip()
        key = Fernet.generate_key()
        self.key_file.parent.mkdir(parents=True, exist_ok=True)
        self.key_file.write_bytes(key)
        try:
            os.chmod(self.key_file, 0o600)
        except OSError:
            pass
        return key

    def encrypt_dict(self, payload: dict[str, Any]) -> str:
        """Encrypt a dictionary into a URL-safe token string."""
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return self._fernet.encrypt(raw).decode("utf-8")

    def decrypt_dict(self, token: str) -> dict[str, Any]:
        """Decrypt an encrypted credential token back into a dictionary."""
        if not token:
            return {}
        try:
            raw = self._fernet.decrypt(token.encode("utf-8"))
            return dict(json.loads(raw.decode("utf-8")))
        except (InvalidToken, ValueError):
            return {}


def canonical_fingerprint(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 fingerprint for approval-gated payloads."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def mask_secret(value: str, visible_tail: int = 4) -> str:
    """Mask sensitive secrets for safe UI display."""
    if not value:
        return ""
    if len(value) <= visible_tail:
        return "*" * len(value)
    return f"{'*' * min(len(value) - visible_tail, 10)}{value[-visible_tail:]}"
