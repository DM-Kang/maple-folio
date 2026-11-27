"""SQLite online ZIP backup/restore and optional HMAC-signed dashboard PIN lock."""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
from pathlib import Path
import secrets
import shutil
import sqlite3
import tempfile
from typing import Any
import zipfile

from shared.config import Settings, get_settings
from shared.schemas import utc_now
from shared.storage import InvestmentRepository


_MAX_RESTORE_BYTES = 50 * 1024 * 1024


def create_backup_zip(db_path: Path) -> bytes:
    """Create a ZIP archive containing an online SQLite backup (excludes secrets/keys)."""
    with tempfile.TemporaryDirectory() as tmp:
        backup_db = Path(tmp) / "maple.db"
        src = sqlite3.connect(db_path)
        dst = sqlite3.connect(backup_db)
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()

        buf = io.BytesIO()
        manifest = {
            "app": "maple-folio",
            "created_at": utc_now().isoformat(),
            "excludes_secrets": True,
        }
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(backup_db, arcname="maple.db")
            zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        return buf.getvalue()


def restore_backup_zip(db_path: Path, zip_bytes: bytes) -> dict[str, Any]:
    """Validate and restore maple.db from a ZIP backup, saving a pre-restore safety copy."""
    if len(zip_bytes) > _MAX_RESTORE_BYTES:
        raise ValueError("백업 파일 크기가 허용 한도(50MB)를 초과합니다.")

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = zf.namelist()
        for name in names:
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError(f"안전하지 않은 ZIP 경로가 감지되었습니다: {name}")
        if "maple.db" not in names:
            raise ValueError("유효한 백업이 아닙니다: maple.db 파일이 없습니다.")

        info = zf.getinfo("maple.db")
        if info.file_size > _MAX_RESTORE_BYTES:
            raise ValueError("압축 해제된 DB 크기가 허용 한도를 초과합니다.")

        with tempfile.TemporaryDirectory() as tmp:
            extracted = Path(tmp) / "maple.db"
            extracted.write_bytes(zf.read("maple.db"))

            conn = sqlite3.connect(extracted)
            try:
                chk = conn.execute("PRAGMA integrity_check").fetchone()
                if not chk or chk[0] != "ok":
                    raise ValueError("SQLite 무결성 검사(integrity_check)에 실패했습니다.")
                tables = {
                    r[0]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                if "order_proposals" not in tables or "runtime_settings" not in tables:
                    raise ValueError("필수 maple-folio 테이블 스키마가 누락되었습니다.")
            finally:
                conn.close()

            if db_path.exists():
                recovery = db_path.with_name(f"maple.pre_restore_{utc_now().strftime('%Y%m%d%H%M%S')}.db")
                shutil.copy2(db_path, recovery)

            shutil.copy2(extracted, db_path)

    return {"restored": True, "restored_at": utc_now().isoformat()}


class PinAuthManager:
    """Optional salted-SHA256 PIN lock and HMAC-signed session cookie manager."""

    COOKIE_NAME = "maple_session"

    def __init__(self, repo: InvestmentRepository, settings: Settings | None = None) -> None:
        self.repo = repo
        self.settings = settings or get_settings()
        self._secret_path = self.repo.db_path.parent / ".session.secret"

    def _get_hmac_key(self) -> bytes:
        if self._secret_path.exists():
            return self._secret_path.read_bytes().strip()
        key = secrets.token_hex(32).encode("utf-8")
        self._secret_path.parent.mkdir(parents=True, exist_ok=True)
        self._secret_path.write_bytes(key)
        try:
            os.chmod(self._secret_path, 0o600)
        except OSError:
            pass
        return key

    def _hash_pin(self, pin: str, salt: str) -> str:
        return hashlib.sha256(f"{salt}:{pin}".encode("utf-8")).hexdigest()

    def is_enabled(self) -> bool:
        """Return True if a PIN lock is configured either in SQLite or env."""
        if self.repo.get_runtime_setting("dashboard_pin_hash"):
            return True
        return bool(self.settings.dashboard_pin.strip())

    def set_pin(self, new_pin: str) -> bool:
        """Set or clear (when empty string) the dashboard PIN lock."""
        clean = new_pin.strip()
        if not clean:
            self.repo.set_runtime_setting("dashboard_pin_hash", "")
            self.repo.set_runtime_setting("dashboard_pin_salt", "")
            return False
        if len(clean) < 4:
            raise ValueError("PIN은 최소 4자리 이상이어야 합니다.")
        salt = secrets.token_hex(16)
        self.repo.set_runtime_setting("dashboard_pin_salt", salt)
        self.repo.set_runtime_setting("dashboard_pin_hash", self._hash_pin(clean, salt))
        return True

    def verify_pin(self, pin: str) -> bool:
        """Verify candidate PIN against stored salted hash or env fallback."""
        clean = pin.strip()
        stored_hash = self.repo.get_runtime_setting("dashboard_pin_hash")
        stored_salt = self.repo.get_runtime_setting("dashboard_pin_salt")
        if stored_hash and stored_salt:
            return hmac.compare_digest(self._hash_pin(clean, stored_salt), stored_hash)
        env_pin = self.settings.dashboard_pin.strip()
        if env_pin:
            return hmac.compare_digest(clean, env_pin)
        return True

    def create_session_token(self) -> str:
        """Create an HMAC-signed session token."""
        nonce = secrets.token_hex(16)
        sig = hmac.new(self._get_hmac_key(), nonce.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{nonce}.{sig}"

    def verify_session_token(self, token: str | None) -> bool:
        """Validate session cookie when PIN lock is enabled."""
        if not self.is_enabled():
            return True
        if not token or "." not in token:
            return False
        nonce, sig = token.split(".", 1)
        expected = hmac.new(self._get_hmac_key(), nonce.encode("utf-8"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, expected)
