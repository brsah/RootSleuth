"""Accounts and sign-ins.

There are two roles. `demo` can only read. `user` can also add alerts, investigate and review.
Passwords and session tokens are stored as hashes only.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import Session

from copilot.api import audit
from copilot.vector.models import SessionRow, UserRow

Role = Literal["demo", "user"]
DEMO_USER = "demo"
MIN_PASSWORD = 12
SESSION_LENGTH = timedelta(hours=12)
# OWASP's settings for 16 MB of memory. Slow on purpose, to make guessing expensive.
SCRYPT = {"n": 2**14, "r": 8, "p": 5}
USERNAME = re.compile(r"[a-z0-9][a-z0-9._-]{1,49}")


@dataclass(frozen=True)
class User:
    username: str
    role: Role


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    return f"scrypt${salt.hex()}${_scrypt(password, salt).hex()}"


def check_password(password: str, stored: str) -> bool:
    _, salt, expected = stored.split("$")
    return hmac.compare_digest(_scrypt(password, bytes.fromhex(salt)), bytes.fromhex(expected))


def _scrypt(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, dklen=32, **SCRYPT)


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Accounts:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def save(self, username: str, password: str, role: Role) -> None:
        """Create an account or change its password, which also signs it out everywhere."""
        if not USERNAME.fullmatch(username):
            raise ValueError("Use 2 to 50 lower-case letters, digits, dots, dashes or underscores")
        if len(password) < MIN_PASSWORD:
            raise ValueError(f"The password needs at least {MIN_PASSWORD} characters")
        with Session(self._engine) as session, session.begin():
            session.execute(delete(SessionRow).where(SessionRow.username == username))
            session.merge(
                UserRow(
                    username=username,
                    password_hash=hash_password(password),
                    role=role,
                    created_at=datetime.now(UTC),
                )
            )
            if role != "demo":  # the demo account is saved again at every start
                audit.record(session, audit.SYSTEM, "account_saved", username)

    def set_demo(self, password: str) -> None:
        """Make the demo account match the settings. No password means no demo account."""
        if password:
            self.save(DEMO_USER, password, "demo")
            return
        with Session(self._engine) as session, session.begin():
            session.execute(delete(SessionRow).where(SessionRow.username == DEMO_USER))
            session.execute(delete(UserRow).where(UserRow.username == DEMO_USER))

    def sign_in(self, username: str, password: str) -> tuple[str, User] | None:
        with Session(self._engine) as session, session.begin():
            row = session.get(UserRow, username)
            if row is None:
                hash_password(password)  # takes as long, so the time doesn't reveal valid names
                return None
            if not check_password(password, row.password_hash):
                audit.record(session, username, "sign_in_failed")
                return None
            now = datetime.now(UTC)
            session.execute(delete(SessionRow).where(SessionRow.expires_at < now))
            token = secrets.token_urlsafe(32)
            session.add(
                SessionRow(
                    token_hash=_digest(token), username=username, expires_at=now + SESSION_LENGTH
                )
            )
            audit.record(session, username, "signed_in")
            return token, _to_user(row)

    def user(self, token: str) -> User | None:
        query = (
            select(UserRow)
            .join(SessionRow, SessionRow.username == UserRow.username)
            .where(SessionRow.token_hash == _digest(token))
            .where(SessionRow.expires_at > datetime.now(UTC))
        )
        with Session(self._engine) as session:
            row = session.scalar(query)
            return _to_user(row) if row else None

    def sign_out(self, token: str) -> None:
        with Session(self._engine) as session, session.begin():
            row = session.get(SessionRow, _digest(token))
            if row is not None:
                audit.record(session, row.username, "signed_out")
                session.delete(row)


def _to_user(row: UserRow) -> User:
    return User(row.username, "user" if row.role == "user" else "demo")


class SignInLimit:
    """Slows down password guessing. Counts per visitor and username, so nobody can lock out
    someone else."""

    def __init__(self, tries: int = 10, window_s: float = 900) -> None:
        self._tries = tries
        self._window_s = window_s
        self._failed: dict[tuple[str, str], list[float]] = {}

    def blocked(self, visitor: str, username: str) -> bool:
        cutoff = time.monotonic() - self._window_s
        self._failed = {
            key: recent
            for key, times in self._failed.items()
            if (recent := [t for t in times if t > cutoff])
        }
        return len(self._failed.get((visitor, username), [])) >= self._tries

    def failed(self, visitor: str, username: str) -> None:
        self._failed.setdefault((visitor, username), []).append(time.monotonic())
