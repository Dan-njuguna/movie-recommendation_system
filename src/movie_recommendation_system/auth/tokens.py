"""JWT access tokens (HS256)."""

import os
import secrets
from datetime import UTC, datetime, timedelta

import jwt

from movie_recommendation_system.config import get_paths, get_settings

ALGORITHM = "HS256"


def jwt_secret() -> str:
    """``MRS_JWT_SECRET``, or a random secret generated once and kept in ``db/.jwt_secret``
    (mode 600) so tokens survive restarts without shipping a default secret."""
    configured = get_settings().jwt_secret
    if configured:
        return configured
    path = get_paths().jwt_secret_file
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass  # another process created it first
        else:
            with os.fdopen(fd, "w") as f:
                f.write(secrets.token_urlsafe(64))
    return path.read_text().strip()


def create_access_token(user_id: int, minutes: int | None = None) -> str:
    minutes = get_settings().access_token_minutes if minutes is None else minutes
    now = datetime.now(UTC)
    payload = {"sub": str(user_id), "iat": now, "exp": now + timedelta(minutes=minutes)}
    return jwt.encode(payload, jwt_secret(), algorithm=ALGORITHM)


def decode_access_token(token: str) -> int | None:
    """The user id in a valid, unexpired token; None otherwise."""
    try:
        payload = jwt.decode(token, jwt_secret(), algorithms=[ALGORITHM], options={"require": ["sub", "exp"]})
        return int(payload["sub"])
    except (jwt.PyJWTError, ValueError):
        return None
