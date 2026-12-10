"""API keys for trusted backends (act for any user) and admins (also manage models).

A key is ``mrs_<random>``; only its SHA-256 hash is stored, looked up by its first 12 characters.
"""

import hashlib
import hmac
import secrets

from sqlalchemy import select
from sqlalchemy.orm import Session

from movie_recommendation_system.db.engine import utcnow
from movie_recommendation_system.db.tables import ApiKey

PREFIX_LENGTH = 12


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def create_api_key(session: Session, name: str, is_admin: bool = False) -> tuple[ApiKey, str]:
    """Create a key; the plain key is returned once and never stored."""
    key = "mrs_" + secrets.token_urlsafe(32)
    row = ApiKey(name=name, prefix=key[:PREFIX_LENGTH], key_hash=_hash(key), is_admin=is_admin)
    session.add(row)
    session.flush()
    return row, key


def verify_api_key(session: Session, key: str) -> ApiKey | None:
    row = session.scalar(select(ApiKey).where(ApiKey.prefix == key[:PREFIX_LENGTH]))
    if row is None or row.revoked_at is not None or not hmac.compare_digest(row.key_hash, _hash(key)):
        return None
    row.last_used_at = utcnow()
    return row


def revoke_api_key(session: Session, prefix: str) -> bool:
    row = session.scalar(select(ApiKey).where(ApiKey.prefix == prefix))
    if row is None or row.revoked_at is not None:
        return False
    row.revoked_at = utcnow()
    return True


def list_api_keys(session: Session) -> list[ApiKey]:
    return list(session.scalars(select(ApiKey).order_by(ApiKey.created_at)))
