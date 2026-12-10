"""Password hashing (argon2 via pwdlib)."""

import secrets

from pwdlib import PasswordHash

_hasher = PasswordHash.recommended()

DUMMY_HASH = _hasher.hash(secrets.token_urlsafe(32))


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    return _hasher.verify(password, password_hash)
