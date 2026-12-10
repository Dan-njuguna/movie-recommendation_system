"""User accounts."""

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from movie_recommendation_system.auth.passwords import DUMMY_HASH, hash_password, verify_password
from movie_recommendation_system.db.tables import User

# Accounts start above any MovieLens user id so their feedback never mixes with the dataset's users.
FIRST_ACCOUNT_ID = 100001


class UsernameTaken(ValueError):
    pass


def create_user(session: Session, username: str, password: str) -> User:
    if session.scalar(select(User.id).where(func.lower(User.username) == username.lower())):
        raise UsernameTaken(username)
    password_hash = hash_password(password)
    for _ in range(3):  # retry if a concurrent registration took the same id
        next_id = max(session.scalar(select(func.max(User.id))) or 0, FIRST_ACCOUNT_ID - 1) + 1
        user = User(id=next_id, username=username, password_hash=password_hash)
        session.add(user)
        try:
            session.flush()
            return user
        except IntegrityError:
            session.rollback()
            if session.scalar(select(User).where(func.lower(User.username) == username.lower())):
                raise UsernameTaken(username) from None
    raise RuntimeError("Could not allocate a user id")


def authenticate(session: Session, username: str, password: str) -> User | None:
    user = session.scalar(select(User).where(func.lower(User.username) == username.lower()))
    if user is None:
        verify_password(password, DUMMY_HASH)
        return None
    if not user.is_active or not verify_password(password, user.password_hash):
        return None
    return user
