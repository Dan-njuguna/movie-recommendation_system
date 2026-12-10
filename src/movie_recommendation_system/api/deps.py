"""FastAPI dependencies: database session and the two authentication schemes."""

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, HTTPException, Path, Request, Security, status
from fastapi.security import APIKeyHeader, OAuth2PasswordBearer
from sqlalchemy.orm import Session

from movie_recommendation_system.auth.api_keys import verify_api_key
from movie_recommendation_system.auth.tokens import decode_access_token
from movie_recommendation_system.db.engine import session_scope
from movie_recommendation_system.db.tables import ApiKey, User
from movie_recommendation_system.registry import ModelStore

oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="/auth/token", auto_error=False, description="User access token from `POST /auth/token`."
)
api_key_scheme = APIKeyHeader(
    name="X-API-Key", auto_error=False, description="Service or admin key from `movie-recommender api-key create`."
)


def get_session() -> Iterator[Session]:
    with session_scope() as session:
        yield session


SessionDep = Annotated[Session, Depends(get_session, scope="function")]


async def get_model_store(request: Request) -> ModelStore:
    return request.app.state.model_store


ModelStoreDep = Annotated[ModelStore, Depends(get_model_store)]


def current_user(session: SessionDep, token: Annotated[str | None, Security(oauth2_scheme)]) -> User:
    unauthorized = HTTPException(
        status.HTTP_401_UNAUTHORIZED, "Invalid or missing access token.", headers={"WWW-Authenticate": "Bearer"}
    )
    user_id = decode_access_token(token) if token else None
    if user_id is None:
        raise unauthorized
    user = session.get(User, user_id)
    if user is None or not user.is_active:
        raise unauthorized
    return user


def service_key(session: SessionDep, key: Annotated[str | None, Security(api_key_scheme)]) -> ApiKey:
    row = verify_api_key(session, key) if key else None
    if row is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing API key.")
    return row


def admin_key(key: Annotated[ApiKey, Depends(service_key)]) -> ApiKey:
    if not key.is_admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This API key is not an admin key.")
    return key


def me(user: Annotated[User, Depends(current_user)]) -> int:
    return user.id


def user_by_service(
    user_id: Annotated[int, Path(gt=0, description="Any user id: MovieLens (1–610) or an account id.")],
    _key: Annotated[ApiKey, Depends(service_key)],
) -> int:
    return user_id
