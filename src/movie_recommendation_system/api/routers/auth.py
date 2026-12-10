"""Account registration and login."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from movie_recommendation_system.api.feedback import movie_out, require_movie
from movie_recommendation_system.api.deps import SessionDep, current_user
from movie_recommendation_system.api.schemas import AccountUpdate, MovieOut, RegisterIn, TokenOut, UserOut
from movie_recommendation_system.auth.tokens import create_access_token
from movie_recommendation_system.auth.users import UsernameTaken, authenticate, create_user
from movie_recommendation_system.catalog import get_catalog
from movie_recommendation_system.config import get_settings
from movie_recommendation_system.db.tables import User, UserEmbedding, WatchEvent, WatchlistItem

router = APIRouter(tags=["Auth"])
Account = Annotated[User, Depends(current_user)]


def _user_out(user: User) -> UserOut:
    return UserOut(
        id=user.id, username=user.username, created_at=user.created_at,
        display_name=user.display_name, favorite_genres=user.favorite_genres or [],
    )


@router.post("/auth/register", response_model=UserOut, status_code=201, summary="Create an account",
             responses={409: {"description": "Username taken"}})
def register(body: RegisterIn, session: SessionDep):
    try:
        user = create_user(session, body.username, body.password)
    except UsernameTaken:
        raise HTTPException(status.HTTP_409_CONFLICT, "That username is taken.") from None
    return _user_out(user)


@router.post("/auth/token", response_model=TokenOut, summary="Log in (OAuth2 password flow)",
             responses={401: {"description": "Wrong username or password"}})
def login(form: Annotated[OAuth2PasswordRequestForm, Depends()], session: SessionDep):
    user = authenticate(session, form.username, form.password)
    if user is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "Wrong username or password.", headers={"WWW-Authenticate": "Bearer"}
        )
    minutes = get_settings().access_token_minutes
    return TokenOut(access_token=create_access_token(user.id, minutes), expires_in=minutes * 60)


@router.get("/me", response_model=UserOut, summary="The logged-in account")
def whoami(user: Account):
    return _user_out(user)


@router.patch("/me", response_model=UserOut, summary="Update account profile")
def update_account(body: AccountUpdate, user: Account, session: SessionDep):
    if "favorite_genres" in body.model_fields_set:
        genres = list(dict.fromkeys(body.favorite_genres or []))
        if set(genres) - set(get_catalog().genres):
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Choose genres from the catalogue.")
        user.favorite_genres = genres
    if "display_name" in body.model_fields_set:
        user.display_name = (body.display_name or "").strip() or None
    session.flush()
    return _user_out(user)


@router.get("/me/watchlist", response_model=list[MovieOut], summary="List saved movies")
def list_watchlist(user: Account, session: SessionDep):
    ids = session.scalars(
        select(WatchlistItem.movie_id).where(WatchlistItem.user_id == user.id)
        .order_by(WatchlistItem.created_at.desc(), WatchlistItem.movie_id)
    )
    return [movie for movie_id in ids if (movie := movie_out(movie_id)) is not None]


@router.put("/me/watchlist/{movie_id}", status_code=204, summary="Save a movie")
def save_movie(movie_id: int, user: Account, session: SessionDep):
    require_movie(movie_id)
    insert = postgres_insert if session.get_bind().dialect.name == "postgresql" else sqlite_insert
    session.execute(
        insert(WatchlistItem).values(user_id=user.id, movie_id=movie_id)
        .on_conflict_do_nothing(index_elements=[WatchlistItem.user_id, WatchlistItem.movie_id])
    )
    return Response(status_code=204)


@router.delete("/me/watchlist/{movie_id}", status_code=204, summary="Remove a saved movie")
def remove_saved_movie(movie_id: int, user: Account, session: SessionDep):
    session.execute(delete(WatchlistItem).where(WatchlistItem.user_id == user.id, WatchlistItem.movie_id == movie_id))
    return Response(status_code=204)


@router.delete("/me/watch-history/{movie_id}", status_code=204, summary="Remove all watch events for a movie")
def remove_watch_history(movie_id: int, user: Account, session: SessionDep):
    deleted = session.execute(delete(WatchEvent).where(WatchEvent.user_id == user.id, WatchEvent.movie_id == movie_id))
    if deleted.rowcount:
        session.execute(delete(UserEmbedding).where(UserEmbedding.user_id == user.id))
    return Response(status_code=204)
