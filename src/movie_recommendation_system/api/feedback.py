"""Feedback storage and per-user read models, shared by the ``/me`` and ``/users/{id}`` routes."""

from collections import Counter

from fastapi import HTTPException, status
from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from movie_recommendation_system.api.schemas import (
    EventIn,
    EventsOut,
    FeedbackState,
    GenreCount,
    HistoryItem,
    MovieOut,
    ProfileOut,
)
from movie_recommendation_system.catalog import get_catalog
from movie_recommendation_system.db.engine import utcnow
from movie_recommendation_system.db.tables import Rating, Reaction, UserEmbedding, WatchEvent
from movie_recommendation_system.recommend.signals import COMPLETED_PROGRESS, LIKED_MIN_RATING


def require_movie(movie_id: int) -> None:
    if movie_id not in get_catalog():
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Movie {movie_id} not found.")


def movie_out(movie_id: int) -> MovieOut | None:
    movie = get_catalog().get(movie_id)
    return MovieOut.of(movie) if movie else None


def _put_feedback[T: (Rating, Reaction)](
    session: Session, table: type[T], user_id: int, movie_id: int, **values: float | str
) -> tuple[T, bool]:
    require_movie(movie_id)
    now = utcnow()
    insert = postgres_insert if session.get_bind().dialect.name == "postgresql" else sqlite_insert
    row = session.scalar(
        insert(table)
        .values(user_id=user_id, movie_id=movie_id, created_at=now, updated_at=now, **values)
        .on_conflict_do_nothing(index_elements=[table.user_id, table.movie_id])
        .returning(table)
    )
    if row is not None:
        return row, True
    row = session.scalars(
        update(table)
        .where(table.user_id == user_id, table.movie_id == movie_id)
        .values(updated_at=now, **values)
        .returning(table),
        execution_options={"populate_existing": True},
    ).one()
    return row, False


def put_rating(session: Session, user_id: int, movie_id: int, value: float) -> tuple[Rating, bool]:
    return _put_feedback(session, Rating, user_id, movie_id, rating=value)


def put_reaction(session: Session, user_id: int, movie_id: int, value: str) -> tuple[Reaction, bool]:
    return _put_feedback(session, Reaction, user_id, movie_id, reaction=value)


def delete_feedback(session: Session, table, user_id: int, movie_id: int) -> None:
    result = session.execute(delete(table).where(table.user_id == user_id, table.movie_id == movie_id))
    if result.rowcount == 0:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Nothing to delete.")
    session.execute(delete(UserEmbedding).where(UserEmbedding.user_id == user_id))


def add_events(session: Session, user_id: int, events: list[EventIn]) -> EventsOut:
    unknown = sorted({e.movie_id for e in events if e.movie_id not in get_catalog()})
    if unknown:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown movie ids: {unknown}")

    ids = [e.event_id for e in events]
    existing = set(session.scalars(select(WatchEvent.event_id).where(WatchEvent.event_id.in_(ids))))
    duplicates, accepted, batch_seen = [], 0, set()
    for e in events:
        if e.event_id in existing or e.event_id in batch_seen:
            duplicates.append(e.event_id)
            continue
        batch_seen.add(e.event_id)
        try:
            with session.begin_nested():  # a concurrent insert of the same id loses on the unique constraint
                session.add(WatchEvent(user_id=user_id, **e.model_dump()))
            accepted += 1
        except IntegrityError:
            duplicates.append(e.event_id)
    return EventsOut(accepted=accepted, duplicates=duplicates)


def _user_rows(session: Session, user_id: int):
    ratings = session.scalars(select(Rating).where(Rating.user_id == user_id)).all()
    reactions = session.scalars(select(Reaction).where(Reaction.user_id == user_id)).all()
    events = session.scalars(select(WatchEvent).where(WatchEvent.user_id == user_id)).all()
    return ratings, reactions, events


def history(session: Session, user_id: int, limit: int) -> list[HistoryItem]:
    ratings = session.scalars(
        select(Rating).where(Rating.user_id == user_id).order_by(Rating.updated_at.desc()).limit(limit)
    ).all()
    reactions = session.scalars(
        select(Reaction).where(Reaction.user_id == user_id).order_by(Reaction.updated_at.desc()).limit(limit)
    ).all()
    events = session.scalars(
        select(WatchEvent).where(WatchEvent.user_id == user_id).order_by(WatchEvent.created_at.desc()).limit(limit)
    ).all()
    items = (
        [HistoryItem(kind="rating", movie=movie_out(r.movie_id), movie_id=r.movie_id, value=r.rating, at=r.updated_at)
         for r in ratings]
        + [HistoryItem(kind="reaction", movie=movie_out(r.movie_id), movie_id=r.movie_id, value=r.reaction,
                       at=r.updated_at) for r in reactions]
        + [HistoryItem(kind="event", movie=movie_out(e.movie_id), movie_id=e.movie_id, value=e.event,
                       progress=e.progress, at=e.created_at) for e in events]
    )
    items.sort(key=lambda i: i.at, reverse=True)
    return items[:limit]


def _watch_progress(events) -> dict[int, float]:
    best: dict[int, float] = {}
    for e in events:
        p = 1.0 if e.event == "complete" else (e.progress or 0.0)
        best[e.movie_id] = max(best.get(e.movie_id, 0.0), p)
    return best


def profile(session: Session, user_id: int) -> ProfileOut:
    ratings, reactions, events = _user_rows(session, user_id)
    progress = _watch_progress(events)
    completed = {m for m, p in progress.items() if p >= COMPLETED_PROGRESS}
    reaction_of = {r.movie_id: r.reaction for r in reactions}
    rating_of = {r.movie_id: r.rating for r in ratings}

    liked = {m for m, r in reaction_of.items() if r == "like"}
    liked |= {m for m, r in rating_of.items() if r >= LIKED_MIN_RATING and reaction_of.get(m) != "dislike"}
    liked |= {m for m in completed if m not in reaction_of and m not in rating_of}
    genres = Counter(g for m in liked if (movie := get_catalog().get(m)) for g in movie.genres)

    times = [r.updated_at for r in ratings] + [r.updated_at for r in reactions] + [e.created_at for e in events]
    return ProfileOut(
        user_id=user_id,
        ratings=len(ratings),
        likes=sum(r == "like" for r in reaction_of.values()),
        dislikes=sum(r == "dislike" for r in reaction_of.values()),
        watch_events=len(events),
        movies_started=len(progress),
        movies_completed=len(completed),
        completion_rate=round(len(completed) / len(progress), 4) if progress else None,
        average_rating=round(sum(rating_of.values()) / len(rating_of), 3) if rating_of else None,
        top_genres=[GenreCount(genre=g, count=c) for g, c in genres.most_common(5)],
        last_active=max(times) if times else None,
    )


def feedback_state(session: Session, user_id: int, movie_ids: list[int]) -> list[FeedbackState]:
    ratings = dict(session.execute(
        select(Rating.movie_id, Rating.rating).where(Rating.user_id == user_id, Rating.movie_id.in_(movie_ids))
    ).all())
    reactions = dict(session.execute(
        select(Reaction.movie_id, Reaction.reaction).where(Reaction.user_id == user_id, Reaction.movie_id.in_(movie_ids))
    ).all())
    events = session.scalars(
        select(WatchEvent).where(WatchEvent.user_id == user_id, WatchEvent.movie_id.in_(movie_ids))
    ).all()
    progress = _watch_progress(events)
    return [
        FeedbackState(
            movie_id=m, rating=ratings.get(m), reaction=reactions.get(m),
            watched=progress.get(m, 0.0) >= COMPLETED_PROGRESS, progress=progress.get(m),
        )
        for m in movie_ids
    ]
