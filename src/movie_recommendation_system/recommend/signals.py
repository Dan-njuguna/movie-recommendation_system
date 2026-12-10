"""Turn stored feedback into ratings on the 1–5 scale.

Sources, lowest precedence first, for each (user, movie):
  1. MovieLens ``ratings.csv``
  2. implicit signals: a reaction (like 5, dislike 1) beats watch behaviour
     (completed 4, abandoned under 20% 2)
  3. explicit ratings stored in the database
"""

import functools
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from movie_recommendation_system.db.tables import Rating, Reaction, WatchEvent

LIKE_RATING = 5.0
DISLIKE_RATING = 1.0
COMPLETED_RATING = 4.0
ABANDONED_RATING = 2.0
COMPLETED_PROGRESS = 0.9
ABANDONED_PROGRESS = 0.2
LIKED_MIN_RATING = 4.0

COLUMNS = ["userId", "movieId", "rating", "ts"]


@functools.lru_cache(maxsize=4)
def _csv_ratings(path: str, mtime: float) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["userId", "movieId", "rating", "timestamp"])
    df["ts"] = pd.to_datetime(df.pop("timestamp"), unit="s")
    return df[COLUMNS]


def csv_ratings(path: Path) -> pd.DataFrame:
    """MovieLens ratings with a ``ts`` column, cached until the file changes."""
    return _csv_ratings(str(path), path.stat().st_mtime)


def _watch_outcomes(events: pd.DataFrame) -> pd.DataFrame:
    """Per (user, movie): best progress, whether completed or abandoned, last event time."""
    if events.empty:
        return pd.DataFrame(columns=["userId", "movieId", "max_progress", "completed", "abandoned", "ts"])
    events = events.copy()
    events.loc[events["event"] == "complete", "progress"] = 1.0
    events["is_abandon"] = events["event"] == "abandon"
    out = events.groupby(["userId", "movieId"], as_index=False).agg(
        max_progress=("progress", "max"), abandoned=("is_abandon", "any"), ts=("ts", "max")
    )
    out["max_progress"] = out["max_progress"].fillna(0.0)
    out["completed"] = out["max_progress"] >= COMPLETED_PROGRESS
    return out


def implicit_ratings(reactions: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Ratings derived from reactions and watch behaviour; reactions take precedence."""
    watched = _watch_outcomes(events)
    watched["rating"] = None
    watched.loc[watched["abandoned"] & (watched["max_progress"] < ABANDONED_PROGRESS), "rating"] = ABANDONED_RATING
    watched.loc[watched["completed"], "rating"] = COMPLETED_RATING
    watched = watched.dropna(subset=["rating"])[COLUMNS]

    reacted = reactions.copy()
    reacted["rating"] = reacted.pop("reaction").map({"like": LIKE_RATING, "dislike": DISLIKE_RATING})
    reacted = reacted[COLUMNS]

    return _latest_wins([watched, reacted])


def _latest_wins(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate in precedence order and keep the last row per (user, movie)."""
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    df["rating"] = df["rating"].astype(float)
    return df.drop_duplicates(subset=["userId", "movieId"], keep="last").reset_index(drop=True)


def _frame(session: Session, stmt, columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(session.execute(stmt).all(), columns=columns)


def _db_frames(session: Session, user_id: int | None = None):
    rating_stmt = select(Rating.user_id, Rating.movie_id, Rating.rating, Rating.updated_at)
    reaction_stmt = select(Reaction.user_id, Reaction.movie_id, Reaction.reaction, Reaction.updated_at)
    event_stmt = select(
        WatchEvent.user_id, WatchEvent.movie_id, WatchEvent.event, WatchEvent.progress, WatchEvent.created_at
    )
    if user_id is not None:
        rating_stmt = rating_stmt.where(Rating.user_id == user_id)
        reaction_stmt = reaction_stmt.where(Reaction.user_id == user_id)
        event_stmt = event_stmt.where(WatchEvent.user_id == user_id)
    ratings = _frame(session, rating_stmt, COLUMNS)
    reactions = _frame(session, reaction_stmt, ["userId", "movieId", "reaction", "ts"])
    events = _frame(session, event_stmt, ["userId", "movieId", "event", "progress", "ts"])
    events["progress"] = events["progress"].astype(float)
    return ratings, reactions, events


def build_training_table(session: Session, ratings_csv: Path) -> pd.DataFrame:
    """Every known (user, movie, rating), merged by precedence, ready for training."""
    db_ratings, reactions, events = _db_frames(session)
    table = _latest_wins([csv_ratings(ratings_csv), implicit_ratings(reactions, events), db_ratings])
    table["userId"] = table["userId"].astype(int)
    table["movieId"] = table["movieId"].astype(int)
    return table[["userId", "movieId", "rating"]]


def count_new_signals(session: Session, since: datetime) -> int:
    """Ratings, reactions and decisive watch events (complete/abandon) recorded after ``since``."""
    ratings = session.scalar(select(func.count()).select_from(Rating).where(Rating.updated_at > since))
    reactions = session.scalar(select(func.count()).select_from(Reaction).where(Reaction.updated_at > since))
    events = session.scalar(
        select(func.count())
        .select_from(WatchEvent)
        .where(WatchEvent.created_at > since, or_(WatchEvent.event == "complete", WatchEvent.event == "abandon"))
    )
    return int(ratings + reactions + events)


@dataclass
class UserSignals:
    """Everything the recommender knows about one user."""

    user_id: int
    ratings: dict[int, float] = field(default_factory=dict)  # merged training signal per movie
    seen: set[int] = field(default_factory=set)
    liked: list[int] = field(default_factory=list)  # most recent first
    latest_db_signal: datetime | None = None  # newest feedback stored in the database

    @property
    def n_signals(self) -> int:
        return len(self.ratings)


def user_signals(session: Session, user_id: int, ratings_csv: Path, max_liked: int = 50) -> UserSignals:
    csv = csv_ratings(ratings_csv)
    csv = csv[csv["userId"] == user_id]
    db_ratings, reactions, events = _db_frames(session, user_id)
    merged = _latest_wins([csv, implicit_ratings(reactions, events), db_ratings])

    signals = UserSignals(user_id=user_id)
    signals.ratings = {int(m): float(r) for m, r in zip(merged["movieId"], merged["rating"])}

    watched = _watch_outcomes(events)
    completed = {int(m) for m in watched.loc[watched["completed"], "movieId"]}
    reaction_of = {int(m): r for m, r in zip(reactions["movieId"], reactions["reaction"])}
    explicit = {int(m): float(r) for m, r in zip(csv["movieId"], csv["rating"])}
    explicit.update({int(m): float(r) for m, r in zip(db_ratings["movieId"], db_ratings["rating"])})

    signals.seen = set(explicit) | set(reaction_of) | completed

    # A like is the strongest statement; then dislike; then an explicit rating; then completion.
    def is_liked(movie_id: int) -> bool:
        if movie_id in reaction_of:
            return reaction_of[movie_id] == "like"
        if movie_id in explicit:
            return explicit[movie_id] >= LIKED_MIN_RATING
        return movie_id in completed

    last_touch = merged.set_index("movieId")["ts"].to_dict()
    for movie_id in completed | set(reaction_of):
        last_touch.setdefault(movie_id, pd.Timestamp.min)
    liked = [m for m in signals.seen if is_liked(m)]
    liked.sort(key=lambda m: last_touch.get(m, pd.Timestamp.min), reverse=True)
    signals.liked = liked[:max_liked]

    db_times = [t for f in (db_ratings, reactions, events) for t in f["ts"]]
    signals.latest_db_signal = max(db_times) if db_times else None
    return signals


def epoch() -> datetime:
    return datetime.fromtimestamp(0, UTC).replace(tzinfo=None)
