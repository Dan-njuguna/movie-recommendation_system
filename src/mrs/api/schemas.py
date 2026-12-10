"""Request and response models for the API."""

import json
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mrs.catalog import Movie

MAX_CONTEXT_BYTES = 4096


class UserRequest(BaseModel):
    user_id: int = Field(
        description="The user id for the user to get recommendations for...",
        examples=[1]
    )
    num_recs: int = Field(
        description="The number of recommendations to be made for the user.",
        examples=[5],
        ge=1,
        le=100,
    )


class MovieOut(BaseModel):
    movie_id: int
    title: str
    year: int | None
    genres: list[str]
    imdb_url: str | None
    tmdb_url: str | None
    avg_rating: float | None = Field(None, description=(
        "Average rating on the app's 1–5 scale: the Bayesian average under the active model or, "
        "for synced movies the model has not learned yet, the TMDB/IMDb rating converted from 1–10 "
        "(see `rating_source`)."))
    rating_source: Literal["model", "external"] | None = None
    source: Literal["movielens", "tmdb", "imdb"] = Field(
        "movielens", description="Where the movie came from: the MovieLens snapshot, or a TMDB/IMDb sync."
    )
    release_date: date | None = None
    poster_url: str | None = None
    overview: str | None = None
    external_rating: float | None = Field(
        None, description="Raw vote-weighted TMDB/IMDb rating on their 1–10 scale, for reference only."
    )
    external_votes: int | None = None

    @classmethod
    def of(cls, movie: Movie, avg_rating: float | None = None) -> "MovieOut":
        rating_source = "model" if avg_rating is not None else None
        if avg_rating is None and (converted := movie.external_avg_5()) is not None:
            avg_rating, rating_source = converted, "external"
        return cls(
            movie_id=movie.movie_id, title=movie.title, year=movie.year, genres=list(movie.genres),
            imdb_url=movie.imdb_url, tmdb_url=movie.tmdb_url,
            avg_rating=round(avg_rating, 3) if avg_rating is not None else None,
            rating_source=rating_source, source=movie.source, release_date=movie.release_date, poster_url=movie.poster_url,
            overview=movie.overview, external_rating=movie.external_rating,
            external_votes=movie.external_votes or None,
        )


class MoviePage(BaseModel):
    items: list[MovieOut]
    page: int
    size: int
    total: int


class MovieKeyword(BaseModel):
    id: int
    name: str


class MovieMediaOut(BaseModel):
    movie_id: int
    imdb_videos_url: str | None = None
    source: Literal["tmdb"] | None = None
    poster_url: str | None = None
    backdrop_url: str | None = None
    overview: str | None = None
    runtime_minutes: int | None = None
    original_language: str | None = Field(default=None, description="Original language code from TMDB.")
    keywords: list[MovieKeyword] = Field(default_factory=list)
    trailer_url: str | None = None
    trailer_name: str | None = None


class SimilarMovie(BaseModel):
    movie: MovieOut
    score: float


class RegisterIn(BaseModel):
    username: str = Field(min_length=3, max_length=32, pattern=r"^[A-Za-z0-9_.-]+$", examples=["moviefan"])
    password: str = Field(min_length=8, max_length=128)


class UserOut(BaseModel):
    id: int
    username: str
    created_at: datetime
    display_name: str | None = None
    favorite_genres: list[str] = Field(default_factory=list)


class AccountUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    display_name: str | None = Field(default=None, max_length=40)
    favorite_genres: list[str] | None = Field(default=None, max_length=32)


class TokenOut(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(description="Seconds until the token expires.")


class RatingIn(BaseModel):
    rating: float = Field(ge=1.0, le=5.0, description="1 = least liked, 5 = favourite, in 0.5 steps.", examples=[4.5])

    @field_validator("rating")
    @classmethod
    def half_steps(cls, v: float) -> float:
        if (v * 2) != int(v * 2):
            raise ValueError("rating must be in steps of 0.5")
        return v


class RatingOut(BaseModel):
    movie_id: int
    rating: float
    created_at: datetime
    updated_at: datetime


class ReactionIn(BaseModel):
    reaction: Literal["like", "dislike"]


class ReactionOut(BaseModel):
    movie_id: int
    reaction: Literal["like", "dislike"]
    created_at: datetime
    updated_at: datetime


class EventIn(BaseModel):
    event_id: str = Field(
        min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.:-]+$",
        description="Client-generated unique id (a UUID is ideal); repeats are ignored.",
        examples=["9b2f6c1e-0c55-4a8e-b8f6-0b1f8d3c2a71"],
    )
    movie_id: int
    event: Literal["start", "progress", "complete", "abandon"]
    position_seconds: float | None = Field(None, ge=0)
    duration_seconds: float | None = Field(None, gt=0)
    progress: float | None = Field(None, ge=0, le=1, description="0–1; derived from position/duration if omitted.")
    client: str | None = Field(None, max_length=100, description="Device or app, e.g. `web`, `android`.")
    context: dict | None = Field(None, description="Free-form JSON metadata, at most 4 KB.")
    occurred_at: datetime | None = Field(None, description="When it happened on the client.")

    @field_validator("context")
    @classmethod
    def small_context(cls, v: dict | None) -> dict | None:
        if v is not None and len(json.dumps(v)) > MAX_CONTEXT_BYTES:
            raise ValueError(f"context must be at most {MAX_CONTEXT_BYTES} bytes of JSON")
        return v

    @model_validator(mode="after")
    def derive_progress(self) -> "EventIn":
        if self.progress is None and self.position_seconds is not None and self.duration_seconds:
            self.progress = min(self.position_seconds / self.duration_seconds, 1.0)
        return self


class EventsIn(BaseModel):
    events: list[EventIn] = Field(min_length=1, max_length=100)


class EventsOut(BaseModel):
    accepted: int
    duplicates: list[str]


class HistoryItem(BaseModel):
    kind: Literal["rating", "reaction", "event"]
    movie: MovieOut | None
    movie_id: int
    value: float | str | None = Field(description="The rating, the reaction, or the event type.")
    progress: float | None = None
    at: datetime


class GenreCount(BaseModel):
    genre: str
    count: int


class ProfileOut(BaseModel):
    user_id: int
    ratings: int
    likes: int
    dislikes: int
    watch_events: int
    movies_started: int
    movies_completed: int
    completion_rate: float | None
    average_rating: float | None
    top_genres: list[GenreCount]
    last_active: datetime | None


class FeedbackState(BaseModel):
    movie_id: int
    rating: float | None
    reaction: Literal["like", "dislike"] | None
    watched: bool
    progress: float | None


class RecItemOut(BaseModel):
    movie: MovieOut
    score: float
    source: Literal["model", "similarity", "popular", "new"] = Field(
        description="Why it was picked: the trained model, similarity to movies you liked, overall "
        "quality, or a newly added movie the model has not learned yet."
    )


class RecommendationsOut(BaseModel):
    user_id: int
    model_version: str
    items: list[RecItemOut]


class LegacyRecommendationsOut(RecommendationsOut):
    status: str
    message: str
    recommendations: list[str]


class ModelVersionOut(BaseModel):
    version: str
    status: str
    created_at: datetime
    data_cutoff: datetime
    n_ratings: int
    n_users: int
    n_movies: int
    rmse: float | None
    gate_candidate_rmse: float | None
    gate_active_rmse: float | None
    gate_rows: int | None


class CatalogSyncOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    source: str
    status: Literal["running", "ok", "failed"]
    started_at: datetime
    finished_at: datetime | None
    window_start: date | None
    fetched: int
    added: int
    updated: int
    error: str | None


class CatalogStatusOut(BaseModel):
    movielens_movies: int
    synced_movies: int
    recent_syncs: list[CatalogSyncOut]


class HealthOut(BaseModel):
    status: Literal["ok", "unavailable"]
    version: str
    model_version: str | None
    detail: str | None = None
