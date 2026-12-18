"""The movie catalogue: MovieLens ``movies.csv`` joined with ``links.csv``, plus the movies that
``movie-recommender sync-movies`` added from TMDB and IMDb (the ``catalog_movies`` table).

Each process keeps one loaded catalogue and checks the database for newly synced movies at most
every ``MRS_CATALOG_RELOAD_SECONDS``.
"""

import math
import re
import threading
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from mrs.config import get_paths, get_settings
from mrs.log import get_logger

logger = get_logger(__name__)

_YEAR = re.compile(r"\((\d{4})\)\s*$")
NO_GENRES = "(no genres listed)"
TMDB_IMAGES = "https://image.tmdb.org/t/p"

# External ratings are shrunk towards a neutral prior so a few thousand (often brigaded)
# votes cannot make a movie look like a masterpiece. On the real IMDb data, new titles rated
# 9.8–10 on 1–5k votes otherwise outranked Dune: Part Two. The shrunk 1–10 value is then put
# on the app's 1–5 scale by the fitted ``Calibration`` (see ``mrs.ingest.calibration``).
EXTERNAL_PRIOR_MEAN = 6.0  # on the 1–10 scale
EXTERNAL_PRIOR_VOTES = 10_000


class Calibration:
    """Apply stored knots; without any, fall back to the straight 1–10 -> 1–5 line."""

    def __init__(self, knots: dict | None = None):
        self.x = np.asarray(knots["x"], dtype=float) if knots else None
        self.y = np.asarray(knots["y"], dtype=float) if knots else None

    @property
    def fitted(self) -> bool:
        return self.x is not None

    def to_5(self, rating_10: float) -> float:
        if self.x is None:
            return 1.0 + (rating_10 - 1.0) * 4.0 / 9.0
        return float(np.interp(rating_10, self.x, self.y))


def shrunk_rating(rating_10: float | None, votes: int) -> float:
    votes = votes if rating_10 is not None else 0
    return (EXTERNAL_PRIOR_VOTES * EXTERNAL_PRIOR_MEAN + votes * (rating_10 or 0.0)) / (EXTERNAL_PRIOR_VOTES + votes)


@dataclass(frozen=True)
class Movie:
    movie_id: int
    title: str
    year: int | None
    genres: tuple[str, ...]
    imdb_url: str | None
    tmdb_url: str | None
    source: str = "movielens"  # movielens | tmdb | imdb (first external source that added it)
    release_date: date | None = None
    poster_url: str | None = None
    overview: str | None = None
    external_rating: float | None = None  # vote-weighted TMDB/IMDb average, 1–10
    external_votes: int = 0
    rating_5: float | None = None  # shrunk and calibrated external rating on the app's 1–5 scale

    @property
    def is_external(self) -> bool:
        return self.source != "movielens"

    def released_by(self, today: date) -> bool:
        if self.release_date is not None:
            return self.release_date <= today
        return self.year is not None and self.year <= today.year

    def external_quality(self) -> float:
        """The calibrated external rating scaled from 1–5 to [0, 1]."""
        rating = self.rating_5 if self.rating_5 is not None else Calibration().to_5(EXTERNAL_PRIOR_MEAN)
        return min(max((rating - 1.0) / 4.0, 0.0), 1.0)

    def external_avg_5(self) -> float | None:
        """The shrunk, calibrated external rating on the app's 1–5 scale. Like the model's
        Bayesian average, it is what ranking uses, so displayed numbers and sort order agree."""
        return self.rating_5 if self.external_votes else None


def display_title(name: str, year: int | None) -> str:
    """MovieLens style ``Title (Year)``."""
    name = name.strip()
    return f"{name} ({year})" if year and not _YEAR.search(name) else name


def tmdb_poster_url(path: str | None, size: str = "w500") -> str | None:
    if path and re.fullmatch(r"/[A-Za-z0-9_-]+\.(?:jpg|png|webp)", path):
        return f"{TMDB_IMAGES}/{size}{path}"
    return None


def _combined_rating(row) -> tuple[float | None, int]:
    pairs = [(row.tmdb_vote_average, row.tmdb_vote_count), (row.imdb_rating, row.imdb_votes)]
    pairs = [(float(a), int(n)) for a, n in pairs if a is not None and n and a > 0]
    votes = sum(n for _, n in pairs)
    if not votes:
        return None, 0
    return sum(a * n for a, n in pairs) / votes, votes


def movie_from_row(row, calibration: "Calibration | None" = None) -> Movie:
    """A ``Movie`` from a ``CatalogMovie`` row."""
    rating, votes = _combined_rating(row)
    calibration = calibration or Calibration()
    sources = list(row.sources or [])
    return Movie(
        movie_id=int(row.movie_id),
        title=display_title(row.title, row.year),
        year=row.year,
        genres=tuple(row.genres or ()),
        imdb_url=f"https://www.imdb.com/title/{row.imdb_id}/" if row.imdb_id else None,
        tmdb_url=f"https://www.themoviedb.org/movie/{row.tmdb_id}" if row.tmdb_id else None,
        source=sources[0] if sources else "tmdb",
        release_date=row.release_date,
        poster_url=tmdb_poster_url(row.poster_path),
        overview=row.overview,
        external_rating=round(rating, 3) if rating is not None else None,
        external_votes=votes,
        rating_5=round(calibration.to_5(shrunk_rating(rating, votes)), 4),
    )


class Catalog:
    def __init__(self, movies: dict[int, Movie], stamp: tuple = ()):
        self.movies = movies
        self.stamp = stamp
        self.genres = sorted({g for m in movies.values() for g in m.genres})
        self.imdb_ids = {
            m.imdb_url.rstrip("/").rsplit("/", 1)[-1]: m.movie_id for m in movies.values() if m.imdb_url
        }
        self.tmdb_ids = {
            int(m.tmdb_url.rsplit("/", 1)[-1]): m.movie_id for m in movies.values() if m.tmdb_url
        }
        self.external = [m for m in movies.values() if m.is_external]

    def __contains__(self, movie_id: int) -> bool:
        return movie_id in self.movies

    def get(self, movie_id: int) -> Movie | None:
        return self.movies.get(movie_id)

    @staticmethod
    def load_csv(movies_csv: Path, links_csv: Path | None = None) -> dict[int, Movie]:
        df = pd.read_csv(movies_csv, usecols=["movieId", "title", "genres"])
        if links_csv is not None and links_csv.exists():
            links = pd.read_csv(links_csv, dtype={"imdbId": "string"})
            df = df.merge(links, on="movieId", how="left")
        else:
            df["imdbId"] = pd.NA
            df["tmdbId"] = pd.NA

        movies = {}
        for row in df.itertuples(index=False):
            title = str(row.title).strip()
            match = _YEAR.search(title)
            genres = tuple(g for g in str(row.genres).split("|") if g and g != NO_GENRES)
            movies[int(row.movieId)] = Movie(
                movie_id=int(row.movieId),
                title=title,
                year=int(match.group(1)) if match else None,
                genres=genres,
                imdb_url=f"https://www.imdb.com/title/tt{row.imdbId}/" if pd.notna(row.imdbId) else None,
                tmdb_url=f"https://www.themoviedb.org/movie/{int(row.tmdbId)}" if pd.notna(row.tmdbId) else None,
            )
        return movies

    @classmethod
    def load(cls, movies_csv: Path, links_csv: Path | None = None, extra: list[Movie] = (), stamp: tuple = ()) -> "Catalog":
        movies = cls.load_csv(movies_csv, links_csv)
        for movie in extra:
            movies.setdefault(movie.movie_id, movie)
        return cls(movies, stamp)


def _db_stamp() -> tuple | None:
    """(count, newest update) of synced movies, or None when the table is not there yet."""
    from sqlalchemy import func, select
    from sqlalchemy.exc import SQLAlchemyError

    from mrs.db.engine import session_scope
    from mrs.db.tables import CatalogMovie, RatingCalibration

    try:
        with session_scope() as session:
            count, newest = session.execute(
                select(func.count(), func.max(CatalogMovie.updated_at)).select_from(CatalogMovie)
            ).one()
            calibration = session.scalar(select(func.max(RatingCalibration.id)))
        return int(count), newest, calibration
    except SQLAlchemyError:
        return None


def _db_movies() -> list[Movie]:
    from sqlalchemy import select

    from mrs.db.engine import session_scope
    from mrs.db.tables import CatalogMovie, RatingCalibration

    with session_scope() as session:
        latest = session.scalar(select(RatingCalibration).order_by(RatingCalibration.id.desc()).limit(1))
        calibration = Calibration(latest.knots if latest else None)
        return [movie_from_row(row, calibration) for row in session.scalars(select(CatalogMovie))]


@dataclass
class _Entry:
    catalog: Catalog
    checked_at: float


_cache: dict[tuple[Path, str], _Entry] = {}
_lock = threading.Lock()


def _load(paths, stamp) -> Catalog:
    extra = _db_movies() if stamp and stamp[0] else []
    return Catalog.load(paths.movies_csv, paths.links_csv, extra, stamp or ())


def get_catalog() -> Catalog:
    """The catalogue for the current ``MRS_HOME`` and database, refreshed when movies are synced."""
    paths = get_paths()
    settings = get_settings()
    key = (paths.movies_csv, settings.resolved_database_url())
    with _lock:
        entry = _cache.get(key)
        now = time.monotonic()
        if entry is not None and now - entry.checked_at < settings.catalog_reload_seconds:
            return entry.catalog
        stamp = _db_stamp()
        if entry is None or (stamp or ()) != entry.catalog.stamp:
            try:
                catalog = _load(paths, stamp)
            except Exception:
                if entry is None:
                    raise
                logger.exception("Catalogue reload failed; keeping the loaded one")
                catalog = entry.catalog
            if entry is not None and catalog is not entry.catalog:
                logger.info("Catalogue reloaded: %d movies (%d synced)", len(catalog.movies), len(catalog.external))
            entry = _Entry(catalog, now)
            _cache[key] = entry
        else:
            entry.checked_at = now
        return entry.catalog


def refresh_catalog() -> Catalog:
    """Drop this process's cached catalogue and load it again (after a sync in the same process)."""
    paths = get_paths()
    key = (paths.movies_csv, get_settings().resolved_database_url())
    with _lock:
        _cache.pop(key, None)
    return get_catalog()


def recency(movie: Movie, today: date, half_life_days: float = 120.0) -> float:
    """1.0 for a movie released today, halving every ``half_life_days``."""
    released = movie.release_date or (date(movie.year, 7, 1) if movie.year else None)
    if released is None:
        return 0.0
    age = max((today - released).days, 0)
    return math.pow(0.5, age / half_life_days)
