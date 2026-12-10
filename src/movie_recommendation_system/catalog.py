"""The movie catalogue: MovieLens ``movies.csv`` joined with ``links.csv``."""

import re
import threading
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from movie_recommendation_system.config import get_paths

_YEAR = re.compile(r"\((\d{4})\)\s*$")
NO_GENRES = "(no genres listed)"


@dataclass(frozen=True)
class Movie:
    movie_id: int
    title: str
    year: int | None
    genres: tuple[str, ...]
    imdb_url: str | None
    tmdb_url: str | None


class Catalog:
    def __init__(self, movies: dict[int, Movie]):
        self.movies = movies
        self.genres = sorted({g for m in movies.values() for g in m.genres})

    def __contains__(self, movie_id: int) -> bool:
        return movie_id in self.movies

    def get(self, movie_id: int) -> Movie | None:
        return self.movies.get(movie_id)

    @classmethod
    def load(cls, movies_csv: Path, links_csv: Path | None = None) -> "Catalog":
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
        return cls(movies)


_cache: dict[Path, Catalog] = {}
_lock = threading.Lock()


def get_catalog() -> Catalog:
    """The catalogue for the current ``MRS_HOME``, loaded once per process."""
    paths = get_paths()
    with _lock:
        if paths.movies_csv not in _cache:
            _cache[paths.movies_csv] = Catalog.load(paths.movies_csv, paths.links_csv)
        return _cache[paths.movies_csv]
