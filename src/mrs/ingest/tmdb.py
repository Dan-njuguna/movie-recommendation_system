"""New releases from TMDB's discover API (needs ``MRS_TMDB_READ_TOKEN``).

One run asks for movies released inside the look-back window, most popular first, up to
``MRS_TMDB_MAX_PAGES`` pages of 20. Movies already synced get fresh votes and artwork;
new ones cost one details call each, to learn their IMDb id, runtime and full genres.
"""

import re
from datetime import date

from mrs.ingest.genres import tmdb_genres
from mrs.ingest.http import FetchError, get_json
from mrs.ingest.store import MovieStore
from mrs.log import get_logger

logger = get_logger(__name__, "catalog.log")

API = "https://api.themoviedb.org/3"
_IMDB_ID = re.compile(r"tt\d{7,10}")
_POSTER = re.compile(r"/[A-Za-z0-9_-]+\.(?:jpg|png|webp)")
_LANGUAGE = re.compile(r"[a-z]{2,3}")


def _date(value) -> date | None:
    try:
        return date.fromisoformat(value) if isinstance(value, str) and value else None
    except ValueError:
        return None


def _text(value, limit: int) -> str | None:
    return value.strip()[:limit] or None if isinstance(value, str) else None


def movie_values(payload: dict) -> dict | None:
    """Columns for ``catalog_movies`` from a TMDB list item or details payload."""
    tmdb_id = payload.get("id")
    if type(tmdb_id) is not int or tmdb_id <= 0 or payload.get("adult") is True:
        return None
    release = _date(payload.get("release_date"))
    imdb_id = payload.get("imdb_id")
    poster = payload.get("poster_path")
    language = payload.get("original_language")
    votes = payload.get("vote_count")
    average = payload.get("vote_average")
    popularity = payload.get("popularity")
    runtime = payload.get("runtime")
    return {
        "tmdb_id": tmdb_id,
        "imdb_id": imdb_id if isinstance(imdb_id, str) and _IMDB_ID.fullmatch(imdb_id) else None,
        "title": _text(payload.get("title"), 300),
        "year": release.year if release else None,
        "release_date": release,
        "genres": tmdb_genres(payload),
        "overview": _text(payload.get("overview"), 4000),
        "poster_path": poster if isinstance(poster, str) and _POSTER.fullmatch(poster) else None,
        "original_language": language if isinstance(language, str) and _LANGUAGE.fullmatch(language) else None,
        "runtime_minutes": runtime if type(runtime) is int and runtime > 0 else None,
        "tmdb_vote_average": float(average) if isinstance(average, int | float) and 0 <= average <= 10 else None,
        "tmdb_vote_count": votes if type(votes) is int and votes >= 0 else None,
        "tmdb_popularity": float(popularity) if isinstance(popularity, int | float) and popularity >= 0 else None,
    }


def sync_tmdb(store: MovieStore, token: str, window_start: date, today: date, *,
              max_pages: int, min_votes: int, fetch=get_json) -> None:
    pages = 1
    page = 1
    while page <= min(pages, max_pages):
        listing = fetch(f"{API}/discover/movie", {
            "primary_release_date.gte": window_start.isoformat(),
            "primary_release_date.lte": today.isoformat(),
            "sort_by": "popularity.desc",
            "vote_count.gte": min_votes,
            "include_adult": "false",
            "include_video": "false",
            "page": page,
        }, token)
        total = listing.get("total_pages")
        pages = min(total, 500) if type(total) is int else 1
        results = listing.get("results")
        for item in results if isinstance(results, list) else []:
            values = movie_values(item) if isinstance(item, dict) else None
            if values is None or not values["title"]:
                continue
            store.counts.fetched += 1
            tmdb_id = values["tmdb_id"]
            if store.find(tmdb_id=tmdb_id) is not None:
                store.save(values)
                continue
            if store.in_movielens(tmdb_id=tmdb_id):
                store.counts.skipped += 1
                continue
            try:
                details = fetch(f"{API}/movie/{tmdb_id}", None, token)
            except FetchError as error:
                logger.warning("TMDB details for %s unavailable: %s", tmdb_id, error)
                store.counts.failed += 1
                continue
            detailed = movie_values(details) if details.get("id") == tmdb_id else None
            if detailed is None:
                store.counts.failed += 1
                continue
            store.save({k: detailed[k] if detailed[k] is not None else values[k] for k in values})
        page += 1
