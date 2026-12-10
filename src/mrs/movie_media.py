"""Optional movie enrichment through TMDB's authenticated read API."""

import json
import logging
import re
from functools import lru_cache
from time import monotonic
from urllib.request import Request, urlopen

from mrs.catalog import Movie
from mrs.config import get_settings

logger = logging.getLogger(__name__)
TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_IMAGES = "https://image.tmdb.org/t/p"


@lru_cache(maxsize=2048)
def _movie_details(tmdb_id: int, token: str, cache_period: int) -> dict:
    request = Request(
        f"{TMDB_BASE}/movie/{tmdb_id}?append_to_response=videos,keywords",
        headers={"Accept": "application/json"},
    )
    request.add_unredirected_header("Authorization", f"Bearer {token}")
    with urlopen(request, timeout=4) as response:
        payload = json.load(response)
    if not isinstance(payload, dict) or payload.get("id") != tmdb_id:
        raise ValueError("Unexpected TMDB movie response")
    return payload


def _image_url(path: object, size: str) -> str | None:
    if isinstance(path, str) and re.fullmatch(r"/[A-Za-z0-9_-]+\.(?:jpg|png|webp)", path):
        return f"{TMDB_IMAGES}/{size}{path}"
    return None


def _trailer(payload: dict) -> tuple[str | None, str | None]:
    videos = payload.get("videos")
    results = videos.get("results") if isinstance(videos, dict) else None
    if not isinstance(results, list):
        return None, None

    candidates = []
    for item in results:
        if not isinstance(item, dict) or item.get("type") != "Trailer":
            continue
        key, site = item.get("key"), item.get("site")
        if not isinstance(key, str):
            continue
        if site == "YouTube" and re.fullmatch(r"[A-Za-z0-9_-]{11}", key):
            url = f"https://www.youtube.com/watch?v={key}"
        elif site == "Vimeo" and re.fullmatch(r"\d{1,20}", key):
            url = f"https://vimeo.com/{key}"
        else:
            continue
        name = item.get("name")
        candidates.append((item.get("official") is True, url, name if isinstance(name, str) else None))
    if not candidates:
        return None, None
    _, url, name = max(candidates, key=lambda candidate: candidate[0])
    return url, name


def _keywords(payload: dict) -> list[dict]:
    section = payload.get("keywords")
    entries = section.get("keywords") if isinstance(section, dict) else None
    if not isinstance(entries, list):
        return []

    keywords = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        keyword_id, name = entry.get("id"), entry.get("name")
        if type(keyword_id) is int and keyword_id > 0 and isinstance(name, str) and name.strip():
            keywords.setdefault(keyword_id, {"id": keyword_id, "name": name.strip()})
    return list(keywords.values())


def get_movie_media(movie: Movie) -> dict:
    """Return local links even when external enrichment is disabled or unavailable."""
    imdb_videos_url = f"{movie.imdb_url.rstrip('/')}/videogallery/" if movie.imdb_url else None
    local = {"movie_id": movie.movie_id, "imdb_videos_url": imdb_videos_url}
    token_setting = get_settings().tmdb_read_token
    token = token_setting.get_secret_value().strip() if token_setting else ""
    match = re.fullmatch(r"https://www\.themoviedb\.org/movie/(\d+)", movie.tmdb_url or "")
    if not token or not match:
        return local

    try:
        movie_data = _movie_details(int(match[1]), token, int(monotonic() // 3600))
    except (OSError, ValueError) as error:
        logger.warning("TMDB metadata unavailable for movie %s (%s)", movie.movie_id, type(error).__name__)
        return local

    trailer_url, trailer_name = _trailer(movie_data)
    overview, runtime = movie_data.get("overview"), movie_data.get("runtime")
    language = movie_data.get("original_language")
    return {
        **local,
        "source": "tmdb",
        "poster_url": _image_url(movie_data.get("poster_path"), "w500"),
        "backdrop_url": _image_url(movie_data.get("backdrop_path"), "w1280"),
        "overview": (overview.strip() or None) if isinstance(overview, str) else None,
        "runtime_minutes": runtime if type(runtime) is int and runtime > 0 else None,
        "original_language": language.lower() if isinstance(language, str) and re.fullmatch(r"[A-Za-z]{2,3}", language) else None,
        "keywords": _keywords(movie_data),
        "trailer_url": trailer_url,
        "trailer_name": trailer_name,
    }
