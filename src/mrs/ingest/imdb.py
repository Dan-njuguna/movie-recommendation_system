"""Recent, well-voted movies from IMDb's non-commercial datasets (https://developer.imdb.com/non-commercial-datasets/).

IMDb has no public API; it publishes daily TSV dumps instead. ``title.ratings`` (a few MB) is
read first to keep titles with at least ``MRS_IMDB_MIN_VOTES`` votes, then ``title.basics``
(about 200 MB compressed) is streamed once, never stored, to pick out recent feature films.
The data is licensed for personal and non-commercial use only, so this source is opt-in
(``MRS_IMDB_SYNC=true``).
"""

import gzip
import io
from collections.abc import Iterator
from datetime import date

from mrs.ingest.calibration import calibrate_from_imdb
from mrs.ingest.genres import to_movielens
from mrs.ingest.http import open_stream
from mrs.ingest.store import MovieStore

NULL = "\\N"


def _rows(url: str, opener=open_stream) -> Iterator[list[str]]:
    with opener(url) as response, gzip.open(response, "rt", encoding="utf-8", newline="\n") as lines:
        header = next(lines, "").rstrip("\n").split("\t")
        yield header
        for line in lines:
            yield line.rstrip("\n").split("\t")


def _columns(rows: Iterator[list[str]], *names: str) -> Iterator[tuple[str, ...]]:
    header = next(rows)
    try:
        index = [header.index(n) for n in names]
    except ValueError as error:
        raise ValueError(f"IMDb dataset is missing a column: {error}") from error
    width = max(index) + 1
    for row in rows:
        if len(row) >= width:
            yield tuple(row[i] for i in index)


def popular_titles(base_url: str, min_votes: int, opener=open_stream) -> dict[str, tuple[float, int]]:
    """tconst -> (average rating, votes) for titles with at least ``min_votes`` votes."""
    out = {}
    for tconst, rating, votes in _columns(_rows(f"{base_url}/title.ratings.tsv.gz", opener),
                                          "tconst", "averageRating", "numVotes"):
        try:
            n = int(votes)
            if n >= min_votes:
                out[tconst] = (float(rating), n)
        except ValueError:
            continue
    return out


def sync_imdb(store: MovieStore, base_url: str, today: date, *, lookback_years: int, min_votes: int,
              opener=open_stream) -> None:
    ratings = popular_titles(base_url, min_votes, opener)
    store.counts.calibration_pairs = calibrate_from_imdb(store.session, ratings, store.movielens_by_imdb)
    first_year = today.year - lookback_years
    rows = _columns(_rows(f"{base_url}/title.basics.tsv.gz", opener),
                    "tconst", "titleType", "primaryTitle", "isAdult", "startYear", "runtimeMinutes", "genres")
    for tconst, kind, title, adult, year, runtime, genres in rows:
        if kind != "movie" or adult == "1" or tconst not in ratings or not year.isdigit():
            continue
        if not first_year <= int(year) <= today.year:
            continue
        store.counts.fetched += 1
        rating, votes = ratings[tconst]
        store.save({
            "imdb_id": tconst,
            "title": title.strip()[:300] or None,
            "year": int(year),
            "genres": to_movielens(genres.split(",")) if genres != NULL else [],
            "runtime_minutes": int(runtime) if runtime.isdigit() and int(runtime) > 0 else None,
            "imdb_rating": rating,
            "imdb_votes": votes,
        })


def gzip_tsv(rows: list[list[str]]) -> bytes:
    """Build a dataset file in IMDb's format (used by tests and local mirrors)."""
    buffer = io.BytesIO()
    with gzip.open(buffer, "wt", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write("\t".join(row) + "\n")
    return buffer.getvalue()
