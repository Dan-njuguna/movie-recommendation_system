"""Insert or update synced movies, matching on TMDB and IMDb ids across every source."""

from dataclasses import dataclass, field

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from mrs.catalog import Catalog
from mrs.config import get_paths
from mrs.db.engine import utcnow
from mrs.db.tables import CatalogMovie

# MovieLens ids stay well below this (ml-latest tops out under 300,000).
FIRST_CATALOG_MOVIE_ID = 1_000_001

# Columns a source may set. None never overwrites a stored value.
FIELDS = (
    "tmdb_id", "imdb_id", "title", "year", "release_date", "genres", "overview", "poster_path",
    "original_language", "runtime_minutes", "tmdb_vote_average", "tmdb_vote_count",
    "tmdb_popularity", "imdb_rating", "imdb_votes",
)


@dataclass
class Counts:
    fetched: int = 0
    added: int = 0
    updated: int = 0
    skipped: int = 0  # already in MovieLens
    failed: int = 0
    calibration_pairs: int = 0  # > 0 when this run fitted a new rating calibration
    added_ids: list[int] = field(default_factory=list)


class MovieStore:
    """The synced-movie table for one run, indexed by external id."""

    def __init__(self, session: Session, source: str):
        self.session = session
        self.source = source
        rows = session.scalars(select(CatalogMovie)).all()
        self.by_tmdb = {r.tmdb_id: r for r in rows if r.tmdb_id is not None}
        self.by_imdb = {r.imdb_id: r for r in rows if r.imdb_id}
        movielens = Catalog.load_csv(get_paths().movies_csv, get_paths().links_csv).values()
        self.movielens_tmdb = {int(m.tmdb_url.rsplit("/", 1)[-1]) for m in movielens if m.tmdb_url}
        self.movielens_by_imdb = {
            m.imdb_url.rstrip("/").rsplit("/", 1)[-1]: m.movie_id for m in movielens if m.imdb_url
        }
        self.movielens_imdb = set(self.movielens_by_imdb)
        top = session.scalar(select(func.max(CatalogMovie.movie_id)))
        self.next_id = max(top or 0, FIRST_CATALOG_MOVIE_ID - 1) + 1
        self.counts = Counts()

    def find(self, tmdb_id: int | None = None, imdb_id: str | None = None) -> CatalogMovie | None:
        return (self.by_tmdb.get(tmdb_id) if tmdb_id is not None else None) or (
            self.by_imdb.get(imdb_id) if imdb_id else None)

    def in_movielens(self, tmdb_id: int | None = None, imdb_id: str | None = None) -> bool:
        return (tmdb_id is not None and tmdb_id in self.movielens_tmdb) or bool(imdb_id and imdb_id in self.movielens_imdb)

    def save(self, values: dict) -> str:
        """Insert or update one movie. Returns added, updated, unchanged or skipped."""
        tmdb_id, imdb_id = values.get("tmdb_id"), values.get("imdb_id")
        row = self.find(tmdb_id, imdb_id)
        if row is None and self.in_movielens(tmdb_id, imdb_id):
            self.counts.skipped += 1
            return "skipped"
        if row is None:
            if not values.get("title"):
                return "skipped"
            now = utcnow()
            columns = {k: v for k, v in values.items() if k in FIELDS and v is not None}
            columns.setdefault("genres", [])
            row = CatalogMovie(
                movie_id=self.next_id, sources=[self.source], first_seen_at=now, updated_at=now, **columns
            )
            self.next_id += 1
            self.session.add(row)
            self._index(row)
            self.counts.added += 1
            self.counts.added_ids.append(row.movie_id)
            return "added"

        changed = False
        for key in FIELDS:
            value = values.get(key)
            if value is None or (key == "genres" and not value) or getattr(row, key) == value:
                continue
            # Another movie may already hold this external id; never steal it.
            if key == "tmdb_id" and value in self.by_tmdb and self.by_tmdb[value] is not row:
                continue
            if key == "imdb_id" and value in self.by_imdb and self.by_imdb[value] is not row:
                continue
            setattr(row, key, value)
            changed = True
        if self.source not in (row.sources or []):
            row.sources = [*(row.sources or []), self.source]
            changed = True
        if not changed:
            return "unchanged"
        row.updated_at = utcnow()
        self._index(row)
        self.counts.updated += 1
        return "updated"

    def _index(self, row: CatalogMovie) -> None:
        if row.tmdb_id is not None:
            self.by_tmdb[row.tmdb_id] = row
        if row.imdb_id:
            self.by_imdb[row.imdb_id] = row
