"""``movie-recommender sync-movies``: add new movies from TMDB and IMDb to the catalogue.

Synced movies are recommendable straight away through genre similarity and their external
ratings (see ``recommend.engine``). Once people rate them, the next retrain learns them like
any MovieLens movie.
"""

import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, timedelta

from filelock import FileLock, Timeout
from sqlalchemy import select

from mrs.catalog import refresh_catalog
from mrs.config import get_paths, get_settings
from mrs.db.engine import session_scope, utcnow
from mrs.db.tables import CatalogSync
from mrs.ingest.imdb import sync_imdb
from mrs.ingest.store import Counts, MovieStore
from mrs.ingest.tmdb import sync_tmdb
from mrs.log import get_logger

logger = get_logger(__name__, "catalog.log")

SOURCES = ("tmdb", "imdb")
MAX_CATCH_UP_DAYS = 3 * 365


class SyncLocked(RuntimeError):
    pass


@dataclass
class SourceResult:
    source: str
    status: str  # ok | failed | disabled
    counts: Counts | None = None
    message: str = ""


@contextmanager
def sync_lock():
    path = get_paths().catalog_sync_lock
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(path)
    try:
        lock.acquire(timeout=0)
    except Timeout as exc:
        raise SyncLocked("Another catalogue sync is running.") from exc
    try:
        yield
    finally:
        lock.release()


def tmdb_window_start(session, today: date, lookback_days: int) -> date:
    """The look-back window, stretched back to the last successful run if that is older,
    so a long outage does not leave a gap."""
    start = today - timedelta(days=lookback_days)
    last_ok = session.scalar(
        select(CatalogSync.started_at)
        .where(CatalogSync.source == "tmdb", CatalogSync.status == "ok")
        .order_by(CatalogSync.started_at.desc())
        .limit(1)
    )
    if last_ok is not None and last_ok.date() - timedelta(days=7) < start:
        start = max(last_ok.date() - timedelta(days=7), today - timedelta(days=MAX_CATCH_UP_DAYS))
    return start


def _run_source(source: str, today: date, **overrides) -> SourceResult:
    settings = get_settings()
    if source == "tmdb" and not settings.tmdb_token:
        return SourceResult(source, "disabled", message="tmdb: disabled (set MRS_TMDB_READ_TOKEN)")
    if source == "imdb" and not (settings.imdb_sync or overrides.get("force_imdb")):
        return SourceResult(source, "disabled", message="imdb: disabled (set MRS_IMDB_SYNC=true)")

    with session_scope() as session:
        window = tmdb_window_start(session, today, overrides.get("days") or settings.tmdb_lookback_days) \
            if source == "tmdb" else date(today.year - settings.imdb_lookback_years, 1, 1)
        run = CatalogSync(source=source, status="running", started_at=utcnow(), window_start=window)
        session.add(run)
        session.flush()
        run_id = run.id

    try:
        with session_scope() as session:
            store = MovieStore(session, source)
            if source == "tmdb":
                sync_tmdb(store, settings.tmdb_token, window, today,
                          max_pages=overrides.get("max_pages") or settings.tmdb_max_pages,
                          min_votes=settings.tmdb_min_votes)
            else:
                sync_imdb(store, settings.imdb_datasets_url.rstrip("/"), today,
                          lookback_years=settings.imdb_lookback_years, min_votes=settings.imdb_min_votes)
            counts = store.counts
            if counts.fetched and counts.failed == counts.fetched:
                raise RuntimeError(f"all {counts.failed} {source} lookups failed")
    except Exception as error:
        logger.exception("%s sync failed", source)
        with session_scope() as session:
            run = session.get(CatalogSync, run_id)
            run.status, run.finished_at, run.error = "failed", utcnow(), f"{type(error).__name__}: {error}"[:500]
        return SourceResult(source, "failed", message=f"{source}: failed ({error})")

    with session_scope() as session:
        run = session.get(CatalogSync, run_id)
        run.status, run.finished_at = "ok", utcnow()
        run.fetched, run.added, run.updated = counts.fetched, counts.added, counts.updated
    message = (f"{source}: {counts.fetched} fetched, {counts.added} added, {counts.updated} updated, "
               f"{counts.skipped} already in MovieLens" + (f", {counts.failed} failed" if counts.failed else "")
               + (f"; rating calibration refitted on {counts.calibration_pairs} movies" if counts.calibration_pairs else ""))
    logger.info(message)
    return SourceResult(source, "ok", counts, message)


def sync_movies(sources: tuple[str, ...] = SOURCES, today: date | None = None, **overrides) -> list[SourceResult]:
    """Run each enabled source once. A failing source does not stop the others."""
    today = today or utcnow().date()
    with sync_lock():
        results = [_run_source(source, today, **overrides) for source in sources]
    if any(r.counts and (r.counts.added or r.counts.updated or r.counts.calibration_pairs) for r in results):
        refresh_catalog()
    return results


def sync_forever(interval_seconds: float, **kwargs) -> None:
    while True:
        try:
            for result in sync_movies(**kwargs):
                logger.info(result.message)
        except SyncLocked as e:
            logger.warning(str(e))
        except Exception:
            logger.exception("Catalogue sync failed")
        time.sleep(interval_seconds)
