"""``movie-recommender init``: migrate the database and make sure a model version is active.

Idempotent; runs at container start and from ``setup.sh``.
"""

import shutil

from movie_recommendation_system import registry
from movie_recommendation_system.catalog import get_catalog
from movie_recommendation_system.config import get_paths
from movie_recommendation_system.db import migrate
from movie_recommendation_system.db.engine import session_scope
from movie_recommendation_system.db.tables import ModelVersion
from movie_recommendation_system.log import get_logger
from movie_recommendation_system.model.matrix_factorization import ARCHITECTURE_FILE, WEIGHTS_FILE
from movie_recommendation_system.pipelines.training import TrainParams, retrain
from movie_recommendation_system.recommend.signals import csv_ratings, epoch
from movie_recommendation_system.recommend.similarity import SIMILARITY_FILE, build_similarity

logger = get_logger(__name__)

# Where version 0.2.0 kept the single model, relative to models/.
_LEGACY_FILES = {
    "movie_model.pth": WEIGHTS_FILE,
    "architecture/movie_model_architecture.json": ARCHITECTURE_FILE,
    "mappings/user_mapping.json": registry.USER_MAPPING_FILE,
    "mappings/movie_mapping.json": registry.MOVIE_MAPPING_FILE,
}


def _adopt_legacy_layout() -> None:
    """Move a 0.2.0-style flat model into ``versions/baseline`` (e.g. an old Docker volume)."""
    models = get_paths().models_dir
    baseline = registry.version_dir(registry.BASELINE)
    if baseline.exists() or not all((models / old).exists() for old in _LEGACY_FILES):
        return
    baseline.mkdir(parents=True)
    for old, new in _LEGACY_FILES.items():
        shutil.move(models / old, baseline / new)
    for leftover in ("architecture", "mappings"):
        shutil.rmtree(models / leftover, ignore_errors=True)
    logger.info("Moved the legacy model files into %s", baseline)


def _register_baseline() -> bool:
    directory = registry.version_dir(registry.BASELINE)
    if not (directory / WEIGHTS_FILE).exists():
        return False
    user_index, movie_index = registry.load_mappings(directory)
    if not (directory / SIMILARITY_FILE).exists():
        logger.info("Building similarity index for the baseline model")
        catalog = get_catalog()
        genres = [()] * len(movie_index)
        for movie_id, idx in movie_index.items():
            movie = catalog.get(movie_id)
            genres[idx] = movie.genres if movie else ()
        table = csv_ratings(get_paths().ratings_csv)
        table = table[table["userId"].isin(user_index.keys()) & table["movieId"].isin(movie_index.keys())]
        build_similarity(table, user_index, movie_index, genres).save(directory)
    with session_scope() as session:
        session.add(ModelVersion(
            version=registry.BASELINE,
            status="retired",
            # Trained on the CSV only, so every stored signal counts as new.
            data_cutoff=epoch(),
            n_users=len(user_index),
            n_movies=len(movie_index),
        ))
        session.flush()
        registry.activate(session, registry.BASELINE)
    return True


def init(params: TrainParams | None = None) -> str:
    migrate.upgrade()
    _adopt_legacy_layout()
    with session_scope() as session:
        active = registry.get_active(session)
        if active is not None:
            return f"Database migrated; model version {active.version} is active."
        if session.query(ModelVersion).count():
            return "Database migrated; no model version is active. Use `movie-recommender activate <version>`."
    if _register_baseline():
        return "Database migrated; registered and activated the baseline model."
    result = retrain(force=True, params=params)
    return f"Database migrated; trained an initial model. {result.message}"
