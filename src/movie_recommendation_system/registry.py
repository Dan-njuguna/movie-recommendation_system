"""Model versions: on-disk layout, the active-version pointer (in the database) and the
in-process cache of the active model's artifacts.

Layout: ``models/versions/<version>/{weights.pth, architecture.json, user_mapping.json,
movie_mapping.json, similarity.npz, metrics.json}``.
"""

import json
import shutil
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from movie_recommendation_system.config import get_paths, get_settings
from movie_recommendation_system.db.engine import session_scope, utcnow
from movie_recommendation_system.db.tables import ModelVersion
from movie_recommendation_system.log import get_logger
from movie_recommendation_system.model.matrix_factorization import MatrixFactorization
from movie_recommendation_system.recommend.similarity import SimilarityIndex

logger = get_logger(__name__, "training.log")

USER_MAPPING_FILE = "user_mapping.json"
MOVIE_MAPPING_FILE = "movie_mapping.json"
METRICS_FILE = "metrics.json"
BASELINE = "baseline"


class NoActiveModel(RuntimeError):
    """No model version is active yet (run ``movie-recommender init``)."""


def new_version_name() -> str:
    return utcnow().strftime("%Y%m%dT%H%M%S%fZ")


def version_dir(version: str) -> Path:
    return get_paths().versions_dir / version


def save_mappings(directory: Path, user_index: dict[int, int], movie_index: dict[int, int]) -> None:
    (directory / USER_MAPPING_FILE).write_text(json.dumps({str(k): v for k, v in user_index.items()}))
    (directory / MOVIE_MAPPING_FILE).write_text(json.dumps({str(k): v for k, v in movie_index.items()}))


def load_mappings(directory: Path) -> tuple[dict[int, int], dict[int, int]]:
    users = json.loads((directory / USER_MAPPING_FILE).read_text())
    movies = json.loads((directory / MOVIE_MAPPING_FILE).read_text())
    return {int(k): int(v) for k, v in users.items()}, {int(k): int(v) for k, v in movies.items()}


def get_active(session: Session) -> ModelVersion | None:
    return session.scalar(select(ModelVersion).where(ModelVersion.status == "active"))


def activate(session: Session, version: str) -> None:
    """Make ``version`` the active model (the previous active one becomes ``retired``)."""
    row = session.get(ModelVersion, version)
    if row is None:
        raise ValueError(f"Unknown model version {version!r}")
    if not version_dir(version).is_dir():
        raise ValueError(f"Files for model version {version!r} are missing")
    session.execute(
        update(ModelVersion)
        .where(ModelVersion.status == "active", ModelVersion.version != version)
        .values(status="retired")
    )
    row.status = "active"
    logger.info("Model version %s is now active", version)


def prune(session: Session, keep: int | None = None) -> list[str]:
    """Delete files of all but the newest ``keep`` versions (the active one is always kept)."""
    keep = get_settings().keep_versions if keep is None else keep
    rows = session.scalars(
        select(ModelVersion).where(ModelVersion.status != "pruned").order_by(ModelVersion.created_at.desc())
    ).all()
    removed = []
    for row in rows[keep:]:
        if row.status == "active":
            continue
        shutil.rmtree(version_dir(row.version), ignore_errors=True)
        row.status = "pruned"
        removed.append(row.version)
    if removed:
        logger.info("Pruned model versions: %s", ", ".join(removed))
    return removed


@dataclass(frozen=True)
class Artifacts:
    """Everything needed to score with one model version, loaded into memory."""

    version: str
    data_cutoff: datetime
    model: MatrixFactorization
    user_index: dict[int, int]
    movie_index: dict[int, int]
    movie_ids: np.ndarray  # model movie index -> MovieLens movie id
    similarity: SimilarityIndex
    mean_user_embedding: torch.Tensor

    @classmethod
    def load(cls, version: str, data_cutoff: datetime) -> "Artifacts":
        directory = version_dir(version)
        model = MatrixFactorization.load(directory)
        user_index, movie_index = load_mappings(directory)
        if (sorted(user_index.values()) != list(range(model.num_users))
                or sorted(movie_index.values()) != list(range(model.num_movies))):
            raise ValueError(f"Model {version} has incompatible user or movie mappings")
        movie_ids = np.empty(len(movie_index), dtype=np.int64)
        for movie_id, idx in movie_index.items():
            movie_ids[idx] = movie_id
        similarity = SimilarityIndex.load(directory)
        if (
            similarity.neighbors.ndim != 2
            or similarity.neighbors.shape[0] != model.num_movies
            or similarity.neighbors.shape != similarity.scores.shape
            or not np.issubdtype(similarity.neighbors.dtype, np.integer)
            or np.any((similarity.neighbors < -1) | (similarity.neighbors >= model.num_movies))
            or any(a.shape != (model.num_movies,) for a in (similarity.quality, similarity.counts, similarity.bayes_avg))
        ):
            raise ValueError(f"Model {version} has an incompatible similarity index")
        with torch.no_grad():
            mean_user = model.user_embedding.weight.mean(dim=0).clone()
        return cls(
            version=version,
            data_cutoff=data_cutoff,
            model=model,
            user_index=user_index,
            movie_index=movie_index,
            movie_ids=movie_ids,
            similarity=similarity,
            mean_user_embedding=mean_user,
        )


def active_model_key() -> tuple[str, datetime] | None:
    with session_scope() as session:
        active = get_active(session)
        return (active.version, active.data_cutoff) if active else None


def load_active_artifacts() -> Artifacts:
    """Load once for standalone callers such as the prediction CLI."""
    key = active_model_key()
    if key is None:
        raise NoActiveModel("No active model version. Run `movie-recommender init`.")
    return Artifacts.load(*key)


class ModelStore:
    """One warmed model snapshot and one reload thread per API worker."""

    def __init__(self, interval: float):
        self._interval = max(interval, 0.05)
        self._lock = threading.Lock()
        self._artifacts: Artifacts | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, name="model-reloader")

    def current(self) -> Artifacts | None:
        with self._lock:
            return self._artifacts

    def get(self) -> Artifacts:
        artifacts = self.current()
        if artifacts is None:
            raise NoActiveModel("No model is loaded. Check the active version and run `movie-recommender init` if needed.")
        return artifacts

    def start(self) -> None:
        self._refresh()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    def _poll(self) -> None:
        while not self._stop.wait(self._interval):
            self._refresh()

    def _refresh(self) -> None:
        try:
            key = active_model_key()
            current = self.current()
            if key is None or (current is not None and key == (current.version, current.data_cutoff)):
                return
            candidate = Artifacts.load(*key)
            if active_model_key() != key or self._stop.is_set():
                return
            with self._lock:
                self._artifacts = candidate
            logger.info("Loaded model version %s", candidate.version)
        except Exception:
            logger.exception("Model refresh failed")
