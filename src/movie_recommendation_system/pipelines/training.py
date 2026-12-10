"""
Training pipeline: build the training table from MovieLens + collected feedback, train a
candidate version, gate it against the active model and promote it.

AUTHOR: DAN NJUGUNA
DATE: 2025-04-03
"""

import hashlib
import io
import json
import shutil
import time
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from filelock import FileLock, Timeout
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

from movie_recommendation_system import registry
from movie_recommendation_system.catalog import get_catalog
from movie_recommendation_system.config import get_paths, get_settings
from movie_recommendation_system.data.features import MovieLensDataset
from movie_recommendation_system.db.engine import session_scope, utcnow
from movie_recommendation_system.db.tables import ModelVersion
from movie_recommendation_system.log import get_logger
from movie_recommendation_system.model.matrix_factorization import MatrixFactorization
from movie_recommendation_system.recommend.signals import build_training_table, count_new_signals
from movie_recommendation_system.recommend.similarity import build_similarity

logger = get_logger(__name__, "training.log")


class Trainer:
    """This class implements the training of the model.
    -----
    Args:
        model (nn.Module): The model to be trained.
        train_loader (DataLoader): DataLoader for the training data.
        test_loader (DataLoader): DataLoader for the test data.
        criterion (nn.Module): Loss function to be used.
        optimizer (torch.optim.Optimizer): Optimizer to be used.
    """
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        test_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
    ):
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.criterion = criterion
        self.optimizer = optimizer

    def train(self, num_epochs: int = 10) -> nn.Module:
        """This function trains the model.
        -----
        Args:
            num_epochs (int): Number of epochs to train the model for.
        -------
        Returns:
            nn.Module - The trained model.
        """
        for epoch in range(num_epochs):
            self.model.train()
            running_loss = 0.0
            pbar = tqdm(
                self.train_loader, desc=f'Epoch {epoch+1}/{num_epochs}',
                colour="green", mininterval=0.3, miniters=0.3
            )
            for user, movie, rating in pbar:
                self.optimizer.zero_grad()
                outputs = self.model(user, movie)
                loss = self.criterion(outputs, rating.view(-1, 1))
                loss.backward()
                self.optimizer.step()
                running_loss += loss.item()
                pbar.set_postfix({'loss': running_loss / (pbar.n + 1)})

            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {running_loss/len(self.train_loader)}")
        self.model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for user, movie, rating in self.test_loader:
                outputs = self.model(user, movie)
                loss = self.criterion(outputs, rating.view(-1, 1))
                test_loss += loss.item()
        mse = test_loss/len(self.test_loader)
        logger.info(f"Test Loss (MSE): {mse}")
        logger.info(f"Root Mean Square Error (RMSE): {mse ** 0.5}")

        return self.model


GATE_TOLERANCE = 1.02
TEST_SIZE = 0.2
SEED = 42
# Preserve the split labels used by existing model artifacts.
HASH_SPLIT = "hash-v1"
LEGACY_SPLIT = "legacy-sklearn-42"
HOLDOUT_FILE = "holdout.npy"
# The 0.2.0 split used row positions in the original MovieLens CSV.
BASELINE_RATINGS_SHA256 = "aa289ca83157595d0df6aea1be6a4ded676ddc4385472e8313a8ed9805352646"
PAIR_COLUMNS = ["userId", "movieId"]


@dataclass
class TrainParams:
    epochs: int = 10
    batch_size: int = 32
    embedding_size: int = 50


@dataclass
class RetrainResult:
    status: str  # "skipped", "active" or "rejected"
    version: str | None = None
    message: str = ""


def holdout_mask(table: pd.DataFrame) -> np.ndarray:
    """Deterministic ~20% holdout: the same (user, movie) pair always lands on the same side."""
    hashes = pd.util.hash_pandas_object(table[PAIR_COLUMNS], index=False).to_numpy()
    return (hashes % 1000) < int(TEST_SIZE * 1000)


def _legacy_holdout_pairs() -> set[tuple[int, int]] | None:
    source = get_paths().ratings_csv.read_bytes()
    if hashlib.sha256(source).hexdigest() != BASELINE_RATINGS_SHA256:
        return None
    pairs = pd.read_csv(io.BytesIO(source), usecols=PAIR_COLUMNS)[PAIR_COLUMNS].to_numpy(dtype=np.int64)
    train_idx, test_idx = train_test_split(np.arange(len(pairs)), test_size=TEST_SIZE, random_state=SEED)
    return set(map(tuple, pairs[test_idx])) - set(map(tuple, pairs[train_idx]))


def _active_holdout_mask(version: str, holdout: pd.DataFrame) -> np.ndarray | None:
    """Find candidate pairs that were held out by the active version."""
    directory = registry.version_dir(version)
    metrics = directory / registry.METRICS_FILE
    if metrics.is_file():
        metadata = json.loads(metrics.read_text())
    else:
        metadata = {"split": LEGACY_SPLIT} if version == registry.BASELINE else {}

    if metadata.get("holdout_file") == HOLDOUT_FILE:
        try:
            saved = np.load(directory / HOLDOUT_FILE, allow_pickle=False)
        except (OSError, ValueError):
            return None
        if saved.ndim != 2 or saved.shape[1] != len(PAIR_COLUMNS) or saved.dtype != np.int64:
            return None
        pairs = set(map(tuple, saved))
    elif metadata.get("split") == HASH_SPLIT:
        # Compatibility for hash-v1 artifacts published before the manifest existed.
        return holdout_mask(holdout)
    elif metadata.get("split") == LEGACY_SPLIT:
        pairs = _legacy_holdout_pairs()
        if pairs is None:
            return None
    else:
        return None
    return np.fromiter((pair in pairs for pair in holdout[PAIR_COLUMNS].itertuples(index=False, name=None)), dtype=bool)


def index_ids(table: pd.DataFrame) -> tuple[dict[int, int], dict[int, int]]:
    """Map raw user and movie IDs to contiguous embedding indices (order of first appearance)."""
    users = {int(u): i for i, u in enumerate(table["userId"].unique())}
    movies = {int(m): i for i, m in enumerate(table["movieId"].unique())}
    return users, movies


def rmse(model: nn.Module, users: np.ndarray, movies: np.ndarray, ratings: np.ndarray) -> float:
    if len(ratings) == 0:
        return float("nan")
    model.eval()
    with torch.no_grad():
        preds = []
        for start in range(0, len(users), 65536):
            u = torch.tensor(users[start:start + 65536], dtype=torch.long)
            m = torch.tensor(movies[start:start + 65536], dtype=torch.long)
            preds.append(model(u, m).view(-1))
        pred = torch.cat(preds).numpy()
    return float(np.sqrt(np.mean((pred - ratings) ** 2)))


def train_model(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    num_users: int,
    num_movies: int,
    params: TrainParams,
) -> nn.Module:
    """Train a fresh model on indexed (userId, movieId, rating) frames."""
    logger.info(
        "Training model: %d users, %d movies, embedding size %d, %d epochs",
        num_users, num_movies, params.embedding_size, params.epochs,
    )
    model = MatrixFactorization(num_users=num_users, num_movies=num_movies, embedding_size=params.embedding_size)
    train_loader = DataLoader(MovieLensDataset(train_data), batch_size=params.batch_size, shuffle=True)
    test_loader = DataLoader(MovieLensDataset(test_data), batch_size=params.batch_size, shuffle=False)
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    trained = Trainer(model, train_loader, test_loader, criterion, optimizer).train(params.epochs)
    logger.info("Training completed")
    return trained


def build_version(directory, table: pd.DataFrame, params: TrainParams) -> tuple[nn.Module, dict, pd.DataFrame]:
    """Train a model on ``table`` and write every artifact of a version into ``directory``.

    Returns the model, its metrics and the raw-ID holdout used for the promotion gate.
    """
    torch.manual_seed(SEED)
    user_index, movie_index = index_ids(table)
    indexed = table.assign(
        userId=table["userId"].map(user_index), movieId=table["movieId"].map(movie_index)
    )
    test = holdout_mask(table)
    train_data, test_data = indexed[~test], indexed[test]

    model = train_model(train_data, test_data, len(user_index), len(movie_index), params)
    holdout_rmse = rmse(
        model, test_data["userId"].to_numpy(), test_data["movieId"].to_numpy(), test_data["rating"].to_numpy()
    )

    catalog = get_catalog()
    genres = [None] * len(movie_index)
    for movie_id, idx in movie_index.items():
        movie = catalog.get(movie_id)
        genres[idx] = movie.genres if movie else ()
    similarity = build_similarity(table, user_index, movie_index, genres)

    directory.mkdir(parents=True, exist_ok=True)
    model.save(directory)
    registry.save_mappings(directory, user_index, movie_index)
    similarity.save(directory)
    holdout = table[test]
    np.save(directory / HOLDOUT_FILE, holdout[PAIR_COLUMNS].to_numpy(dtype=np.int64), allow_pickle=False)
    metrics = {
        "rmse": holdout_rmse,
        "n_ratings": len(table),
        "n_users": len(user_index),
        "n_movies": len(movie_index),
        "params": params.__dict__,
        "split": HASH_SPLIT,
        "holdout_file": HOLDOUT_FILE,
    }
    (directory / registry.METRICS_FILE).write_text(json.dumps(metrics, indent=2))
    return model, metrics, holdout


def gate(candidate: nn.Module, candidate_dir, holdout: pd.DataFrame, active: "registry.Artifacts | None"):
    """Score candidate and active model on holdout rows that neither trained on and that the
    active model can score.

    Returns (promote, candidate_rmse, active_rmse, rows).
    """
    if active is None:
        return True, None, None, 0
    unseen = _active_holdout_mask(active.version, holdout)
    if unseen is None:
        logger.warning("Cannot verify holdout for %s; rejecting automatic promotion", active.version)
        return False, None, None, 0
    mask = (
        unseen
        & holdout["userId"].isin(active.user_index.keys()).to_numpy()
        & holdout["movieId"].isin(active.movie_index.keys()).to_numpy()
    )
    rows = holdout[mask]
    if rows.empty:
        return True, None, None, 0
    cand_users, cand_movies = registry.load_mappings(candidate_dir)
    ratings = rows["rating"].to_numpy()
    cand = rmse(candidate, rows["userId"].map(cand_users).to_numpy(), rows["movieId"].map(cand_movies).to_numpy(), ratings)
    act = rmse(
        active.model,
        rows["userId"].map(active.user_index).to_numpy(),
        rows["movieId"].map(active.movie_index).to_numpy(),
        ratings,
    )
    return cand <= act * GATE_TOLERANCE, cand, act, len(rows)


class RetrainLocked(RuntimeError):
    pass


@contextmanager
def retrain_lock():
    """Hold an OS file lock across training and publishing, including across containers."""
    path = get_paths().retrain_lock
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(path)
    try:
        lock.acquire(timeout=0)
    except Timeout as exc:
        raise RetrainLocked("Another retrain is running.") from exc
    try:
        yield
    finally:
        lock.release()


def _clean_tmp_dirs() -> None:
    versions = get_paths().versions_dir
    if versions.is_dir():
        for tmp in versions.glob(".tmp-*"):
            shutil.rmtree(tmp, ignore_errors=True)


def retrain(force: bool = False, min_new_signals: int | None = None, params: TrainParams | None = None) -> RetrainResult:
    """Retrain from MovieLens + collected feedback and promote the result if it passes the gate."""
    params = params or TrainParams()
    min_new_signals = get_settings().min_new_signals if min_new_signals is None else min_new_signals
    paths = get_paths()

    with retrain_lock():
        _clean_tmp_dirs()
        cutoff = utcnow()
        with session_scope() as session:
            active_row = registry.get_active(session)
            if active_row is not None and not force:
                new = count_new_signals(session, active_row.data_cutoff)
                if new < min_new_signals:
                    msg = f"{new} new signals since {active_row.version} (< {min_new_signals}); nothing to do."
                    logger.info(msg)
                    return RetrainResult("skipped", message=msg)
            table = build_training_table(session, paths.ratings_csv)
            active_version = (active_row.version, active_row.data_cutoff) if active_row else None

        active = registry.Artifacts.load(*active_version) if active_version else None
        version = registry.new_version_name()
        tmp_dir = paths.versions_dir / f".tmp-{version}"
        model, metrics, holdout = build_version(tmp_dir, table, params)
        promote, cand_rmse, act_rmse, rows = gate(model, tmp_dir, holdout, active)
        final_dir = registry.version_dir(version)
        tmp_dir.rename(final_dir)

        with session_scope() as session:
            session.add(ModelVersion(
                version=version,
                status="rejected",
                data_cutoff=cutoff,
                n_ratings=metrics["n_ratings"],
                n_users=metrics["n_users"],
                n_movies=metrics["n_movies"],
                rmse=metrics["rmse"],
                gate_candidate_rmse=cand_rmse,
                gate_active_rmse=act_rmse,
                gate_rows=rows,
                params=metrics["params"],
            ))
            session.flush()
            if promote:
                registry.activate(session, version)
            registry.prune(session)

        status = "active" if promote else "rejected"
        detail = (
            f"gate: candidate RMSE {cand_rmse:.4f} vs active {act_rmse:.4f} on {rows} rows"
            if cand_rmse is not None else "no comparable active model"
        )
        msg = f"Version {version} {status} (holdout RMSE {metrics['rmse']:.4f}; {detail})."
        logger.info(msg)
        return RetrainResult(status, version, msg)


def retrain_forever(interval_seconds: float, **kwargs) -> None:
    """Run :func:`retrain` every ``interval_seconds``; failures are logged and retried next round."""
    while True:
        try:
            retrain(**kwargs)
        except RetrainLocked as e:
            logger.warning(str(e))
        except Exception:
            logger.exception("Retrain failed")
        time.sleep(interval_seconds)
