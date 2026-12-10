"""Hybrid recommender: trained model + similarity to what the user liked + global quality.

Weights by which terms are available for the user (each term scaled to [0, 1] over candidates):
  model and similarity  0.60 m + 0.25 s + 0.15 q
  model only            0.85 m + 0.15 q
  similarity only       0.75 s + 0.25 q
  neither (cold start)  q
"""

from dataclasses import dataclass

import numpy as np
import torch
from sqlalchemy.orm import Session

from movie_recommendation_system.catalog import get_catalog
from movie_recommendation_system.config import get_paths
from movie_recommendation_system.db.engine import utcnow
from movie_recommendation_system.db.tables import RecommendationLog, UserEmbedding
from movie_recommendation_system.recommend.foldin import fold_in, score_movies
from movie_recommendation_system.recommend.signals import UserSignals, epoch, user_signals
from movie_recommendation_system.registry import Artifacts, load_active_artifacts

WEIGHTS = {
    (True, True): (0.60, 0.25, 0.15),
    (True, False): (0.85, 0.0, 0.15),
    (False, True): (0.0, 0.75, 0.25),
    (False, False): (0.0, 0.0, 1.0),
}
SOURCES = ("model", "similarity", "popular")


@dataclass
class RecItem:
    movie_id: int
    score: float
    source: str


@dataclass
class Recommendations:
    user_id: int
    model_version: str
    items: list[RecItem]


def _minmax(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.zeros_like(values)
    lo, hi = values[mask].min(), values[mask].max()
    if hi - lo < 1e-9:
        return np.where(mask, 1.0, 0.0)
    return (values - lo) / (hi - lo)


def user_vector(session: Session, art: Artifacts, signals: UserSignals) -> torch.Tensor | None:
    """The user's embedding: trained, cached fold-in, fresh fold-in, or None (not enough signal)."""
    idx = art.user_index.get(signals.user_id)
    trained = art.model.user_embedding.weight[idx].detach() if idx is not None else None
    latest = signals.latest_db_signal
    if trained is not None and (latest is None or latest <= art.data_cutoff):
        return trained

    cached = session.get(UserEmbedding, (signals.user_id, art.version))
    if cached is not None and latest is not None and cached.signals_until == latest and cached.n_signals == signals.n_signals:
        return torch.from_numpy(np.frombuffer(cached.vector, dtype=np.float32).copy())

    vector = fold_in(art.model, art.movie_index, signals.ratings, trained if trained is not None else art.mean_user_embedding)
    if vector is None:
        return trained
    if cached is None:
        cached = UserEmbedding(user_id=signals.user_id, model_version=art.version)
        session.add(cached)
    cached.vector = vector.numpy().astype(np.float32).tobytes()
    cached.n_signals = signals.n_signals
    cached.signals_until = latest or epoch()
    cached.updated_at = utcnow()
    return vector


def similarity_to_liked(art: Artifacts, liked: list[int]) -> np.ndarray:
    n = len(art.movie_ids)
    total = np.zeros(n, dtype=np.float64)
    liked_idx = [art.movie_index[m] for m in liked if m in art.movie_index]
    for i in liked_idx:
        neighbours, scores = art.similarity.neighbors[i], art.similarity.scores[i]
        keep = neighbours >= 0
        np.add.at(total, neighbours[keep], scores[keep])
    return total / max(len(liked_idx), 1)


def recommend_for_user(
    session: Session, user_id: int, k: int = 10, log: bool = True, *, artifacts: Artifacts | None = None
) -> Recommendations:
    art = artifacts if artifacts is not None else load_active_artifacts()
    signals = user_signals(session, user_id, get_paths().ratings_csv)
    n = len(art.movie_ids)

    candidates = np.ones(n, dtype=bool)
    for movie_id in signals.seen:
        if movie_id in art.movie_index:
            candidates[art.movie_index[movie_id]] = False
    if not candidates.any() or k <= 0:
        return Recommendations(user_id, art.version, [])

    vector = user_vector(session, art, signals)
    model_term = np.zeros(n)
    if vector is not None:
        with torch.no_grad():
            predicted = score_movies(art.model, vector.view(1, -1), torch.arange(n)).numpy()
        model_term = _minmax(predicted, candidates)

    sim_term = similarity_to_liked(art, signals.liked)
    has_sim = bool((sim_term[candidates] > 0).any())
    if has_sim:
        sim_term = sim_term / sim_term[candidates].max()

    quality_term = _minmax(art.similarity.quality.astype(np.float64), candidates)

    w_m, w_s, w_q = WEIGHTS[(vector is not None, has_sim)]
    parts = np.stack([w_m * model_term, w_s * sim_term, w_q * quality_term])
    score = parts.sum(axis=0)
    score[~candidates] = -np.inf

    k = min(k, int(candidates.sum()))
    top = np.argpartition(-score, k - 1)[:k]
    top = top[np.argsort(-score[top])]
    items = [
        RecItem(int(art.movie_ids[i]), round(float(score[i]), 6), SOURCES[int(parts[:, i].argmax())])
        for i in top
    ]

    if log:
        session.add_all(
            RecommendationLog(
                user_id=user_id, movie_id=item.movie_id, rank=rank, score=item.score,
                source=item.source, model_version=art.version,
            )
            for rank, item in enumerate(items, start=1)
        )
    return Recommendations(user_id, art.version, items)


def similar_movies(movie_id: int, k: int = 10, *, artifacts: Artifacts | None = None) -> list[tuple[int, float]]:
    """Movies most similar to ``movie_id``: precomputed neighbours, or genre overlap for
    catalogue movies the model has never seen rated."""
    art = artifacts if artifacts is not None else load_active_artifacts()
    idx = art.movie_index.get(movie_id)
    if idx is not None:
        neighbours, scores = art.similarity.neighbors[idx], art.similarity.scores[idx]
        return [(int(art.movie_ids[j]), float(s)) for j, s in zip(neighbours, scores) if j >= 0][:k]

    movie = get_catalog().get(movie_id)
    if movie is None or not movie.genres:
        return []
    target = set(movie.genres)
    scored = []
    for j, other_id in enumerate(art.movie_ids):
        other = get_catalog().get(int(other_id))
        if other is None or not other.genres:
            continue
        union = len(target | set(other.genres))
        jaccard = len(target & set(other.genres)) / union
        if jaccard > 0:
            scored.append((jaccard, float(art.similarity.quality[j]), int(other_id)))
    scored.sort(reverse=True)
    return [(mid, round(jac, 6)) for jac, _, mid in scored[:k]]


def quality_of(movie_id: int) -> float | None:
    """Bayesian average rating (1–5) of a movie under the active model, if it has one."""
    art = load_active_artifacts()
    idx = art.movie_index.get(movie_id)
    return float(art.similarity.bayes_avg[idx]) if idx is not None else None


def recommend(user_id: int, top_k: int = 5) -> list[str]:
    """Titles of the ``top_k`` movies recommended for ``user_id`` (CLI convenience)."""
    from movie_recommendation_system.db.engine import session_scope

    catalog = get_catalog()
    with session_scope() as session:
        recs = recommend_for_user(session, user_id, top_k, log=False)
    return [catalog.get(item.movie_id).title if catalog.get(item.movie_id) else str(item.movie_id) for item in recs.items]
