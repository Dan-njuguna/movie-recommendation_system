"""Hybrid recommender: trained model + similarity to what the user liked + global quality.

Weights by which terms are available for the user (each term scaled to [0, 1] over candidates):
  model and similarity  0.60 m + 0.25 s + 0.15 q
  model only            0.85 m + 0.15 q
  similarity only       0.75 s + 0.25 q
  neither (cold start)  q

Movies synced from TMDB/IMDb after the model was trained have no embedding and no ratings
yet, so they cannot compete on those terms. A share of every list (``MRS_NEW_RELEASE_SHARE``,
default 20%) is reserved for them instead, ranked by genre affinity to what the user liked
(or their favourite genres), their shrunk external rating, how many people voted (log scale,
relative to the pool) and how recently they came out:
  with affinity     0.4 a + 0.3 q_ext + 0.2 votes + 0.1 recency
  without           0.45 q_ext + 0.35 votes + 0.2 recency
They are spread through the list with ``source = "new"``. Once people rate them, the next
retrain gives them embeddings and they compete like any other movie.
"""

import math
from dataclasses import dataclass
from datetime import date

import numpy as np
import torch
from sqlalchemy.orm import Session

from mrs.catalog import Catalog, get_catalog, recency
from mrs.config import get_paths, get_settings
from mrs.db.engine import utcnow
from mrs.db.tables import RecommendationLog, User, UserEmbedding
from mrs.recommend.foldin import fold_in, score_movies
from mrs.recommend.signals import UserSignals, epoch, user_signals
from mrs.registry import Artifacts, load_active_artifacts

WEIGHTS = {
    (True, True): (0.60, 0.25, 0.15),
    (True, False): (0.85, 0.0, 0.15),
    (False, True): (0.0, 0.75, 0.25),
    (False, False): (0.0, 0.0, 1.0),
}
SOURCES = ("model", "similarity", "popular")
FRESH_WEIGHTS = {True: (0.4, 0.3, 0.2, 0.1), False: (0.0, 0.45, 0.35, 0.2)}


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


def _genre_matrix(genre_lists: list[tuple[str, ...]], vocab: dict[str, int]) -> np.ndarray:
    matrix = np.zeros((len(genre_lists), max(len(vocab), 1)), dtype=np.float32)
    for row, genres in enumerate(genre_lists):
        for genre in genres:
            if genre in vocab:
                matrix[row, vocab[genre]] = 1.0
    return matrix


def _mean_jaccard(pool: np.ndarray, profile: np.ndarray) -> np.ndarray:
    """Mean genre Jaccard of each pool row against each profile row."""
    inter = pool @ profile.T
    union = pool.sum(axis=1, keepdims=True) + profile.sum(axis=1)[None, :] - inter
    jaccard = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    return jaccard.mean(axis=1)


def fresh_picks(
    session: Session, art: Artifacts, signals: UserSignals, catalog: Catalog, k: int, today: date
) -> list[RecItem]:
    """The best ``k`` released, unseen movies that the model has not trained on yet."""
    pool = [
        m for m in catalog.external
        if m.movie_id not in art.movie_index and m.movie_id not in signals.seen and m.released_by(today)
    ]
    if not pool or k <= 0:
        return []
    vocab = {g: i for i, g in enumerate(catalog.genres)}
    pool_genres = _genre_matrix([m.genres for m in pool], vocab)

    liked = [g for m in signals.liked if (movie := catalog.get(m)) and (g := movie.genres)]
    user = session.get(User, signals.user_id)
    favourite = tuple(user.favorite_genres or ()) if user is not None else ()
    affinity = np.zeros(len(pool))
    if liked:
        affinity = _mean_jaccard(pool_genres, _genre_matrix(liked, vocab))
    elif favourite:
        affinity = _mean_jaccard(pool_genres, _genre_matrix([favourite], vocab))
    has_affinity = bool(affinity.max() > 0)
    if has_affinity:
        affinity = affinity / affinity.max()

    quality = np.array([m.external_quality() for m in pool])
    votes = np.log1p([m.external_votes for m in pool])
    votes = votes / votes.max() if votes.max() > 0 else votes
    fresh = np.array([recency(m, today) for m in pool])
    w_a, w_q, w_v, w_r = FRESH_WEIGHTS[has_affinity]
    score = w_a * affinity + w_q * quality + w_v * votes + w_r * fresh
    top = np.argsort(-score, kind="stable")[:k]
    return [RecItem(pool[i].movie_id, round(float(score[i]), 6), "new") for i in top]


def _interleave(main: list[RecItem], fresh: list[RecItem], k: int, n_slots: int) -> list[RecItem]:
    """Reserve ``n_slots`` evenly spread places for ``fresh``; when either list runs out,
    the other fills the remaining places."""
    slots = {(i + 1) * k // (n_slots + 1) for i in range(n_slots)}
    main_iter, fresh_iter, out = iter(main), iter(fresh), []
    for position in range(k):
        first, second = (fresh_iter, main_iter) if position in slots else (main_iter, fresh_iter)
        item = next(first, None) or next(second, None)
        if item is None:
            break
        out.append(item)
    return out


def _ranked_model_items(session: Session, art: Artifacts, signals: UserSignals, k: int) -> list[RecItem]:
    n = len(art.movie_ids)
    candidates = np.ones(n, dtype=bool)
    for movie_id in signals.seen:
        if movie_id in art.movie_index:
            candidates[art.movie_index[movie_id]] = False
    if not candidates.any() or k <= 0:
        return []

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
    return [
        RecItem(int(art.movie_ids[i]), round(float(score[i]), 6), SOURCES[int(parts[:, i].argmax())])
        for i in top
    ]


def recommend_for_user(
    session: Session, user_id: int, k: int = 10, log: bool = True, *, artifacts: Artifacts | None = None,
    today: date | None = None,
) -> Recommendations:
    art = artifacts if artifacts is not None else load_active_artifacts()
    if k <= 0:
        return Recommendations(user_id, art.version, [])
    signals = user_signals(session, user_id, get_paths().ratings_csv)
    catalog = get_catalog()

    share = min(max(get_settings().new_release_share, 0.0), 1.0)
    # Ask for a full list of each so either can fill in when the other runs short.
    fresh = fresh_picks(session, art, signals, catalog, k, today or utcnow().date()) if share else []
    main = _ranked_model_items(session, art, signals, k)
    items = _interleave(main, fresh, k, min(len(fresh), math.ceil(k * share)))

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
    catalogue movies the model has never seen rated (MovieLens leftovers and synced movies)."""
    art = artifacts if artifacts is not None else load_active_artifacts()
    idx = art.movie_index.get(movie_id)
    if idx is not None:
        neighbours, scores = art.similarity.neighbors[idx], art.similarity.scores[idx]
        return [(int(art.movie_ids[j]), float(s)) for j, s in zip(neighbours, scores) if j >= 0][:k]

    catalog = get_catalog()
    movie = catalog.get(movie_id)
    if movie is None or not movie.genres:
        return []
    target = set(movie.genres)
    quality = {int(m): float(q) for m, q in zip(art.movie_ids, art.similarity.quality)}
    others = [catalog.get(int(m)) for m in art.movie_ids] + catalog.external
    scored = []
    for other in others:
        if other is None or other.movie_id == movie_id or not other.genres:
            continue
        jaccard = len(target & set(other.genres)) / len(target | set(other.genres))
        if jaccard > 0:
            tie_break = quality.get(other.movie_id, other.external_quality())
            scored.append((jaccard, tie_break, other.movie_id))
    scored.sort(reverse=True)
    return [(mid, round(jac, 6)) for jac, _, mid in scored[:k]]


def quality_of(movie_id: int) -> float | None:
    """Bayesian average rating (1–5) of a movie under the active model, if it has one."""
    art = load_active_artifacts()
    idx = art.movie_index.get(movie_id)
    return float(art.similarity.bayes_avg[idx]) if idx is not None else None


def recommend(user_id: int, top_k: int = 5) -> list[str]:
    """Titles of the ``top_k`` movies recommended for ``user_id`` (CLI convenience)."""
    from mrs.db.engine import session_scope

    catalog = get_catalog()
    with session_scope() as session:
        recs = recommend_for_user(session, user_id, top_k, log=False)
    return [catalog.get(item.movie_id).title if catalog.get(item.movie_id) else str(item.movie_id) for item in recs.items]
