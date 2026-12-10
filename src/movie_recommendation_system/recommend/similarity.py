"""Movie-to-movie similarity and global movie quality, built once per model version.

similarity(a, b) = 0.8 * item-item CF cosine (mean-centred ratings) + 0.2 * genre Jaccard.
The CF term is 0 when either movie has fewer than ``MIN_CF_RATINGS`` ratings, so sparse
movies are matched on genres alone.

quality = Bayesian average rating ``(C*mu + sum) / (C + n)`` scaled from 1–5 to 0–1: a movie
many people rate 1 sinks towards 0, one many people rate 5 rises towards 1, and a movie
with only a couple of ratings stays near the global mean.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

CF_WEIGHT = 0.8
GENRE_WEIGHT = 0.2
MIN_CF_RATINGS = 3
TOP_K = 50
PRIOR_WEIGHT = 20
CHUNK = 1000

SIMILARITY_FILE = "similarity.npz"


@dataclass
class SimilarityIndex:
    neighbors: np.ndarray  # (n_movies, TOP_K) int32 movie indices, -1 = none
    scores: np.ndarray  # (n_movies, TOP_K) float32, descending
    quality: np.ndarray  # (n_movies,) float32 in [0, 1]
    counts: np.ndarray  # (n_movies,) int32 number of ratings
    bayes_avg: np.ndarray  # (n_movies,) float32 on the 1–5 scale

    def save(self, directory: Path) -> None:
        np.savez_compressed(
            directory / SIMILARITY_FILE,
            neighbors=self.neighbors,
            scores=self.scores,
            quality=self.quality,
            counts=self.counts,
            bayes_avg=self.bayes_avg,
        )

    @classmethod
    def load(cls, directory: Path) -> "SimilarityIndex":
        with np.load(directory / SIMILARITY_FILE) as data:
            return cls(**{k: data[k] for k in data.files})


def quality_scores(movie_idx: np.ndarray, ratings: np.ndarray, n_movies: int):
    counts = np.bincount(movie_idx, minlength=n_movies)
    sums = np.bincount(movie_idx, weights=ratings, minlength=n_movies)
    mu = float(ratings.mean()) if len(ratings) else 3.0
    bayes = (PRIOR_WEIGHT * mu + sums) / (PRIOR_WEIGHT + counts)
    quality = np.clip((bayes - 1.0) / 4.0, 0.0, 1.0)
    return quality.astype(np.float32), counts.astype(np.int32), bayes.astype(np.float32)


def _genre_matrix(genres: list[tuple[str, ...]]) -> sparse.csr_matrix:
    vocab = {g: i for i, g in enumerate(sorted({g for gs in genres for g in gs}))}
    rows, cols = [], []
    for r, gs in enumerate(genres):
        for g in gs:
            rows.append(r)
            cols.append(vocab[g])
    data = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(genres), max(len(vocab), 1)))


def build_similarity(
    table: pd.DataFrame,
    user_index: dict[int, int],
    movie_index: dict[int, int],
    genres_by_index: list[tuple[str, ...]],
) -> SimilarityIndex:
    """Build the similarity index from the training table (userId, movieId, rating).

    ``genres_by_index[i]`` holds the genres of the movie with model index ``i``.
    """
    n_movies = len(movie_index)
    u = table["userId"].map(user_index).to_numpy()
    m = table["movieId"].map(movie_index).to_numpy()
    r = table["rating"].to_numpy(dtype=np.float64)

    quality, counts, bayes = quality_scores(m, r, n_movies)

    # Item vectors over users, ratings centred on each user's mean, rows L2-normalised.
    user_means = np.bincount(u, weights=r) / np.maximum(np.bincount(u), 1)
    centred = (r - user_means[u]).astype(np.float32)
    items = sparse.csr_matrix((centred, (m, u)), shape=(n_movies, len(user_index)))
    norms = np.sqrt(np.asarray(items.multiply(items).sum(axis=1)).ravel())
    items = sparse.diags(1.0 / np.where(norms > 0, norms, 1.0)).dot(items).tocsr()
    has_cf = counts >= MIN_CF_RATINGS

    genres = _genre_matrix(genres_by_index)
    genre_sizes = np.asarray(genres.sum(axis=1)).ravel()

    k = min(TOP_K, max(n_movies - 1, 0))
    neighbors = np.full((n_movies, TOP_K), -1, dtype=np.int32)
    scores = np.zeros((n_movies, TOP_K), dtype=np.float32)
    if k == 0:
        return SimilarityIndex(neighbors, scores, quality, counts, bayes)

    for start in range(0, n_movies, CHUNK):
        stop = min(start + CHUNK, n_movies)
        cf = items[start:stop].dot(items.T).toarray()
        cf[:, ~has_cf] = 0.0
        cf[~has_cf[start:stop], :] = 0.0

        inter = genres[start:stop].dot(genres.T).toarray()
        union = genre_sizes[start:stop, None] + genre_sizes[None, :] - inter
        jaccard = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

        # cf is 0 wherever either movie is too sparse, so those pairs rank on genres alone
        # but stay below pairs that genuinely co-rate.
        sim = (CF_WEIGHT * cf + GENRE_WEIGHT * jaccard).astype(np.float32)
        sim[np.arange(stop - start), np.arange(start, stop)] = -np.inf  # never your own neighbour

        top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        top_scores = np.take_along_axis(sim, top, axis=1)
        order = np.argsort(-top_scores, axis=1)
        top = np.take_along_axis(top, order, axis=1)
        top_scores = np.take_along_axis(top_scores, order, axis=1)
        keep = top_scores > 0
        neighbors[start:stop, :k] = np.where(keep, top, -1)
        scores[start:stop, :k] = np.where(keep, top_scores, 0.0)

    return SimilarityIndex(neighbors, scores, quality, counts, bayes)
