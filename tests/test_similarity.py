import numpy as np
import pandas as pd

from movie_recommendation_system.recommend.similarity import build_similarity, quality_scores
from tests.conftest import cluster_of


def test_quality_prefers_many_high_ratings_over_few():
    # movie 0: many 5s, movie 1: many 1s, movie 2: a single 5
    movies = np.array([0] * 50 + [1] * 50 + [2])
    ratings = np.array([5.0] * 50 + [1.0] * 50 + [5.0])
    quality, counts, bayes = quality_scores(movies, ratings, 3)
    assert quality[0] > quality[2] > quality[1]
    assert counts.tolist() == [50, 50, 1]
    assert 1.0 <= bayes.min() and bayes.max() <= 5.0


def test_neighbours_are_sorted_exclude_self_and_follow_taste(home):
    table = pd.read_csv(home / "data" / "ratings.csv")
    users = {u: i for i, u in enumerate(table["userId"].unique())}
    movies = {m: i for i, m in enumerate(table["movieId"].unique())}
    from movie_recommendation_system.catalog import get_catalog

    catalog = get_catalog()
    genres = [()] * len(movies)
    for m, i in movies.items():
        genres[i] = catalog.get(int(m)).genres
    index = build_similarity(table, users, movies, genres)
    ids = {i: m for m, i in movies.items()}

    for movie, i in movies.items():
        neighbours = [j for j in index.neighbors[i] if j >= 0]
        scores = index.scores[i][: len(neighbours)]
        assert i not in neighbours
        assert np.all(np.diff(scores) <= 1e-6)
        if movie <= 30:
            top = [ids[j] for j in neighbours[:5]]
            assert all(cluster_of(m) == cluster_of(movie) for m in top if m <= 30)
