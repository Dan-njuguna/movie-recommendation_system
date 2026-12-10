"""Shared fixtures: a tiny, deterministic MovieLens-shaped dataset in a temporary MRS_HOME.

Movies come in three taste clusters; each user loves one cluster and dislikes the others,
so similarity and personalisation have a clear right answer.
"""

import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

CLUSTERS = {
    "Action|Sci-Fi": range(1, 11),
    "Comedy|Romance": range(11, 21),
    "Animation|Children": range(21, 31),
}
SPARSE_MOVIE = 31  # one rating only
UNRATED_MOVIE = 32  # in movies.csv, never rated
N_USERS = 12


def cluster_of(movie_id: int) -> str:
    return next(g for g, ids in CLUSTERS.items() if movie_id in ids)


def write_dataset(data_dir: Path) -> None:
    data_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    movies = [(m, f"Movie {m} ({1990 + m})", genres) for genres, ids in CLUSTERS.items() for m in ids]
    movies += [(SPARSE_MOVIE, "Sparse Film (2001)", "Drama"), (UNRATED_MOVIE, "Unrated Film (2002)", "Drama")]
    pd.DataFrame(movies, columns=["movieId", "title", "genres"]).to_csv(data_dir / "movies.csv", index=False)
    links = [(m, f"{m:07d}", 1000 + m) for m, _, _ in movies]
    pd.DataFrame(links, columns=["movieId", "imdbId", "tmdbId"]).to_csv(data_dir / "links.csv", index=False)

    rows, ts = [], 1_500_000_000
    favourites = list(CLUSTERS)
    for user in range(1, N_USERS + 1):
        favourite = favourites[(user - 1) % 3]
        for genres, ids in CLUSTERS.items():
            for movie in rng.choice(list(ids), size=7, replace=False):
                rating = rng.choice([4.0, 4.5, 5.0]) if genres == favourite else rng.choice([1.0, 1.5, 2.0])
                rows.append((user, int(movie), float(rating), ts))
                ts += 1
    rows.append((1, SPARSE_MOVIE, 3.0, ts))
    pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"]).to_csv(
        data_dir / "ratings.csv", index=False
    )




def make_home(root: Path) -> Path:
    """Create a home with the dataset, point MRS_HOME at it and run ``init`` (trains a tiny model)."""
    from movie_recommendation_system.pipelines.bootstrap import init
    from movie_recommendation_system.pipelines.training import TrainParams

    write_dataset(root / "data")
    os.environ["MRS_HOME"] = str(root)
    init(TrainParams(epochs=30, batch_size=32, embedding_size=8))
    return root


@pytest.fixture(scope="session")
def home(tmp_path_factory) -> Path:
    return make_home(tmp_path_factory.mktemp("home"))


@pytest.fixture
def fresh_home(tmp_path) -> Path:
    """A home of its own, for tests that retrain or change the active version."""
    yield make_home(tmp_path / "home")


@pytest.fixture
def client(home) -> Iterator[TestClient]:
    from movie_recommendation_system.api.app import create_app

    os.environ["MRS_HOME"] = str(home)
    with TestClient(create_app()) as client:
        yield client


@pytest.fixture
def user(client) -> dict:
    """A brand-new account: {'id', 'username', 'headers'}."""
    username = f"u{uuid.uuid4().hex[:10]}"
    created = client.post("/auth/register", json={"username": username, "password": "correct horse"})
    assert created.status_code == 201, created.text
    token = client.post("/auth/token", data={"username": username, "password": "correct horse"}).json()
    return {**created.json(), "headers": {"Authorization": f"Bearer {token['access_token']}"}}


@pytest.fixture
def service_headers(client) -> dict:
    from movie_recommendation_system.auth.api_keys import create_api_key
    from movie_recommendation_system.db.engine import session_scope

    with session_scope() as session:
        _, key = create_api_key(session, "tests")
    return {"X-API-Key": key}


@pytest.fixture
def admin_headers(client) -> dict:
    from movie_recommendation_system.auth.api_keys import create_api_key
    from movie_recommendation_system.db.engine import session_scope

    with session_scope() as session:
        _, key = create_api_key(session, "tests-admin", is_admin=True)
    return {"X-API-Key": key}


def event(movie_id: int, kind: str = "complete", **extra) -> dict:
    return {"event_id": str(uuid.uuid4()), "movie_id": movie_id, "event": kind, **extra}
