import time
from threading import Event

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from movie_recommendation_system import registry
from movie_recommendation_system.api.app import create_app
from movie_recommendation_system.config import Settings
from movie_recommendation_system.db.engine import session_scope
from movie_recommendation_system.db.tables import ModelVersion
from movie_recommendation_system.pipelines.training import (
    HOLDOUT_FILE,
    RetrainLocked,
    TrainParams,
    _active_holdout_mask,
    retrain,
    retrain_lock,
)
from tests.conftest import event

PARAMS = TrainParams(epochs=30, batch_size=32, embedding_size=8)


@pytest.fixture
def reload_client(fresh_home):
    with TestClient(create_app(Settings(model_reload_seconds=0.05))) as client:
        yield client


def _wait_for_version(client, version):
    deadline = time.monotonic() + 5
    while client.get("/health").json()["model_version"] != version:
        assert time.monotonic() < deadline, f"Worker did not load {version}"
        time.sleep(0.02)


def _versions():
    with session_scope() as session:
        return {v.version: v.status for v in session.scalars(select(ModelVersion))}


def test_retrain_skips_without_enough_new_signals(fresh_home):
    before = _versions()
    result = retrain(min_new_signals=5, params=PARAMS)
    assert result.status == "skipped"
    assert _versions() == before


def test_forced_retrain_records_gate_metrics_and_api_hot_reloads(reload_client):
    client = reload_client
    first = client.get("/health").json()["model_version"]

    # A new user whose feedback the next model should learn.
    client.post("/auth/register", json={"username": "learner", "password": "learning123"})
    token = client.post("/auth/token", data={"username": "learner", "password": "learning123"}).json()["access_token"]
    h = {"Authorization": f"Bearer {token}"}
    for m in (21, 22, 23, 24):
        client.put(f"/me/ratings/{m}", json={"rating": 5}, headers=h)
    client.post("/me/events", json={"events": [event(25)]}, headers=h)

    result = retrain(min_new_signals=5, params=PARAMS)
    assert result.status in {"active", "rejected"}
    with session_scope() as session:
        row = session.get(ModelVersion, result.version)
        assert row.rmse is not None and row.n_users == 13
        assert row.gate_rows and row.gate_candidate_rmse is not None and row.gate_active_rmse is not None

    if result.status == "rejected":
        with session_scope() as session:
            registry.activate(session, result.version)
    assert result.version != first
    _wait_for_version(client, result.version)

    recs = client.get("/me/recommendations?k=3", headers=h).json()
    assert recs["model_version"] == result.version
    assert all(i["source"] in {"model", "similarity"} for i in recs["items"])


def test_gate_rejects_a_clearly_worse_candidate(fresh_home):
    worse = retrain(force=True, params=TrainParams(epochs=1, batch_size=512, embedding_size=2))
    assert worse.status == "rejected"
    with session_scope() as session:
        assert registry.get_active(session).version != worse.version


def test_gate_uses_persisted_holdout_and_requires_it_when_declared(fresh_home):
    with session_scope() as session:
        version = registry.get_active(session).version
    manifest = registry.version_dir(version) / HOLDOUT_FILE
    saved = np.load(manifest, allow_pickle=False)
    probe = pd.DataFrame([tuple(saved[0]), (-1, -1)], columns=["userId", "movieId"])
    assert _active_holdout_mask(version, probe).tolist() == [True, False]
    manifest.unlink()
    assert _active_holdout_mask(version, probe) is None


def test_legacy_holdout_rejects_modified_csv(tmp_path, monkeypatch):
    from pathlib import Path

    original = Path("data/ratings.csv").read_bytes()
    data = tmp_path / "data"
    data.mkdir()
    ratings = data / "ratings.csv"
    ratings.write_bytes(original)
    monkeypatch.setenv("MRS_HOME", str(tmp_path))
    probe = pd.read_csv(ratings, usecols=["userId", "movieId"])
    mask = _active_holdout_mask(registry.BASELINE, probe)
    assert 0.19 < mask.mean() < 0.21
    header, *rows = original.splitlines(keepends=True)
    ratings.write_bytes(b"".join([header, rows[1], rows[0], *rows[2:]]))
    assert _active_holdout_mask(registry.BASELINE, probe) is None


def test_prune_keeps_newest_versions_and_the_active_one(fresh_home):
    with session_scope() as session:
        active = registry.get_active(session).version
    made = [retrain(force=True, params=TrainParams(epochs=1, batch_size=512, embedding_size=2)).version
            for _ in range(3)]
    with session_scope() as session:
        registry.prune(session, keep=2)
    statuses = _versions()
    assert statuses[active] == "active"
    assert statuses[made[0]] == "pruned" and not registry.version_dir(made[0]).exists()
    assert registry.version_dir(made[-1]).exists()


def test_only_one_retrain_at_a_time(fresh_home):
    with retrain_lock():
        with pytest.raises(RetrainLocked):
            retrain(force=True, params=PARAMS)


def test_admin_can_roll_back(reload_client):
    from movie_recommendation_system.auth.api_keys import create_api_key

    with session_scope() as session:
        _, key = create_api_key(session, "admin", is_admin=True)
        original = registry.get_active(session).version
    candidate = retrain(force=True, params=PARAMS).version
    with session_scope() as session:
        registry.activate(session, candidate)
    client = reload_client
    _wait_for_version(client, candidate)
    r = client.post(f"/admin/models/{original}/activate", headers={"X-API-Key": key})
    assert r.status_code == 200 and r.json()["status"] == "active"
    _wait_for_version(client, original)
    assert client.post("/admin/models/nope/activate", headers={"X-API-Key": key}).status_code == 404



def test_slow_failed_reload_keeps_serving_and_retries(reload_client, monkeypatch):
    client = reload_client
    old_version = client.get("/health").json()["model_version"]
    candidate = retrain(force=True, params=TrainParams(epochs=1, batch_size=512, embedding_size=2)).version
    load_started = Event()
    release_load = Event()
    retry_started = Event()
    real_load = registry.Artifacts.load

    def load(version, cutoff):
        if version == candidate and not load_started.is_set():
            load_started.set()
            assert release_load.wait(5)
            raise ValueError("Unreadable artifact")
        retry_started.set()
        return real_load(version, cutoff)

    monkeypatch.setattr(registry.Artifacts, "load", staticmethod(load))
    with session_scope() as session:
        registry.activate(session, candidate)
    try:
        assert load_started.wait(5)
        assert client.get("/health").json()["model_version"] == old_version
        assert client.get("/movies/1/similar").status_code == 200
        assert not retry_started.is_set()
    finally:
        release_load.set()
    assert retry_started.wait(5)
    _wait_for_version(client, candidate)
