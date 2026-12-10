"""Catalogue sync from TMDB and IMDb, and how synced movies reach recommendations."""

import io
import json
import os
import uuid
from datetime import date, timedelta
from urllib.error import HTTPError

import pytest
from fastapi.testclient import TestClient

from mrs.ingest import http
from mrs.ingest.genres import tmdb_genres, to_movielens
from mrs.ingest.imdb import gzip_tsv
from mrs.recommend.engine import RecItem, _interleave

TODAY = date.today()


def discover_item(tmdb_id, title, genre_ids, days_ago, votes=300, average=7.5, **extra):
    return {"id": tmdb_id, "title": title, "genre_ids": genre_ids, "vote_count": votes, "vote_average": average,
            "release_date": (TODAY - timedelta(days=days_ago)).isoformat(), "popularity": 50.0,
            "poster_path": f"/p{tmdb_id}.jpg", "overview": f"About {title}.", "original_language": "en", **extra}


DISCOVER = {
    1: {"total_pages": 2, "results": [
        discover_item(1001, "Movie 1", [28], 5),  # MovieLens movie 1 (tmdbId 1001 in the fixture)
        discover_item(5001, "Robot Uprising", [28, 878], 10, votes=4000, average=8.1),
        discover_item(5003, "Adult Film", [18], 3, adult=True),
    ]},
    2: {"total_pages": 2, "results": [
        discover_item(5002, "Cozy Love", [35, 10749], 40, votes=50, average=6.2),
        discover_item(5004, "Broken Details", [18], 15),
    ]},
}
DETAILS = {
    5001: {"imdb_id": "tt9000001", "runtime": 110, "genres": [{"id": 28, "name": "Action"},
                                                              {"id": 878, "name": "Science Fiction"}]},
    5002: {"imdb_id": "tt9000002", "runtime": 95, "genres": [{"id": 35, "name": "Comedy"},
                                                             {"id": 10749, "name": "Romance"}]},
}


def imdb_files():
    year = str(TODAY.year)
    ratings = [["tconst", "averageRating", "numVotes"],
               ["tt9000002", "7.1", "5000"],    # also on TMDB: merged into the same movie
               ["tt9000003", "8.0", "20000"],   # IMDb only
               ["tt0000001", "8.5", "90000"],   # MovieLens movie 1
               ["tt9000004", "9.0", "10"],      # too few votes
               ["tt9000005", "7.0", "8000"],    # too old
               ["tt9000006", "7.0", "8000"]]    # a TV series
    basics = [["tconst", "titleType", "primaryTitle", "originalTitle", "isAdult", "startYear", "endYear",
               "runtimeMinutes", "genres"],
              ["tt9000002", "movie", "Cozy Love", "Cozy Love", "0", year, "\\N", "95", "Comedy,Romance"],
              ["tt9000003", "movie", "The Long Walk", "The Long Walk", "0", year, "\\N", "130", "Biography,Drama"],
              ["tt0000001", "movie", "Movie 1", "Movie 1", "0", year, "\\N", "100", "Action"],
              ["tt9000004", "movie", "Tiny", "Tiny", "0", year, "\\N", "80", "Drama"],
              ["tt9000005", "movie", "Old", "Old", "0", "1999", "\\N", "80", "Drama"],
              ["tt9000006", "tvSeries", "Show", "Show", "0", year, "\\N", "40", "Drama"]]
    return {"title.ratings.tsv.gz": gzip_tsv(ratings), "title.basics.tsv.gz": gzip_tsv(basics)}


class FakeNetwork:
    def __init__(self):
        self.calls = []
        self.imdb = imdb_files()

    def __call__(self, request, timeout):
        url = request.full_url
        self.calls.append(url)
        if url.startswith("https://datasets.example/"):
            return io.BytesIO(self.imdb[url.rsplit("/", 1)[-1]])
        assert request.get_header("Authorization") == "Bearer test-token"
        path, _, query = url.removeprefix("https://api.themoviedb.org/3").partition("?")
        if path == "/discover/movie":
            page = int(dict(p.split("=") for p in query.split("&"))["page"])
            return io.BytesIO(json.dumps(DISCOVER[page]).encode())
        tmdb_id = int(path.rsplit("/", 1)[-1])
        if tmdb_id not in DETAILS:
            raise HTTPError(url, 404, "Not Found", {}, None)
        base = next(i for page in DISCOVER.values() for i in page["results"] if i["id"] == tmdb_id)
        return io.BytesIO(json.dumps({**base, **DETAILS[tmdb_id]}).encode())


@pytest.fixture
def network(monkeypatch):
    fake = FakeNetwork()
    monkeypatch.setattr(http, "urlopen", fake)
    monkeypatch.setenv("MRS_TMDB_READ_TOKEN", "test-token")
    monkeypatch.setenv("MRS_IMDB_DATASETS_URL", "https://datasets.example")
    return fake


def synced(fresh_home):
    from sqlalchemy import select

    from mrs.db.engine import session_scope
    from mrs.db.tables import CatalogMovie

    with session_scope() as session:
        return {r.tmdb_id or r.imdb_id: r for r in session.scalars(select(CatalogMovie))}


def test_genres_map_onto_movielens():
    assert to_movielens(["Science Fiction", "Family", "TV Movie", "Biography", "Drama"]) == ["Sci-Fi", "Children", "Drama"]
    assert tmdb_genres({"genre_ids": [28, 878, 10770]}) == ["Action", "Sci-Fi"]


def test_interleave_spreads_new_movies_and_fills_gaps():
    main = [RecItem(i, 1.0, "model") for i in range(10)]
    fresh = [RecItem(100 + i, 0.5, "new") for i in range(5)]
    items = _interleave(main, fresh, 10, 2)
    assert [i.source for i in items].count("new") == 2 and len(items) == 10
    assert items[0].source == "model"
    # Main runs out: fresh fills the rest of the list.
    assert [i.movie_id for i in _interleave(main[:3], fresh, 6, 1)] == [0, 1, 2, 100, 101, 102]
    # No main items at all (whole trained catalogue seen): fresh only.
    assert [i.movie_id for i in _interleave([], fresh, 3, 1)] == [100, 101, 102]


def test_tmdb_sync_adds_new_releases_and_refreshes_known_ones(fresh_home, network):
    from mrs.catalog import get_catalog
    from mrs.ingest.store import FIRST_CATALOG_MOVIE_ID
    from mrs.ingest.sync import sync_movies

    [tmdb, imdb] = sync_movies()
    assert tmdb.status == "ok", tmdb.message
    assert imdb.status == "disabled"
    assert (tmdb.counts.added, tmdb.counts.skipped, tmdb.counts.failed) == (2, 1, 1)

    rows = synced(fresh_home)
    assert set(rows) == {5001, 5002}
    robot = rows[5001]
    assert robot.movie_id >= FIRST_CATALOG_MOVIE_ID
    assert (robot.imdb_id, robot.genres, robot.runtime_minutes) == ("tt9000001", ["Action", "Sci-Fi"], 110)

    movie = get_catalog().get(robot.movie_id)
    assert movie.title == f"Robot Uprising ({(TODAY - timedelta(days=10)).year})"
    assert movie.source == "tmdb" and movie.poster_url == "https://image.tmdb.org/t/p/w500/p5001.jpg"
    assert movie.imdb_url == "https://www.imdb.com/title/tt9000001/"

    # Second run: known movies are refreshed from the listing alone, with no details calls.
    DISCOVER[1]["results"][1]["vote_count"] = 4500
    try:
        network.calls.clear()
        [again, _] = sync_movies()
        assert again.counts.added == 0 and again.counts.updated == 1
        assert not any("/movie/5001" in c or "/movie/5002" in c for c in network.calls)
        assert synced(fresh_home)[5001].tmdb_vote_count == 4500
    finally:
        DISCOVER[1]["results"][1]["vote_count"] = 4000


def test_imdb_sync_is_opt_in_and_merges_with_tmdb(fresh_home, network):
    from mrs.catalog import get_catalog
    from mrs.ingest.sync import sync_movies

    sync_movies(("tmdb",))
    [imdb] = sync_movies(("imdb",))
    assert imdb.status == "disabled"

    [imdb] = sync_movies(("imdb",), force_imdb=True)
    assert imdb.status == "ok", imdb.message
    assert (imdb.counts.fetched, imdb.counts.added, imdb.counts.updated, imdb.counts.skipped) == (3, 1, 1, 1)

    rows = synced(fresh_home)
    cozy = rows[5002]
    assert cozy.sources == ["tmdb", "imdb"] and (cozy.imdb_rating, cozy.imdb_votes) == (7.1, 5000)
    walk = rows["tt9000003"]
    assert walk.genres == ["Drama"] and walk.sources == ["imdb"] and walk.tmdb_id is None

    movie = get_catalog().get(walk.movie_id)
    assert movie.source == "imdb" and movie.title == f"The Long Walk ({TODAY.year})"
    # Vote-weighted across sources.
    assert get_catalog().get(cozy.movie_id).external_rating == pytest.approx((6.2 * 50 + 7.1 * 5000) / 5050, abs=1e-3)


def test_failed_source_is_recorded(fresh_home, monkeypatch):
    from mrs.ingest.sync import sync_movies

    def offline(request, timeout):
        raise HTTPError(request.full_url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr(http, "urlopen", offline)
    monkeypatch.setenv("MRS_TMDB_READ_TOKEN", "bad-token")
    [tmdb, _] = sync_movies()
    assert tmdb.status == "failed" and "401" in tmdb.message


@pytest.fixture
def synced_client(fresh_home, network):
    from mrs.api.app import create_app
    from mrs.ingest.sync import sync_movies

    sync_movies(("tmdb",))
    os.environ["MRS_HOME"] = str(fresh_home)
    with TestClient(create_app()) as client:
        yield client


def register(client) -> dict:
    username = f"u{uuid.uuid4().hex[:10]}"
    assert client.post("/auth/register", json={"username": username, "password": "correct horse"}).status_code == 201
    token = client.post("/auth/token", data={"username": username, "password": "correct horse"}).json()
    return {"Authorization": f"Bearer {token['access_token']}"}


def test_synced_movies_are_browsable(synced_client):
    page = synced_client.get("/movies", params={"source": "synced", "sort": "added"}).json()
    assert [m["tmdb_url"] for m in page["items"]] == [
        "https://www.themoviedb.org/movie/5002", "https://www.themoviedb.org/movie/5001"]
    assert page["items"][1]["source"] == "tmdb"
    assert page["items"][1]["release_date"] == (TODAY - timedelta(days=10)).isoformat()
    assert page["items"][1]["external_rating"] == 8.1
    # Shown on the app's 1–5 scale: shrunk toward 6/10 by a 10,000-vote prior, then 1–10 -> 1–5.
    shrunk = (10_000 * 6.0 + 4000 * 8.1) / 14_000
    assert page["items"][1]["avg_rating"] == pytest.approx(1 + (shrunk - 1) * 4 / 9, abs=1e-3)
    assert page["items"][1]["rating_source"] == "external"
    movielens = synced_client.get("/movies/1").json()
    assert movielens["rating_source"] == "model" and 1 <= movielens["avg_rating"] <= 5

    found = synced_client.get("/movies", params={"search": "robot"}).json()["items"]
    similar = synced_client.get(f"/movies/{found[0]['movie_id']}/similar", params={"k": 5}).json()
    assert similar and all("Action" in s["movie"]["genres"] or "Sci-Fi" in s["movie"]["genres"] for s in similar)


def test_new_movies_get_reserved_slots_ranked_by_taste(synced_client):
    headers = register(synced_client)
    cold = synced_client.get("/me/recommendations", params={"k": 10}, headers=headers).json()["items"]
    assert [i["source"] for i in cold].count("new") == 2
    assert cold[0]["source"] == "popular"

    for movie_id in (1, 2, 3):  # the Action|Sci-Fi cluster
        assert synced_client.put(f"/me/reactions/{movie_id}", json={"reaction": "like"}, headers=headers).status_code in (200, 201)
    items = synced_client.get("/me/recommendations", params={"k": 10}, headers=headers).json()["items"]
    new = [i for i in items if i["source"] == "new"]
    assert [i["movie"]["title"].split(" (")[0] for i in new] == ["Robot Uprising", "Cozy Love"]

    # Rated new movies count as seen; the rating is stored like any other.
    robot = new[0]["movie"]["movie_id"]
    assert synced_client.put(f"/me/ratings/{robot}", json={"rating": 5}, headers=headers).status_code == 201
    items = synced_client.get("/me/recommendations", params={"k": 10}, headers=headers).json()["items"]
    assert robot not in {i["movie"]["movie_id"] for i in items}


def test_no_slots_when_share_is_zero(synced_client, monkeypatch):
    monkeypatch.setenv("MRS_NEW_RELEASE_SHARE", "0")
    items = synced_client.get("/me/recommendations", params={"k": 10}, headers=register(synced_client)).json()["items"]
    assert all(i["source"] != "new" for i in items)


def test_retrain_learns_rated_new_movies(synced_client):
    from mrs import registry
    from mrs.catalog import get_catalog
    from mrs.pipelines.training import retrain

    robot = next(m for m in get_catalog().external if m.title.startswith("Robot"))
    for _ in range(3):
        headers = register(synced_client)
        assert synced_client.put(f"/me/ratings/{robot.movie_id}", json={"rating": 4.5}, headers=headers).status_code == 201
    result = retrain(force=True)
    _, movie_index = registry.load_mappings(registry.version_dir(result.version))
    assert robot.movie_id in movie_index


def test_admin_sees_sync_history(synced_client):
    from mrs.auth.api_keys import create_api_key
    from mrs.db.engine import session_scope

    with session_scope() as session:
        _, key = create_api_key(session, "admin", is_admin=True)
    status = synced_client.get("/admin/catalog", headers={"X-API-Key": key}).json()
    assert status["synced_movies"] == 2
    assert status["recent_syncs"][0]["source"] == "tmdb" and status["recent_syncs"][0]["added"] == 2


def test_calibration_learns_a_monotone_map_and_needs_enough_pairs():
    import numpy as np

    from mrs.catalog import Calibration
    from mrs.ingest.calibration import MIN_PAIRS, fit

    rng = np.random.default_rng(0)
    imdb = rng.uniform(4.0, 9.3, 2000)
    # Our raters: compressed and lower than a straight 1–10 -> 1–5 line.
    ours = np.clip(1.5 + (imdb - 4.0) * 0.5 + rng.normal(0, 0.15, imdb.size), 1, 5)
    calibration = Calibration(fit(imdb, ours))
    assert calibration.fitted
    assert calibration.to_5(9.2) > calibration.to_5(8.4) > calibration.to_5(6.0)
    assert calibration.to_5(8.4) == pytest.approx(1.5 + 4.4 * 0.5, abs=0.1)
    assert calibration.to_5(8.4) < Calibration().to_5(8.4)  # the line overrates it
    assert 1.0 <= calibration.to_5(1.0) and calibration.to_5(10.0) <= 5.0
    assert fit(imdb[:MIN_PAIRS - 1], ours[:MIN_PAIRS - 1]) is None
    assert Calibration().to_5(10.0) == 5.0 and Calibration().to_5(1.0) == 1.0


def test_catalog_applies_the_newest_calibration(fresh_home, network):
    from mrs.catalog import refresh_catalog, shrunk_rating
    from mrs.db.engine import session_scope
    from mrs.db.tables import RatingCalibration
    from mrs.ingest.sync import sync_movies

    sync_movies(("tmdb",))
    robot = next(m for m in refresh_catalog().external if m.title.startswith("Robot"))
    with session_scope() as session:  # everything external maps to 2.0 .. 3.0
        session.add(RatingCalibration(source="imdb", n_pairs=500, knots={"x": [1.0, 10.0], "y": [2.0, 3.0]}))
    robot = refresh_catalog().get(robot.movie_id)
    assert robot.rating_5 == pytest.approx(2.0 + (shrunk_rating(8.1, 4000) - 1.0) / 9.0, abs=1e-3)
    assert robot.external_quality() == pytest.approx((robot.rating_5 - 1) / 4)
