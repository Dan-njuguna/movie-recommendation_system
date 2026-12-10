from tests.conftest import UNRATED_MOVIE, cluster_of, event


def _recs(client, headers, k=5, path="/me/recommendations"):
    r = client.get(f"{path}?k={k}", headers=headers)
    assert r.status_code == 200, r.text
    return r.json()


def test_new_user_cold_start_then_similarity_then_model(client, user):
    h = user["headers"]
    cold = _recs(client, h)
    assert {i["source"] for i in cold["items"]} == {"popular"}
    qualities = [i["movie"]["avg_rating"] for i in cold["items"]]
    assert qualities == sorted(qualities, reverse=True)

    client.put("/me/reactions/21", json={"reaction": "like"}, headers=h)
    after_like = _recs(client, h)
    assert any(i["source"] == "similarity" for i in after_like["items"])
    assert cluster_of(after_like["items"][0]["movie"]["movie_id"]) == "Animation|Children"

    for m in (22, 23):
        client.put(f"/me/ratings/{m}", json={"rating": 5}, headers=h)
    client.put("/me/ratings/1", json={"rating": 1}, headers=h)
    personal = _recs(client, h, k=6)
    assert any(i["source"] == "model" for i in personal["items"])
    top_clusters = [cluster_of(i["movie"]["movie_id"]) for i in personal["items"][:4] if i["movie"]["movie_id"] <= 30]
    assert top_clusters.count("Animation|Children") >= 3


def test_recommendations_exclude_everything_seen(client, user):
    h = user["headers"]
    client.put("/me/ratings/24", json={"rating": 2}, headers=h)
    client.put("/me/reactions/25", json={"reaction": "dislike"}, headers=h)
    client.post("/me/events", json={"events": [event(26), event(27, "progress", progress=0.95)]}, headers=h)
    seen = {24, 25, 26, 27}
    items = _recs(client, h, k=100)["items"]
    assert not seen & {i["movie"]["movie_id"] for i in items}


def test_deleting_feedback_invalidates_cached_fold_in(client, user):
    from movie_recommendation_system.db.engine import session_scope
    from movie_recommendation_system.db.tables import UserEmbedding

    h = user["headers"]
    for movie_id in (21, 22, 23):
        assert client.put(f"/me/ratings/{movie_id}", json={"rating": 5}, headers=h).status_code == 201

    model_version = _recs(client, h)["model_version"]
    with session_scope() as session:
        assert session.get(UserEmbedding, (user["id"], model_version)).n_signals == 3

    assert client.delete("/me/ratings/23", headers=h).status_code == 204
    assert all(item["source"] != "model" for item in _recs(client, h)["items"])
    with session_scope() as session:
        assert session.get(UserEmbedding, (user["id"], model_version)) is None


def test_known_movielens_user_uses_the_model(client, service_headers):
    recs = _recs(client, service_headers, path="/users/3/recommendations")
    assert recs["items"] and all(i["source"] in {"model", "similarity", "popular"} for i in recs["items"])


def test_legacy_endpoint_needs_a_key_and_keeps_titles(client, service_headers):
    body = {"user_id": 1, "num_recs": 3}
    assert client.post("/recommendations", json=body).status_code == 401
    r = client.post("/recommendations", json=body, headers=service_headers).json()
    assert r["status"] == "success" and len(r["recommendations"]) == 3
    assert r["recommendations"] == [i["movie"]["title"] for i in r["items"]]


def test_similar_movies(client):
    similar = client.get("/movies/1/similar?k=5").json()
    ids = [s["movie"]["movie_id"] for s in similar]
    assert 1 not in ids and len(ids) == 5
    scores = [s["score"] for s in similar]
    assert scores == sorted(scores, reverse=True)
    assert cluster_of(ids[0]) == "Action|Sci-Fi"
    assert client.get(f"/movies/{UNRATED_MOVIE}/similar").status_code == 200
    assert client.get("/movies/99999/similar").status_code == 404


def test_movie_catalogue_search_filter_paging_and_links(client):
    movie = client.get("/movies/1").json()
    assert movie["imdb_url"] == "https://www.imdb.com/title/tt0000001/"
    assert movie["tmdb_url"] == "https://www.themoviedb.org/movie/1001"
    assert movie["year"] == 1991

    found = client.get("/movies?search=sparse").json()
    assert [m["movie_id"] for m in found["items"]] == [31]
    comedy = client.get("/movies?genre=Comedy&size=4&page=2").json()
    assert comedy["total"] == 10 and len(comedy["items"]) == 4 and comedy["page"] == 2
    assert all("Comedy" in m["genres"] for m in comedy["items"])
    assert "Animation" in client.get("/genres").json()


def test_docs_ui_and_health(client):
    docs = client.get("/docs")
    assert docs.status_code == 200 and "elements-api" in docs.text and "/openapi.json" in docs.text
    spec = client.get("/openapi.json").json()
    assert {"OAuth2PasswordBearer", "APIKeyHeader"} <= set(spec["components"]["securitySchemes"])
    assert all(op.get("tags") for path in spec["paths"].values() for op in path.values())
    ui = client.get("/")
    assert ui.status_code == 200 and "<title>MR</title>" in ui.text and 'id="root"' in ui.text
    assert client.get("/static/app.js").status_code == 200
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["model_version"]
