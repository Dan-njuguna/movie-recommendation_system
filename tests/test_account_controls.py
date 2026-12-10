from tests.conftest import event


def test_account_preferences_persist_and_validate(client, user):
    headers = user["headers"]
    updated = client.patch("/me", json={"display_name": " Alex ", "favorite_genres": ["Drama", "Drama"]}, headers=headers)
    assert updated.status_code == 200
    assert updated.json()["display_name"] == "Alex"
    assert client.get("/me", headers=headers).json()["favorite_genres"] == ["Drama"]
    invalid = client.patch("/me", json={"favorite_genres": ["Invalid"], "display_name": "Other"}, headers=headers)
    assert invalid.status_code == 422
    assert client.get("/me", headers=headers).json()["display_name"] == "Alex"
    cleared = client.patch("/me", json={"display_name": None}, headers=headers).json()
    assert cleared["display_name"] is None and cleared["favorite_genres"] == ["Drama"]
    assert client.patch("/me", json={"is_active": False}, headers=headers).status_code == 422
    assert client.patch("/me", json={"display_name": "Guest"}).status_code == 401


def test_watchlist_is_private_and_idempotent(client, user):
    headers = user["headers"]
    assert client.get("/me/watchlist").status_code == 401
    assert client.put("/me/watchlist/99999", headers=headers).status_code == 404
    for _ in range(2):
        assert client.put("/me/watchlist/1", headers=headers).status_code == 204
    assert [movie["movie_id"] for movie in client.get("/me/watchlist", headers=headers).json()] == [1]

    client.post("/auth/register", json={"username": "watchlist-other", "password": "correct horse"})
    token = client.post("/auth/token", data={"username": "watchlist-other", "password": "correct horse"}).json()["access_token"]
    other = {"Authorization": f"Bearer {token}"}
    assert client.get("/me/watchlist", headers=other).json() == []
    assert client.delete("/me/watchlist/1", headers=other).status_code == 204
    assert len(client.get("/me/watchlist", headers=headers).json()) == 1

    for _ in range(2):
        assert client.delete("/me/watchlist/1", headers=headers).status_code == 204
    assert client.get("/me/watchlist", headers=headers).json() == []


def test_undo_watched_preserves_other_feedback(client, user):
    headers = user["headers"]
    client.put("/me/ratings/1", json={"rating": 4.5}, headers=headers)
    client.put("/me/reactions/1", json={"reaction": "like"}, headers=headers)
    client.post("/me/events", json={"events": [event(1), event(2)]}, headers=headers)
    for _ in range(2):
        assert client.delete("/me/watch-history/1", headers=headers).status_code == 204
    first, second = client.get("/me/feedback?movie_ids=1&movie_ids=2", headers=headers).json()
    assert first == {"movie_id": 1, "rating": 4.5, "reaction": "like", "watched": False, "progress": None}
    assert second["watched"]
