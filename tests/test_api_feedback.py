from concurrent.futures import ThreadPoolExecutor

import pytest

from tests.conftest import event


def test_rating_create_then_update(client, user):
    first = client.put("/me/ratings/1", json={"rating": 4.5}, headers=user["headers"])
    assert first.status_code == 201
    second = client.put("/me/ratings/1", json={"rating": 3.0}, headers=user["headers"])
    assert second.status_code == 200
    assert second.json()["rating"] == 3.0
    history = client.get("/me/history", headers=user["headers"]).json()
    assert [h["value"] for h in history if h["kind"] == "rating"] == [3.0]


@pytest.mark.parametrize(
    ("resource", "first", "second"),
    [
        ("ratings", {"rating": 4.5}, {"rating": 3}),
        ("reactions", {"reaction": "like"}, {"reaction": "dislike"}),
    ],
)
def test_concurrent_first_feedback_puts(client, user, resource, first, second):
    def put(value):
        return client.put(f"/me/{resource}/1", json=value, headers=user["headers"])

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = sorted(pool.map(put, [first, second]), key=lambda response: response.status_code)
    assert [response.status_code for response in responses] == [200, 201]
    assert responses[0].json()["created_at"] == responses[1].json()["created_at"]


def test_rating_validation_and_unknown_movie(client, user):
    for bad in (0.5, 4.3, 6):
        assert client.put("/me/ratings/1", json={"rating": bad}, headers=user["headers"]).status_code == 422
    assert client.put("/me/ratings/99999", json={"rating": 4}, headers=user["headers"]).status_code == 404


def test_delete_rating_and_reaction(client, user):
    h = user["headers"]
    client.put("/me/ratings/2", json={"rating": 2}, headers=h)
    assert client.delete("/me/ratings/2", headers=h).status_code == 204
    assert client.delete("/me/ratings/2", headers=h).status_code == 404
    client.put("/me/reactions/2", json={"reaction": "like"}, headers=h)
    assert client.delete("/me/reactions/2", headers=h).status_code == 204


def test_events_are_deduplicated_within_and_across_batches(client, user):
    h = user["headers"]
    e1, e2 = event(3), event(4, "progress", position_seconds=30, duration_seconds=120)
    first = client.post("/me/events", json={"events": [e1, e2, e1]}, headers=h)
    assert first.status_code == 202
    assert first.json() == {"accepted": 2, "duplicates": [e1["event_id"]]}
    again = client.post("/me/events", json={"events": [e1]}, headers=h).json()
    assert again == {"accepted": 0, "duplicates": [e1["event_id"]]}

    progress = [x for x in client.get("/me/history", headers=h).json() if x["value"] == "progress"]
    assert progress[0]["progress"] == 0.25


def test_event_batch_limits_and_validation(client, user):
    h = user["headers"]
    assert client.post("/me/events", json={"events": [event(1) for _ in range(101)]}, headers=h).status_code == 422
    assert client.post("/me/events", json={"events": []}, headers=h).status_code == 422
    big = event(1, context={"blob": "x" * 5000})
    assert client.post("/me/events", json={"events": [big]}, headers=h).status_code == 422
    assert client.post("/me/events", json={"events": [event(99999)]}, headers=h).status_code == 404


def test_history_is_newest_first_and_profile_matches(client, user):
    h = user["headers"]
    client.put("/me/ratings/21", json={"rating": 5}, headers=h)
    client.put("/me/reactions/22", json={"reaction": "like"}, headers=h)
    client.put("/me/reactions/1", json={"reaction": "dislike"}, headers=h)
    client.post("/me/events", json={"events": [event(23), event(24, "start")]}, headers=h)

    history = client.get("/me/history", headers=h).json()
    times = [x["at"] for x in history]
    assert times == sorted(times, reverse=True)
    assert history[0]["movie"]["imdb_url"].startswith("https://www.imdb.com/title/tt")

    profile = client.get("/me/profile", headers=h).json()
    assert profile["ratings"] == 1 and profile["likes"] == 1 and profile["dislikes"] == 1
    assert profile["movies_started"] == 2 and profile["movies_completed"] == 1
    assert profile["completion_rate"] == 0.5
    assert profile["top_genres"][0]["genre"] in {"Animation", "Children"}


def test_feedback_state_for_cards(client, user):
    h = user["headers"]
    client.put("/me/ratings/5", json={"rating": 4}, headers=h)
    client.put("/me/reactions/6", json={"reaction": "dislike"}, headers=h)
    client.post("/me/events", json={"events": [event(7)]}, headers=h)
    state = {s["movie_id"]: s for s in client.get("/me/feedback?movie_ids=5&movie_ids=6&movie_ids=7&movie_ids=8",
                                                    headers=h).json()}
    assert state[5]["rating"] == 4 and state[6]["reaction"] == "dislike" and state[7]["watched"]
    assert state[8] == {"movie_id": 8, "rating": None, "reaction": None, "watched": False, "progress": None}


def test_service_key_writes_for_any_user(client, service_headers):
    r = client.put("/users/424242/ratings/1", json={"rating": 5}, headers=service_headers)
    assert r.status_code in (200, 201)
    assert client.get("/users/424242/profile", headers=service_headers).json()["ratings"] == 1
