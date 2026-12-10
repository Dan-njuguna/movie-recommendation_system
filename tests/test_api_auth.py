def test_register_login_and_me(client, user):
    me = client.get("/me", headers=user["headers"])
    assert me.status_code == 200
    assert me.json()["id"] >= 100001


def test_duplicate_username_is_409(client, user):
    again = client.post("/auth/register", json={"username": user["username"].upper(), "password": "whatever123"})
    assert again.status_code == 409


def test_wrong_password_and_missing_token_are_401(client, user):
    bad = client.post("/auth/token", data={"username": user["username"], "password": "nope-nope"})
    assert bad.status_code == 401
    assert client.post("/auth/token", data={"username": "ghost-user", "password": "nope-nope"}).status_code == 401
    assert client.get("/me/profile").status_code == 401
    assert client.get("/me/profile", headers={"Authorization": "Bearer not-a-jwt"}).status_code == 401


def test_short_password_is_rejected(client):
    assert client.post("/auth/register", json={"username": "shorty", "password": "short"}).status_code == 422


def test_service_routes_need_a_valid_key(client, service_headers):
    assert client.get("/users/1/profile").status_code == 401
    assert client.get("/users/1/profile", headers={"X-API-Key": "mrs_bogus"}).status_code == 401
    assert client.get("/users/1/profile", headers=service_headers).status_code == 200


def test_user_token_cannot_use_service_routes(client, user):
    assert client.get("/users/1/profile", headers=user["headers"]).status_code == 401


def test_admin_routes_need_an_admin_key(client, service_headers, admin_headers):
    assert client.get("/admin/models", headers=service_headers).status_code == 403
    assert client.get("/admin/models", headers=admin_headers).status_code == 200


def test_revoked_key_is_rejected(client, service_headers):
    from movie_recommendation_system.auth.api_keys import PREFIX_LENGTH, revoke_api_key
    from movie_recommendation_system.db.engine import session_scope

    with session_scope() as session:
        assert revoke_api_key(session, service_headers["X-API-Key"][:PREFIX_LENGTH])
    assert client.get("/users/1/profile", headers=service_headers).status_code == 401


def test_expired_token_is_rejected(client, user):
    from movie_recommendation_system.auth.tokens import create_access_token

    expired = create_access_token(user["id"], minutes=-1)
    assert client.get("/me", headers={"Authorization": f"Bearer {expired}"}).status_code == 401
