import pytest
from fastapi.testclient import TestClient

from mrs.api.app import create_app
from mrs.config import Settings
from mrs.db.migrate import alembic_config


@pytest.mark.parametrize(
    ("env", "enable_docs", "visible"),
    [
        ("dev", None, True),
        ("dev", False, False),
        ("staging", None, False),
        ("staging", True, True),
        ("prod", True, False),
    ],
)
def test_docs_visibility(env, enable_docs, visible):
    with TestClient(create_app(Settings(env=env, enable_docs=enable_docs))) as client:
        for url in ("/docs", "/redoc", "/openapi.json"):
            assert client.get(url).status_code == (200 if visible else 404)
        home = client.get("/")
        assert home.status_code == 200
        config = client.get("/app-config")
        assert config.json() == {"docs_enabled": visible}
        assert config.headers["Cache-Control"] == "no-store"


def test_migrations_keep_encoded_database_url():
    url = "postgresql+psycopg://user:a%40b@localhost/movies"
    assert alembic_config(url).get_main_option("sqlalchemy.url") == url
