"""Runtime configuration.

Every path hangs off one project home directory: ``MRS_HOME`` if set, otherwise the
current working directory. Other settings come from ``MRS_*`` environment variables or a
``.env`` file in that directory (real environment variables win); see ``.env.example``.
They are read each time ``get_settings()`` is called, so tests can change them.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass(frozen=True)
class Paths:
    home: Path

    @property
    def data_dir(self) -> Path:
        return self.home / "data"

    @property
    def models_dir(self) -> Path:
        return self.home / "models"

    @property
    def versions_dir(self) -> Path:
        return self.models_dir / "versions"

    @property
    def retrain_lock(self) -> Path:
        return self.models_dir / ".retrain.lock"

    @property
    def db_dir(self) -> Path:
        return self.home / "db"

    @property
    def catalog_sync_lock(self) -> Path:
        return self.db_dir / ".catalog-sync.lock"

    @property
    def jwt_secret_file(self) -> Path:
        return self.db_dir / ".jwt_secret"

    @property
    def logs_dir(self) -> Path:
        return self.home / "logs"

    @property
    def ratings_csv(self) -> Path:
        return self.data_dir / "ratings.csv"

    @property
    def movies_csv(self) -> Path:
        return self.data_dir / "movies.csv"

    @property
    def links_csv(self) -> Path:
        return self.data_dir / "links.csv"


def get_paths() -> Paths:
    """Resolve the project paths from ``MRS_HOME`` (or the working directory)."""
    return Paths(Path(os.environ.get("MRS_HOME", Path.cwd())).resolve())


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MRS_", env_file_encoding="utf-8", extra="ignore")

    env: Literal["dev", "staging", "prod"] = "dev"
    enable_docs: bool | None = None
    database_url: str | None = None
    jwt_secret: str | None = None
    tmdb_read_token: SecretStr | None = None
    access_token_minutes: int = 60
    model_reload_seconds: float = 30.0
    min_new_signals: int = 100
    keep_versions: int = 5
    # Catalogue sync (``movie-recommender sync-movies``).
    catalog_reload_seconds: float = 60.0
    tmdb_lookback_days: int = 120
    tmdb_max_pages: int = 5
    tmdb_min_votes: int = 20
    imdb_sync: bool = False
    imdb_datasets_url: str = "https://datasets.imdbws.com"
    imdb_lookback_years: int = 2
    imdb_min_votes: int = 1000
    # Share of each recommendation list reserved for movies the model has not trained on yet.
    new_release_share: float = 0.2

    @property
    def tmdb_token(self) -> str:
        return self.tmdb_read_token.get_secret_value().strip() if self.tmdb_read_token else ""

    @property
    def docs_enabled(self) -> bool:
        if self.env == "prod":
            return False
        return self.enable_docs if self.enable_docs is not None else self.env == "dev"

    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{get_paths().db_dir / 'mrs.sqlite3'}"


def get_settings() -> Settings:
    return Settings(_env_file=get_paths().home / ".env")
