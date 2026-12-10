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
    access_token_minutes: int = 60
    model_reload_seconds: float = 30.0
    min_new_signals: int = 100
    keep_versions: int = 5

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
