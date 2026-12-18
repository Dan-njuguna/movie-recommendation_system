"""Movies added from TMDB and IMDb, and a log of catalogue sync runs."""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "catalog_movies",
        sa.Column("movie_id", sa.Integer(), primary_key=True, autoincrement=False),
        sa.Column("tmdb_id", sa.Integer(), nullable=True, unique=True),
        sa.Column("imdb_id", sa.String(16), nullable=True, unique=True),
        sa.Column("title", sa.String(300), nullable=False),
        sa.Column("year", sa.Integer(), nullable=True),
        sa.Column("release_date", sa.Date(), nullable=True),
        sa.Column("genres", sa.JSON(), nullable=False),
        sa.Column("overview", sa.Text(), nullable=True),
        sa.Column("poster_path", sa.String(100), nullable=True),
        sa.Column("original_language", sa.String(8), nullable=True),
        sa.Column("runtime_minutes", sa.Integer(), nullable=True),
        sa.Column("tmdb_vote_average", sa.Float(), nullable=True),
        sa.Column("tmdb_vote_count", sa.Integer(), nullable=True),
        sa.Column("tmdb_popularity", sa.Float(), nullable=True),
        sa.Column("imdb_rating", sa.Float(), nullable=True),
        sa.Column("imdb_votes", sa.Integer(), nullable=True),
        sa.Column("sources", sa.JSON(), nullable=False),
        sa.Column("first_seen_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
    )
    op.create_index("ix_catalog_movies_release_date", "catalog_movies", ["release_date"])
    op.create_index("ix_catalog_movies_first_seen_at", "catalog_movies", ["first_seen_at"])
    op.create_index("ix_catalog_movies_updated_at", "catalog_movies", ["updated_at"])
    op.create_table(
        "catalog_syncs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("source", sa.String(16), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("started_at", sa.DateTime(), nullable=False),
        sa.Column("finished_at", sa.DateTime(), nullable=True),
        sa.Column("window_start", sa.Date(), nullable=True),
        sa.Column("fetched", sa.Integer(), nullable=False),
        sa.Column("added", sa.Integer(), nullable=False),
        sa.Column("updated", sa.Integer(), nullable=False),
        sa.Column("error", sa.String(500), nullable=True),
    )
    op.create_index("ix_catalog_syncs_source_started", "catalog_syncs", ["source", "started_at"])


def downgrade() -> None:
    op.drop_index("ix_catalog_syncs_source_started", table_name="catalog_syncs")
    op.drop_table("catalog_syncs")
    op.drop_index("ix_catalog_movies_updated_at", table_name="catalog_movies")
    op.drop_index("ix_catalog_movies_first_seen_at", table_name="catalog_movies")
    op.drop_index("ix_catalog_movies_release_date", table_name="catalog_movies")
    op.drop_table("catalog_movies")
