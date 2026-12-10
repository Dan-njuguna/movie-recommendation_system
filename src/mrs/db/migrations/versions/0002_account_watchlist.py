"""Add account preferences and watchlists."""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("users", sa.Column("display_name", sa.String(40), nullable=True))
    op.add_column("users", sa.Column("favorite_genres", sa.JSON(), nullable=True))
    op.create_table(
        "watchlist_items",
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("movie_id", sa.Integer(), primary_key=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("watchlist_items")
    with op.batch_alter_table("users") as batch:
        batch.drop_column("favorite_genres")
        batch.drop_column("display_name")
