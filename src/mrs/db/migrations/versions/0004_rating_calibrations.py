"""Calibration from external 1–10 ratings to the app's 1–5 scale."""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "rating_calibrations",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("source", sa.String(16), nullable=False),
        sa.Column("fitted_at", sa.DateTime(), nullable=False),
        sa.Column("n_pairs", sa.Integer(), nullable=False),
        sa.Column("knots", sa.JSON(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("rating_calibrations")
