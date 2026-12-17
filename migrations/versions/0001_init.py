"""init: baseline data model with row-level security

Revision ID: 0001
Revises:
Create Date: 2026-12-16

The SQL lives in migrations/sql/0001_init.sql. There is no down migration for the baseline.
"""

from adlc.common.migrations import run_sql_for

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    run_sql_for(__file__)


def downgrade() -> None:
    raise NotImplementedError("The baseline cannot be downgraded; drop the database instead.")
