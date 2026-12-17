"""app role grants

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-16

The SQL lives in migrations/sql/0002_app_role_grants.sql (and .down.sql).
"""

from adlc.common.migrations import run_sql_for

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    run_sql_for(__file__)


def downgrade() -> None:
    run_sql_for(__file__, down=True)
