"""skill evals: results per skill version and model

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-31

The SQL lives in migrations/sql/0005_skill_evals.sql (and .down.sql).
"""

from adlc.common.migrations import run_sql_for

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    run_sql_for(__file__)


def downgrade() -> None:
    run_sql_for(__file__, down=True)
