"""skill registry: package digest, description, explicit immutability

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-31

The SQL lives in migrations/sql/0004_skill_registry.sql (and .down.sql).
"""

from adlc.common.migrations import run_sql_for

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    run_sql_for(__file__)


def downgrade() -> None:
    run_sql_for(__file__, down=True)
