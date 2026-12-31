"""model endpoint routing columns, platform endpoints, change notifications

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-31

The SQL lives in migrations/sql/0003_model_endpoint_routing.sql (and .down.sql).
"""

from adlc.common.migrations import run_sql_for

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    run_sql_for(__file__)


def downgrade() -> None:
    run_sql_for(__file__, down=True)
