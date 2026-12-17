"""${message}

Revision ID: ${up_revision}
Revises: ${down_revision | comma,n}
Create Date: ${create_date}

The SQL lives in migrations/sql/<this file's name>.sql (and .down.sql).
"""

from adlc.common.migrations import run_sql_for

revision = ${repr(up_revision)}
down_revision = ${repr(down_revision)}
branch_labels = ${repr(branch_labels)}
depends_on = ${repr(depends_on)}


def upgrade() -> None:
    run_sql_for(__file__)


def downgrade() -> None:
    run_sql_for(__file__, down=True)
