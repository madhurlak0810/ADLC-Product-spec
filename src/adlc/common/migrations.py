"""Schema migrations: Alembic revisions that each run one raw SQL file.

    python -m adlc.common.migrations upgrade [REV]   # same as `make migrate`
    python -m adlc.common.migrations new NAME        # same as `make migrate-new name=NAME`

A revision migrations/versions/0003_add_foo.py runs migrations/sql/0003_add_foo.sql on upgrade
and migrations/sql/0003_add_foo.down.sql on downgrade.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from alembic.config import Config

ROOT = Path(__file__).resolve().parents[3]
ALEMBIC_INI = ROOT / "alembic.ini"
SQL_DIR = ROOT / "migrations" / "sql"
VERSIONS_DIR = ROOT / "migrations" / "versions"
BOOTSTRAP_SQL = ROOT / "infra" / "postgres" / "init" / "00_roles.sql"


def run_sql_for(revision_file: str, *, down: bool = False) -> None:
    """Run the SQL file paired with a revision module. Called from inside a migration."""
    from alembic import context, op

    stem = Path(revision_file).stem
    path = SQL_DIR / f"{stem}{'.down' if down else ''}.sql"
    if not path.exists():
        raise FileNotFoundError(f"missing migration SQL: {path}")
    sql = path.read_text()
    if context.is_offline_mode():
        op.execute(sql)
        return
    # Hand the whole file to psycopg with no parameters: it then uses the simple query protocol,
    # which allows many statements per call and leaves '%' (as in format('%I')) alone.
    driver_conn = op.get_bind().connection.driver_connection
    assert driver_conn is not None
    driver_conn.execute(sql)


def _config(url: str | None = None) -> Config:
    from alembic.config import Config

    cfg = Config(str(ALEMBIC_INI))
    if url:
        cfg.attributes["url"] = url
    return cfg


def upgrade(url: str | None = None, revision: str = "head") -> None:
    """Apply migrations. `url` is the migration role's URL; defaults to MIGRATION_DATABASE_URL."""
    from alembic import command

    cfg = _config(url)
    if url:
        # Called from code (tests): leave the caller's logging alone.
        cfg.attributes["configure_logger"] = False
    command.upgrade(cfg, revision)


def new(name: str) -> tuple[Path, Path, Path]:
    """Create the next numbered revision plus empty up and down SQL files."""
    from alembic import command

    if not re.fullmatch(r"[a-z0-9_]+", name):
        raise SystemExit("name must be lower_snake_case, e.g. add_run_index")
    numbers = [
        int(m.group(1)) for p in VERSIONS_DIR.glob("*.py") if (m := re.match(r"(\d+)_", p.name))
    ]
    rev_id = f"{max(numbers, default=0) + 1:04d}"
    script = command.revision(_config(), message=name, rev_id=rev_id)
    assert script is not None and not isinstance(script, list)
    stem = Path(script.path).stem
    up, down = SQL_DIR / f"{stem}.sql", SQL_DIR / f"{stem}.down.sql"
    up.write_text(f"-- {rev_id}: {name}\n")
    down.write_text(f"-- Reverts {rev_id}: {name}\n")
    return Path(script.path), up, down


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m adlc.common.migrations")
    sub = parser.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("upgrade", help="apply migrations (default: to head)")
    up.add_argument("revision", nargs="?", default="head")
    mk = sub.add_parser("new", help="create the next revision and its SQL files")
    mk.add_argument("name")
    args = parser.parse_args(argv)
    if args.cmd == "upgrade":
        upgrade(revision=args.revision)
    else:
        for path in new(args.name):
            print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
