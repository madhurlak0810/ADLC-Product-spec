"""Fail if any configured secret value appears in log files: `make secret-scan LOGS='a.log b.log'`.

The values searched for are the ones this checkout is configured with (environment and .env,
via adlc.common.config.Settings): every SecretStr setting and every password in a connection URL,
plus anything passed with --value (e.g. a tenant secret a test run wrote to Vault). Values
shorter than 6 characters (the Vault dev token `dev`) are skipped: they match ordinary text.

Exits 1 and prints file:line (never the value) for each hit, 0 if the logs are clean.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from adlc.common.config import load_settings

MIN_LEN = 6


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("logs", nargs="+", type=Path, help="log files to scan ('-' for stdin)")
    ap.add_argument("--value", action="append", default=[], help="another secret to look for")
    args = ap.parse_args(argv)

    settings = load_settings()
    needles = {v for v in [*settings.secret_values(), *args.value] if len(v) >= MIN_LEN}
    if not needles:
        print("no secret values configured; nothing to look for", file=sys.stderr)
        return 0

    hits = 0
    for path in args.logs:
        lines = sys.stdin if str(path) == "-" else path.open(errors="replace")
        with lines:
            for n, line in enumerate(lines, 1):
                if any(v in line for v in needles):
                    print(f"{path}:{n}: contains a secret value")
                    hits += 1
    print(f"scanned {len(args.logs)} file(s) for {len(needles)} secret value(s): {hits} hit(s)")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
