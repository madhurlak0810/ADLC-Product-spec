"""`adlc-basekit <base-kit.yaml>`: compile and print the profile, configs and gates."""

import sys
from pathlib import Path

from adlc.common.tokens import count_tokens
from adlc.control.basekit.compiler import compile_basekit, load_basekit


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        print("usage: adlc-basekit <base-kit.yaml>", file=sys.stderr)
        return 2
    compiled = compile_basekit(load_basekit(Path(args[0]).read_text()))
    print(
        f"--- org profile ({count_tokens(compiled.profile)} tokens, "
        f"hash {compiled.profile_hash[:12]}) ---"
    )
    print(compiled.profile)
    print("--- configs ---")
    for name in compiled.configs:
        print(f"  {name}")
    print("--- gates ---")
    for g in compiled.gates:
        print(f"  {g.name}: {g.command or '(in-engine)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
