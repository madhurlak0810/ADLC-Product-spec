"""Repo map: symbols and signatures instead of full files.

TODO: tree-sitter for real parsing across languages. This regex fallback covers py/ts/js so the
pipeline works end to end.
"""

from __future__ import annotations

import re
from pathlib import Path

from adlc.common.tokens import count_tokens, truncate_to_tokens

_PATTERNS = {
    ".py": re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+[A-Za-z_]\w*[^:]*", re.MULTILINE),
    ".ts": re.compile(
        r"^\s*export\s+(?:default\s+)?(?:async\s+)?(?:function|class|interface|type|const)\s+\w+[^{=]*",
        re.MULTILINE,
    ),
}
_PATTERNS[".tsx"] = _PATTERNS[".js"] = _PATTERNS[".ts"]
_SKIP = {"node_modules", ".git", ".venv", "dist", "build", ".next", "__pycache__"}


def build_repo_map(root: str | Path, max_tokens: int = 2000) -> str:
    root = Path(root)
    lines: list[str] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or _SKIP & set(p.parts) or p.suffix not in _PATTERNS:
            continue
        sigs = [
            m.group(0).strip() for m in _PATTERNS[p.suffix].finditer(p.read_text(errors="ignore"))
        ]
        if sigs:
            lines.append(f"{p.relative_to(root)}:")
            lines.extend(f"  {s}" for s in sigs)
    text = "\n".join(lines)
    return text if count_tokens(text) <= max_tokens else truncate_to_tokens(text, max_tokens)
