"""Embedding model eval: retrieval over this repository, plus the vector size.

The corpus is the ADLC source tree split into chunks; each query in embeddings/queries.yaml
names the file that answers it. We report recall@5, MRR and the dimension the model returns.
That dimension is what `vector(N)` in migrations/sql/0001_init.sql must become.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass
from typing import Any

import httpx
import yaml

from adlc_bench import BENCH_ROOT, REPO_ROOT

QUERIES_FILE = BENCH_ROOT / "embeddings" / "queries.yaml"
CHUNK_CHARS = 1500


@dataclass
class EmbeddingConfig:
    name: str
    model: str
    base_url: str
    hf_id: str | None = None
    api_key_env: str | None = None
    dimensions: int | None = None  # request a truncated (Matryoshka) size, if supported
    query_prefix: str = ""  # some models want "query: " / an instruction before queries
    batch: int = 32

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EmbeddingConfig:
        return cls(**d)


@dataclass
class EmbeddingResult:
    name: str
    hf_id: str | None
    dimension: int
    recall_at_5: float
    mrr: float
    queries: int
    chunks: int
    seconds: float
    error: str = ""


def corpus() -> list[tuple[str, str]]:
    """(path, chunk) pairs over src/adlc, migrations/sql, infra and skills."""
    out = []
    roots = ["src/adlc", "migrations/sql", "infra", "skills"]
    for r in roots:
        for p in sorted((REPO_ROOT / r).rglob("*")):
            if p.suffix not in {".py", ".sql", ".yaml", ".yml", ".md", ".json", ".tf"}:
                continue
            if "__pycache__" in p.parts or not p.is_file():
                continue
            rel = str(p.relative_to(REPO_ROOT))
            text = p.read_text(errors="replace")
            for i in range(0, max(len(text), 1), CHUNK_CHARS):
                chunk = text[i : i + CHUNK_CHARS].strip()
                if chunk:
                    out.append((rel, f"{rel}\n{chunk}"))
    return out


def queries() -> list[dict[str, str]]:
    return yaml.safe_load(QUERIES_FILE.read_text())["queries"]


def _cos(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def score(
    q_vecs: list[list[float]], expected: list[str], docs: list[tuple[str, list[float]]], k: int = 5
) -> tuple[float, float]:
    """recall@k and MRR, ranking files by their best chunk."""
    hits, rr = 0, 0.0
    for qv, want in zip(q_vecs, expected, strict=True):
        best: dict[str, float] = {}
        for path, dv in docs:
            s = _cos(qv, dv)
            if s > best.get(path, -2.0):
                best[path] = s
        ranked = sorted(best, key=lambda p: -best[p])
        if want in ranked[:k]:
            hits += 1
        if want in ranked:
            rr += 1 / (ranked.index(want) + 1)
    n = len(expected)
    return round(hits / n, 4), round(rr / n, 4)


async def _embed(
    http: httpx.AsyncClient, cfg: EmbeddingConfig, texts: list[str]
) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(0, len(texts), cfg.batch):
        body: dict[str, Any] = {"model": cfg.model, "input": texts[i : i + cfg.batch]}
        if cfg.dimensions:
            body["dimensions"] = cfg.dimensions
        r = await http.post("/embeddings", json=body)
        r.raise_for_status()
        data = sorted(r.json()["data"], key=lambda d: d["index"])
        out.extend(d["embedding"] for d in data)
    return out


async def evaluate(cfg: EmbeddingConfig) -> EmbeddingResult:
    headers = {}
    if cfg.api_key_env and os.environ.get(cfg.api_key_env):
        headers["Authorization"] = f"Bearer {os.environ[cfg.api_key_env]}"
    docs = corpus()
    qs = queries()
    start = time.perf_counter()
    try:
        async with httpx.AsyncClient(
            base_url=cfg.base_url.rstrip("/"), headers=headers, timeout=300
        ) as http:
            d_vecs = await _embed(http, cfg, [t for _, t in docs])
            q_vecs = await _embed(http, cfg, [cfg.query_prefix + q["query"] for q in qs])
    except httpx.HTTPError as e:
        return EmbeddingResult(cfg.name, cfg.hf_id, 0, 0.0, 0.0, len(qs), len(docs), 0.0, str(e))
    recall, mrr = score(
        q_vecs, [q["file"] for q in qs], [(p, v) for (p, _), v in zip(docs, d_vecs, strict=True)]
    )
    return EmbeddingResult(
        cfg.name,
        cfg.hf_id,
        len(d_vecs[0]) if d_vecs else 0,
        recall,
        mrr,
        len(qs),
        len(docs),
        round(time.perf_counter() - start, 2),
    )


def to_json(results: list[EmbeddingResult]) -> list[dict[str, Any]]:
    return [asdict(r) for r in results]
