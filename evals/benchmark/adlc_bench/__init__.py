"""P0-02 model benchmark: quality, serving throughput, cost, embeddings and licences.

Run everything with `make benchmark`; see evals/benchmark/README.md.
"""

from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCH_ROOT.parents[1]
