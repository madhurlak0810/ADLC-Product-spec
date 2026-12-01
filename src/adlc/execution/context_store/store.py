"""Context store: specs, decisions and lessons with tags; repo map and embeddings.

Production: Postgres + pgvector, per-tenant namespaces, RLS on tenant_id.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from adlc.common.tokens import count_tokens


@dataclass
class ContextDoc:
    id: str
    tenant_id: str
    kind: str  # requirement | spec | adr | plan | lesson | decision
    tags: dict[str, list[str]]  # {"component": ["invoices"], "domain": ["finance"]}
    text: str
    score: float = 0.0

    @property
    def tokens(self) -> int:
        return count_tokens(self.text)


class ContextStore(Protocol):
    def retrieve(
        self, tenant_id: str, query: str, tags: dict[str, list[str]], top_k: int, max_tokens: int
    ) -> list[ContextDoc]: ...

    def put(self, doc: ContextDoc) -> None: ...


@dataclass
class InMemoryContextStore:
    docs: list[ContextDoc] = field(default_factory=list)

    def put(self, doc: ContextDoc) -> None:
        self.docs.append(doc)

    def retrieve(
        self, tenant_id: str, query: str, tags: dict[str, list[str]], top_k: int, max_tokens: int
    ) -> list[ContextDoc]:
        """Tag-scoped retrieval under a token cap. Real impl: tag filter then pgvector ANN."""
        q = set(query.lower().split())
        scored = []
        for d in self.docs:
            if d.tenant_id != tenant_id:
                continue
            tag_hits = sum(len(set(d.tags.get(k, [])) & set(v)) for k, v in tags.items())
            if tags and tag_hits == 0:
                continue
            overlap = len(q & set(d.text.lower().split()))
            scored.append((tag_hits * 2 + overlap, d))
        scored.sort(key=lambda x: -x[0])
        out, used = [], 0
        for score, d in scored[:top_k]:
            if used + d.tokens > max_tokens:
                continue
            used += d.tokens
            out.append(ContextDoc(**{**d.__dict__, "score": float(score)}))
        return out
