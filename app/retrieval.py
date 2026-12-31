"""Hybrid search over the records one caller may read."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from app.config import Settings
from app.llm import ModelRuntime
from app.schemas import Principal, WithheldReason, WithheldSource
from app.store import Chunk, DocumentStore, StoredDocument
from app.text import terms

# Equal parts meaning (cosine) and exact words. Embeddings blur codes: TF-809 and TF-890 look
# almost the same to them, while a support question usually turns on that one token.
SEMANTIC_WEIGHT = 0.5
# For the same reason a code counts for more than a word. It works both ways: a question about a
# code that no record mentions scores low, however familiar the rest of it sounds.
CODE_BOOST = 3
# Small enough to finish within the request timeout on a busy CPU.
EMBED_BATCH = 32
# Stops one long record from filling every slot and hiding a second one that contradicts it.
MAX_CHUNKS_PER_DOCUMENT = 2


@dataclass(frozen=True, eq=False)
class Match:
    document: StoredDocument
    chunk: Chunk
    score: float

    @property
    def source_id(self) -> str:
        return self.document.source_id


@dataclass(frozen=True)
class RetrievalResult:
    evidence: list[Match]
    withheld: list[WithheldSource]


class Retriever:
    def __init__(self, store: DocumentStore, runtime: ModelRuntime, settings: Settings) -> None:
        self._store = store
        self._runtime = runtime
        self._settings = settings

    def search(self, principal: Principal, query: str) -> RetrievalResult:
        """Rank what the caller may see and keep what is relevant, current and not suspicious.

        There is deliberately no argument to relax a filter: the bug behind the incident was a
        retry that searched again with fewer of them.
        """
        candidates = [
            (document, chunk)
            for document in self._store.visible(principal)
            for chunk in document.chunks
        ]
        if not candidates:
            return RetrievalResult([], [])
        scores = self._score(query, [chunk for _, chunk in candidates])
        matches = [
            Match(document, chunk, score)
            for (document, chunk), score in zip(candidates, scores)
            if score >= self._settings.min_score
        ]
        matches.sort(key=lambda match: match.score, reverse=True)

        withheld: dict[str, WithheldReason] = {}
        usable: list[Match] = []
        for match in matches:
            if match.document.outdated:
                withheld[match.source_id] = WithheldReason.OUTDATED
            elif match.chunk.flagged:
                withheld[match.source_id] = WithheldReason.SUSPECTED_INJECTION
            else:
                usable.append(match)
        return RetrievalResult(
            evidence=self._select(usable),
            withheld=[WithheldSource(source_id=s, reason=r) for s, r in withheld.items()],
        )

    def _select(self, ranked: list[Match]) -> list[Match]:
        selected: dict[str, list[Match]] = {}  # in order of each record's best passage
        slots = self._settings.top_k
        for match in ranked:
            passages = selected.get(match.source_id, [])
            if slots and len(passages) < MAX_CHUNKS_PER_DOCUMENT:
                selected[match.source_id] = [*passages, match]
                slots -= 1
        # Passages of one record go back into reading order, so numbered steps stay in order.
        return [
            match
            for passages in selected.values()
            for match in sorted(passages, key=lambda m: m.document.chunks.index(m.chunk))
        ]

    def _score(self, query: str, chunks: list[Chunk]) -> list[float]:
        missing = [chunk for chunk in chunks if chunk.embedding is None]
        for start in range(0, len(missing), EMBED_BATCH):
            # Every finished batch is kept, so that a timeout does not mean starting over.
            batch = missing[start : start + EMBED_BATCH]
            vectors = self._runtime.embed([chunk.search_text for chunk in batch])
            for chunk, vector in zip(batch, vectors):
                chunk.embedding = vector
        query_vector = self._runtime.embed([query])[0]
        cosine = np.clip(np.stack([chunk.embedding for chunk in chunks]) @ query_vector, 0, 1)
        coverage = _term_coverage(terms(query), chunks)
        return [
            float(SEMANTIC_WEIGHT * c + (1 - SEMANTIC_WEIGHT) * w)
            for c, w in zip(cosine, coverage)
        ]


def _term_coverage(query_terms: frozenset[str], chunks: list[Chunk]) -> list[float]:
    """Share of the query's terms found in each chunk, where rare terms weigh more.

    Rarity is counted over `chunks`, which holds only what the caller may read. Counting over the
    whole store would let scores hint at words in other tenants' or restricted records.
    """
    frequency = Counter(term for chunk in chunks for term in chunk.terms & query_terms)
    weight = {
        term: math.log(1 + len(chunks) / (1 + frequency[term]))
        * (CODE_BOOST if _is_code(term) else 1)
        for term in query_terms
    }
    total = sum(weight.values())
    if not total:
        return [0.0] * len(chunks)
    return [sum(weight[term] for term in chunk.terms & query_terms) / total for chunk in chunks]


def _is_code(term: str) -> bool:
    return any(ch.isdigit() for ch in term) and any(ch.isalpha() for ch in term)
