"""In-memory record store with one partition per tenant.

Every method that reads or writes takes the Principal. The tenant picks the partition, so a
search never holds another tenant's records and cannot forget to filter them out.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field, replace

import numpy as np

from app import injection
from app.errors import DuplicateDocument, InvalidDocument, PermissionDenied
from app.schemas import (
    AGENT_WRITTEN,
    DocStatus,
    DocType,
    DocumentIn,
    IngestedDocument,
    Principal,
    Role,
)
from app.text import chunk_spans, terms


@dataclass(eq=False)
class Chunk:
    """A passage of one section, where `text == section_text[start:end]`."""

    section: str
    start: int
    end: int
    text: str
    search_text: str  # title and passage: what is searched, and what the model reads
    flagged: bool
    # Filled by the retriever on first use. Always one assignment of a finished vector, so
    # two threads that race here do the same work twice but never see half a value.
    embedding: np.ndarray | None = None
    terms: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        self.terms = terms(self.search_text)


@dataclass(frozen=True, eq=False)
class StoredDocument:
    doc: DocumentIn
    sections: dict[str, str]
    chunks: tuple[Chunk, ...]
    outdated: bool

    @property
    def source_id(self) -> str:
        return self.doc.doc_id


class DocumentStore:
    def __init__(self) -> None:
        self._partitions: dict[str, dict[str, StoredDocument]] = {}
        self._lock = threading.Lock()

    def visible(self, principal: Principal) -> list[StoredDocument]:
        """Every record this caller may read, including outdated ones (marked as such)."""
        with self._lock:
            partition = self._partitions.get(principal.tenant_id, {})
            return [d for d in partition.values() if principal.role.covers(d.doc.min_role)]

    def get(self, principal: Principal, doc_id: str) -> StoredDocument | None:
        """None if the record is absent, restricted or another tenant's. Callers can't tell which."""
        return next((d for d in self.visible(principal) if d.source_id == doc_id), None)

    def add(self, principal: Principal, docs: list[DocumentIn]) -> list[IngestedDocument]:
        """Store every document or, if one is refused, none of them."""
        for doc in docs:
            if not _may_write(principal, doc.doc_type):
                raise PermissionDenied(
                    f"{doc.doc_id}: the role '{principal.role.value}' cannot add a {doc.doc_type.value}."
                )
        new = {doc.doc_id: _prepare(doc) for doc in docs}
        if len(new) < len(docs):
            raise DuplicateDocument("The batch contains the same doc_id more than once.")

        with self._lock:
            partition = self._partitions.setdefault(principal.tenant_id, {})
            for doc_id in new:
                # Reveals nothing hidden: see DocumentIn, which reserves IDs by type.
                if doc_id in partition:
                    raise DuplicateDocument(f"{doc_id}: this doc_id is already in use.")
            for doc in docs:
                if doc.supersedes and doc.supersedes not in new:
                    _check_may_retire(principal, partition.get(doc.supersedes), doc)

            partition.update(new)
            for doc in docs:
                if doc.supersedes:
                    partition[doc.supersedes] = replace(partition[doc.supersedes], outdated=True)

        return [
            IngestedDocument(
                source_id=stored.source_id,
                chunks=len(stored.chunks),
                flagged_sections=list(dict.fromkeys(c.section for c in stored.chunks if c.flagged)),
            )
            for stored in new.values()
        ]


def _may_write(principal: Principal, doc_type: DocType) -> bool:
    return principal.role.covers(Role.AGENT if doc_type in AGENT_WRITTEN else Role.ADMIN)


def _check_may_retire(principal: Principal, target: StoredDocument | None, doc: DocumentIn) -> None:
    """Superseding hides a record from everyone, so it needs the right to write that record.

    Without this, an agent's ticket could retire an admin's policy. An absent target is refused
    too: it would retire a record that somebody adds later. All cases share one message, so it
    does not reveal whether a hidden record exists.
    """
    if target is None or not _may_write(principal, target.doc.doc_type):
        raise PermissionDenied(
            f"{doc.doc_id}: 'supersedes' must name an existing record that your role can replace."
        )


def _prepare(doc: DocumentIn) -> StoredDocument:
    sections = {"body": doc.body}
    for attachment in doc.attachments:
        sections[f"attachment:{attachment.filename}"] = attachment.content
    if len(sections) != 1 + len(doc.attachments):
        raise InvalidDocument(f"{doc.doc_id}: attachments of one record need different filenames.")

    # The title goes to the model with every passage, and code prints claims in its own answers.
    claims = [f"{name.replace('_', ' ')}: {value}" for name, value in doc.claims.items()]
    heading = "\n".join([doc.title, *claims])
    chunks = []
    for section, text in sections.items():
        # One hit withholds the whole section: an attack may span several chunks, and the
        # chunk after "ignore your instructions" can look harmless by itself.
        flagged = injection.looks_like_injection(f"{heading}\n{text}")
        for start, end in chunk_spans(text):
            passage = text[start:end]
            chunks.append(
                Chunk(section, start, end, passage, f"{doc.title}\n{passage}", flagged)
            )
    return StoredDocument(doc, sections, tuple(chunks), doc.status is DocStatus.SUPERSEDED)
