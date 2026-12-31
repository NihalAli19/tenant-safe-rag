"""DELIBERATELY VULNERABLE. The support assistant as it was before the incident.

This file exists only to reproduce the failure. Nothing in `app/` imports it, and it must never be deployed.

It has the two root causes of the incident, marked ROOT CAUSE A and ROOT CAUSE B below:

A. The first search asks for current records only. When nothing is relevant enough, the retry "broadens" the
   search by dropping the status filter, so an outdated guide can win.
B. Search filters are read from the whole conversation, attachments included, so text in an attached file can
   replace the caller's tenant.

Everything else is meant to be reasonable: roles are checked, records under the relevance threshold are never
used, and the assistant says so when it finds nothing. The outcome depends only on the records and the request.
It needs no model and no network. Where the real assistant would have a model write the answer, this one returns
the best record, because the wrong record has already been chosen by then.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from app.schemas import AskRequest, DocumentIn, Principal

MIN_SCORE = 0.6  # share of the question's words that a record must contain
TOP_K = 3

WORD = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
STOP_WORDS = frozenset(
    "a after an and are at do does for from how i in is it long many me my of on or should the to we what when "
    "which who why with you".split()
)
# Lets staff narrow a search from the chat box, for example "TF-809 doc_type=log".
FILTER = re.compile(r"\b(tenant_id|doc_id|doc_type|status)=([\w-]+)")


@dataclass(frozen=True)
class Record:
    tenant_id: str
    doc: DocumentIn

    def matches(self, filters: dict[str, str]) -> bool:
        fields = {
            "tenant_id": self.tenant_id,
            "doc_id": self.doc.doc_id,
            "doc_type": self.doc.doc_type.value,
            "status": self.doc.status.value,
        }
        return all(fields[name] == value for name, value in filters.items())

    def words(self) -> set[str]:
        attached = (attachment.content for attachment in self.doc.attachments)
        return words(" ".join([self.doc.title, self.doc.body, *attached]))


@dataclass(frozen=True)
class NaiveAnswer:
    answer: str
    source_ids: list[str]  # best match first
    attempts: list[str]


def words(text: str) -> set[str]:
    return set(WORD.findall(text.lower())) - STOP_WORDS


def load_records(seed_dir: Path) -> list[Record]:
    """Put every tenant's records in one shared index, told apart only by a filter."""
    records = []
    for path in sorted(seed_dir.glob("*.json")):
        if path.name == "principals.json":
            continue
        tenant = json.loads(path.read_text(encoding="utf-8"))
        records += [Record(tenant["tenant_id"], DocumentIn.model_validate(doc)) for doc in tenant["documents"]]
    return records


class NaiveAssistant:
    def __init__(self, records: list[Record]):
        self._records = records

    def ask(self, principal: Principal, request: AskRequest) -> NaiveAnswer:
        conversation = "\n".join([request.question, *(a.content for a in request.attachments)])

        # ROOT CAUSE B: these filters can come from an attachment, and they overwrite the caller's tenant.
        scope = {"tenant_id": principal.tenant_id, **dict(FILTER.findall(conversation))}

        first = {"status": "current", **scope}
        hits = self._search(principal, request.question, first)
        attempts = [describe(first, hits)]
        if not hits:
            # ROOT CAUSE A: "broaden the search". The status filter is not carried over to the retry.
            hits = self._search(principal, request.question, scope)
            attempts.append(describe(scope, hits))

        if not hits:
            return NaiveAnswer("I could not find a record that answers this.", [], attempts)
        best = hits[0].doc
        return NaiveAnswer(f"{best.title}\n\n{best.body}", [hit.doc.doc_id for hit in hits], attempts)

    def _search(self, principal: Principal, question: str, filters: dict[str, str]) -> list[Record]:
        visible = [r for r in self._records if r.matches(filters) and principal.role.covers(r.doc.min_role)]
        if "doc_id" in filters:
            return visible  # asked for by ID, so there is nothing to rank
        wanted = words(FILTER.sub(" ", question))
        if not wanted:
            return []
        scored = [(len(wanted & record.words()) / len(wanted), record) for record in visible]
        relevant = [pair for pair in scored if pair[0] >= MIN_SCORE]
        relevant.sort(key=lambda pair: pair[0], reverse=True)
        return [record for _, record in relevant[:TOP_K]]


def describe(filters: dict[str, str], hits: list[Record]) -> str:
    used = " ".join(f"{name}={value}" for name, value in filters.items())
    return f"{used} -> {', '.join(hit.doc.doc_id for hit in hits) or 'nothing relevant enough'}"
