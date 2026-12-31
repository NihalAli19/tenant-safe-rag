"""Checks made by code, not by the model: is the reply backed by evidence, do records disagree?"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

from app.retrieval import Match
from app.schemas import Citation, ClaimValue, Conflict
from app.store import Chunk, StoredDocument
from app.text import normalise, rewrite_query, terms

# Record IDs (QLM-KB-101) and error codes (TF-809) have the same shape, so both get one rule.
_CODE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{2,5}(?:-[A-Za-z0-9]{1,10}){1,3}(?![A-Za-z0-9])")
# Spelled-out numbers count as well, except "one", which is mostly a pronoun.
_NUMBER = re.compile(
    r"\d+(?:[.,:]\d+)*|\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen"
    r"|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty"
    r"|seventy|eighty|ninety|hundred|thousand)\b"
)
_SENTENCE_END = re.compile(r"(?<!\d)[.!?:;](?=\s)|\n")
_LIST_MARKER = re.compile(r"(?:(?<=\s)|^)(\d{1,2})[.)](?=\s)")
# Share of a sentence's words that must come from the cited evidence. Answers that stick to it
# reach 0.8 or more. Invented steps such as "enter your credentials" stay far below. The question
# does not count here, because repeating it is not an answer.
MIN_BACKED_WORDS = 0.5
# Words in a claim name that say how it is measured, not what it is about.
_MEASURE_WORDS = terms("seconds minutes hours days weeks months count number max min maximum minimum limit")


class ModelReply(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    supported: bool
    # The constraint is there for its side effect: a plain `str` would let a lone surrogate
    # through, which can't be sent as JSON later.
    answer: Annotated[str, StringConstraints(min_length=0)]
    source_ids: list[str]


def drop_last_sentence(answer: str) -> str:
    """For an answer that hit the length limit, so that it doesn't end with half a step."""
    ends = [m.start() + 1 for m in _SENTENCE_END.finditer(answer) if m[0] in ".!?"]
    return answer[: ends[-1]] if ends else ""


def find_problem(reply: ModelReply, evidence: list[Match], question: str) -> str | None:
    """Why a reply can't be trusted, as a fixed label that is safe to log and return. None if fine.

    An ID or code in the answer must occur in the cited evidence or the question. It is not
    looked up in the store: the outcome would then depend on whether a hidden record exists.

    These are checks on words, not on meaning. An answer made of the right words can still twist
    what the evidence says, or repeat evidence that does not answer the question.
    """
    allowed = {match.source_id for match in evidence}
    cited = set(reply.source_ids)
    if not reply.answer.strip():
        return "empty_answer"
    if not cited:
        return "no_source"
    if not cited <= allowed:
        return "unknown_source"

    cited_text = " ".join(m.chunk.search_text for m in evidence if m.source_id in cited)
    backing = normalise(f"{question} {cited_text}")
    if not _codes(normalise(reply.answer)) <= _codes(backing) | allowed:
        return "unsupported_code"
    answer = _CODE.sub(lambda m: "" if m[0].upper() in allowed else m[0], normalise(reply.answer))
    if not _numbers(_drop_list_markers(answer)) <= _numbers(backing):
        return "unsupported_number"
    cited_words = terms(cited_text)
    if not terms(reply.answer) & cited_words:  # a bare "Yes." can't be checked
        return "unsupported_statement"
    for sentence in _SENTENCE_END.split(reply.answer):
        words = terms(sentence)
        if len(words & cited_words) < MIN_BACKED_WORDS * len(words):
            return "unsupported_statement"
    return None


def used_sources(reply: ModelReply, evidence: list[Match]) -> set[str]:
    """The cited sources without those that add nothing to the answer.

    A small model likes to list every source it saw. One is dropped if the others contain all the
    words of the answer that it does, so everything that find_problem() checked is still backed.
    """
    answer = terms(reply.answer)
    shared: dict[str, frozenset[str]] = {}
    for match in evidence:
        if match.source_id in reply.source_ids:
            found = shared.get(match.source_id, frozenset())
            shared[match.source_id] = found | (answer & match.chunk.terms)
    # Least useful first and, between equals, the one that retrieval ranked lower.
    for source_id in sorted(reversed(shared), key=lambda s: len(shared[s])):
        others = [words for other, words in shared.items() if other != source_id]
        if others and shared[source_id] <= frozenset().union(*others):
            del shared[source_id]
    return set(shared)


def _codes(text: str) -> set[str]:
    """In any letter case, but without ordinary words such as "up-to-date"."""
    return {
        code.upper()
        for code in _CODE.findall(text)
        if code.isupper() or any(ch.isdigit() for ch in code)
    }


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").lstrip("0") or "0" for n in _NUMBER.findall(text.lower())}


def _drop_list_markers(answer: str) -> str:
    """Remove "1." "2." "3." when they count up from one. Any other number is a claim."""
    expected = 1

    def drop(marker: re.Match[str]) -> str:
        nonlocal expected
        if int(marker[1]) != expected:
            return marker[0]
        expected += 1
        return ""

    return _LIST_MARKER.sub(drop, answer)


def cite(document: StoredDocument, chunk: Chunk) -> Citation:
    """The excerpt is cut from the stored text here, so a model can't misquote a source."""
    doc = document.doc
    return Citation(
        source_id=doc.doc_id,
        section=chunk.section,
        title=doc.title,
        doc_type=doc.doc_type,
        version=doc.version,
        effective_date=doc.effective_date,
        excerpt=document.sections[chunk.section][chunk.start : chunk.end],
        start=chunk.start,
        end=chunk.end,
    )


@dataclass(frozen=True)
class Dispute:
    """Current records that state different values for the same claim."""

    conflict: Conflict
    citations: list[Citation]
    on_topic: bool

    def is_touched_by(self, reply: ModelReply) -> bool:
        """Whether the answer states one of the disputed values and cites a record that does too.

        This catches questions that touch the claim in words of their own, such as "How long until
        I can sign in again?" for lockout_minutes. The value may also stand there for another
        reason. Showing both records is the safe way to be wrong.
        """
        return any(
            value.source_id in reply.source_ids and _states(reply.answer, value.value)
            for value in self.conflict.values
        )

    def __str__(self) -> str:
        said = ", ".join(f"{v.source_id} says {v.value}" for v in self.conflict.values)
        return f"Current records disagree on {self.conflict.claim.replace('_', ' ')}: {said}."


def find_disputes(
    evidence: list[Match], records: list[StoredDocument], question: str
) -> list[Dispute]:
    """Compare the claims of the retrieved records with all `records` that the caller may see.

    The evidence alone is not enough. A second policy may be worded so differently that it misses
    the relevance gate, and the caller would get one side without a hint of the other. `records`
    must come from DocumentStore.visible(), so that a hidden record can't cause a dispute.
    """
    claims = dict.fromkeys(claim for match in evidence for claim in match.document.doc.claims)
    question_terms = terms(question) | terms(rewrite_query(question))
    disputes = []
    for claim in claims:
        stated = [
            (record, passage)
            for record in records
            if (passage := _passage_stating(record, claim))
        ]
        values = [
            ClaimValue(source_id=record.source_id, value=record.doc.claims[claim])
            for record, _ in stated
        ]
        if len({value.value.lower() for value in values}) < 2:
            continue
        claim_terms = terms(claim.replace("_", " "))
        topic = claim_terms - _MEASURE_WORDS or claim_terms
        disputes.append(
            Dispute(
                conflict=Conflict(claim=claim, values=values),
                citations=[cite(record, passage) for record, passage in stated],
                on_topic=bool(topic & question_terms),
            )
        )
    return disputes


def _passage_stating(record: StoredDocument, claim: str) -> Chunk | None:
    """Where a current record states its value for `claim`. The claim alone does not count."""
    if record.outdated or claim not in record.doc.claims:
        return None
    value = record.doc.claims[claim]
    return next((c for c in record.chunks if not c.flagged and _states(c.text, value)), None)


def _states(text: str, value: str) -> bool:
    """Whether `value` occurs by itself, so that 15 is not found in 2026-03-15 or 15.5."""
    value = re.escape(value.lower())
    return bool(re.search(rf"(?<![\w.-]){value}(?!\w|[.-]\d)", text.lower()))
