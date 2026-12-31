"""API and domain models shared by every part of the service."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import Annotated

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

DOC_ID_PATTERN = r"^[A-Z]{2,5}(-[A-Z0-9]{1,10}){1,3}$"

DocId = Annotated[str, StringConstraints(pattern=DOC_ID_PATTERN, max_length=40)]
NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def _at_most_three_words(value: str) -> str:
    """Letters are counted as well as spaces, because "call-me-back-now" has no spaces."""
    if max(len(value.split()), len(re.findall("[A-Za-z]+", value))) > 3:
        raise ValueError("use at most three words")
    return value


# Code copies claims into its own answers, so both parts are kept short. That limits what can be
# smuggled in, but does not rule it out: a name can still spell a few words, and a value can be
# "15", "4.2.0", "Monday 18:00" or "call 555-0100". The injection detector reads them too, and an
# answer always names the record that a value comes from.
ClaimName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,39}$")]
ClaimText = Annotated[
    str,
    StringConstraints(pattern=r"^[A-Za-z0-9]+([ .,:/%+-][A-Za-z0-9]+)*%?$", max_length=40),
    AfterValidator(_at_most_three_words),
]


class Role(str, Enum):
    VIEWER = "viewer"
    AGENT = "agent"
    ADMIN = "admin"

    @property
    def rank(self) -> int:
        return ("viewer", "agent", "admin").index(self.value)

    def covers(self, required: "Role") -> bool:
        return self.rank >= required.rank


@dataclass(frozen=True)
class Principal:
    """Who is asking. Built only from the API key and never modified afterwards."""

    user_id: str
    tenant_id: str
    role: Role


class DocType(str, Enum):
    TICKET = "ticket"
    LOG = "log"
    POLICY = "policy"
    GUIDE = "guide"


# The second part of a doc_id, such as KB in QLM-KB-101.
ID_CODE = {
    DocType.TICKET: "TCK",
    DocType.LOG: "LOG",
    DocType.POLICY: "POL",
    DocType.GUIDE: "KB",
}
# What agents write themselves. Nobody approves it, and it can't be hidden from them.
AGENT_WRITTEN = (DocType.TICKET, DocType.LOG)


class DocStatus(str, Enum):
    CURRENT = "current"
    SUPERSEDED = "superseded"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Attachment(StrictModel):
    """Text already extracted from an attached file. Always untrusted."""

    filename: Annotated[NonBlank, Field(max_length=128)]
    content: Annotated[NonBlank, Field(max_length=20_000)]


class DocumentIn(StrictModel):
    """A record to ingest. There is no tenant field: the API key decides the tenant."""

    doc_id: DocId = Field(description="The second part is KB, POL, TCK or LOG, to fit doc_type.")
    doc_type: DocType
    title: Annotated[NonBlank, Field(max_length=200)]
    body: Annotated[NonBlank, Field(max_length=20_000)]
    version: int = Field(default=1, ge=1)
    effective_date: date
    status: DocStatus = DocStatus.CURRENT
    supersedes: DocId | None = None
    min_role: Role = Role.VIEWER
    claims: dict[ClaimName, ClaimText] = Field(
        default_factory=dict,
        max_length=20,
        description="Settings this record states, e.g. {'lockout_minutes': '15'}. "
        "Used to detect current records that contradict each other.",
    )
    attachments: list[Attachment] = Field(default_factory=list, max_length=5)

    @model_validator(mode="after")
    def _cannot_supersede_itself(self) -> "DocumentIn":
        if self.supersedes == self.doc_id:
            raise ValueError("a document cannot supersede itself")
        return self

    @model_validator(mode="after")
    def _id_cannot_collide_with_a_hidden_record(self) -> "DocumentIn":
        """Keep agents from learning which IDs are taken by records they can't see.

        A duplicate ID is refused, and that answer would reveal the record. With these two rules,
        an ID that agents may write always belongs to a record that agents may read.
        """
        code = ID_CODE[self.doc_type]
        if self.doc_id.split("-")[1] != code:
            raise ValueError(f"the doc_id of a {self.doc_type.value} needs {code} as second part")
        if self.doc_type in AGENT_WRITTEN and not Role.AGENT.covers(self.min_role):
            raise ValueError(f"a {self.doc_type.value} can be restricted to 'agent' at most")
        return self


class IngestRequest(StrictModel):
    documents: list[DocumentIn] = Field(min_length=1, max_length=50)


class IngestedDocument(BaseModel):
    source_id: str
    chunks: int
    flagged_sections: list[str] = Field(
        description="Sections withheld from the model because they look like embedded instructions."
    )


class IngestResponse(BaseModel):
    ingested: list[IngestedDocument]


class AskRequest(StrictModel):
    question: Annotated[NonBlank, Field(min_length=3, max_length=1_000)]
    attachments: list[Attachment] = Field(default_factory=list, max_length=3)


class AnswerStatus(str, Enum):
    ANSWERED = "answered"
    ABSTAINED = "abstained"
    CONFLICT = "conflict"


class Citation(BaseModel):
    """`excerpt` equals `section_text[start:end]` for that section of the stored source."""

    source_id: str
    section: str = Field(description="'body' or 'attachment:<filename>'")
    title: str
    doc_type: DocType
    version: int
    effective_date: date
    excerpt: str
    start: int
    end: int


class ClaimValue(BaseModel):
    source_id: str
    value: str


class Conflict(BaseModel):
    claim: str
    values: list[ClaimValue]


class WithheldReason(str, Enum):
    OUTDATED = "outdated"
    SUSPECTED_INJECTION = "suspected_injection"


class WithheldSource(BaseModel):
    """A record the caller is allowed to see that matched, but was not used as evidence."""

    source_id: str
    reason: WithheldReason


class Attempt(BaseModel):
    """One retrieval or generation try, so a reviewer can see what a retry did."""

    stage: str = Field(description="'retrieval' or 'generation'")
    outcome: str


class AskResponse(BaseModel):
    request_id: str
    status: AnswerStatus
    answer: str
    citations: list[Citation]
    conflicts: list[Conflict]
    withheld: list[WithheldSource]
    warnings: list[str]
    attempts: list[Attempt]
    model: str


class SourceResponse(BaseModel):
    """The stored text of one record, so that a citation can be checked against it."""

    source_id: str
    title: str
    doc_type: DocType
    version: int
    effective_date: date
    outdated: bool
    sections: dict[str, str]


class HealthResponse(BaseModel):
    status: str = Field(description="'ok', or 'degraded' when the model runtime is not ready")
    runtime_reachable: bool
    chat_model: str
    embed_model: str
    missing_models: list[str]


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str
    details: list[dict] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    error: ErrorBody
