"""Answers one question: retrieve, check for contradictions, generate, verify.

The Principal is passed unchanged to every attempt. A retry can change the wording of the search
or ask the model again, but it cannot widen what is searched.
"""

from __future__ import annotations

import secrets

from pydantic import ValidationError

from app import injection
from app.audit import security_event
from app.config import Settings
from app.grounding import (
    Dispute,
    ModelReply,
    cite,
    drop_last_sentence,
    find_disputes,
    find_problem,
    used_sources,
)
from app.llm import ModelOutputError, ModelRuntime, ModelUnavailable
from app.prompts import (
    MAX_ANSWER_CHARS,
    MAX_ATTACHMENT_CHARS,
    RETRY_NOTE,
    SYSTEM_PROMPT,
    build_prompt,
    reply_schema,
)
from app.retrieval import Match, RetrievalResult, Retriever
from app.schemas import (
    AGENT_WRITTEN,
    AnswerStatus,
    AskRequest,
    AskResponse,
    Attachment,
    Attempt,
    Principal,
    WithheldReason,
)
from app.store import DocumentStore
from app.text import rewrite_query

MAX_ATTEMPTS = 2  # per stage

NO_EVIDENCE = "I found no current record available to you that answers this question."
UNVERIFIED = "I could not produce an answer that your records support, so I am not giving one."
SHORTENED = "The answer was shortened. Read the cited sources for the rest."
NOT_APPROVED = "This comes from tickets or logs only, not from an approved guide or policy."
CONFLICT_NOT_APPROVED = (
    "At least one of these records is a ticket or log, not an approved guide or policy."
)


class SupportAssistant:
    def __init__(self, store: DocumentStore, runtime: ModelRuntime, settings: Settings) -> None:
        self._store = store
        self._retriever = Retriever(store, runtime, settings)
        self._runtime = runtime
        self._model = settings.chat_model

    def ask(self, principal: Principal, request: AskRequest, request_id: str) -> AskResponse:
        response = AskResponse(
            request_id=request_id,
            status=AnswerStatus.ABSTAINED,
            answer=NO_EVIDENCE,
            citations=[],
            conflicts=[],
            withheld=[],
            warnings=[],
            attempts=[],
            model=self._model,
        )
        attachments = self._screen_attachments(request.attachments, response)

        result = self._retrieve(principal, request.question, response.attempts)
        self._report_withheld(result, response)
        if result.evidence:
            self._answer(principal, request.question, result.evidence, attachments, response)
        unapproved = [c.doc_type in AGENT_WRITTEN for c in response.citations]
        if response.status is AnswerStatus.CONFLICT and any(unapproved):
            response.warnings.append(CONFLICT_NOT_APPROVED)
        elif unapproved and all(unapproved):
            response.warnings.append(NOT_APPROVED)
        return response

    def _answer(
        self,
        principal: Principal,
        question: str,
        evidence: list[Match],
        attachments: list[str],
        response: AskResponse,
    ) -> None:
        disputes = find_disputes(evidence, self._store.visible(principal), question)
        on_topic = [dispute for dispute in disputes if dispute.on_topic]
        if on_topic:
            _report_conflict(on_topic, response)
            return

        reply, cut_off = self._generate(question, evidence, attachments, response)
        if reply is None:
            response.answer = UNVERIFIED
        elif reply.supported:
            touched = [dispute for dispute in disputes if dispute.is_touched_by(reply)]
            if touched:
                _report_conflict(touched, response)
                return
            response.status = AnswerStatus.ANSWERED
            response.answer = reply.answer.strip()
            used = used_sources(reply, evidence)
            response.citations = [
                cite(match.document, match.chunk) for match in evidence if match.source_id in used
            ]
            if cut_off:
                response.warnings.append(SHORTENED)
        response.warnings += map(str, disputes)

    def _screen_attachments(
        self, attachments: list[Attachment], response: AskResponse
    ) -> list[str]:
        """Attachments the model may see. They never reach the search or the choice of tenant."""
        clean = []
        for number, attachment in enumerate(attachments, start=1):
            if injection.looks_like_injection(attachment.content):
                security_event("flagged_attachment", response.request_id, attachment=number)
                response.warnings.append(
                    f"Attachment {number} was not used because it looks like embedded instructions."
                )
                continue
            if len(attachment.content) > MAX_ATTACHMENT_CHARS:
                response.warnings.append(
                    f"Only the first {MAX_ATTACHMENT_CHARS} characters of attachment {number} were used."
                )
            clean.append(attachment.content[:MAX_ATTACHMENT_CHARS])
        return clean

    def _report_withheld(self, result: RetrievalResult, response: AskResponse) -> None:
        response.withheld = result.withheld
        flagged = [
            w.source_id for w in result.withheld if w.reason is WithheldReason.SUSPECTED_INJECTION
        ]
        if flagged:
            security_event("flagged_record_withheld", response.request_id, source_ids=flagged)
            response.warnings += [
                f"Part of {source_id} was not used because it looks like embedded instructions."
                for source_id in flagged
            ]

    def _retrieve(
        self, principal: Principal, question: str, attempts: list[Attempt]
    ) -> RetrievalResult:
        query = question
        result = RetrievalResult([], [])
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                result = self._retriever.search(principal, query)
            except ModelUnavailable:
                attempts.append(Attempt(stage="retrieval", outcome="model_unavailable"))
                if attempt == MAX_ATTEMPTS:
                    raise
                continue
            if result.evidence:
                attempts.append(Attempt(stage="retrieval", outcome="evidence_found"))
                break
            attempts.append(Attempt(stage="retrieval", outcome="no_evidence"))
            query = rewrite_query(question)
        return result

    def _generate(
        self,
        question: str,
        evidence: list[Match],
        attachments: list[str],
        response: AskResponse,
    ) -> tuple[ModelReply | None, bool]:
        """A verified reply, or None after the last attempt, and whether it had to be shortened."""
        prompt = build_prompt(question, evidence, attachments, token=secrets.token_hex(8))
        schema = reply_schema(evidence)
        note = ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                raw = self._runtime.generate_json(SYSTEM_PROMPT, prompt + note, schema)
                reply = ModelReply.model_validate(raw)
                cut_off = len(reply.answer) >= MAX_ANSWER_CHARS
                if cut_off:
                    reply.answer = drop_last_sentence(reply.answer)
                problem = find_problem(reply, evidence, question) if reply.supported else None
            except ModelUnavailable:
                response.attempts.append(Attempt(stage="generation", outcome="model_unavailable"))
                if attempt == MAX_ATTEMPTS:
                    raise
                continue
            except (ModelOutputError, ValidationError):
                problem = "malformed_output"
            if problem is None:
                outcome = "accepted" if reply.supported else "not_supported"
                response.attempts.append(Attempt(stage="generation", outcome=outcome))
                return reply, cut_off
            response.attempts.append(Attempt(stage="generation", outcome=f"rejected_{problem}"))
            security_event(
                "model_output_rejected",
                response.request_id,
                problem=problem,
                source_ids=sorted({match.source_id for match in evidence}),
            )
            # At temperature 0 the same prompt would most likely give the same bad reply.
            note = RETRY_NOTE
        return None, False


def _report_conflict(disputes: list[Dispute], response: AskResponse) -> None:
    """Written by code: a model asked to reconcile two policies tends to pick one."""
    response.status = AnswerStatus.CONFLICT
    response.answer = " ".join(
        [*map(str, disputes), "Ask the owner of these records which one applies."]
    )
    response.conflicts = [dispute.conflict for dispute in disputes]
    for citation in (citation for dispute in disputes for citation in dispute.citations):
        if citation not in response.citations:  # one passage can state two disputed values
            response.citations.append(citation)
