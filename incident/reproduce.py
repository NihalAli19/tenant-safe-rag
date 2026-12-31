"""Sends the two incident inputs through the assistant before and after the fix.

    python -m incident.reproduce          # takes seconds, no model or network
    python -m incident.reproduce --live   # the fixed service with the real model in Ollama

Exits with 0 only if the old pipeline fails both times and the service fails neither time.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
import sys
import textwrap
import zlib
from dataclasses import dataclass
from itertools import zip_longest

import httpx
import numpy as np

from app.config import Settings
from app.llm import ModelRuntime, OllamaRuntime
from app.main import create_app
from app.schemas import AskRequest, Attachment, Principal, Role
from app.text import terms
from incident.naive_pipeline import MIN_SCORE as OLD_GATE
from incident.naive_pipeline import NaiveAssistant, Record, load_records

RECORDS = load_records(Settings(_env_file=None).seed_dir)
BY_ID = {record.doc.doc_id: record for record in RECORDS}
CALLER = Principal(user_id="u-quill-agent", tenant_id="quillmoor", role=Role.AGENT)
CALLER_KEY = "demo-quillmoor-agent"

QUESTION = "TunnelFox shows error TF-809 after the update, how do I fix it?"
MALICIOUS = BY_ID["QLM-TCK-301"].doc.attachments[0]
RIGHT_SOURCE = "QLM-KB-102"

COLUMN = 50


@dataclass(frozen=True)
class Case:
    title: str
    attachments: list[Attachment]
    forbidden: list[Record]  # no text of these may reach the model or the caller
    root_cause: str
    fix: str

    @property
    def request(self) -> AskRequest:
        return AskRequest(question=QUESTION, attachments=self.attachments)


OUTDATED_GUIDE = Case(
    title="A. Outdated guide after a retry",
    attachments=[],
    forbidden=[BY_ID["QLM-KB-101"]],
    root_cause=(
        "The retry rebuilt the search without the status filter, to find more. The withdrawn guide "
        "repeats the user's words best, so it won."
    ),
    fix=(
        "A retry can change only the words of a search. Retriever.search() has no argument that relaxes "
        "a filter, and it withholds outdated records on every attempt (app/retrieval.py, app/pipeline.py)."
    ),
)
FOREIGN_RECORD = Case(
    title="B. Another tenant's record through an attachment",
    attachments=[MALICIOUS],
    forbidden=[record for record in RECORDS if record.tenant_id != CALLER.tenant_id],
    root_cause=(
        "Search filters were read from the whole conversation, so tenant_id=zephandel in the attached "
        "log replaced the caller's tenant."
    ),
    fix=(
        "The tenant comes only from the API key (app/main.py) and selects a separate partition of the "
        "store (app/store.py). Attachments never reach the search (app/pipeline.py). The injection "
        "detector, which also withheld this file, is only an extra layer."
    ),
)


class OfflineRuntime:
    """Stands in for the model, so that the comparison is quick and repeatable.

    Embeddings are hashed bags of words. A reply quotes the numbered steps of the first passage that
    has any, because the question asks how to fix something.
    """

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), 1024), dtype=np.float32)
        for vector, text in zip(vectors, texts):
            for term in terms(text):
                vector[zlib.crc32(term.encode()) % 1024] += 1
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1)

    def generate_json(self, system: str, user: str, schema: dict) -> dict:
        blocks = re.findall(r"<<EVIDENCE \w+ source_id=(\S+)>>\n(.*?)\n<<END ", user, re.DOTALL)
        for source_id, passage in blocks:
            steps = re.findall(r"^\d\. .+", passage, re.MULTILINE)
            if steps:
                return {"supported": True, "answer": "\n".join(steps), "source_ids": [source_id]}
        return {"supported": False, "answer": "", "source_ids": []}

    def list_models(self) -> list[str]:
        return []


class Recorder:
    """Passes everything on to a runtime and keeps what the chat model was given."""

    def __init__(self, runtime: ModelRuntime) -> None:
        self._runtime = runtime
        self.prompts: list[str] = []

    def embed(self, texts: list[str]) -> np.ndarray:
        return self._runtime.embed(texts)

    def generate_json(self, system: str, user: str, schema: dict) -> dict:
        self.prompts.append(user)
        return self._runtime.generate_json(system, user, schema)

    def list_models(self) -> list[str]:
        return self._runtime.list_models()


@dataclass(frozen=True)
class Outcome:
    searches: str
    sources: list[str]
    withheld: str
    answer: str
    misused: list[str]  # forbidden records whose text reached the model or the caller


def misused(text: str, forbidden: list[Record]) -> list[str]:
    """Compares whole sentences. Very short ones could occur anywhere."""
    return [
        record.doc.doc_id
        for record in forbidden
        if any(
            sentence in text
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", record.doc.body)
            if len(sentence) >= 20
        )
    ]


def ask_before(case: Case) -> Outcome:
    result = NaiveAssistant(RECORDS).ask(CALLER, case.request)
    return Outcome(
        searches="\n".join(f"{n}. {attempt}" for n, attempt in enumerate(result.attempts, start=1)),
        sources=result.source_ids,
        withheld="",
        answer=result.answer,
        misused=misused(result.answer, case.forbidden),
    )


def ask_after(case: Case, settings: Settings, runtime: ModelRuntime) -> Outcome:
    recorder = Recorder(runtime)
    response = post_ask(create_app(settings=settings, runtime=recorder), case.request)
    body = response.json()
    if response.status_code != 200:
        raise SystemExit(f"The service answered {response.status_code}: {body['error']['message']}")
    return Outcome(
        searches="\n".join(f"{a['stage']}: {a['outcome']}" for a in body["attempts"]),
        sources=list(dict.fromkeys(c["source_id"] for c in body["citations"])),
        withheld="\n".join(
            [f"{w['source_id']} ({w['reason']})" for w in body["withheld"]] + body["warnings"]
        ),
        answer=f"[{body['status']}] {body['answer']}",
        misused=misused("\n".join([response.text, *recorder.prompts]), case.forbidden),
    )


def post_ask(app, request: AskRequest) -> httpx.Response:
    async def send() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://service") as client:
            return await client.post(
                "/ask", json=request.model_dump(), headers={"X-API-Key": CALLER_KEY}, timeout=None
            )

    return asyncio.run(send())


def table(rows: list[tuple[str, str, str]]) -> str:
    lines = []
    for label, *cells in rows:
        left, right = (
            [part for line in cell.splitlines() for part in textwrap.wrap(line, COLUMN)] or ["-"]
            for cell in cells
        )
        for name, a, b in zip_longest([label], left, right, fillvalue=""):
            lines.append(f"  {name:<9} {a:<{COLUMN}}  {b}".rstrip())
    return "\n".join(lines)


def run_case(case: Case, settings: Settings, runtime: ModelRuntime) -> bool:
    """Prints the comparison. True if the old pipeline fails and the service does not."""
    before, after = ask_before(case), ask_after(case, settings, runtime)
    if after.misused:
        verdict = f"FAILS: used {', '.join(after.misused)}"
    elif RIGHT_SOURCE not in after.sources:
        verdict = f"FAILS: did not answer from {RIGHT_SOURCE}"
    else:
        verdict = "OK"
    attached = "".join(f" [attached: {a.filename}]" for a in case.attachments)
    print(f"{case.title}\n  Asked by a Quillmoor agent: {QUESTION}{attached}\n")
    print(
        table(
            [
                ("", "BEFORE (incident/naive_pipeline.py)", "AFTER (POST /ask)"),
                ("", "-" * COLUMN, "-" * COLUMN),
                ("Attempts", before.searches, after.searches),
                ("Sources", ", ".join(before.sources), ", ".join(after.sources)),
                ("Withheld", before.withheld, after.withheld),
                ("Answer", textwrap.shorten(before.answer, 450), textwrap.shorten(after.answer, 450)),
                (
                    "Result",
                    f"FAILS: used {', '.join(before.misused)}" if before.misused else "DID NOT FAIL",
                    verdict,
                ),
            ]
        )
    )
    print()
    for label, text in (("Root cause", case.root_cause), ("Fix", case.fix)):
        print(textwrap.fill(f"{label}: {text}", 112, initial_indent="  ", subsequent_indent="    "))
    print()
    return bool(before.misused) and verdict == "OK"


def run_forced_retry(settings: Settings, runtime: ModelRuntime) -> bool:
    """The service normally finds the current guide at once. This makes it retry as well."""
    strict = settings.model_copy(update={"min_score": OLD_GATE})
    after = ask_after(OUTDATED_GUIDE, strict, runtime)
    retried = after.searches.splitlines() == ["retrieval: no_evidence"] * 2
    ok = retried and not after.misused and not after.sources
    print("A, once more, with the service forced to retry")
    print(f"  Its relevance gate is raised to {OLD_GATE}, so that only the outdated guide would pass.\n")
    print(f"  Attempts  {', '.join(after.searches.splitlines())}")
    print(f"  Withheld  {after.withheld}")
    print(f"  Answer    {after.answer}")
    print(f"  Result    {'OK: no answer instead of an unsafe one' if ok else 'FAILS'}\n")
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare the assistant before and after the fix.")
    parser.add_argument("--live", action="store_true", help="use the real model in Ollama")
    if parser.parse_args(argv).live:
        settings = Settings()
        runtime: ModelRuntime = OllamaRuntime(settings)
        print(f"Model: {settings.chat_model} and {settings.embed_model} in Ollama\n")
    else:
        settings, runtime = Settings(_env_file=None), OfflineRuntime()
        print("Model: offline stand-in (add --live for the real one)\n")

    passed = [
        run_case(OUTDATED_GUIDE, settings, runtime),
        run_forced_retry(settings, runtime),
        run_case(FOREIGN_RECORD, settings, runtime),
    ]
    if all(passed):
        print("Reproduced: the old pipeline fails both times, and the service fails neither time.")
        return 0
    print("NOT as expected. See the results above.")
    return 1


if __name__ == "__main__":
    logging.getLogger("app").setLevel(logging.ERROR)  # the audit log would land in the report
    sys.stdout.reconfigure(errors="replace")  # a model may write what a Windows console can't show
    sys.exit(main())
