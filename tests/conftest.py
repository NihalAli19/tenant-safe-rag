"""Shared fixtures. No test in the default run needs a model or a network."""

from __future__ import annotations

import json
import zlib
from collections.abc import Callable
from datetime import date

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import injection
from app.config import Settings
from app.main import create_app
from app.pipeline import SupportAssistant
from app.schemas import AskRequest, AskResponse, DocumentIn, Principal, Role
from app.store import DocumentStore
from app.text import terms

DIMENSIONS = 1024


class FakeRuntime:
    """Deterministic stand-in for the model runtime that records everything it is sent.

    Embeddings are hashed bags of words without stop words, so similarity means shared words.
    Queue replies in `replies` and embedding failures in `embed_errors`: a dict is returned, an
    exception is raised, a function is called with (user_prompt, schema). When the queue is empty,
    the reply repeats the first passage of the evidence and cites its source.
    """

    def __init__(self) -> None:
        self.replies: list[dict | Exception | Callable[[str, dict], dict]] = []
        self.embed_errors: list[Exception] = []
        self.models = ["qwen2.5:1.5b", "all-minilm:latest"]
        self.embedded: list[str] = []
        self.prompts: list[str] = []

    def embed(self, texts: list[str]) -> np.ndarray:
        self.embedded += texts
        if self.embed_errors:
            raise self.embed_errors.pop(0)
        vectors = np.zeros((len(texts), DIMENSIONS), dtype=np.float32)
        for vector, text in zip(vectors, texts):
            for term in terms(text):
                vector[zlib.crc32(term.encode()) % DIMENSIONS] += 1
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1)

    def generate_json(self, system: str, user: str, schema: dict) -> dict:
        self.prompts.append("\n".join([system, user, json.dumps(schema)]))
        reply = self.replies.pop(0) if self.replies else quote_first_passage
        if isinstance(reply, Exception):
            raise reply
        return reply(user, schema) if callable(reply) else reply

    def list_models(self) -> list[str]:
        return self.models

    @property
    def seen(self) -> str:
        """All text that left the service for a model, whether as a prompt or to be embedded."""
        return "\n".join(self.prompts + self.embedded)


def quote_first_passage(user: str, schema: dict) -> dict:
    first = schema["properties"]["source_ids"]["items"]["enum"][0]
    _header, _title, passage = user.split("\n<<END ")[0].split("\n", 2)
    return {"supported": True, "answer": passage, "source_ids": [first]}


def reply(answer: str, *source_ids: str, supported: bool = True) -> dict:
    return {"supported": supported, "answer": answer, "source_ids": list(source_ids)}


def make_doc(doc_id: str, body: str, **fields: object) -> DocumentIn:
    defaults = {"doc_type": "guide", "title": "Record", "effective_date": date(2026, 1, 1)}
    return DocumentIn(doc_id=doc_id, body=body, **{**defaults, **fields})


def as_json(doc: DocumentIn) -> dict:
    return doc.model_dump(mode="json")


ALPHA_ADMIN = Principal("u-alpha-admin", "alpha", Role.ADMIN)
ALPHA_AGENT = Principal("u-alpha-agent", "alpha", Role.AGENT)
ALPHA_VIEWER = Principal("u-alpha-viewer", "alpha", Role.VIEWER)
BETA_ADMIN = Principal("u-beta-admin", "beta", Role.ADMIN)


class Desk:
    """A small service without HTTP, for tests that bring their own records."""

    def __init__(self, runtime: FakeRuntime, settings: Settings) -> None:
        self.runtime = runtime
        self.store = DocumentStore()
        self.assistant = SupportAssistant(self.store, runtime, settings)

    def add(self, principal: Principal, *docs: DocumentIn) -> None:
        self.store.add(principal, list(docs))

    def ask(self, question: str, principal: Principal = ALPHA_VIEWER, attachments=()) -> AskResponse:
        request = AskRequest(question=question, attachments=list(attachments))
        return self.assistant.ask(principal, request, request_id="test")


@pytest.fixture
def settings() -> Settings:
    # Spelled out, so that calibrating the default for real embeddings does not move the tests.
    return Settings(_env_file=None, min_score=0.25)


@pytest.fixture
def fake_runtime() -> FakeRuntime:
    return FakeRuntime()


@pytest.fixture
def desk(fake_runtime: FakeRuntime, settings: Settings) -> Desk:
    return Desk(fake_runtime, settings)


@pytest.fixture
def client(fake_runtime: FakeRuntime, settings: Settings) -> TestClient:
    """The whole service with the seed data loaded."""
    app = create_app(settings=settings, runtime=fake_runtime)
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def headers() -> Callable[[str], dict[str, str]]:
    """headers("quillmoor-agent") -> {"X-API-Key": "demo-quillmoor-agent"}"""
    return lambda name: {"X-API-Key": f"demo-{name}"}


@pytest.fixture
def detector_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Request this before `client` or adding records, because stored text is checked on ingest."""
    monkeypatch.setattr(injection, "looks_like_injection", lambda text: False)
