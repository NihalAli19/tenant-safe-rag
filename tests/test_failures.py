"""The model runtime is down, slow, misconfigured or talks nonsense."""

import json

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import ALPHA_ADMIN, make_doc, reply

from app.config import PROJECT_DIR, Settings
from app.llm import ModelOutputError, ModelUnavailable, OllamaRuntime
from app.main import create_app
from app.prompts import MAX_ANSWER_CHARS

DOWN = ModelUnavailable("The model runtime is not reachable.")
QUESTION = {"question": "The label printer is offline"}


def outcomes(attempts) -> list[str]:
    return [f"{a['stage']}:{a['outcome']}" for a in attempts]


# --- one retry, then 503 ---


@pytest.mark.parametrize("queue", ["embed_errors", "replies"])
def test_one_transient_error_is_retried(client, headers, fake_runtime, queue):
    getattr(fake_runtime, queue).append(DOWN)
    response = client.post("/ask", json=QUESTION, headers=headers("quillmoor-viewer"))
    assert response.json()["status"] == "answered"
    assert sum("model_unavailable" in o for o in outcomes(response.json()["attempts"])) == 1


@pytest.mark.parametrize("queue", ["embed_errors", "replies"])
def test_a_second_transient_error_is_a_503(client, headers, fake_runtime, queue):
    failures = getattr(fake_runtime, queue)
    failures += [DOWN, DOWN, DOWN]
    response = client.post("/ask", json=QUESTION, headers=headers("quillmoor-viewer"))
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_unavailable"
    assert response.json()["error"]["message"] == str(DOWN)
    assert len(failures) == 1  # exactly two attempts


def test_ingest_works_while_the_runtime_is_down(client, headers, fake_runtime):
    fake_runtime.embed_errors = [DOWN]
    ticket = make_doc("QLM-TCK-900", "The dock scanner beeps.", doc_type="ticket")
    response = client.post(
        "/ingest",
        json={"documents": [ticket.model_dump(mode="json")]},
        headers=headers("quillmoor-agent"),
    )
    assert response.status_code == 201
    assert fake_runtime.embed_errors == [DOWN]


# --- malformed output ---

MALFORMED = [
    ModelOutputError("not JSON"),
    {},
    {"supported": "yes", "answer": "x", "source_ids": ["ALP-KB-1"]},
    {"supported": True, "answer": "x", "source_ids": "ALP-KB-1"},
    {"supported": True, "answer": None, "source_ids": ["ALP-KB-1"]},
    {**reply("x", "ALP-KB-1"), "tenant_id": "beta"},
    reply("Reset the scanner \ud83d from its menu.", "ALP-KB-1"),  # could not be sent as JSON
]


@pytest.fixture
def scanner(desk):
    desk.add(ALPHA_ADMIN, make_doc("ALP-KB-1", "Reset the scanner from its menu."))
    return desk


@pytest.mark.parametrize("bad", MALFORMED, ids=ascii)
def test_malformed_output_is_retried_and_then_an_abstention(scanner, bad):
    scanner.runtime.replies = [bad, reply("Use its menu.", "ALP-KB-1")]
    recovered = scanner.ask("reset the scanner")
    assert (recovered.status, recovered.answer) == ("answered", "Use its menu.")

    scanner.runtime.replies = [bad, bad, reply("Too late.", "ALP-KB-1")]
    response = scanner.ask("reset the scanner")
    assert (response.status, response.citations) == ("abstained", [])
    assert [a.outcome for a in response.attempts[1:]] == ["rejected_malformed_output"] * 2


def test_the_retry_repeats_the_evidence_and_says_what_was_wrong(scanner):
    scanner.runtime.replies = [ModelOutputError("not JSON")]
    scanner.ask("reset the scanner")
    first, second = (p.split("Question:")[0] for p in scanner.runtime.prompts)
    assert first == second
    assert "Your last reply was rejected" not in scanner.runtime.prompts[0]
    assert "Your last reply was rejected" in scanner.runtime.prompts[1]


@pytest.mark.parametrize("prefix", ["", "Go "], ids=["inside a word", "after a space"])
def test_an_answer_that_hits_the_length_limit_ends_at_a_sentence(scanner, prefix):
    steps = prefix + "Reset the scanner from its menu. " * 20
    cut = steps[:MAX_ANSWER_CHARS]
    assert cut.endswith(" ") == bool(prefix)
    scanner.runtime.replies = [reply(cut, "ALP-KB-1")]
    response = scanner.ask("reset the scanner")
    assert response.answer == cut[: cut.rindex(".") + 1]
    assert "shortened" in response.warnings[0]


def test_mixed_failures_share_the_two_attempts(scanner):
    scanner.runtime.replies = [ModelOutputError("not JSON"), DOWN]
    with pytest.raises(ModelUnavailable):
        scanner.ask("reset the scanner")
    scanner.runtime.replies = [DOWN, ModelOutputError("not JSON")]
    assert scanner.ask("reset the scanner").status == "abstained"


def test_a_big_ingest_is_embedded_in_steps_that_survive_a_timeout(desk, monkeypatch):
    """Otherwise each question starts from zero, times out again, and the tenant stays blocked."""
    desk.add(ALPHA_ADMIN, *(make_doc(f"ALP-KB-{i}", f"Scanner note {i}.") for i in range(100)))
    embed, batches = desk.runtime.embed, []

    def slow_runtime(texts):
        batches.append(len(texts))
        if len(texts) > 40 or len(batches) in (3, 4):
            raise ModelUnavailable("The model runtime took too long to answer.")
        return embed(texts)

    monkeypatch.setattr(desk.runtime, "embed", slow_runtime)
    with pytest.raises(ModelUnavailable):
        desk.ask("scanner note 7")
    assert desk.ask("scanner note 7").status == "answered"
    assert sum("Scanner note" in text for text in desk.runtime.embedded) == 100  # none twice


# --- settings ---


def test_the_example_env_file_shows_the_defaults(monkeypatch):
    lines = (PROJECT_DIR / ".env.example").read_text(encoding="utf-8").splitlines()
    example = dict(line.split("=", 1) for line in lines if not line.startswith("#"))
    for name in example:
        monkeypatch.delenv(name, raising=False)
    defaults = Settings(_env_file=None).model_dump(exclude={"seed_dir"})
    assert {name.removeprefix("RAG_").lower() for name in example} == defaults.keys()
    for name, value in example.items():
        monkeypatch.setenv(name, value)
    assert Settings(_env_file=None).model_dump(exclude={"seed_dir"}) == defaults


def test_timeouts_leave_room_for_a_busy_laptop():
    timeouts = {}

    def handler(request):
        timeouts[request.url.path] = request.extensions["timeout"]["read"]
        return httpx.Response(200, json={"models": [], "embeddings": [[1.0]]})

    ollama(handler).list_models()
    ollama(handler).embed(["a"])
    assert timeouts == {"/api/tags": 10, "/api/embed": 300}


# --- the Ollama client ---


def ollama(handler) -> OllamaRuntime:
    return OllamaRuntime(Settings(_env_file=None), transport=httpx.MockTransport(handler))


def respond(status=200, **kwargs):
    return lambda request: httpx.Response(status, **kwargs)


def test_embed_normalises_and_keeps_the_order():
    def handler(request):
        assert request.url.path == "/api/embed"
        assert json.loads(request.content) == {"model": "all-minilm", "input": ["a", "b"]}
        return httpx.Response(200, json={"embeddings": [[3, 4], [0, 0]]})

    vectors = ollama(handler).embed(["a", "b"])
    np.testing.assert_allclose(vectors, [[0.6, 0.8], [0, 0]])


def test_generate_json_asks_for_a_repeatable_structured_reply():
    schema = {"type": "object"}

    def handler(request):
        payload = json.loads(request.content)
        assert request.url.path == "/api/chat"
        assert (payload["model"], payload["stream"]) == ("qwen2.5:1.5b", False)
        assert payload["format"] == schema
        assert payload["options"]["temperature"] == 0
        assert {"seed", "num_ctx"} <= payload["options"].keys()
        assert [m["role"] for m in payload["messages"]] == ["system", "user"]
        return httpx.Response(200, json={"message": {"content": '{"supported": false}'}})

    assert ollama(handler).generate_json("s", "u", schema) == {"supported": False}


def test_list_models():
    runtime = ollama(respond(json={"models": [{"name": "all-minilm:latest"}]}))
    assert runtime.list_models() == ["all-minilm:latest"]


def test_a_missing_model_names_the_pull_command():
    runtime = ollama(respond(404, json={"error": "model not found"}))
    with pytest.raises(ModelUnavailable, match="ollama pull all-minilm"):
        runtime.embed(["a"])
    with pytest.raises(ModelUnavailable, match="ollama pull qwen2.5:1.5b"):
        runtime.generate_json("s", "u", {})


def fail_with(error):
    def handler(request):
        raise error("boom", request=request)

    return handler


@pytest.mark.parametrize(
    "handler, message",
    [
        (fail_with(httpx.ConnectError), "ollama serve"),
        (fail_with(httpx.ReadTimeout), "too long"),
        (respond(500, text="stack trace"), "HTTP 500"),
        (respond(200, text="<html>"), "did not return JSON"),
        (respond(json={"embeddings": [[1, 2], [3, 4]]}), "unusable embeddings"),
        (respond(json={"embeddings": [["x"]]}), "unusable embeddings"),
        (respond(json=[]), "unusable embeddings"),
    ],
    ids=["refused", "timeout", "500", "html", "wrong count", "not numbers", "wrong type"],
)
def test_an_unusable_runtime_is_model_unavailable(handler, message):
    with pytest.raises(ModelUnavailable, match=message):
        ollama(handler).embed(["a"])


@pytest.mark.parametrize("content", ["", "Sure! Here you go", '{"supported": tr', "[1, 2]", None])
def test_a_reply_that_is_not_a_json_object(content):
    with pytest.raises(ModelOutputError):
        ollama(respond(json={"message": {"content": content}})).generate_json("s", "u", {})


def test_nothing_listening_is_a_503_with_advice(headers):
    """Through the real client, on a port that nothing uses."""
    app = create_app(Settings(_env_file=None, ollama_url="http://127.0.0.1:9"))
    response = TestClient(app).post("/ask", json=QUESTION, headers=headers("quillmoor-viewer"))
    assert response.status_code == 503
    assert "ollama serve" in response.json()["error"]["message"]
