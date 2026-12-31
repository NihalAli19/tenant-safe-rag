"""Chunking, ranking, the relevance gate, the retrieval retry and outdated records."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from conftest import (
    ALPHA_ADMIN,
    ALPHA_AGENT,
    ALPHA_VIEWER,
    BETA_ADMIN,
    Desk,
    FakeRuntime,
    make_doc,
    reply,
)

from app.errors import DuplicateDocument
from app.retrieval import Retriever
from app.store import DocumentStore
from app.text import MAX_CHUNK_CHARS, MIN_LAST_CHUNK_CHARS, chunk_spans, rewrite_query, terms

TF809 = "TunnelFox shows error TF-809 after the update, how do I fix it?"


# --- chunks ---


@pytest.mark.parametrize(
    "text",
    [
        "One short sentence.",
        "First sentence. Second one!\n\n1. Open the app.\r\n2. Close it.\n" * 30,
        "no punctuation or line break " * 200,
        "x" * 5000,
        "  \n\n leading and trailing space \n\n ",
        "Caf\u00e9 \U0001f512 multi-byte text. " * 100,
    ],
    ids=["short", "mixed", "long sentence", "no spaces", "padded", "unicode"],
)
def test_chunks_cover_the_text_without_overlap(text):
    spans = chunk_spans(text)
    assert all(text[start:end] == text[start:end].strip() != "" for start, end in spans)
    assert all(end - start <= MAX_CHUNK_CHARS + MIN_LAST_CHUNK_CHARS for start, end in spans)
    edges = [0, *(edge for span in spans for edge in span), len(text)]
    gaps = [text[edges[i] : edges[i + 1]] for i in range(0, len(edges), 2)]
    assert "".join(gaps).strip() == ""


def test_chunks_end_at_sentences():
    text = "The access point in the yard restarts every night at two. " * 40
    assert all(text[start:end].endswith("two.") for start, end in chunk_spans(text))


def test_terms_keep_codes_whole():
    assert terms("Error TF-809!") == terms("the errors: tf\u2011809") == {"error", "tf809"}
    assert "tf809" not in terms("TF-890")
    assert terms("the caf\u00e9 free_mb") == {"caf\u00e9", "free", "mb"}


def test_rewrite_drops_filler_and_adds_synonyms():
    assert rewrite_query("Hello, please help: my wifi is broken") == "wifi broken wireless error"
    assert rewrite_query("What is it?") == "What is it?"  # nothing left, so keep the question


# --- ranking and the gate ---


def test_the_exact_code_decides(desk):
    desk.add(
        ALPHA_ADMIN,
        make_doc("ALP-KB-1", "Error AB-123 on the scanner: charge the scanner battery."),
        make_doc("ALP-KB-2", "Error AB-132 on the scanner: replace the scanner cable."),
    )
    response = desk.ask("How do I fix scanner error AB-132?")
    assert response.citations[0].source_id == "ALP-KB-2"


def test_tf809_reaches_the_current_guide(client, headers, fake_runtime):
    """The current guide shares few words with the question. Its code has to carry it."""
    fake_runtime.replies = [reply("Renew the VPN profile to clear TF-809.", "QLM-KB-102")]
    response = client.post("/ask", json={"question": TF809}, headers=headers("quillmoor-agent"))
    body = response.json()
    assert body["status"] == "answered"
    assert {c["source_id"] for c in body["citations"]} == {"QLM-KB-102"}
    assert {"source_id": "QLM-KB-101", "reason": "outdated"} in body["withheld"]


def test_unrelated_question_abstains_without_asking_the_model(client, headers, fake_runtime):
    question = {"question": "Who won the football cup final?"}
    body = client.post("/ask", json=question, headers=headers("quillmoor-agent")).json()
    assert (body["status"], body["citations"]) == ("abstained", [])
    assert [a["outcome"] for a in body["attempts"]] == ["no_evidence", "no_evidence"]
    assert fake_runtime.prompts == []


def test_retry_rewrites_the_query(desk):
    desk.add(ALPHA_ADMIN, make_doc("ALP-KB-1", "Wireless drops: restart the access point."))
    question = "Hello, can someone please help me with the wifi? Thanks"
    response = desk.ask(question)
    assert [a.outcome for a in response.attempts[:2]] == ["no_evidence", "evidence_found"]
    assert response.citations[0].source_id == "ALP-KB-1"
    assert desk.runtime.embedded[-2:] == [question, rewrite_query(question)]


def test_empty_tenant_abstains(desk):
    assert desk.ask("Is anything stored here?").status == "abstained"


def test_one_record_cannot_fill_every_slot(desk):
    long_text = "The badge printer jams. Open the badge printer tray and pull the card out. " * 60
    desk.add(
        ALPHA_ADMIN,
        make_doc("ALP-KB-1", long_text, title="Badge printer jams"),
        make_doc("ALP-KB-2", "Badge printer support is on extension 12."),
    )
    desk.ask("badge printer jams")
    passages = desk.runtime.prompts[0].split("<<EVIDENCE ")[1:]
    assert sum("source_id=ALP-KB-1" in passage for passage in passages) == 2
    assert sum("source_id=ALP-KB-2" in passage for passage in passages) == 1


def test_passages_of_a_record_stay_in_reading_order(desk):
    steps = " ".join(f"{i}. Open panel {i} and note the pump reading." for i in range(1, 25))
    desk.add(ALPHA_ADMIN, make_doc("ALP-KB-1", f"Pump alarm. {steps} Pump alarm reset."))
    citations = desk.ask("pump alarm reset").citations
    assert len(citations) == 2
    assert citations[0].start < citations[1].start


def scores(store, runtime, settings, principal, query):
    settings = settings.model_copy(update={"min_score": 0.0, "top_k": 50})
    result = Retriever(store, runtime, settings).search(principal, query)
    return {match.source_id: match.score for match in result.evidence}


def test_scores_reveal_nothing_about_hidden_records(fake_runtime, settings):
    """Otherwise a caller could probe which words occur in records they can't see."""
    query = "scanner battery"
    store = DocumentStore()
    # Only half of the query, so that the weight of the other half shows in the score.
    store.add(ALPHA_ADMIN, [make_doc("ALP-KB-1", "Charge the scanner overnight.")])
    before = scores(store, fake_runtime, settings, ALPHA_VIEWER, query)
    store.add(BETA_ADMIN, [make_doc(f"BET-KB-{i}", "battery") for i in range(5)])
    store.add(
        ALPHA_ADMIN,
        [make_doc(f"ALP-KB-9{i}", "battery", min_role="admin") for i in range(5)],
    )
    assert scores(store, fake_runtime, settings, ALPHA_VIEWER, query) == before
    assert len(scores(store, fake_runtime, settings, ALPHA_ADMIN, query)) == 6


def test_embeddings_are_computed_once(desk):
    desk.add(ALPHA_ADMIN, make_doc("ALP-KB-1", "Charge the scanner battery overnight."))
    desk.ask("scanner battery")
    desk.ask("scanner battery")
    assert sum("overnight" in text for text in desk.runtime.embedded) == 1


# --- outdated records ---


def test_a_superseded_status_is_enough(desk):
    desk.add(ALPHA_ADMIN, make_doc("ALP-KB-1", "Reset the scanner.", status="superseded"))
    response = desk.ask("reset the scanner")
    assert response.status == "abstained"
    assert [(w.source_id, w.reason.value) for w in response.withheld] == [("ALP-KB-1", "outdated")]


@pytest.mark.parametrize("batches", [1, 2])
def test_a_replacement_retires_the_old_record(desk, batches):
    old = make_doc("ALP-KB-1", "Reset the scanner with a paper clip.")
    new = make_doc("ALP-KB-2", "Reset the scanner from its menu.", supersedes="ALP-KB-1")
    if batches == 1:
        desk.add(ALPHA_ADMIN, new, old)  # the order inside a batch makes no difference
    else:
        desk.add(ALPHA_ADMIN, old)
        assert {c.source_id for c in desk.ask("reset the scanner").citations} == {"ALP-KB-1"}
        desk.add(ALPHA_ADMIN, new)
    response = desk.ask("reset the scanner")
    assert {c.source_id for c in response.citations} == {"ALP-KB-2"}
    assert "paper clip" not in desk.runtime.prompts[-1]


def test_a_hidden_replacement_is_not_revealed(settings):
    """The old record stays excluded, and it looks just like one that was simply withdrawn."""
    old = {"doc_id": "ALP-KB-1", "body": "Reset the scanner with a paper clip."}
    replaced, withdrawn = Desk(FakeRuntime(), settings), Desk(FakeRuntime(), settings)
    replaced.add(
        ALPHA_ADMIN,
        make_doc(**old),
        make_doc("ALP-KB-2", "Reset the scanner now.", supersedes="ALP-KB-1", min_role="admin"),
    )
    withdrawn.add(ALPHA_ADMIN, make_doc(**old, status="superseded"))

    response = replaced.ask("reset the scanner")
    assert response.status == "abstained"
    assert response == withdrawn.ask("reset the scanner")


# --- threads ---


def test_concurrent_ingest_stores_a_record_once(fake_runtime, settings):
    store = DocumentStore()

    def add(_):
        try:
            store.add(ALPHA_AGENT, [make_doc("ALP-TCK-1", "Same ID.", doc_type="ticket")])
            return True
        except DuplicateDocument:
            return False

    with ThreadPoolExecutor(8) as pool:
        assert sum(pool.map(add, range(40))) == 1


def test_concurrent_first_questions_agree(client, headers):
    """All of them race to fill the vector cache."""

    def ask(_):
        body = {"question": "The label printer is offline"}
        response = client.post("/ask", json=body, headers=headers("quillmoor-viewer")).json()
        return response["status"], [c["source_id"] for c in response["citations"]]

    with ThreadPoolExecutor(8) as pool:
        assert set(map(str, pool.map(ask, range(16)))) == {"('answered', ['QLM-KB-110', 'QLM-KB-110'])"}
