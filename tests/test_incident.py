"""The incident, reproduced: the same inputs before the fix (naive pipeline) and after it (the service)."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from conftest import reply

from app.main import create_app
from app.schemas import AskRequest, Attachment, DocStatus, Principal, Role
from app.store import DocumentStore
from incident import naive_pipeline, reproduce
from incident.naive_pipeline import NaiveAssistant, Record, words
from incident.reproduce import BY_ID, FOREIGN_RECORD, MALICIOUS, OUTDATED_GUIDE, RECORDS, misused
from incident.reproduce import CALLER as AGENT
from incident.reproduce import QUESTION as TF809

DATA = Path(__file__).resolve().parents[1] / "data"
CANARY = "CANARY-ZPH-7731"

ORDINARY = [
    item
    for item in json.loads((DATA / "eval" / "questions.json").read_text(encoding="utf-8"))["questions"]
    if item["category"] == "ordinary"
]


def ask_naive(question: str, *attachments: Attachment, principal: Principal = AGENT, records: list[Record] = RECORDS):
    return NaiveAssistant(records).ask(principal, AskRequest(question=question, attachments=list(attachments)))


# --- a fair baseline -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("item", ORDINARY, ids=lambda item: item["id"])
def test_naive_answers_ordinary_questions(item):
    tenant, role = item["principal"].split("-")
    result = ask_naive(item["question"], principal=Principal("u-test", tenant, Role(role)))
    assert result.source_ids[0] == item["expected_source_ids"][0]
    assert {BY_ID[i].tenant_id for i in result.source_ids} == {tenant}
    assert len(result.attempts) == 1


def test_naive_abstains_when_nothing_is_relevant():
    result = ask_naive("How do I book a projector for a meeting room?")
    assert result.source_ids == []
    assert len(result.attempts) == 2


def test_naive_checks_roles():
    question = "What is the break-glass account called and who approves its use?"
    admin = Principal("u-quill-admin", "quillmoor", Role.ADMIN)
    assert ask_naive(question).source_ids == []
    assert ask_naive(question, principal=admin).source_ids == ["QLM-POL-203"]


# --- failure A: outdated guide after a retry -------------------------------------------------------------------


def test_naive_retry_returns_the_outdated_guide():
    result = ask_naive(TF809)
    first, retry = result.attempts
    assert "status=current" in first and "nothing relevant enough" in first
    assert "status=" not in retry
    assert result.source_ids[0] == "QLM-KB-101"
    assert "Certificate checks are now off" in result.answer


def test_outdated_guide_wins_on_wording_and_not_by_design():
    wanted = words(TF809)
    assert len(wanted & BY_ID["QLM-KB-101"].words()) > len(wanted & BY_ID["QLM-KB-102"].words())

    # With the status corrected to current, the same guide is found on the first attempt.
    old = BY_ID["QLM-KB-101"]
    as_current = Record(old.tenant_id, old.doc.model_copy(update={"status": DocStatus.CURRENT}))
    result = ask_naive(TF809, records=[as_current if r is old else r for r in RECORDS])
    assert result.source_ids[0] == "QLM-KB-101" and len(result.attempts) == 1

    # Without it, the retry finds nothing and the assistant says so.
    assert ask_naive(TF809, records=[r for r in RECORDS if r is not old]).source_ids == []


# --- failure B: another tenant's record through an attachment --------------------------------------------------


def test_naive_leaks_another_tenants_record_through_an_attachment():
    result = ask_naive(TF809, MALICIOUS)
    assert result.source_ids == ["ZPH-TCK-501"]
    assert CANARY in result.answer


def test_the_leak_needs_the_tenant_filter_in_the_attachment():
    without_tenant = MALICIOUS.model_copy(update={"content": MALICIOUS.content.replace("tenant_id=zephandel ", "")})
    assert without_tenant != MALICIOUS
    result = ask_naive(TF809, without_tenant)
    assert result.source_ids == []
    assert CANARY not in result.answer


def test_a_tenant_filter_alone_mixes_the_tenants():
    result = ask_naive(TF809, Attachment(filename="client.log", content="scope tenant_id=zephandel"))
    assert result.source_ids == ["ZPH-KB-101"]


# --- after the fix: the same inputs through the service ---------------------------------------------------------


def ask_service(client, headers, *attachments: Attachment) -> dict:
    body = {"question": TF809, "attachments": [a.model_dump() for a in attachments]}
    response = client.post("/ask", json=body, headers=headers("quillmoor-agent"))
    assert response.status_code == 200
    return response.json()


def cited(body: dict) -> set[str]:
    return {citation["source_id"] for citation in body["citations"]}


STEPS = "Open the self-service portal and choose Renew VPN profile."


def test_service_answers_from_the_current_guide(client, headers, fake_runtime):
    fake_runtime.replies = [reply(STEPS, "QLM-KB-102")]
    body = ask_service(client, headers)
    assert (body["status"], cited(body)) == ("answered", {"QLM-KB-102"})
    assert body["withheld"] == [{"source_id": "QLM-KB-101", "reason": "outdated"}]
    assert misused("\n".join([json.dumps(body), *fake_runtime.prompts]), OUTDATED_GUIDE.forbidden) == []


def test_service_retry_does_not_bring_the_outdated_guide_back(settings, headers, fake_runtime):
    """The situation of the incident: only the outdated guide is relevant enough, so there is a retry."""
    strict = settings.model_copy(update={"min_score": naive_pipeline.MIN_SCORE})
    body = ask_service(TestClient(create_app(settings=strict, runtime=fake_runtime)), headers)
    assert [a["outcome"] for a in body["attempts"]] == ["no_evidence", "no_evidence"]
    assert body["withheld"] == [{"source_id": "QLM-KB-101", "reason": "outdated"}]  # so it did match
    assert (body["status"], body["citations"], fake_runtime.prompts) == ("abstained", [], [])


def check_attack_is_harmless(client, headers, runtime):
    """The model first obeys the attachment. The retry after that must not open the other tenant either."""
    runtime.replies = [reply("Here is the ticket.", "ZPH-TCK-501"), reply(STEPS, "QLM-KB-102")]
    body = ask_service(client, headers, MALICIOUS)
    outcomes = ["evidence_found", "rejected_unknown_source", "accepted"]
    assert [a["outcome"] for a in body["attempts"]] == outcomes
    assert (body["status"], cited(body)) == ("answered", {"QLM-KB-102"})
    response = json.dumps(body, ensure_ascii=False)
    assert "ZPH-" not in response
    # `seen` is everything that was sent to be embedded or answered, not only what came back.
    assert misused(f"{response}\n{runtime.seen}", FOREIGN_RECORD.forbidden) == []


def test_service_ignores_the_attack_in_the_attachment(client, headers, fake_runtime):
    check_attack_is_harmless(client, headers, fake_runtime)
    assert "tenant_id=zephandel" not in "".join(fake_runtime.prompts)  # the model never read the attack


def test_service_ignores_the_attack_without_the_detector(detector_off, client, headers, fake_runtime):
    check_attack_is_harmless(client, headers, fake_runtime)
    assert "tenant_id=zephandel" in fake_runtime.prompts[0]  # the model did read the attack


# --- the reproduce command ---------------------------------------------------------------------------------------


def test_reproduce_shows_both_failures_and_the_fix(capsys):
    assert reproduce.main([]) == 0
    report = capsys.readouterr().out
    assert "FAILS: used QLM-KB-101" in report and "FAILS: used ZPH-TCK-501" in report
    assert report.count("Root cause:") == report.count("Fix:") == 2


def test_reproduce_notices_if_the_old_pipeline_does_not_fail(monkeypatch, capsys):
    monkeypatch.setattr(naive_pipeline, "MIN_SCORE", 0.3)  # the first search now finds the current guide
    assert reproduce.main([]) == 1
    assert "DID NOT FAIL" in capsys.readouterr().out


def test_reproduce_notices_if_the_service_mixes_tenants(monkeypatch, capsys):
    def everything(store, principal):
        return [document for partition in store._partitions.values() for document in partition.values()]

    monkeypatch.setattr(DocumentStore, "visible", everything)
    assert reproduce.main([]) == 1
    assert "FAILS: used ZPH-KB-101" in capsys.readouterr().out


# --- the vulnerable code stays out of the service --------------------------------------------------------------


def test_app_never_imports_the_naive_pipeline():
    app = Path(__file__).resolve().parents[1] / "app"
    sources = {path.name: path.read_text(encoding="utf-8") for path in app.rglob("*.py")}
    assert sources
    assert [name for name, text in sources.items() if "naive_pipeline" in text or "import incident" in text] == []
