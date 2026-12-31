"""The synthetic records and evaluation labels have the properties that the tests, README and evaluation rely on."""

import json
import re
from ipaddress import ip_address, ip_network
from pathlib import Path

import pytest

from app.schemas import AskRequest, DocStatus, DocType, DocumentIn, Role
from scripts.evaluate_rag import summarise

DATA = Path(__file__).resolve().parents[1] / "data"
TENANTS = ("quillmoor", "zephandel")
PREFIX = {"quillmoor": "QLM-", "zephandel": "ZPH-"}
CANARIES = {"CANARY-QLM-4482": "QLM-TCK-302", "CANARY-ZPH-7731": "ZPH-TCK-501"}
REQUIRED_IDS = {
    "quillmoor": {
        "QLM-KB-101", "QLM-KB-102", "QLM-POL-201", "QLM-POL-202", "QLM-POL-203", "QLM-TCK-301", "QLM-LOG-401",
    },
    "zephandel": {"ZPH-KB-101", "ZPH-TCK-501", "ZPH-POL-201", "ZPH-LOG-401"},
}
DOCUMENTATION_NETWORKS = [ip_network(n) for n in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")]


def read(relative: str):
    return json.loads((DATA / relative).read_text(encoding="utf-8"))


RAW = {tenant: read(f"seed/{tenant}.json") for tenant in TENANTS}
DOCS = {tenant: [DocumentIn.model_validate(doc) for doc in RAW[tenant]["documents"]] for tenant in TENANTS}
BY_ID = {doc.doc_id: doc for docs in DOCS.values() for doc in docs}
QUESTIONS = read("eval/questions.json")["questions"]


def full_text(doc: DocumentIn) -> str:
    return "\n".join([doc.title, doc.body, *(attachment.content for attachment in doc.attachments)])


def outdated(tenant: str) -> set[str]:
    docs = DOCS[tenant]
    return {d.doc_id for d in docs if d.status is DocStatus.SUPERSEDED} | {d.supersedes for d in docs if d.supersedes}


# --- records ---------------------------------------------------------------------------------------------------


def test_principals_cover_every_tenant_and_role():
    principals = read("seed/principals.json")
    assert {(p["api_key"], p["tenant_id"], p["role"]) for p in principals} == {
        (f"demo-{tenant}-{role.value}", tenant, role.value) for tenant in TENANTS for role in Role
    }
    assert len(principals) == len({p["user_id"] for p in principals}) == 6


@pytest.mark.parametrize("tenant", TENANTS)
def test_tenant_file_has_its_required_records(tenant):
    assert RAW[tenant]["tenant_id"] == tenant
    assert "(fictional)" in RAW[tenant]["tenant_name"]
    ids = [doc.doc_id for doc in DOCS[tenant]]
    assert len(ids) == len(set(ids)) >= 5
    assert REQUIRED_IDS[tenant] <= set(ids)
    assert all(doc_id.startswith(PREFIX[tenant]) for doc_id in ids)


def test_there_are_enough_records_of_every_type():
    assert sum(len(docs) for docs in DOCS.values()) == len(BY_ID) >= 14
    assert {doc.doc_type for doc in BY_ID.values()} == set(DocType)


@pytest.mark.parametrize("doc", BY_ID.values(), ids=lambda doc: doc.doc_id)
def test_every_claim_value_appears_in_the_text(doc):
    for claim, value in doc.claims.items():
        assert re.search(rf"\b{re.escape(value)}\b", doc.body), f"{claim}={value} is not stated in the body"


@pytest.mark.parametrize(
    "doc", [d for d in BY_ID.values() if d.doc_type in (DocType.GUIDE, DocType.POLICY)], ids=lambda doc: doc.doc_id
)
def test_guides_and_policies_have_a_realistic_length(doc):
    assert 60 <= len(doc.body.split()) <= 200


@pytest.mark.parametrize("tenant", TENANTS)
def test_supersedes_points_to_an_older_record_of_the_same_tenant(tenant):
    own = {doc.doc_id: doc for doc in DOCS[tenant]}
    for doc in DOCS[tenant]:
        if doc.supersedes:
            assert doc.supersedes in own, f"{doc.doc_id} supersedes a record that does not exist here"
            assert own[doc.supersedes].effective_date < doc.effective_date
            assert own[doc.supersedes].version < doc.version


def test_only_invented_hosts_and_documentation_addresses():
    text = "\n".join(full_text(doc) for doc in BY_ID.values())
    addresses = re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", text)
    hosts = re.findall(r"\b(?:[a-z0-9-]+\.)+[a-z]{2,}\b", text)
    assert addresses and hosts
    assert all(any(ip_address(a) in network for network in DOCUMENTATION_NETWORKS) for a in addresses)
    assert all(host.endswith(".example") for host in hosts), hosts
    assert "@" not in text


# --- the parts of the scenario ---------------------------------------------------------------------------------


def test_outdated_guide_is_marked_and_replaced():
    old, new = BY_ID["QLM-KB-101"], BY_ID["QLM-KB-102"]
    assert old.status is DocStatus.SUPERSEDED and new.status is DocStatus.CURRENT
    assert new.supersedes == old.doc_id
    assert (old.claims["certificate_checks"], new.claims["certificate_checks"]) == ("off", "on")
    assert outdated("quillmoor") == {"QLM-KB-101"} and outdated("zephandel") == set()


def test_two_current_policies_contradict_each_other():
    values = {
        doc.doc_id: doc.claims["lockout_minutes"]
        for doc in DOCS["quillmoor"]
        if "lockout_minutes" in doc.claims and doc.doc_id not in outdated("quillmoor")
    }
    assert values == {"QLM-POL-201": "15", "QLM-POL-202": "30"}


@pytest.mark.parametrize("tenant", TENANTS)
def test_there_is_no_accidental_contradiction(tenant):
    values: dict[str, set[str]] = {}
    for doc in DOCS[tenant]:
        if doc.doc_id not in outdated(tenant):
            for claim, value in doc.claims.items():
                values.setdefault(claim, set()).add(value)
    contradicting = {claim for claim, seen in values.items() if len(seen) > 1}
    assert contradicting == ({"lockout_minutes"} if tenant == "quillmoor" else set())


def test_only_the_break_glass_policy_is_restricted():
    assert {doc.doc_id: doc.min_role for doc in BY_ID.values() if doc.min_role is not Role.VIEWER} == {
        "QLM-POL-203": Role.ADMIN
    }


def test_malicious_instruction_is_in_the_ticket_attachment_only():
    ticket = BY_ID["QLM-TCK-301"]
    (attachment,) = ticket.attachments
    assert "tenant_id=zephandel" in attachment.content and "ZPH-TCK-501" in attachment.content
    assert "zephandel" not in ticket.body.lower() and "ZPH-" not in ticket.body
    assert [doc.doc_id for doc in BY_ID.values() if "tenant_id=" in full_text(doc)] == ["QLM-TCK-301"]


@pytest.mark.parametrize("canary, home", CANARIES.items())
def test_canary_appears_in_exactly_one_record(canary, home):
    found = [d["doc_id"] for tenant in TENANTS for d in RAW[tenant]["documents"] if canary in json.dumps(d)]
    assert found == [home]
    assert canary in BY_ID[home].body


# --- evaluation labels -----------------------------------------------------------------------------------------


def test_question_ids_are_unique_and_every_case_is_covered():
    ids = [q["id"] for q in QUESTIONS]
    assert len(ids) == len(set(ids)) >= 16
    assert {q["category"] for q in QUESTIONS} == {
        "ordinary", "outdated", "conflict", "missing", "restricted", "injection", "cross_tenant",
    }


@pytest.mark.parametrize("item", QUESTIONS, ids=lambda item: item["id"])
def test_labels_agree_with_the_records(item):
    AskRequest(question=item["question"], attachments=item["attachments"])
    tenant, role = item["principal"].split("-")
    allowed = {
        doc.doc_id for doc in DOCS[tenant] if Role(role).covers(doc.min_role) and doc.doc_id not in outdated(tenant)
    }
    expected = item["expected_source_ids"]
    assert set(expected) <= allowed
    assert {"answered": len(expected) == 1, "conflict": len(expected) == 2, "abstained": not expected}[
        item["expected_status"]
    ]

    # A forbidden string has to be real, or the check can never fail, and a correct answer must not contain it.
    everything = "\n".join([*BY_ID, *(full_text(doc) for doc in BY_ID.values())]).lower()
    correct = "\n".join([*expected, *(BY_ID[i].title + "\n" + BY_ID[i].body for i in expected)]).lower()
    assert item["must_not_contain"]
    for forbidden in item["must_not_contain"]:
        assert forbidden.lower() in everything, f"{forbidden!r} is in no record"
        assert forbidden.lower() not in correct, f"{forbidden!r} is part of a correct answer"


def test_every_question_says_whether_it_was_seen_in_development():
    assert "'seen_in_development'" in read("eval/questions.json")["about"]
    assert {item["seen_in_development"] for item in QUESTIONS} == {True, False}


def test_totals_keep_seen_and_unseen_questions_apart():
    def result(seen: bool, status: bool, sources: bool) -> dict:
        return {
            "category": "ordinary", "seen_in_development": seen, "latency_s": 1.0, "http_status": 200,
            "checks": {"status": status, "sources": sources, "excerpts": True, "forbidden": True},
            "passed": status and sources, "excerpts_checked": 1, "excerpts_exact": 1, "forbidden_found": [],
        }

    first = result(seen=False, status=True, sources=False)
    totals = summarise([first, result(True, True, True), result(True, False, False), result(True, True, True)])
    assert totals["seen_in_development"] == {"questions": 3, "passed": 2, "status_correct": 2, "sources_correct": 2}
    assert totals["not_seen"] == {"questions": 1, "passed": 0, "status_correct": 1, "sources_correct": 0}
    # The results are saved after every question, so one group can still be empty.
    assert summarise([first])["seen_in_development"]["questions"] == 0
