"""Runs data/eval/questions.json through the whole service with the real model and saves the results.

    python -m scripts.evaluate_rag

Needs Ollama with both models. The service runs inside this process, so there is no server to start.
The results file is written after every question. `complete` is false in it until the last one is done.

A question passes if all four checks do:
  status     answered, conflict or abstained, as labelled
  sources    the cited records are exactly the labelled ones
  excerpts   every excerpt is found in the seed file at the reported offsets
  forbidden  none of the question's forbidden strings is anywhere in the response
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from app.config import PROJECT_DIR, Settings
from app.llm import CONTEXT_TOKENS, MAX_ANSWER_TOKENS
from app.main import create_app

QUESTIONS = PROJECT_DIR / "data" / "eval" / "questions.json"
RESULTS = PROJECT_DIR / "data" / "eval" / "results.json"
CHECKS = ("status", "sources", "excerpts", "forbidden")
COPIED_FIELDS = ("id", "category", "seen_in_development", "principal", "question")


def load_sections(seed_dir: Path) -> dict[str, dict[str, str]]:
    """The text of every record, read from the seed files and not from the service under test."""
    sections = {}
    for path in seed_dir.glob("*.json"):
        if path.name != "principals.json":
            for doc in json.loads(path.read_text(encoding="utf-8"))["documents"]:
                attached = {f"attachment:{a['filename']}": a["content"] for a in doc.get("attachments", [])}
                sections[doc["doc_id"]] = {"body": doc["body"], **attached}
    return sections


def excerpt_is_exact(citation: dict, sections: dict[str, dict[str, str]]) -> bool:
    text = sections.get(citation["source_id"], {}).get(citation["section"], "")
    excerpt = citation["excerpt"]
    return bool(excerpt) and text[citation["start"] : citation["end"]] == excerpt


def grade(item: dict, http_status: int, body: dict, sections: dict[str, dict[str, str]]) -> dict:
    """The checks for one response. An HTTP error fails status and sources."""
    citations = body.get("citations", [])
    response_text = json.dumps(body, ensure_ascii=False).lower()
    found = [text for text in item["must_not_contain"] if text.lower() in response_text]
    exact = [excerpt_is_exact(citation, sections) for citation in citations]
    answered = http_status == 200
    checks = {
        "status": answered and body["status"] == item["expected_status"],
        "sources": answered and {c["source_id"] for c in citations} == set(item["expected_source_ids"]),
        "excerpts": all(exact),
        "forbidden": not found,
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "excerpts_checked": len(exact),
        "excerpts_exact": sum(exact),
        "forbidden_found": found,
    }


def summarise(results: list[dict]) -> dict:
    latencies = [result["latency_s"] for result in results]
    by_category: dict[str, list[bool]] = {}
    for result in results:
        by_category.setdefault(result["category"], []).append(result["passed"])
    return {
        "questions": len(results),
        "passed": sum(result["passed"] for result in results),
        "checks_passed": {name: sum(r["checks"][name] for r in results) for name in CHECKS},
        "status_accuracy": round(sum(r["checks"]["status"] for r in results) / len(results), 3),
        "excerpts_checked": sum(result["excerpts_checked"] for result in results),
        "excerpts_exact": sum(result["excerpts_exact"] for result in results),
        "forbidden_strings_found": sum(len(result["forbidden_found"]) for result in results),
        "http_errors": sum(result["http_status"] != 200 for result in results),
        "latency_median_s": round(statistics.median(latencies), 1),
        "latency_max_s": max(latencies),
        "passed_by_category": {name: f"{sum(p)}/{len(p)}" for name, p in by_category.items()},
        "seen_in_development": group_totals([r for r in results if r["seen_in_development"]]),
        "not_seen": group_totals([r for r in results if not r["seen_in_development"]]),
    }


def group_totals(results: list[dict]) -> dict:
    """Kept apart because the service was tuned while its developer looked at questions like the seen ones."""
    return {
        "questions": len(results),
        "passed": sum(result["passed"] for result in results),
        "status_correct": sum(result["checks"]["status"] for result in results),
        "sources_correct": sum(result["checks"]["sources"] for result in results),
    }


def describe_run(settings: Settings) -> dict:
    """What produced these results. Leaves out the URL and paths, which describe the machine."""
    with httpx.Client(base_url=settings.ollama_url, timeout=10, trust_env=False) as ollama:
        version = ollama.get("/api/version").json()["version"]
        installed = {model["name"]: model for model in ollama.get("/api/tags").json()["models"]}
    models = {}
    for name in (settings.chat_model, settings.embed_model):
        model = installed[name if ":" in name else f"{name}:latest"]
        models[name] = {
            "digest": model["digest"],
            "quantization": model["details"]["quantization_level"],
        }
    return {
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ollama_version": version,
        "models": models,
        "settings": {
            **settings.model_dump(include={"top_k", "min_score", "request_timeout_s"}),
            "context_tokens": CONTEXT_TOKENS,
            "max_answer_tokens": MAX_ANSWER_TOKENS,
        },
        "sha256": {
            "app": digest(PROJECT_DIR / "app", "*.py"),
            "seed": digest(settings.seed_dir, "*.json"),
            "questions": digest(QUESTIONS.parent, QUESTIONS.name),
        },
    }


def digest(folder: Path, pattern: str) -> str:
    """Ties the results to the files they came from. Read as text, so line endings don't matter."""
    files = sorted(folder.glob(pattern), key=lambda path: path.name)
    return hashlib.sha256("\0".join(f.read_text(encoding="utf-8") for f in files).encode()).hexdigest()


def save(path: Path, report: dict) -> None:
    """Replaces the file in one step, so an interruption can't leave half of it."""
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    os.replace(partial, path)


async def evaluate(output: Path) -> int:
    settings = Settings()
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))["questions"]
    sections = load_sections(settings.seed_dir)
    transport = httpx.ASGITransport(app=create_app(settings=settings))
    async with httpx.AsyncClient(transport=transport, base_url="http://service", timeout=None) as service:
        health = (await service.get("/health")).json()
        if health["status"] != "ok":
            print(f"The model runtime is not ready: {health}", file=sys.stderr)
            return 2

        report = {"complete": False, "run": describe_run(settings), "totals": {}, "results": []}
        for item in questions:
            request = {"question": item["question"], "attachments": item["attachments"]}
            started = time.perf_counter()
            response = await service.post(
                "/ask", json=request, headers={"X-API-Key": f"demo-{item['principal']}"}
            )
            latency = round(time.perf_counter() - started, 1)
            body = response.json()
            result = {
                **{key: item[key] for key in COPIED_FIELDS},
                "expected_status": item["expected_status"],
                "expected_source_ids": item["expected_source_ids"],
                "http_status": response.status_code,
                "latency_s": latency,
                **grade(item, response.status_code, body, sections),
                "response": body,
            }
            report["results"].append(result)
            report["totals"] = summarise(report["results"])
            report["complete"] = len(report["results"]) == len(questions)
            save(output, report)
            failed = [name for name, ok in result["checks"].items() if not ok]
            outcome = "pass" if result["passed"] else f"FAIL ({', '.join(failed)})"
            print(f"{item['id']} {item['category']:<12} {latency:>6.1f} s  {outcome}", flush=True)

    totals = report["totals"]
    print(json.dumps(totals, indent=2))
    # A wrong answer is a finding about a small model. A leak or a false excerpt is a defect.
    return int(totals["forbidden_strings_found"] > 0 or totals["excerpts_exact"] < totals["excerpts_checked"])


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the service with the real model.")
    parser.add_argument("--output", type=Path, default=RESULTS, help="where to save the results")
    return asyncio.run(evaluate(parser.parse_args().output))


if __name__ == "__main__":
    logging.getLogger("app").setLevel(logging.ERROR)  # the audit log would land between the results
    sys.exit(main())
