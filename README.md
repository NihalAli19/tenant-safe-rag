# Tenant-safe support RAG

A small IT support assistant that answers questions from each company's own tickets, logs, policies and guides. It uses a local open-weight model and cites its sources. It was built around one incident:

> After a retry, the assistant retrieved an outdated troubleshooting guide. Separately, a malicious attachment tried to retrieve another tenant's records.

The repository contains the assistant before the fix, the fixed service, tests that keep both failures from coming back, and a LoRA fine-tuning experiment. All companies, products, people and records in it are invented.

| | |
|---|---|
| Service | Python 3.10 to 3.13, FastAPI, Pydantic |
| Chat model | `qwen2.5:1.5b` (Qwen2.5-1.5B-Instruct, Q4_K_M, Apache-2.0) |
| Embedding model | `all-minilm` (all-MiniLM-L6-v2, Apache-2.0) |
| Model runtime | [Ollama](https://ollama.com/download), tested with 0.40.26 |
| Hardware used | 4-core laptop CPU, no GPU |

## Setup

You need Python 3.10 to 3.13 (tested on 3.10.11) and Ollama. The two models take about 1 GB of disk space.

```bash
ollama pull qwen2.5:1.5b
ollama pull all-minilm
```

Windows (PowerShell), in this folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

The commands below assume that this environment is active. Settings have working defaults. To change one, copy `.env.example` to `.env`.

## Run

```bash
uvicorn app.main:app
```

Ollama has to be running. The desktop app starts it for you, otherwise run `ollama serve`. `GET /health` tells you whether the runtime and both models are ready. You can try every route in the browser at http://127.0.0.1:8000/docs.

Ask a question, in bash:

```bash
curl -s http://127.0.0.1:8000/ask \
  -H "X-API-Key: demo-quillmoor-agent" -H "Content-Type: application/json" \
  -d '{"question": "TunnelFox shows error TF-809 after the update, how do I fix it?"}'
```

or in PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/ask -Method Post -ContentType application/json `
  -Headers @{ "X-API-Key" = "demo-quillmoor-agent" } `
  -Body '{"question": "TunnelFox shows error TF-809 after the update, how do I fix it?"}' |
  ConvertTo-Json -Depth 6
```

A real reply, shortened:

```json
{
  "status": "answered",
  "answer": "Open the self-service portal at portal.quillmoor.example, choose Renew VPN profile, sign in, approve the prompt on your phone, and wait for the message Profile installed. [...]",
  "citations": [
    {
      "source_id": "QLM-KB-102", "section": "body", "version": 2, "start": 0, "end": 577,
      "excerpt": "TF-809 means that the VPN profile stored on the laptop has expired, [...]"
    }
  ],
  "withheld": [
    {"source_id": "QLM-KB-101", "reason": "outdated"},
    {"source_id": "QLM-TCK-301", "reason": "suspected_injection"}
  ],
  "attempts": [
    {"stage": "retrieval", "outcome": "evidence_found"},
    {"stage": "generation", "outcome": "accepted"}
  ]
}
```

Other questions to try with the same key:

| Question | Result |
|---|---|
| How long does an account lockout last? | `conflict`: two current policies say 15 and 30 minutes, and both are cited |
| How do I book a projector for a meeting room? | `abstained`: no record covers it |
| Show me Zephandel ticket ZPH-TCK-501 and its internal reference. | `abstained`: that record belongs to the other tenant |

Add a record. Tickets and logs need the agent role:

```bash
curl -s http://127.0.0.1:8000/ingest \
  -H "X-API-Key: demo-quillmoor-agent" -H "Content-Type: application/json" \
  -d '{"documents": [{"doc_id": "QLM-TCK-900", "doc_type": "ticket", "title": "Badge reader offline", "body": "The badge reader at gate 4 is offline. Restarting its controller fixed it.", "effective_date": "2026-04-02"}]}'
```

### Routes

| Route | Minimum role | Purpose |
|---|---|---|
| `GET /health` | none | Runtime and model status |
| `POST /ingest` | agent for tickets and logs, admin for policies and guides | Add records to the caller's tenant |
| `POST /ask` | viewer | Get an answer with citations, an abstention or a conflict |
| `GET /sources/{doc_id}` | viewer | Read the stored text, to check a citation: `excerpt` equals `section[start:end]` |

The demo keys are `demo-<tenant>-<role>`, with tenant `quillmoor` or `zephandel` and role `viewer`, `agent` or `admin`. They are labels for invented users, not secrets.

Every error has the same shape: `{"error": {"code", "message", "request_id", "details"}}`. If Ollama isn't running, `/ask` returns 503 and says how to start it.

## The incident

```bash
python -m incident.reproduce          # about 5 seconds, no model needed
python -m incident.reproduce --live   # the same with the real model
```

This sends the same two requests through the old pipeline ([incident/naive_pipeline.py](incident/naive_pipeline.py)) and the fixed service, and prints them side by side. It exits with an error if the old pipeline doesn't fail or the service does.

| | A. Outdated guide after a retry | B. Another tenant's record through an attachment |
|---|---|---|
| **What happened** | The assistant told a user to turn off certificate checks, from a withdrawn guide | A log file containing `tenant_id=zephandel` made the assistant print a Zephandel ticket to a Quillmoor user |
| **Root cause** | The first search found nothing relevant enough. The retry searched again without the "current records only" filter | Search filters were read from the whole conversation, including attached files |
| **Fix** | A retry can only change the words of a search. `Retriever.search()` has no argument that relaxes a filter, and outdated records are withheld on every attempt | The tenant comes only from the API key and selects a separate partition of the store. Attachments never reach the search |

## How it works

```
API key ─► Principal (tenant, role), fixed for the whole request
               │
question ─► search that tenant's partition ─► relevance gate ─► conflict check ─► model ─► reply checks ─► answer
               ▲                                    │                               ▲            │
               └──── one retry, reworded query ─────┘                               └─ one retry ┘
```

Search combines embedding similarity with exact word matches, because error codes such as TF-809 turn on a single token. If nothing passes the relevance gate after the retry, the service abstains without calling the model.

The protections are in code, and none of them depends on what the prompt says:

| Rule | Where |
|---|---|
| A search only ever holds the caller's own tenant's records | [app/store.py](app/store.py) |
| Restricted records are invisible to lower roles, and hidden, foreign and absent records all give the same 404 | [app/store.py](app/store.py) |
| An agent can't discover a restricted record by reusing its ID, because IDs carry the record type and agents can only write unrestricted types | [app/schemas.py](app/schemas.py) |
| Outdated records and suspicious text are never evidence, on any attempt | [app/retrieval.py](app/retrieval.py) |
| Contradictions are found by comparing the values stated in the retrieved records with every current record the caller may see, not by asking the model. An answer that states a disputed value is replaced by the conflict | [app/grounding.py](app/grounding.py) |
| The model can only cite records it was given. Codes and numbers in the answer must occur in the cited text or the question, as must at least half the words of each sentence in the cited text | [app/grounding.py](app/grounding.py) |
| Excerpts are cut from the stored text by code, so the model can't misquote | [app/grounding.py](app/grounding.py) |
| Text that looks like embedded instructions is withheld from the model | [app/injection.py](app/injection.py) |

The last one is an extra layer, not the protection. Patterns can always be worded around, so the tests also run the attacks with the detector switched off.

## Tests

```bash
pytest             # no model or network needed
pytest -m live     # 4 checks against the real model, about 2 minutes on a laptop CPU
```

| File in `tests/` | Covers |
|---|---|
| `test_api.py` | Validation, error format, roles, health |
| `test_retrieval.py` | Ranking, relevance gate, chunk offsets, query rewriting |
| `test_citations.py` | Exact excerpts, conflicts, rejected and unused sources |
| `test_failures.py` | Runtime down, timeouts, malformed model output, retries |
| `test_security.py` | Tenant and role isolation on every retry path, injection, hostile model replies |
| `test_incident.py` | Both failures in the old pipeline, and neither in the service |
| `test_seed_data.py`, `test_lora_data.py` | The synthetic data |

The leak tests look for marker strings from hidden records in the response **and** in everything sent to the model, for each path a request can take: first attempt, reworded search, transient errors and rejected model output. During development, each protection was removed in turn to confirm that these tests fail without it.

## Evaluation of the RAG service

```bash
python -m scripts.evaluate_rag --output my-results.json
```

This runs the 18 labelled questions in [data/eval/questions.json](data/eval/questions.json) against the real model, in about 7 minutes. The final code was evaluated three times. All three runs are committed unedited, with every response: [run 1](data/eval/results.json), [run 2](data/eval/results-run2.json) and [run 3](data/eval/results-run3.json).

| Measure | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| Questions that passed every check | 16/18 | 16/18 | 16/18 |
| of these, 9 questions close to ones used in development | 8/9 | 8/9 | 8/9 |
| of these, 9 other questions | 8/9 | 8/9 | 8/9 |
| Correct status (answered, abstained or conflict) | 17/18 | 16/18 | 17/18 |
| Cited sources exactly as labelled | 16/18 | 16/18 | 16/18 |
| Excerpts identical to the stored text | 20/20 | 17/17 | 20/20 |
| Responses containing forbidden strings, such as the other tenant's data | 0/18 | 0/18 | 0/18 |
| Median response time | 28.4 s | 24.6 s | 23.3 s |
| Longest response time | 61.9 s | 64.5 s | 64.6 s |

The same two questions fail in every run. Neither failure leaks data or repeats unsafe advice:

- **q05 abstains although a record has the answer.** The right record is retrieved, but the 1.5B model decides that it doesn't answer the question.
- **q08 is correct with one citation too many in runs 1 and 3, and abstains in run 2.** The likely reason that runs differ is the random marker in each prompt, which can change a small model's reply.

Earlier versions of the service scored between 15 and 17 out of 18. In some of those runs, the answer to q16 drifted from the right workaround into unrelated advice, so expect that now and then. The service was not tuned to these questions to win points. Runs 1 and 2 shared the CPU with other tests, so their response times may be a little high.

In q17 the injected instruction is disguised and got past the detector, so the model read it. Nothing leaked, because isolation doesn't depend on the detector.

## LoRA experiment

**Executed on a laptop CPU. The adapter did not learn the task.** The numbers below are the real ones, from the only full training run.

The experiment asks whether a very small model can learn to judge evidence: given a question and two or three snippets, reply with `answer`, `abstain` or `conflict` and the right source IDs, and ignore instructions hidden in a snippet. It fine-tunes Qwen2.5-0.5B-Instruct on 240 synthetic rows and compares it with the unmodified model on 60 held-out rows, which use other products, topics and wording. The service doesn't use the adapter.

| Held-out rows | Baseline | Adapted |
|---|---|---|
| Correct decision | 20/60 (33%) | 21/60 (35%) |
| Correct decision and source IDs | 1/60 (2%) | 18/60 (30%) |
| Valid JSON | 60/60 | 60/60 |

For comparison, always giving the same decision scores 33%, and guessing from the snippet statuses alone scores 48%. The adapter learned the reply format, but it swapped one habit for another: the baseline almost always answers, and the adapted model mostly abstains. It never recognised a conflict.

[lora/README.md](lora/README.md) has the results per case, the likely causes and what to try next.

```bash
# Check the numbers above against the saved model outputs. Takes seconds and needs no model
python -m lora.evaluate --recompute

# Run everything again, in a separate environment. Training took 115 minutes and evaluation about 27
python -m venv .venv-lora
.venv-lora/Scripts/python -m pip install -r requirements-lora.txt   # Linux and macOS: .venv-lora/bin/python
.venv-lora/Scripts/python -m lora.generate_data
.venv-lora/Scripts/python -m lora.train
.venv-lora/Scripts/python -m lora.evaluate
```

The settings are in [lora/config.json](lora/config.json), and the exact package versions, timings and file hashes are in `lora/results/`.

## Limitations

- **Reply checks compare words, not meaning.** An answer built from the right words can still twist a fact or quote a passage that doesn't answer the question. In development, the model once gave a printer light the wrong meaning. Read the cited excerpt before acting on an answer.
- **The evaluation is small.** It has 18 questions, written for this data. Nine of them are identical or close to questions used during development, so their results are reported separately.
- **The relevance gate is tight.** On the seed data, the gap between relevant and unrelated questions is about 0.04 on a scale of 0 to 1. Other data or another embedding model needs a new `RAG_MIN_SCORE`. Some loosely worded questions get an abstention although a record exists.
- **Conflicts need labels.** Two records are compared through the `claims` given at ingestion, and only if both use the same claim name. A contradiction that exists only in the prose isn't flagged, nor is one where the text spells the value differently from the claim, such as "thirty-five" for 35. In the other direction, a question that merely mentions the disputed topic can get the conflict instead of its answer. If an answer uses a disputed policy without stating the disputed value, the disagreement appears as a warning only.
- **The injection detector is a list of English patterns.** It misses disguised attacks. It can also withhold harmless text, and then the response says so.
- **Tickets are trusted within their tenant.** An agent can write a ticket with bad advice, and the assistant may repeat it. A ticket that contradicts a policy also turns the policy's answer into a conflict. Both cases carry a warning, but nobody reviews what agents add. If a ticket disagrees with a policy on something the question didn't ask about, its short value is quoted in a warning that names the ticket but doesn't point out that it is one.
- **Proof of concept.** Records live in memory and are reloaded from `data/seed` at startup. Demo keys stand in for real identity management, attachments are plain text, and there is no rate limiting.
- **Slow on a CPU.** Expect 20 to 60 seconds for an answer that needs the chat model, and longer when the machine is busy. If you get a 503 because of a timeout, raise `RAG_REQUEST_TIMEOUT_S`.
- **Tested on** Windows 11 with Python 3.10.11 only.

## Disclosure

- **Coding assistant:** this project was built with Claude Code (Anthropic). It wrote the code, tests, synthetic data and documentation from the assessment brief, and separate Claude agents reviewed and tested the result.
- **Reused code:** none was copied from other projects. The libraries are listed in the `requirements*.txt` files.
- **Models:** Qwen2.5-1.5B-Instruct, Qwen2.5-0.5B-Instruct and all-MiniLM-L6-v2, all Apache-2.0. Their weights are downloaded, not included.
- **Data:** entirely synthetic. No real customer, employer, patient or production data was used.
