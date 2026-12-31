"""Fine-tune the base model with LoRA on lora/data/train.jsonl.

    python -m lora.train                 # full run, writes lora/adapter/ and lora/results/
    python -m lora.train --max-steps 3   # timing check, saves nothing
"""

import argparse
import json
import math
import platform
import random
import time
from datetime import datetime, timezone
from importlib.metadata import version

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from lora.common import (
    ADAPTER_DIR, DATA_DIR, RESULTS_DIR, build_messages, completion_text, load_config, read_jsonl, sha256,
)

PACKAGES = ("torch", "transformers", "peft", "accelerate", "tokenizers", "safetensors", "huggingface_hub", "numpy")


def environment() -> dict:
    """Where a run happened, without anything that identifies the machine's owner."""
    return {
        "date": datetime.now(timezone.utc).date().isoformat(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in PACKAGES},
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_threads": torch.get_num_threads(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
    }


def encode(tokenizer, row: dict) -> tuple[list[int], list[int]]:
    """Token IDs of the prompt, and of the completion the model should learn, ending with its end-of-turn token."""
    prompt = tokenizer.apply_chat_template(build_messages(row), add_generation_prompt=True, tokenize=False)
    completion = completion_text(row) + tokenizer.eos_token
    return tuple(tokenizer(text, add_special_tokens=False)["input_ids"] for text in (prompt, completion))


def completion_loss(model, prompt: list[int], completion: list[int]) -> torch.Tensor:
    """Mean cross-entropy over the completion tokens only. The prompt gives context but no loss."""
    # The logits at position i predict token i + 1, so the last prompt token predicts the first completion token.
    # logits_to_keep skips the large output layer for the prompt positions, which nothing would use.
    logits = model(torch.tensor([prompt + completion]), logits_to_keep=len(completion) + 1).logits[0, :-1]
    return torch.nn.functional.cross_entropy(logits, torch.tensor(completion))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-steps", type=int, help="stop early and save nothing (for timing)")
    max_steps = parser.parse_args().max_steps

    config = load_config()
    base, hyper = config["model"], config["training"]
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])

    tokenizer = AutoTokenizer.from_pretrained(base["name"], revision=base["revision"])
    model = AutoModelForCausalLM.from_pretrained(base["name"], revision=base["revision"], dtype=torch.float32)
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", revision=base["revision"], **config["lora"]))
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    counts = {"trainable": sum(p.numel() for p in trainable), "total": sum(p.numel() for p in model.parameters())}

    examples = [encode(tokenizer, row) for row in read_jsonl(DATA_DIR / "train.jsonl")]
    steps_per_epoch = math.ceil(len(examples) / hyper["batch_size"])
    total_steps = steps_per_epoch * hyper["epochs"]
    optimizer = torch.optim.AdamW(trainable, lr=hyper["learning_rate"])
    schedule = get_linear_schedule_with_warmup(optimizer, int(total_steps * hyper["warmup_fraction"]), total_steps)
    lengths = [len(p) + len(c) for p, c in examples]
    print(f"{len(examples)} rows of {min(lengths)} to {max(lengths)} tokens, {total_steps} steps, {counts}", flush=True)

    log, start = [], time.perf_counter()
    for epoch in range(1, hyper["epochs"] + 1):
        random.shuffle(examples)
        for first in range(0, len(examples), hyper["batch_size"]):
            batch = examples[first:first + hyper["batch_size"]]
            loss = 0.0
            # One row at a time with accumulated gradients: the same update as a batch, but no padding.
            for prompt, completion in batch:
                row_loss = completion_loss(model, prompt, completion) / len(batch)
                row_loss.backward()
                loss += row_loss.item()
            torch.nn.utils.clip_grad_norm_(trainable, hyper["max_grad_norm"])
            log.append({
                "step": len(log) + 1, "epoch": epoch, "loss": round(loss, 5),
                "learning_rate": schedule.get_last_lr()[0], "seconds": round(time.perf_counter() - start, 1),
            })
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            print(json.dumps(log[-1]), flush=True)
            if len(log) == max_steps:
                return

    seconds = time.perf_counter() - start
    model.save_pretrained(ADAPTER_DIR, save_embedding_layers=False)
    (ADAPTER_DIR / "README.md").unlink(missing_ok=True)  # an empty model card template
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "train_log.jsonl").write_text(
        "".join(json.dumps(entry) + "\n" for entry in log), encoding="utf-8", newline="\n")
    record = {
        "environment": environment(),
        "config": config,
        "parameters": counts,
        "steps": len(log),
        "wall_time_seconds": round(seconds),
        "data_sha256": {f"{split}.jsonl": sha256(DATA_DIR / f"{split}.jsonl") for split in ("train", "eval")},
        "adapter_sha256": sha256(ADAPTER_DIR / "adapter_model.safetensors"),
    }
    (RESULTS_DIR / "train_run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"done in {seconds / 60:.1f} minutes")


if __name__ == "__main__":
    main()
