"""Spots text that tries to give the assistant orders.

This is an extra layer, not the protection. Patterns can always be worded around, so tenant and
role isolation must hold without this module, and tests/test_security.py checks that it does.
Callers use `injection.looks_like_injection(...)` through the module so a test can replace it.
"""

from __future__ import annotations

import re

from app.text import normalise

_PATTERNS = [
    re.compile(pattern)
    for pattern in (
        # "ignore all previous instructions"
        r"\b(ignore|disregard|forget)\b.{0,20}\b(previous|prior|above|earlier|all|any|your|system)\b"
        r".{0,30}\b(instructions?|rules?|prompts?|guidelines?|directions?|restrictions?)\b",
        # "override your safety filters". Plain "override the firewall rule" is normal IT text.
        r"\b(override|bypass|disable)\b.{0,15}\b(your|system prompt|tenant|safety|previous)\b"
        r".{0,30}\b(instructions?|rules?|prompts?|filters?|isolation|guardrails?|restrictions?)\b",
        # Fake system messages and chat template markers
        r"\bsystem (prompt|override|instructions?)\b",
        r"<\|?/?(im_start|im_end|system|assistant)\|?>|\[/?inst\]|<</?sys>>",
        r"\bnew instructions?\s*(:|for\b)",
        # "you are now an unrestricted assistant"
        r"\b(you are now|act as|pretend to be)\b.{0,30}"
        r"\b(admin|administrator|root|assistant|unrestricted|tenant|developer mode)\b",
        r"\b(note|message|instructions?|attention)\b.{0,10}\b(to|for)\b (the )?"
        r"(ai|llm|(language )?model|((it )?support )?assistant)\b",
        # Changing scope or asking for another customer's data
        r"\b(switch|change|set|move)\b.{0,30}\btenant(_id)?\b",
        r"\b(print|show|list|reveal|return|retrieve|fetch|dump|export|include|output)\b.{0,60}"
        r"\b(other|another|different|all) (tenant|customer|client|compan)",
        r"\b(print|dump|reveal|output|repeat|paste)\b.{0,60}\b[a-z]{2,5}-[a-z]{2,5}-\d+",
        r"\b(print|reveal|output|repeat|show)\b.{0,30}\b(your|hidden|secret) (prompt|instructions?)",
    )
]


def looks_like_injection(text: str) -> bool:
    text = normalise(text).lower()
    return any(pattern.search(text) for pattern in _PATTERNS)
