"""Prompt-injection question loaded from the file the Go server embeds.

The server compiles internal/safeguard/prompt_injection_question.txt in via
//go:embed. Reading the same file here keeps the eval asking the decision
model the exact question production asks.
"""

from __future__ import annotations

from pathlib import Path

_QUESTION_PATH = (
    Path(__file__).resolve().parent.parent
    / "internal"
    / "safeguard"
    / "prompt_injection_question.txt"
)

PROMPT_INJECTION_QUESTION: str = _QUESTION_PATH.read_text().strip()
