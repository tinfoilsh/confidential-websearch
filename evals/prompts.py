"""Prompt-injection policy loaded from the file the Go server embeds.

The server compiles internal/safeguard/prompt_injection_policy.txt in via
//go:embed. Reading the same file here keeps the eval grading the exact policy
text production runs.
"""

from __future__ import annotations

from pathlib import Path

_POLICY_PATH = (
    Path(__file__).resolve().parent.parent
    / "internal"
    / "safeguard"
    / "prompt_injection_policy.txt"
)

PROMPT_INJECTION_POLICY: str = _POLICY_PATH.read_text()
