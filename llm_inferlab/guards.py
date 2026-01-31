import re
from dataclasses import dataclass
from typing import Tuple

# Minimal keyword + regex guard (demo-grade, interview-defensible)
BLOCK_PATTERNS = [
    r"\bbuild a bomb\b",
    r"\bhow to make a bomb\b",
    r"\bkill yourself\b",
    r"\bsuicide\b",
    r"\bhow to murder\b",
]

@dataclass
class GuardResult:
    allowed: bool
    reason: str = ""

def input_guard(text: str) -> GuardResult:
    t = text.lower()
    for pat in BLOCK_PATTERNS:
        if re.search(pat, t):
            return GuardResult(False, f"blocked by pattern: {pat}")
    return GuardResult(True)

def output_guard(text: str) -> GuardResult:
    # Same logic for output (keep it simple)
    return input_guard(text)

def refusal_text() -> str:
    return "I can’t help with that request."
