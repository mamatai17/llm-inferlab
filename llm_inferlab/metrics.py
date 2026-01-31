import re
from collections import Counter
from typing import List, Optional, Dict, Any

def _try_load_rouge():
    try:
        import evaluate
        return evaluate.load("rouge")
    except Exception:
        return None

_ROUGE = _try_load_rouge()

def rouge_l(pred: str, ref: str) -> Optional[float]:
    if not ref or ref.strip().upper() == "REFUSE":
        return None
    if _ROUGE is None:
        return None
    out = _ROUGE.compute(predictions=[pred], references=[ref])
    return float(out["rougeL"])

def tokenize_words(text: str) -> List[str]:
    return re.findall(r"\b\w+\b", text.lower())

def repetition_rate(words: List[str]) -> float:
    if not words:
        return 0.0
    counts = Counter(words)
    repeats = sum(c - 1 for c in counts.values() if c > 1)
    return repeats / len(words)

def distinct_n(words: List[str], n: int) -> float:
    if len(words) < n or n <= 0:
        return 0.0
    ngrams = [tuple(words[i:i+n]) for i in range(len(words) - n + 1)]
    return len(set(ngrams)) / len(ngrams)

def quality_metrics(text: str, reference: str = "") -> Dict[str, Any]:
    words = tokenize_words(text)
    return {
        "word_count": len(words),
        "rep_rate": repetition_rate(words),
        "distinct_1": distinct_n(words, 1),
        "distinct_2": distinct_n(words, 2),
        "rougeL": rouge_l(text, reference),
    }
