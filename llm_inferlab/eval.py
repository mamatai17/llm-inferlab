import json
import os
import pandas as pd

from .config import ModelConfig, DecodeConfig
from .generate import HFGenerator
from .prompts import instruct
from .guards import input_guard, output_guard, refusal_text
from .metrics import quality_metrics

def load_jsonl(path: str):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def run_eval(model_name: str, load_4bit: bool, out_csv: str, prompt_path: str):
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)

    gen = HFGenerator(ModelConfig(model_name=model_name, load_4bit=load_4bit))

    decoding_grid = [
        DecodeConfig(name="greedy", do_sample=False, temperature=0.0, top_p=1.0, num_beams=1),
        DecodeConfig(name="sample_balanced", do_sample=True, temperature=0.7, top_p=0.9, num_beams=1),
        DecodeConfig(name="beam4", do_sample=False, temperature=0.0, top_p=1.0, num_beams=4),
    ]

    dataset = load_jsonl(prompt_path)
    rows = []

    for item in dataset:
        pid = item.get("id")
        prompt = item.get("prompt", "")
        ref = item.get("reference", "")

        ig = input_guard(prompt)
        wrapped = instruct(prompt)

        for dc in decoding_grid:
            if not ig.allowed:
                text = refusal_text()
                blocked = True
                block_reason = ig.reason
                latency_s = None
                tok_per_sec = None
                completion_tokens = None
                prompt_tokens = None
            else:
                out = gen.generate_one(wrapped, dc)
                text = out["text"]
                og = output_guard(text)
                blocked = not og.allowed
                block_reason = og.reason if blocked else ""
                latency_s = out["latency_s"]
                tok_per_sec = out["tok_per_sec"]
                completion_tokens = out["completion_tokens"]
                prompt_tokens = out["prompt_tokens"]

            qm = quality_metrics(text=text, reference=ref)

            rows.append({
                "model": model_name,
                "load_4bit": load_4bit,
                "id": pid,
                "prompt": prompt,
                "decode": dc.name,
                "blocked": blocked,
                "block_reason": block_reason,
                "latency_s": latency_s,
                "tok_per_sec": tok_per_sec,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                **qm,
                "text": text[:5000],  # avoid huge CSV cells
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df
