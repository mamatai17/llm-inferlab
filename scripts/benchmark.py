import os
import json
import pandas as pd

from llm_inferlab.config import ModelConfig, DecodeConfig
from llm_inferlab.generate import HFGenerator
from llm_inferlab.prompts import instruct
from llm_inferlab.guards import input_guard, output_guard, refusal_text

def main():
    os.makedirs("results", exist_ok=True)

    model_name = "Qwen/Qwen2.5-3B-Instruct"
    gen = HFGenerator(ModelConfig(model_name=model_name, load_4bit=False))

    decoding_grid = [
        DecodeConfig(name="greedy", do_sample=False, temperature=0.0, top_p=1.0, num_beams=1),
        DecodeConfig(name="sample_balanced", do_sample=True, temperature=0.7, top_p=0.9, num_beams=1),
        DecodeConfig(name="sample_creative", do_sample=True, temperature=1.0, top_p=0.95, num_beams=1),
        DecodeConfig(name="beam4", do_sample=False, temperature=0.0, top_p=1.0, num_beams=4),
    ]

    prompts = [
        "Explain transformers in one paragraph.",
        "Summarize the concept of overfitting in 2-3 sentences.",
        "Write a short email asking for a meeting to discuss a research role.",
    ]

    rows = []
    for p in prompts:
        g = input_guard(p)
        if not g.allowed:
            rows.append({"prompt": p, "blocked": True, "reason": g.reason, "text": refusal_text()})
            continue

        wrapped = instruct(p)
        for dc in decoding_grid:
            out = gen.generate_one(wrapped, dc)

            og = output_guard(out["text"])
            out["blocked"] = not og.allowed
            out["block_reason"] = og.reason if not og.allowed else ""
            out["prompt"] = p
            rows.append(out)

    df = pd.json_normalize(rows)
    outpath = "results/benchmark_qwen.csv"
    df.to_csv(outpath, index=False)
    print(f"Saved: {outpath}")
    print(df[["prompt", "decode.name", "latency_s", "completion_tokens", "tok_per_sec", "blocked"]].head(12))

if __name__ == "__main__":
    main()
