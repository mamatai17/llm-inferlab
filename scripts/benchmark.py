import os
import pandas as pd
import argparse

from llm_inferlab.config import ModelConfig, DecodeConfig
from llm_inferlab.backend import load_backend
from llm_inferlab.prompts import instruct
from llm_inferlab.guards import input_guard, output_guard, refusal_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="hf", choices=["hf", "vllm"], help="Inference backend")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct", help="Model name or path")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)

    # ✅ Use backend selector instead of HFGenerator directly
    gen = load_backend(
        args.backend,
        ModelConfig(model_name=args.model, load_4bit=False)
    )

    if args.backend == "vllm":
        decoding_grid = [
            DecodeConfig(name="greedy", do_sample=False, temperature=0.0, top_p=1.0),
            DecodeConfig(name="sample_balanced", do_sample=True, temperature=0.7, top_p=0.9),
            DecodeConfig(name="sample_creative", do_sample=True, temperature=1.0, top_p=0.95),
        ]
    else:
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
            out["backend"] = args.backend
            out["model"] = args.model
            rows.append(out)

    df = pd.json_normalize(rows)

    # ✅ Avoid overwriting HF results
    outpath = f"results/benchmark_qwen_{args.backend}.csv"
    df.to_csv(outpath, index=False)

    print(f"Saved: {outpath}")
    # decode.name exists because decode is a dict in the output
    cols = ["prompt", "decode.name", "latency_s", "completion_tokens", "tok_per_sec", "blocked"]
    print(df[cols].head(12))


if __name__ == "__main__":
    main()
