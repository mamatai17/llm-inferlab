import os
import pandas as pd
import argparse

from llm_inferlab.config import ModelConfig, DecodeConfig
from llm_inferlab.backend import load_backend
from llm_inferlab.prompts import instruct


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="hf", choices=["hf", "vllm"], help="Inference backend")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct", help="Model name or path")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)

    # ✅ backend selector (hf or vllm)
    gen = load_backend(
        args.backend,
        ModelConfig(model_name=args.model, load_4bit=False)
    )

    dc = DecodeConfig(
        name="sample_balanced",
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        max_new_tokens=128,
    )

    base_prompts = [
        "Explain transformers in one paragraph.",
        "Summarize overfitting in 2-3 sentences.",
        "Write a short meeting request email for a research role.",
        "Give 3 bullet points on vLLM vs Transformers inference.",
        "Write a 4-line poem about inference-time scaling.",
    ]
    wrapped = [instruct(p) for p in base_prompts]

    rows = []
    for bs in [1, 2, 4, 8]:
        prompts = (wrapped * ((bs + len(wrapped) - 1) // len(wrapped)))[:bs]
        out = gen.generate_batch(prompts, dc)

        rows.append({
            "model": args.model,
            "backend": args.backend,
            "decode": dc.name,
            "batch_size": bs,
            "latency_s": out["latency_s"],
            "completion_tokens": out["completion_tokens"],
            "tok_per_sec": out["tok_per_sec"],
        })

        print(f"backend={args.backend} bs={bs}  latency={out['latency_s']:.3f}s  tok/s={out['tok_per_sec']:.2f}")

    df = pd.DataFrame(rows)

    out_csv = f"results/batch_scaling_qwen_{args.backend}.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
