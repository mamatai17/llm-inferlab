import os
import pandas as pd

from llm_inferlab.config import ModelConfig, DecodeConfig
from llm_inferlab.generate import HFGenerator
from llm_inferlab.prompts import instruct

def main():
    os.makedirs("results", exist_ok=True)

    model_name = "Qwen/Qwen2.5-3B-Instruct"
    gen = HFGenerator(ModelConfig(model_name=model_name, load_4bit=False))

    dc = DecodeConfig(name="sample_balanced", do_sample=True, temperature=0.7, top_p=0.9, max_new_tokens=128)

    base_prompts = [
        "Explain transformers in one paragraph.",
        "Summarize overfitting in 2-3 sentences.",
        "Write a short meeting request email for a research role.",
        "Give 3 bullet points on vLLM vs Transformers inference.",
        "Write a 4-line poem about inference-time scaling."
    ]
    wrapped = [instruct(p) for p in base_prompts]

    rows = []
    for bs in [1, 2, 4, 8]:
        # repeat prompts to reach batch size
        prompts = (wrapped * ((bs + len(wrapped) - 1) // len(wrapped)))[:bs]
        out = gen.generate_batch(prompts, dc)
        rows.append({
            "model": model_name,
            "decode": dc.name,
            "batch_size": bs,
            "latency_s": out["latency_s"],
            "completion_tokens": out["completion_tokens"],
            "tok_per_sec": out["tok_per_sec"],
        })
        print(f"bs={bs}  latency={out['latency_s']:.3f}s  tok/s={out['tok_per_sec']:.2f}")

    df = pd.DataFrame(rows)
    df.to_csv("results/batch_scaling_qwen.csv", index=False)
    print("Saved: results/batch_scaling_qwen.csv")

if __name__ == "__main__":
    main()
