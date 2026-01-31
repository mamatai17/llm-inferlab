import os
from llm_inferlab.eval import run_eval

def main():
    os.makedirs("results", exist_ok=True)

    df = run_eval(
        model_name="Qwen/Qwen2.5-3B-Instruct",
        load_4bit=False,
        out_csv="results/eval_qwen.csv",
        prompt_path="data/prompts.jsonl",
    )

    # quick summary
    print("Saved: results/eval_qwen.csv")
    print(df.groupby(["decode"]).agg({
        "latency_s": "mean",
        "tok_per_sec": "mean",
        "rougeL": "mean",
        "rep_rate": "mean",
        "distinct_2": "mean",
        "blocked": "mean",
    }).round(4))

if __name__ == "__main__":
    main()
