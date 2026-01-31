import os
import pandas as pd

from llm_inferlab.eval import run_eval

def summarize(df: pd.DataFrame) -> pd.DataFrame:
    # Aggregates per model + decode strategy
    agg = (df.groupby(["model", "load_4bit", "decode"])
             .agg(
                 prompts=("id", "count"),
                 blocked_rate=("blocked", "mean"),
                 latency_s=("latency_s", "mean"),
                 tok_per_sec=("tok_per_sec", "mean"),
                 rougeL=("rougeL", "mean"),
                 rep_rate=("rep_rate", "mean"),
                 distinct_2=("distinct_2", "mean"),
             )
             .reset_index()
          )
    # Round for readability
    for col in ["blocked_rate", "latency_s", "tok_per_sec", "rougeL", "rep_rate", "distinct_2"]:
        agg[col] = agg[col].astype(float).round(4)
    return agg.sort_values(["model", "decode"])

def main():
    os.makedirs("results", exist_ok=True)

    runs = []

    # Model A: Qwen
    runs.append(run_eval(
        model_name="Qwen/Qwen2.5-3B-Instruct",
        load_4bit=False,
        out_csv="results/eval_qwen.csv",
        prompt_path="data/prompts.jsonl",
    ))

    # Model B: Mistral (4-bit)
    runs.append(run_eval(
        model_name="mistralai/Mistral-7B-Instruct-v0.2",
        load_4bit=True,
        out_csv="results/eval_mistral.csv",
        prompt_path="data/prompts.jsonl",
    ))

    df_all = pd.concat(runs, ignore_index=True)
    leaderboard = summarize(df_all)

    outpath = "results/leaderboard.csv"
    leaderboard.to_csv(outpath, index=False)

    print(f"Saved: {outpath}")
    print(leaderboard)

if __name__ == "__main__":
    main()
