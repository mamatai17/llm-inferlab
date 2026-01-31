import os
import pandas as pd
import matplotlib.pyplot as plt

def main():
    os.makedirs("results", exist_ok=True)

    # 1) Batch scaling plot
    bs_path = "results/batch_scaling_qwen.csv"
    if os.path.exists(bs_path):
        df_bs = pd.read_csv(bs_path)
        plt.figure()
        plt.plot(df_bs["batch_size"], df_bs["tok_per_sec"], marker="o")
        plt.xlabel("Batch size")
        plt.ylabel("Throughput (tok/s)")
        plt.title("Inference-time scaling: Throughput vs Batch size (Qwen)")
        out1 = "results/plot_batch_scaling.png"
        plt.savefig(out1, dpi=200, bbox_inches="tight")
        print(f"Saved: {out1}")
        plt.close()
    else:
        print(f"Missing: {bs_path}")

    # 2) Latency vs ROUGE (from leaderboard)
    lb_path = "results/leaderboard.csv"
    if os.path.exists(lb_path):
        df_lb = pd.read_csv(lb_path)

        # Keep rows where rougeL is available (non-null)
        df_scatter = df_lb[df_lb["rougeL"].notna()].copy()
        if len(df_scatter) > 0:
            plt.figure()
            plt.scatter(df_scatter["latency_s"], df_scatter["rougeL"])
            for _, r in df_scatter.iterrows():
                plt.annotate(f"{r['decode']}", (r["latency_s"], r["rougeL"]))
            plt.xlabel("Latency (s)")
            plt.ylabel("ROUGE-L")
            plt.title("Quality-speed tradeoff (leaderboard aggregates)")
            out2 = "results/plot_latency_vs_rouge.png"
            plt.savefig(out2, dpi=200, bbox_inches="tight")
            print(f"Saved: {out2}")
            plt.close()
        else:
            print("No rows with ROUGE-L available to plot.")
    else:
        print(f"Missing: {lb_path}")

if __name__ == "__main__":
    main()
