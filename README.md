# LLM Inference-Time Scaling & Evaluation

A lightweight benchmarking and evaluation framework for analyzing **inference-time scaling**, **latency–throughput tradeoffs**, and **output quality** of large language models (LLMs).

The project is designed as a reproducible proof-of-concept for comparing **decoding strategies**, **batch sizes**, and **model variants** using PyTorch and Hugging Face Transformers.

---

## What This Project Does

- Benchmarks **latency** and **throughput (tokens/sec)** across decoding strategies:
  - greedy
  - nucleus sampling (temperature / top-p)
  - beam search
- Demonstrates **inference-time scaling** via batch-size throughput experiments
- Evaluates **output quality** using:
  - ROUGE-L (when references are available)
  - diversity metrics (distinct-n)
  - repetition rate
- Compares model variants:
  - Qwen 3B (FP16)
  - Mistral 7B (4-bit quantized)
- Includes **prompt templates**, **safety guards**, and reusable evaluation pipelines
- Produces reproducible **CSV artifacts and plots**

---

## Repository Structure

```text
llm-inferlab/
├── llm_inferlab/      # Core inference & evaluation logic
├── scripts/           # Benchmarking and comparison runners
├── data/              # Prompt sets
├── results/           # CSV outputs and plots
├── pyproject.toml
└── README.md
```

---

## Setup (Windows)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -U pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -e .
pip install transformers accelerate datasets evaluate numpy pandas tqdm pydantic bitsandbytes
pip install nltk absl-py rouge-score matplotlib
```

---

## Quickstart

### Benchmark decoding latency & throughput
```powershell
python scripts\benchmark.py
```

### Evaluate output quality
```powershell
python scripts\eval_run.py
```

### Compare models and generate leaderboard
```powershell
python scripts\compare.py
```

### Inference-time scaling (batch size)
```powershell
python scripts\batch_benchmark.py
```

### Generate plots
```powershell
python scripts\plot_results.py
```

---

## Example Results

- **Throughput scaling:** ~9× tokens/sec improvement from batch size 1 → 8  
- **Quality–speed tradeoff:** nucleus sampling provides the best latency–quality balance  
- **Model comparison:** smaller models achieve higher throughput; larger models trade speed for marginal quality gains  

**Generated artifacts**
- `results/leaderboard.csv`
- `results/plot_batch_scaling.png`
- `results/plot_latency_vs_rouge.png`

---

## Notes (Hardware / Backend)
- HF benchmarks were run on **Qwen2.5-3B-Instruct**.
- vLLM benchmarks were run on **Qwen2.5-1.5B-Instruct** under **WSL2** due to 8GB VRAM limits on an RTX 4060 Laptop GPU.
- Beam search is evaluated only for the HF backend. vLLM benchmarks focus on greedy + sampling due to SamplingParams limitations in vLLM v0.15.

---

## License

MIT
