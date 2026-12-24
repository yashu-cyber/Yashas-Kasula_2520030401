# Week 12: Select Generation Defaults from Measured Evidence (Release v0.2)

## Aim
To empirically evaluate text-generation decoding strategies on a local lightweight Hugging Face language model (`openai-community/gpt2`), select evidence-backed generation defaults for **Release v0.2**, record the decision in [ADR-001.md](./ADR-001.md), and demonstrate those defaults in a working Python application ([main.py](./main.py)).

## Objectives
1. Compare Greedy decoding, Temperature sampling (`T = 0.3, 0.7, 1.2`), Top-K (`K = 40`), Top-P (`P = 0.9`), and combined configurations (`T=0.7, K=50, P=0.9` with and without `repetition_penalty=1.15`).
2. Evaluate all 8 configurations across a fixed, reproducible 12-prompt dataset ([dataset.json](./dataset.json)) spanning `factual_technical`, `analytical_reasoning`, and `creative_continuation` tasks using 3 fixed seeds (`42`, `101`, `2026`).
3. Measure actual evidence across response quality, relevance/correctness, repetition (`distinct_1`, `distinct_2`, 3-gram repetition rate, 4-gram loop detection), inter-seed diversity, generation latency, and fixed-seed reproducibility.
4. Formalize the engineering decision in [ADR-001.md](./ADR-001.md) as **Release v0.2** (superseding Week 6/Week 10 `v0.1` greedy baseline).
5. Deliver a FastAPI + CLI application ([main.py](./main.py)) and visual comparison charts ([results/charts/](./results/charts/)).

## Reuse from Previous Weeks
- **Week 6 (`golden_set.json`, `main.py`):** Reused keyword-coverage scoring (`compute_keyword_coverage`) and release versioning convention (`v0.1` baseline -> `v0.2` evidence-driven defaults). Adapted prompts into completion stems suited for GPT-2 base causal LM.
- **Week 7 (`main.py`):** Reused local `openai-community/gpt2` loading via Hugging Face `transformers`.
- **Week 10 (`app.py`):** Reused the FastAPI + HTML single-page interactive pattern and millisecond timing pattern for `main.py`.

## Methodology
- **Model:** `openai-community/gpt2` (124M parameters, cached locally, executed on CPU for strict cross-run determinism).
- **Dataset:** 12 fixed prompts (`P01`–`P12`) × 8 decoding configs × 3 seeds = **288 benchmark runs**, plus **24 reproducibility checks** (`seed=42` repeat check on `P01`, `P05`, `P09`).
- **Evaluation Metrics:**
  - **Relevance & Correctness (0–100):** `0.55 * keyword_coverage_pct + 0.45 * tfidf_reference_similarity_pct`.
  - **Non-Repetition (0–100):** `100 * (0.5 * distinct_2 + 0.5 * (1 - trigram_repetition_rate))`, penalized by `-25` when a 4-gram repeats ≥ 2 times or a 3-gram repeats ≥ 3 times (`loop_detected`).
  - **Fluency & Adequacy (0–100):** Length adequacy (`min(1, words/25) * 70`) + terminal punctuation (`30` if `.`/`!`/`?` present, else `10`).
  - **Composite Quality Score (0–100):** `0.40 * relevance + 0.35 * non_repetition + 0.25 * fluency`.
  - **Inter-Seed Diversity:** Mean pairwise bigram Jaccard distance (`1 - |B_i ∩ B_j| / |B_i ∪ B_j|`) across seeds `[42, 101, 2026]`.
  - **Latency & Throughput:** Wall-clock milliseconds (`time.perf_counter()`) and tokens/second.

## Project Structure
```text
Week 12/
  README.md
  ADR-001.md
  requirements.txt
  main.py
  benchmark.py
  dataset.json
  terminal_output.txt
  results/
    raw_results.csv
    summary.csv
    category_summary.csv
    reproducibility_check.csv
    charts/
      01_quality_vs_repetition.png
      02_diversity_vs_relevance_tradeoff.png
      03_latency_and_throughput.png
      04_category_quality_heatmap.png
  outputs/
    sample_generations.md
    app_demo_output.txt
```

## Setup
```bash
cd "Week 12"
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Execution

### 1. Run the Full Benchmark
```bash
python benchmark.py 2>&1 | tee terminal_output.txt
```
To regenerate charts only from existing CSVs:
```bash
python benchmark.py --charts-only
```

### 2. Run the Release v0.2 Application
- **Non-interactive comparison demo (v0.2 vs v0.1):**
  ```bash
  python main.py --demo
  ```
- **Single prompt generation:**
  ```bash
  python main.py --prompt "Binary search finds a target element in a sorted array by repeatedly"
  ```
- **Interactive CLI:**
  ```bash
  python main.py --cli
  ```
- **FastAPI Web UI (`http://127.0.0.1:8000`):**
  ```bash
  python main.py --serve
  ```

## Measured Results Summary

| Config | Quality (0–100) | Relevance | Keyword Cov. | 3-gram Rep. | Loop Rate | Diversity | Latency (ms) | Reproducibility |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `greedy` | 39.49 | 11.27 | 15.00% | 43.38% | 100.00% | 0.0000 | 1237.52 | 100.0% |
| `temp_0.3` | 44.65 | 10.11 | 13.33% | 29.26% | 88.89% | 0.9144 | 1400.96 | 100.0% |
| `temp_0.7` | 59.97 | 9.34 | 11.67% | 3.24% | 22.22% | 0.9771 | 1463.82 | 100.0% |
| `temp_1.2` | 60.80 | 3.47 | 4.44% | 0.00% | 0.00% | 0.9997 | 1205.93 | 100.0% |
| `top_k_40` | 62.13 | **12.74** | **17.22%** | 1.85% | 19.44% | 0.9873 | 1392.28 | 100.0% |
| **`top_p_0.9` (v0.2)** | **62.38** | 7.98 | 9.44% | 0.34% | 5.56% | 0.9943 | 1617.23 | 100.0% |
| `combo_t0.7_k50_p0.9` | 54.68 | 10.75 | 12.78% | 11.23% | 52.78% | 0.9682 | 1532.95 | 100.0% |
| `combo_t0.7_k50_p0.9_rp1.15` | 61.59 | 6.12 | 7.78% | **0.00%** | **0.00%** | 0.9883 | 1348.26 | 100.0% |

## Conclusion
Empirical benchmarking proves that the **v0.1 greedy baseline** fails on multi-sentence completions with a **100.0% repetition loop rate** and the lowest composite quality (**39.49**). **Top-P nucleus sampling (`top_p=0.9, temperature=1.0, top_k=0, repetition_penalty=1.0`)** is selected as the **Release v0.2 default** because it achieves the **highest composite quality (62.38 ± 3.91)**, near-zero repetition loops (**5.56%**), **0.9943** inter-seed diversity, and **100.0%** deterministic replay when seeded, while avoiding the topic drift of `T=1.2` and the keyword suppression of `repetition_penalty=1.15`.
