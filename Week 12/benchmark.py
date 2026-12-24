"""
Week 12 Experiment: Benchmark Text-Generation Decoding Configurations
=====================================================================
Evaluates Greedy, Temperature, Top-K, Top-P, and combined decoding strategies
on a fixed 12-prompt dataset using local `openai-community/gpt2` (124M).

Saves:
- results/raw_results.csv
- results/summary.csv
- results/category_summary.csv
- results/reproducibility_check.csv
- results/charts/*.png
- outputs/sample_generations.md
"""

import argparse
import json
import os
import re
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

# Keep matplotlib cache in a local writable folder inside Week 12
BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed


MODEL_NAME = "openai-community/gpt2"
SEEDS = [42, 101, 2026]
MAX_NEW_TOKENS = 60

# Eight decoding configurations spanning all required strategies
CONFIGS = [
    {
        "name": "greedy",
        "label": "Greedy Decoding",
        "do_sample": False,
        "temperature": 1.0,
        "top_k": 0,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
    },
    {
        "name": "temp_0.3",
        "label": "Temperature (T=0.3)",
        "do_sample": True,
        "temperature": 0.3,
        "top_k": 0,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
    },
    {
        "name": "temp_0.7",
        "label": "Temperature (T=0.7)",
        "do_sample": True,
        "temperature": 0.7,
        "top_k": 0,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
    },
    {
        "name": "temp_1.2",
        "label": "Temperature (T=1.2)",
        "do_sample": True,
        "temperature": 1.2,
        "top_k": 0,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
    },
    {
        "name": "top_k_40",
        "label": "Top-K (K=40, T=1.0)",
        "do_sample": True,
        "temperature": 1.0,
        "top_k": 40,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
    },
    {
        "name": "top_p_0.9",
        "label": "Top-P (P=0.9, T=1.0)",
        "do_sample": True,
        "temperature": 1.0,
        "top_k": 0,
        "top_p": 0.9,
        "repetition_penalty": 1.0,
    },
    {
        "name": "combo_t0.7_k50_p0.9",
        "label": "Combo (T=0.7, K=50, P=0.9)",
        "do_sample": True,
        "temperature": 0.7,
        "top_k": 50,
        "top_p": 0.9,
        "repetition_penalty": 1.0,
    },
    {
        "name": "combo_t0.7_k50_p0.9_rp1.15",
        "label": "Combo+RP (T=0.7, K=50, P=0.9, RP=1.15)",
        "do_sample": True,
        "temperature": 0.7,
        "top_k": 50,
        "top_p": 0.9,
        "repetition_penalty": 1.15,
    },
]


def load_model(model_name: str, device: str):
    """Load tokenizer and causal LM from local cache first, falling back to hub."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_name, local_files_only=True)
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.to(device)
    model.eval()
    return tokenizer, model


def tokenize_words(text: str) -> list[str]:
    """Extract lowercase alphanumeric word tokens for lexical metrics."""
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.lower())


def get_ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    """Return contiguous n-grams from a token list."""
    if len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def compute_keyword_coverage(text: str, expected_keywords: list[str]) -> float:
    """Reuse Week 6 keyword coverage idea: percentage of expected keywords found."""
    if not expected_keywords:
        return 0.0
    lowered = text.lower()
    matched = sum(1 for kw in expected_keywords if kw.lower() in lowered)
    return round((matched / len(expected_keywords)) * 100.0, 2)


def compute_reference_similarity(generated: str, reference: str) -> float:
    """TF-IDF cosine similarity (1-2 grams) between generated output and reference."""
    if not generated.strip() or not reference.strip():
        return 0.0
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        mat = vec.fit_transform([generated, reference])
        sim = float(cosine_similarity(mat[0:1], mat[1:2])[0, 0])
        return round(sim * 100.0, 2)
    except ValueError:
        return 0.0


def evaluate_text(generated: str, expected_keywords: list[str], reference: str) -> dict:
    """Compute quality, relevance, repetition, and fluency metrics for one output."""
    words = tokenize_words(generated)
    word_count = len(words)

    # Distinct-1 and Distinct-2 (higher = lower repetition / higher lexical diversity)
    distinct_1 = (len(set(words)) / word_count) if word_count > 0 else 0.0
    bigrams = get_ngrams(words, 2)
    distinct_2 = (len(set(bigrams)) / len(bigrams)) if bigrams else 0.0

    # Trigram repetition rate (lower = better)
    trigrams = get_ngrams(words, 3)
    if trigrams:
        trigram_rep_rate = 1.0 - (len(set(trigrams)) / len(trigrams))
    else:
        trigram_rep_rate = 0.0

    # Degenerate repetition loop check: any 4-gram >= 2 times or 3-gram >= 3 times
    fourgrams = get_ngrams(words, 4)
    c4 = Counter(fourgrams)
    c3 = Counter(trigrams)
    loop_detected = any(v >= 2 for v in c4.values()) or any(v >= 3 for v in c3.values())

    # Relevance & correctness
    keyword_cov = compute_keyword_coverage(generated, expected_keywords)
    ref_sim = compute_reference_similarity(generated, reference)
    relevance_score = 0.55 * keyword_cov + 0.45 * ref_sim

    # Non-repetition score (0-100)
    non_rep_raw = 100.0 * (0.5 * distinct_2 + 0.5 * (1.0 - trigram_rep_rate))
    non_rep_score = max(0.0, non_rep_raw - (25.0 if loop_detected else 0.0))

    # Fluency & adequacy score (0-100)
    length_score = min(1.0, word_count / 25.0) * 70.0
    has_terminal_punct = any(ch in generated for ch in (".", "!", "?"))
    punct_score = 30.0 if has_terminal_punct else 10.0
    fluency_score = length_score + punct_score

    # Composite quality score (0-100)
    quality_score = (
        0.40 * relevance_score
        + 0.35 * non_rep_score
        + 0.25 * fluency_score
    )

    return {
        "word_count": word_count,
        "keyword_coverage_pct": round(keyword_cov, 2),
        "reference_similarity_pct": round(ref_sim, 2),
        "relevance_score": round(relevance_score, 2),
        "distinct_1": round(distinct_1, 4),
        "distinct_2": round(distinct_2, 4),
        "trigram_repetition_rate": round(trigram_rep_rate, 4),
        "loop_detected": bool(loop_detected),
        "non_repetition_score": round(non_rep_score, 2),
        "fluency_score": round(fluency_score, 2),
        "quality_score": round(quality_score, 2),
    }


def generate_once(
    tokenizer,
    model,
    prompt: str,
    cfg: dict,
    seed: int,
    max_new_tokens: int,
    device: str,
) -> tuple[str, int, float]:
    """Run one reproducible text generation call and return (continuation, n_tokens, ms)."""
    set_seed(seed)
    torch.manual_seed(seed)

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": cfg["do_sample"],
        "repetition_penalty": cfg["repetition_penalty"],
        "pad_token_id": tokenizer.eos_token_id,
    }
    if cfg["do_sample"]:
        gen_kwargs["temperature"] = cfg["temperature"]
        gen_kwargs["top_k"] = cfg["top_k"]
        gen_kwargs["top_p"] = cfg["top_p"]

    t0 = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    new_token_ids = output_ids[0][prompt_len:]
    generated_text = tokenizer.decode(new_token_ids, skip_special_tokens=True).strip()
    return generated_text, int(new_token_ids.shape[0]), round(latency_ms, 2)


def bigram_jaccard_distance(text_a: str, text_b: str) -> float:
    """Compute 1 - Jaccard similarity over word bigrams between two outputs."""
    bg_a = set(get_ngrams(tokenize_words(text_a), 2))
    bg_b = set(get_ngrams(tokenize_words(text_b), 2))
    if not bg_a and not bg_b:
        return 0.0
    union = bg_a | bg_b
    if not union:
        return 0.0
    return 1.0 - (len(bg_a & bg_b) / len(union))


def compute_inter_seed_diversity(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Measure pairwise diversity across seeds per (config_name, prompt_id)."""
    rows = []
    for (cfg_name, prompt_id), group in raw_df.groupby(["config_name", "prompt_id"], sort=False):
        texts = group["generated_text"].tolist()
        unique_ratio = len(set(texts)) / len(texts) if texts else 0.0
        dists = [bigram_jaccard_distance(a, b) for a, b in combinations(texts, 2)]
        mean_dist = float(np.mean(dists)) if dists else 0.0
        rows.append({
            "config_name": cfg_name,
            "prompt_id": prompt_id,
            "inter_seed_diversity": round(mean_dist, 4),
            "unique_output_ratio": round(unique_ratio, 4),
        })
    return pd.DataFrame(rows)


def generate_charts(summary_df: pd.DataFrame, cat_df: pd.DataFrame, charts_dir: Path) -> None:
    """Create 4 comparison charts in results/charts/."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.25})

    labels = summary_df["config_name"].tolist()
    x = np.arange(len(labels))

    # 1. Quality Score vs Repetition Rate
    fig, ax1 = plt.subplots(figsize=(11, 5.5))
    bars1 = ax1.bar(x - 0.18, summary_df["quality_score_mean"], width=0.36, color="#2563eb", label="Composite Quality Score (0-100)")
    ax1.set_ylabel("Composite Quality Score (0-100)", color="#1e40af", fontweight="bold")
    ax1.set_ylim(0, max(75, summary_df["quality_score_mean"].max() + 12))
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)

    ax2 = ax1.twinx()
    rep_pct = summary_df["trigram_rep_rate_mean"] * 100.0
    bars2 = ax2.bar(x + 0.18, rep_pct, width=0.36, color="#dc2626", alpha=0.82, label="3-gram Repetition Rate (%)")
    ax2.set_ylabel("3-gram Repetition Rate (%)", color="#991b1b", fontweight="bold")
    ax2.set_ylim(0, max(35, rep_pct.max() + 8))
    ax2.grid(False)

    for b in bars1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8)
    for b in bars2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=9)
    plt.title("Generation Quality vs. Trigram Repetition Rate (GPT-2, 12 Prompts × 3 Seeds)")
    plt.tight_layout()
    fig.savefig(charts_dir / "01_quality_vs_repetition.png")
    plt.close(fig)

    # 2. Diversity vs Relevance Trade-off Scatter
    fig, ax = plt.subplots(figsize=(10, 6))
    sizes = 120 + (1.0 - summary_df["loop_rate_pct"] / 100.0) * 180
    scatter = ax.scatter(
        summary_df["inter_seed_diversity_mean"],
        summary_df["relevance_score_mean"],
        s=sizes,
        c=summary_df["quality_score_mean"],
        cmap="viridis",
        edgecolors="black",
        linewidths=1.0,
        alpha=0.9,
    )
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Composite Quality Score")

    offsets = {
        "greedy": (10, 4),
        "temp_0.3": (-78, -6),
        "temp_0.7": (-78, -4),
        "temp_1.2": (-78, 4),
        "top_k_40": (-78, 4),
        "top_p_0.9": (-82, -4),
        "combo_t0.7_k50_p0.9": (-155, 6),
        "combo_t0.7_k50_p0.9_rp1.15": (-188, -4),
    }
    for _, row in summary_df.iterrows():
        name = row["config_name"]
        dx, dy = offsets.get(name, (-80, 4))
        ax.annotate(
            name,
            (row["inter_seed_diversity_mean"], row["relevance_score_mean"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="medium",
        )

    ax.set_xlim(-0.08, 1.10)
    ax.set_ylim(2.5, 14.0)
    ax.set_xlabel("Inter-Seed Response Diversity (Mean Pairwise Bigram Jaccard Distance)")
    ax.set_ylabel("Relevance & Correctness Score (0-100)")
    ax.set_title("Diversity vs. Relevance Trade-off Across Decoding Configurations")
    plt.tight_layout()
    fig.savefig(charts_dir / "02_diversity_vs_relevance_tradeoff.png")
    plt.close(fig)

    # 3. Latency & Throughput
    fig, (ax_lat, ax_tps) = plt.subplots(1, 2, figsize=(12, 4.8))
    ax_lat.bar(x, summary_df["latency_ms_mean"], yerr=summary_df["latency_ms_std"], capsize=4, color="#0d9488", alpha=0.88)
    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
    ax_lat.set_ylabel("Mean Latency (ms)")
    ax_lat.set_title("Generation Latency (ms ± std)")

    ax_tps.bar(x, summary_df["tokens_per_sec_mean"], color="#7c3aed", alpha=0.88)
    ax_tps.set_xticks(x)
    ax_tps.set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
    ax_tps.set_ylabel("Throughput (tokens / sec)")
    ax_tps.set_title("Mean Generation Throughput (tokens/s)")

    plt.tight_layout()
    fig.savefig(charts_dir / "03_latency_and_throughput.png")
    plt.close(fig)

    # 4. Category Quality Heatmap
    pivot = cat_df.pivot(index="config_name", columns="category", values="quality_score_mean")
    pivot = pivot.reindex(labels)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    im = ax.imshow(pivot.values, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, fontsize=9.5)
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=9)
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", color="black", fontsize=9, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Mean Quality Score")
    ax.set_title("Quality Score by Configuration & Prompt Category")
    plt.tight_layout()
    fig.savefig(charts_dir / "04_category_quality_heatmap.png")
    plt.close(fig)


def write_sample_outputs(raw_df: pd.DataFrame, out_path: Path) -> None:
    """Save qualitative side-by-side generation examples for inspection."""
    sample_prompts = ["P01", "P04", "P05", "P09", "P11"]
    lines = [
        "# Sample Generations Across Decoding Configurations (Seed = 42)\n",
        f"Model: `{MODEL_NAME}` | Max new tokens: {MAX_NEW_TOKENS}\n",
    ]
    seed42 = raw_df[raw_df["seed"] == 42]
    for pid in sample_prompts:
        sub = seed42[seed42["prompt_id"] == pid]
        if sub.empty:
            continue
        first = sub.iloc[0]
        lines.append(f"\n## {pid} ({first['category']})\n")
        lines.append(f"**Prompt:** `{first['prompt']}`\n\n")
        for _, r in sub.iterrows():
            text = r["generated_text"].replace("\n", " ")
            lines.append(
                f"- **{r['config_name']}** "
                f"(Quality={r['quality_score']}, Rep3={r['trigram_repetition_rate']}, "
                f"Loop={r['loop_detected']}, Latency={r['latency_ms']} ms): {text}\n"
            )
    out_path.write_text("".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Week 12 Generation Defaults Benchmark")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps"], help="Torch device (default: cpu for strict seed reproducibility)")
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--charts-only", action="store_true", help="Regenerate charts from existing summary CSVs without re-running inference")
    args = parser.parse_args()

    results_dir = BASE_DIR / "results"
    charts_dir = results_dir / "charts"
    outputs_dir = BASE_DIR / "outputs"
    results_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    if args.charts_only:
        summary = pd.read_csv(results_dir / "summary.csv")
        cat_df = pd.read_csv(results_dir / "category_summary.csv")
        generate_charts(summary, cat_df, charts_dir)
        print(f"Regenerated charts in {charts_dir}")
        return

    with open(BASE_DIR / "dataset.json", "r", encoding="utf-8") as f:
        dataset = json.load(f)

    print("=" * 72)
    print("WEEK 12 GENERATION BENCHMARK (v0.2 CANDIDATE EVALUATION)")
    print("=" * 72)
    print(f"Model        : {MODEL_NAME}")
    print(f"Device       : {args.device}")
    print(f"Prompts      : {len(dataset)}")
    print(f"Configs      : {len(CONFIGS)}")
    print(f"Seeds        : {SEEDS}")
    print(f"Max Tokens   : {args.max_new_tokens}")
    print("Loading model...")

    tokenizer, model = load_model(MODEL_NAME, args.device)
    print("Model loaded successfully.\n")

    raw_rows = []
    total_runs = len(dataset) * len(CONFIGS) * len(SEEDS)
    run_idx = 0

    for cfg in CONFIGS:
        print(f"--- Running config: {cfg['name']} ({cfg['label']}) ---")
        for item in dataset:
            for seed in SEEDS:
                run_idx += 1
                gen_text, tok_count, latency_ms = generate_once(
                    tokenizer, model, item["prompt"], cfg, seed, args.max_new_tokens, args.device
                )
                metrics = evaluate_text(
                    gen_text, item["expected_keywords"], item["reference_answer"]
                )
                tps = round(tok_count / (latency_ms / 1000.0), 2) if latency_ms > 0 else 0.0

                raw_rows.append({
                    "prompt_id": item["id"],
                    "category": item["category"],
                    "config_name": cfg["name"],
                    "config_label": cfg["label"],
                    "do_sample": cfg["do_sample"],
                    "temperature": cfg["temperature"],
                    "top_k": cfg["top_k"],
                    "top_p": cfg["top_p"],
                    "repetition_penalty": cfg["repetition_penalty"],
                    "seed": seed,
                    "prompt": item["prompt"],
                    "generated_text": gen_text,
                    "tokens_generated": tok_count,
                    "latency_ms": latency_ms,
                    "tokens_per_sec": tps,
                    **metrics,
                })
        print(f"Completed {run_idx}/{total_runs} runs.")

    raw_df = pd.DataFrame(raw_rows)

    # Reproducibility verification: re-run 3 representative prompts at seed=42 for each config
    repro_prompt_ids = ["P01", "P05", "P09"]
    repro_rows = []
    print("\n--- Verifying Fixed-Seed Reproducibility (seed=42 repeat check) ---")
    for cfg in CONFIGS:
        for pid in repro_prompt_ids:
            item = next(d for d in dataset if d["id"] == pid)
            first_match = raw_df[
                (raw_df["config_name"] == cfg["name"])
                & (raw_df["prompt_id"] == pid)
                & (raw_df["seed"] == 42)
            ].iloc[0]["generated_text"]

            second_text, _, _ = generate_once(
                tokenizer, model, item["prompt"], cfg, 42, args.max_new_tokens, args.device
            )
            exact_match = first_match == second_text
            repro_rows.append({
                "config_name": cfg["name"],
                "prompt_id": pid,
                "seed": 42,
                "exact_match": exact_match,
                "run1_preview": first_match[:80],
                "run2_preview": second_text[:80],
            })
    repro_df = pd.DataFrame(repro_rows)
    repro_by_cfg = repro_df.groupby("config_name")["exact_match"].mean().mul(100.0).round(2)

    # Inter-seed diversity
    div_df = compute_inter_seed_diversity(raw_df)
    div_by_cfg = div_df.groupby("config_name").agg(
        inter_seed_diversity_mean=("inter_seed_diversity", "mean"),
        unique_output_ratio_mean=("unique_output_ratio", "mean"),
    ).round(4)

    # Summary aggregation preserving config order
    cfg_order = [c["name"] for c in CONFIGS]
    summary = raw_df.groupby("config_name").agg(
        runs=("prompt_id", "count"),
        latency_ms_mean=("latency_ms", "mean"),
        latency_ms_std=("latency_ms", "std"),
        tokens_per_sec_mean=("tokens_per_sec", "mean"),
        tokens_generated_mean=("tokens_generated", "mean"),
        keyword_coverage_mean=("keyword_coverage_pct", "mean"),
        reference_similarity_mean=("reference_similarity_pct", "mean"),
        relevance_score_mean=("relevance_score", "mean"),
        distinct_1_mean=("distinct_1", "mean"),
        distinct_2_mean=("distinct_2", "mean"),
        trigram_rep_rate_mean=("trigram_repetition_rate", "mean"),
        loop_rate_pct=("loop_detected", lambda s: float(s.mean()) * 100.0),
        non_repetition_score_mean=("non_repetition_score", "mean"),
        fluency_score_mean=("fluency_score", "mean"),
        quality_score_mean=("quality_score", "mean"),
        quality_score_std=("quality_score", "std"),
    ).round(4)

    summary = summary.join(div_by_cfg)
    summary["reproducibility_pct"] = repro_by_cfg
    summary = summary.reindex(cfg_order).reset_index()

    # Category-level breakdown
    cat_df = raw_df.groupby(["config_name", "category"]).agg(
        quality_score_mean=("quality_score", "mean"),
        relevance_score_mean=("relevance_score", "mean"),
        trigram_rep_rate_mean=("trigram_repetition_rate", "mean"),
        loop_rate_pct=("loop_detected", lambda s: float(s.mean()) * 100.0),
        latency_ms_mean=("latency_ms", "mean"),
    ).round(4).reset_index()

    # Save CSVs & qualitative outputs & charts
    raw_df.to_csv(results_dir / "raw_results.csv", index=False)
    summary.to_csv(results_dir / "summary.csv", index=False)
    cat_df.to_csv(results_dir / "category_summary.csv", index=False)
    repro_df.to_csv(results_dir / "reproducibility_check.csv", index=False)
    write_sample_outputs(raw_df, outputs_dir / "sample_generations.md")
    generate_charts(summary, cat_df, charts_dir)

    print("\n" + "=" * 72)
    print("BENCHMARK SUMMARY (ACTUAL MEASURED RESULTS)")
    print("=" * 72)
    display_cols = [
        "config_name",
        "quality_score_mean",
        "relevance_score_mean",
        "non_repetition_score_mean",
        "trigram_rep_rate_mean",
        "loop_rate_pct",
        "inter_seed_diversity_mean",
        "latency_ms_mean",
        "reproducibility_pct",
    ]
    print(summary[display_cols].to_string(index=False))
    print("\nSaved:")
    print(f"  - {results_dir / 'raw_results.csv'}")
    print(f"  - {results_dir / 'summary.csv'}")
    print(f"  - {results_dir / 'category_summary.csv'}")
    print(f"  - {results_dir / 'reproducibility_check.csv'}")
    print(f"  - {outputs_dir / 'sample_generations.md'}")
    print(f"  - {charts_dir}/*.png")


if __name__ == "__main__":
    main()
