"""Benchmark suite comparing Sentence Transformers, TF-IDF, and BM25.

Evaluates all three retrieval methods on identical course-material documents and
labeled queries using Precision@K, Recall@K, MRR, ranking comparisons, and timing.
Exports CSV reports and comparison charts to results/.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from retrievers import DEFAULT_MODEL_NAME, Retriever, build_all_retrievers, load_corpus

BASE_DIR = Path(__file__).resolve().parent
CORPUS_DIR = BASE_DIR / "corpus"
QUERIES_PATH = CORPUS_DIR / "queries.json"
RESULTS_DIR = BASE_DIR / "results"
CHARTS_DIR = RESULTS_DIR / "charts"

K_VALUES = (1, 3, 5)
METHOD_COLORS = {
    "Sentence Transformers": "#2563EB",
    "TF-IDF": "#D97706",
    "BM25": "#059669",
}


def load_queries(queries_path: Path = QUERIES_PATH) -> list[dict]:
    """Load labeled evaluation queries with ground-truth relevant document IDs."""
    return json.loads(queries_path.read_text(encoding="utf-8"))


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of top-k retrieved documents that are relevant."""
    top_k = retrieved_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / k


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of all relevant documents captured within top-k."""
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / len(relevant_ids)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> tuple[float, int | None]:
    """Return (1 / first_relevant_rank, first_relevant_rank) across full ranking."""
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank, rank
    return 0.0, None


def evaluate_retrievers(
    retrievers: list[Retriever],
    queries: list[dict],
    num_docs: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run all queries across all retrievers and compute summary & per-query tables."""
    per_query_rows: list[dict] = []

    for q_item in queries:
        qid = q_item["id"]
        category = q_item["category"]
        query_text = q_item["query"]
        relevant_set = set(q_item["relevant_docs"])

        for retriever in retrievers:
            ranked_results, latency_ms = retriever.search(query_text, top_k=num_docs)
            retrieved_ids = [r.doc_id for r in ranked_results]
            rr, first_rank = reciprocal_rank(retrieved_ids, relevant_set)

            row = {
                "Query_ID": qid,
                "Category": category,
                "Query": query_text,
                "Method": retriever.name,
                "Relevant_Docs": "; ".join(sorted(relevant_set)),
                "Top_1_Doc": retrieved_ids[0] if len(retrieved_ids) > 0 else "",
                "Top_2_Doc": retrieved_ids[1] if len(retrieved_ids) > 1 else "",
                "Top_3_Doc": retrieved_ids[2] if len(retrieved_ids) > 2 else "",
                "Top_1_Score": round(ranked_results[0].score, 4) if ranked_results else 0.0,
                "First_Relevant_Rank": first_rank if first_rank is not None else num_docs + 1,
                "Reciprocal_Rank": round(rr, 4),
                "Latency_ms": round(latency_ms, 3),
            }
            for k in K_VALUES:
                row[f"P@{k}"] = round(precision_at_k(retrieved_ids, relevant_set, k), 4)
                row[f"R@{k}"] = round(recall_at_k(retrieved_ids, relevant_set, k), 4)
            per_query_rows.append(row)

    per_query_df = pd.DataFrame(per_query_rows)

    summary_rows: list[dict] = []
    for retriever in retrievers:
        subset = per_query_df[per_query_df["Method"] == retriever.name]
        summary_rows.append(
            {
                "Method": retriever.name,
                "Queries": len(subset),
                "P@1": round(subset["P@1"].mean(), 4),
                "P@3": round(subset["P@3"].mean(), 4),
                "P@5": round(subset["P@5"].mean(), 4),
                "R@1": round(subset["R@1"].mean(), 4),
                "R@3": round(subset["R@3"].mean(), 4),
                "R@5": round(subset["R@5"].mean(), 4),
                "MRR": round(subset["Reciprocal_Rank"].mean(), 4),
                "Avg_First_Rank": round(subset["First_Relevant_Rank"].mean(), 2),
                "Avg_Query_Latency_ms": round(subset["Latency_ms"].mean(), 3),
                "Index_Time_ms": round(retriever.index_time_ms, 2),
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    category_df = (
        per_query_df.groupby(["Category", "Method"], as_index=False)
        .agg(
            Queries=("Query_ID", "count"),
            P_at_1=("P@1", "mean"),
            P_at_3=("P@3", "mean"),
            R_at_3=("R@3", "mean"),
            MRR=("Reciprocal_Rank", "mean"),
            Avg_Latency_ms=("Latency_ms", "mean"),
        )
        .rename(columns={"P_at_1": "P@1", "P_at_3": "P@3", "R_at_3": "R@3"})
    )
    for col in ("P@1", "P@3", "R@3", "MRR", "Avg_Latency_ms"):
        category_df[col] = category_df[col].round(4)

    return summary_df, per_query_df, category_df


def compute_ranking_agreement(per_query_df: pd.DataFrame) -> pd.DataFrame:
    """Measure pairwise Top-1 agreement and Top-3 Jaccard overlap between methods."""
    methods = list(per_query_df["Method"].unique())
    queries = list(per_query_df["Query_ID"].unique())

    rows: list[dict] = []
    for m1, m2 in combinations(methods, 2):
        top1_matches = 0
        top3_jaccards: list[float] = []
        for qid in queries:
            r1 = per_query_df[(per_query_df["Query_ID"] == qid) & (per_query_df["Method"] == m1)].iloc[0]
            r2 = per_query_df[(per_query_df["Query_ID"] == qid) & (per_query_df["Method"] == m2)].iloc[0]
            if r1["Top_1_Doc"] == r2["Top_1_Doc"]:
                top1_matches += 1
            set1 = {r1["Top_1_Doc"], r1["Top_2_Doc"], r1["Top_3_Doc"]}
            set2 = {r2["Top_1_Doc"], r2["Top_2_Doc"], r2["Top_3_Doc"]}
            top3_jaccards.append(len(set1 & set2) / len(set1 | set2))
        rows.append(
            {
                "Pair": f"{m1} vs {m2}",
                "Top1_Agreement_Rate": round(top1_matches / len(queries), 4),
                "Mean_Top3_Jaccard": round(float(np.mean(top3_jaccards)), 4),
            }
        )
    return pd.DataFrame(rows)


def generate_charts(
    summary_df: pd.DataFrame,
    per_query_df: pd.DataFrame,
    category_df: pd.DataFrame,
) -> list[Path]:
    """Generate comparison charts under results/charts/."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150})
    saved_paths: list[Path] = []

    # 1. Overall Metrics Comparison (P@1, P@3, P@5, R@1, R@3, R@5, MRR)
    metrics = ["P@1", "P@3", "P@5", "R@1", "R@3", "R@5", "MRR"]
    x = np.arange(len(metrics))
    width = 0.26

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i, row in summary_df.iterrows():
        method = row["Method"]
        vals = [row[m] for m in metrics]
        bars = ax.bar(
            x + (i - 1) * width,
            vals,
            width,
            label=method,
            color=METHOD_COLORS.get(method, "#4B5563"),
            edgecolor="white",
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.015,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Retrieval Performance: Sentence Transformers vs TF-IDF vs BM25")
    ax.legend(frameon=True)
    plt.tight_layout()
    chart1 = CHARTS_DIR / "metrics_comparison.png"
    fig.savefig(chart1)
    plt.close(fig)
    saved_paths.append(chart1)

    # 2. MRR by Query Category
    categories = ["exact_keyword", "semantic_paraphrase", "multi_document"]
    cat_labels = ["Exact Keyword", "Semantic Paraphrase", "Multi-Document"]
    methods = summary_df["Method"].tolist()
    x_cat = np.arange(len(categories))

    fig, ax = plt.subplots(figsize=(9.5, 5))
    for i, method in enumerate(methods):
        vals = []
        for cat in categories:
            match = category_df[(category_df["Category"] == cat) & (category_df["Method"] == method)]
            vals.append(float(match["MRR"].iloc[0]) if not match.empty else 0.0)
        bars = ax.bar(
            x_cat + (i - 1) * width,
            vals,
            width,
            label=method,
            color=METHOD_COLORS.get(method, "#4B5563"),
            edgecolor="white",
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.018,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x_cat)
    ax.set_xticklabels(cat_labels, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Mean Reciprocal Rank (MRR)")
    ax.set_title("MRR Breakdown by Course Query Archetype")
    ax.legend(frameon=True)
    plt.tight_layout()
    chart2 = CHARTS_DIR / "category_mrr_comparison.png"
    fig.savefig(chart2)
    plt.close(fig)
    saved_paths.append(chart2)

    # 3. Accuracy (MRR) vs Query Latency & Index Time Trade-off
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    label_offsets = {
        "BM25": (10, 10),
        "TF-IDF": (10, -24),
        "Sentence Transformers": (-155, -24),
    }
    for _, row in summary_df.iterrows():
        method = row["Method"]
        color = METHOD_COLORS.get(method, "#4B5563")
        ax1.scatter(row["Avg_Query_Latency_ms"], row["MRR"], s=150, color=color, zorder=3)
        dx, dy = label_offsets.get(method, (8, -10))
        ax1.annotate(
            f"{method}\n({row['Avg_Query_Latency_ms']:.2f} ms, MRR={row['MRR']:.3f})",
            (row["Avg_Query_Latency_ms"], row["MRR"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85, edgecolor="#E5E7EB"),
        )
    max_lat = max(summary_df["Avg_Query_Latency_ms"])
    ax1.set_xlim(-max_lat * 0.08, max_lat * 1.18)
    ax1.set_xlabel("Avg Query Latency (ms)")
    ax1.set_ylabel("Mean Reciprocal Rank (MRR)")
    ax1.set_ylim(0, 1.12)
    ax1.set_title("Query Latency vs Retrieval Quality")

    colors = [METHOD_COLORS.get(m, "#4B5563") for m in summary_df["Method"]]
    bars = ax2.bar(summary_df["Method"], summary_df["Index_Time_ms"], color=colors, width=0.5)
    for bar, val in zip(bars, summary_df["Index_Time_ms"]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(summary_df["Index_Time_ms"]) * 0.02,
            f"{val:.1f} ms",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax2.set_ylabel("Index / Model Load Time (ms)")
    ax2.set_title("Setup + Indexing Time on Apple Silicon (CPU)")
    ax2.set_ylim(0, max(summary_df["Index_Time_ms"]) * 1.18)

    plt.tight_layout()
    chart3 = CHARTS_DIR / "latency_vs_mrr_tradeoff.png"
    fig.savefig(chart3)
    plt.close(fig)
    saved_paths.append(chart3)

    # 4. Per-Query First Relevant Rank Heatmap
    pivot = per_query_df.pivot(index="Query_ID", columns="Method", values="First_Relevant_Rank")
    pivot = pivot[methods]  # keep consistent method order
    fig, ax = plt.subplots(figsize=(7.5, 6.8))
    data = pivot.values
    im = ax.imshow(np.clip(data, 1, 6), cmap="YlGn_r", aspect="auto", vmin=1, vmax=6)

    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, fontweight="bold")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title("First Relevant Document Rank per Query (Lower is Better)")

    for r in range(data.shape[0]):
        for c in range(data.shape[1]):
            rank_val = int(data[r, c])
            txt_color = "white" if rank_val <= 2 else "black"
            ax.text(c, r, f"#{rank_val}", ha="center", va="center", color=txt_color, fontsize=8.5, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("First Relevant Rank (clipped at 6+)")
    ax.grid(False)
    plt.tight_layout()
    chart4 = CHARTS_DIR / "rank_heatmap_comparison.png"
    fig.savefig(chart4)
    plt.close(fig)
    saved_paths.append(chart4)

    return saved_paths


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    documents = load_corpus(CORPUS_DIR)
    queries = load_queries(QUERIES_PATH)

    print("=" * 72)
    print("WEEK 13: EMBEDDINGS LAB — SENTENCE TRANSFORMERS vs TF-IDF vs BM25")
    print("=" * 72)
    print(f"Corpus documents : {len(documents)}")
    print(f"Benchmark queries: {len(queries)}")
    print(f"Dense model      : {DEFAULT_MODEL_NAME}")

    retrievers = build_all_retrievers(documents, model_name=DEFAULT_MODEL_NAME)
    summary_df, per_query_df, category_df = evaluate_retrievers(
        retrievers, queries, num_docs=len(documents)
    )
    agreement_df = compute_ranking_agreement(per_query_df)

    # Save CSV artifacts
    comparison_csv = RESULTS_DIR / "comparison.csv"
    per_query_csv = RESULTS_DIR / "per_query_results.csv"
    category_csv = RESULTS_DIR / "category_breakdown.csv"
    summary_df.to_csv(comparison_csv, index=False)
    per_query_df.to_csv(per_query_csv, index=False)
    category_df.to_csv(category_csv, index=False)

    chart_paths = generate_charts(summary_df, per_query_df, category_df)

    print("\n--- Overall Benchmark Summary ---")
    print(summary_df.to_string(index=False))

    print("\n--- Breakdown by Query Category ---")
    print(category_df.to_string(index=False))

    print("\n--- Pairwise Ranking Agreement ---")
    print(agreement_df.to_string(index=False))

    print("\n--- Sample Per-Query Top-1 & First-Relevant Rank Comparison ---")
    sample_view = per_query_df[
        ["Query_ID", "Category", "Method", "Top_1_Doc", "First_Relevant_Rank", "Reciprocal_Rank"]
    ]
    print(sample_view.to_string(index=False))

    print("\nSaved files:")
    print(f"  - {comparison_csv.relative_to(BASE_DIR)}")
    print(f"  - {per_query_csv.relative_to(BASE_DIR)}")
    print(f"  - {category_csv.relative_to(BASE_DIR)}")
    for cp in chart_paths:
        print(f"  - {cp.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
