"""Interactive CLI demonstration comparing Sentence Transformers, TF-IDF, and BM25.

Usage:
    python main.py                                   # Interactive query loop
    python main.py --query "your course question"    # Single query mode
    python main.py --demo                            # Run preset sample queries
"""

from __future__ import annotations

import argparse
from pathlib import Path

from retrievers import DEFAULT_MODEL_NAME, Retriever, build_all_retrievers, load_corpus

BASE_DIR = Path(__file__).resolve().parent
CORPUS_DIR = BASE_DIR / "corpus"

DEMO_QUERIES = [
    "Why do Transformers put unusually high focus on the opening token even when it lacks meaning?",
    "Okapi BM25 k1 saturation and document length normalization b",
]


def display_query_comparison(
    query: str,
    retrievers: list[Retriever],
    top_k: int = 3,
) -> None:
    """Run one query across all three retrievers and print side-by-side results."""
    print("\n" + "=" * 78)
    print(f"QUERY: {query}")
    print("=" * 78)

    top1_by_method: dict[str, str] = {}
    for retriever in retrievers:
        results, latency_ms = retriever.search(query, top_k=top_k)
        top1_by_method[retriever.name] = results[0].doc_id if results else "N/A"
        print(f"\n[{retriever.name}] (top-{top_k}, query latency: {latency_ms:.2f} ms)")
        print("-" * 78)
        for res in results:
            print(f"  #{res.rank} | {res.doc_id} | score={res.score:.4f}")
            print(f"       Title  : {res.title}")
            print(f"       Preview: {res.snippet}")

    print("\nTop-1 Summary:", " | ".join(f"{m}: {d}" for m, d in top1_by_method.items()))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Sentence Transformers, TF-IDF, and BM25 on course queries."
    )
    parser.add_argument("--query", type=str, default=None, help="Run a single query and exit.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of documents to retrieve.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run built-in demonstration queries and exit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    documents = load_corpus(CORPUS_DIR)
    print(f"Loaded {len(documents)} course documents from {CORPUS_DIR.name}/")
    print(f"Initializing retrievers (dense model: {DEFAULT_MODEL_NAME})...")
    retrievers = build_all_retrievers(documents, model_name=DEFAULT_MODEL_NAME)
    print("Ready!")
    for r in retrievers:
        print(f"  - {r.name:<22} index/load time: {r.index_time_ms:.1f} ms")

    if args.query:
        display_query_comparison(args.query.strip(), retrievers, top_k=args.top_k)
        return

    if args.demo:
        for sample in DEMO_QUERIES:
            display_query_comparison(sample, retrievers, top_k=args.top_k)
        return

    print("\nEnter a course-material question (or type 'exit' / press Enter to quit):")
    while True:
        try:
            user_query = input("\nQuery> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not user_query or user_query.lower() in {"exit", "quit", "q"}:
            print("Exiting.")
            break
        display_query_comparison(user_query, retrievers, top_k=args.top_k)


if __name__ == "__main__":
    main()
