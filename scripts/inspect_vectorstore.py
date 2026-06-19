"""
Step 5 — Interactive Vector Store Inspector

Interactive CLI tool for testing retrieval quality.
Runs a hybrid query against the ChromaDB collection and displays:
  - Full scoring breakdown (semantic / keyword / article boost)
  - Article metadata for each result
  - Text preview

Usage:
    python -m scripts.inspect_vectorstore
    python -m scripts.inspect_vectorstore --top-k 10
"""

import argparse
import sys
from pathlib import Path

# Reconfigure stdout/stderr for Unicode support on Windows console
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import COLLECTION_NAME, DEFAULT_RETRIEVE_TOP_K
from app.retriever import hybrid_retrieve
from app.vector_store import get_collection


def print_result(i: int, item: dict) -> None:
    meta = item["metadata"]
    sep  = "-" * 72
    print(f"\n  Result {i}")
    print(f"  {'Article':<16} {meta.get('article_number')} — {meta.get('article_title', '')}")
    print(f"  {'Pages':<16} {meta.get('page_start')} – {meta.get('page_end')}")
    print(f"  {'Chunk ID':<16} {meta.get('chunk_id')}  (part {meta.get('part_index')})")
    print(f"  {'Final score':<16} {item['final_score']:.4f}")
    print(f"    ├ Semantic sim  : {item['semantic_sim']:.4f}")
    print(f"    ├ Keyword score : {item['keyword_score']:.4f}")
    print(f"    └ Article boost : {item['article_boost']:.4f}")
    print()
    preview = item["text"][:600].replace("\n", " ")
    print(f"  {preview}")
    print(f"  {sep}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactively inspect retrieval results from the vector store."
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_RETRIEVE_TOP_K,
        help=f"Number of results to retrieve (default: {DEFAULT_RETRIEVE_TOP_K})",
    )
    args = parser.parse_args()

    print("=" * 72)
    print("  Pakistan Constitution RAG — Vector Store Inspector")
    print("=" * 72)
    print(f"  Collection : {COLLECTION_NAME}")
    print(f"  Top-K      : {args.top_k}")

    try:
        collection = get_collection()
    except Exception as exc:
        print(f"\n  ❌ Could not load collection: {exc}")
        print("     Run scripts/build_vectorstore.py first.")
        sys.exit(1)

    print(f"  Documents  : {collection.count()}")
    print()
    print("  Type your query and press Enter.  Type 'exit' to quit.")
    print("=" * 72)

    while True:
        try:
            query = input("\n  Query> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Exiting.")
            break

        if query.lower() in {"exit", "quit", "q"}:
            print("  Exiting.")
            break

        if not query:
            print("  Please enter a query or type 'exit'.")
            continue

        results = hybrid_retrieve(collection, query, top_k=args.top_k)

        print(f"\n  Retrieved {len(results)} result(s) for: '{query}'")
        print("  " + "=" * 70)

        if not results:
            print("  No results found.")
            continue

        for i, item in enumerate(results, start=1):
            print_result(i, item)


if __name__ == "__main__":
    main()
