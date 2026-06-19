"""
Step 4 — Build Vector Store

Reads chunks from output/constitution_chunks.json, encodes them with
SentenceTransformer, and writes them to the ChromaDB persistent store at:
    chroma_db/

This script resets the vector store on every run (safe to re-run).

Usage:
    python -m scripts.build_vectorstore
    python -m scripts.build_vectorstore --input output/constitution_chunks.json
"""

import argparse
import json
import sys
from pathlib import Path

# Reconfigure stdout/stderr for Unicode support on Windows console
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import CHROMA_DB_DIR, COLLECTION_NAME, OUTPUT_DIR
from app.vector_store import build_collection


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the ChromaDB vector store from constitution chunks."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=OUTPUT_DIR / "constitution_chunks.json",
        help="Path to chunks JSON (default: output/constitution_chunks.json)",
    )
    parser.add_argument(
        "--no-reset",
        action="store_true",
        help="Do not wipe the existing vector store before writing (upsert mode).",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  Step 4 — Build Vector Store")
    print("=" * 60)
    print(f"  Input      : {args.input}")
    print(f"  DB dir     : {CHROMA_DB_DIR}")
    print(f"  Collection : {COLLECTION_NAME}")
    print(f"  Reset DB   : {not args.no_reset}")
    print()

    if not args.input.exists():
        print(f"  ❌ Chunks file not found: {args.input}")
        print("     Run scripts/chunk_document.py first.")
        sys.exit(1)

    chunks = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(chunks, list):
        print("  ❌ Input file must contain a JSON list of chunks.")
        sys.exit(1)

    print(f"  Loaded {len(chunks)} chunks.")
    print()

    collection = build_collection(
        chunks=chunks,
        reset=not args.no_reset,
    )

    count = collection.count()
    print()
    print(f"  ✅ Vector store ready.")
    print(f"     Collection : {COLLECTION_NAME}")
    print(f"     Documents  : {count}")
    print()

    # Smoke test: query for a known term
    print("  Running smoke-test query: 'fundamental rights' ...")
    from app.embeddings import embed_query
    from app.vector_store import query_collection

    qvec   = embed_query("fundamental rights")
    result = query_collection(collection, qvec, n_results=1)

    docs  = result.get("documents",  [[]])[0]
    metas = result.get("metadatas",  [[]])[0]
    dists = result.get("distances",  [[]])[0]

    if docs:
        m = metas[0]
        print(f"  Top result  : Article {m.get('article_number')} — "
              f"{m.get('article_title')} (distance {dists[0]:.4f})")
        print(f"  Preview     : {docs[0][:150].replace(chr(10), ' ')}...")
    else:
        print("  ⚠️  No results returned — check your collection.")

    print()
    print("  Pipeline complete. You can now start the API:")
    print("  uvicorn app.main:app --reload")
    print("=" * 60)


if __name__ == "__main__":
    main()
