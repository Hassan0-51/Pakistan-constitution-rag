"""
Step 3 — Document Chunking

Reads extracted pages from output/constitution_pages.json and produces
semantically coherent article-aligned chunks saved to:
    output/constitution_chunks.json

Usage:
    python -m scripts.chunk_document
    python -m scripts.chunk_document --input output/constitution_pages.json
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

from app.config import OUTPUT_DIR
from app.chunker import chunk_pages


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chunk constitution pages into semantic article-aligned chunks."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=OUTPUT_DIR / "constitution_pages.json",
        help="Path to pages JSON (default: output/constitution_pages.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR / "constitution_chunks.json",
        help="Output chunks JSON path (default: output/constitution_chunks.json)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  Step 3 — Document Chunking")
    print("=" * 60)
    print(f"  Input : {args.input}")
    print(f"  Output: {args.output}")
    print()

    if not args.input.exists():
        print(f"  ❌ Pages file not found: {args.input}")
        print("     Run scripts/extract_pdf.py first.")
        sys.exit(1)

    pages = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(pages, list):
        print("  ❌ Input file must contain a JSON list of pages.")
        sys.exit(1)

    print(f"  Loaded {len(pages)} pages. Running chunker (loads embedding model)...")
    print()

    chunks = chunk_pages(pages)

    print()
    print(f"  ✅ Chunks produced: {len(chunks)}")
    print()

    # Print stats summary
    article_nums = set(c["article_number"] for c in chunks)
    avg_chars = sum(c["char_count"] for c in chunks) / max(1, len(chunks))
    print(f"  Articles detected : {len(article_nums)}")
    print(f"  Avg chunk size    : {avg_chars:.0f} chars")
    print()

    # Print 5 sample chunks
    print("  Sample chunks:")
    print("  " + "-" * 56)
    for sample in chunks[:5]:
        print(f"  Chunk {sample['chunk_id']:4d} | "
              f"Art. {sample['article_number']:<6s} | "
              f"pg {sample['page_start']}-{sample['page_end']} | "
              f"{sample['char_count']} chars | "
              f"{sample['sentence_count']} sentences")
        print(f"           {sample['text'][:120].replace(chr(10), ' ')}...")
        print()

    OUTPUT_DIR.mkdir(exist_ok=True)
    args.output.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"  ✅ Saved {len(chunks)} chunks → {args.output}")
    print("=" * 60)


if __name__ == "__main__":
    main()
