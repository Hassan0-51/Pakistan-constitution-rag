"""
Step 2 — PDF Extraction

Reads the Constitution PDF and writes per-page text to:
    output/constitution_pages.json

Usage:
    python -m scripts.extract_pdf
    python -m scripts.extract_pdf --input data/constitution.pdf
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

from app.config import DATA_DIR, OUTPUT_DIR
from app.document_loader import load_pdf


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract text from the Constitution PDF."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DATA_DIR / "constitution.pdf",
        help="Path to the PDF file (default: data/constitution.pdf)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR / "constitution_pages.json",
        help="Output JSON file path (default: output/constitution_pages.json)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  Step 2 — PDF Extraction")
    print("=" * 60)
    print(f"  Input : {args.input}")
    print(f"  Output: {args.output}")
    print()

    if not args.input.exists():
        print(f"  ❌ PDF not found: {args.input}")
        print("     Place the Constitution PDF at data/constitution.pdf")
        sys.exit(1)

    pages = load_pdf(args.input)

    print(f"  Total pages extracted: {len(pages)}")
    print()

    # Preview first 3 pages
    for page in pages[:3]:
        preview = page["text"][:200].replace("\n", " ")
        print(f"  Page {page['page']:3d}: {len(page['text'])} chars")
        print(f"           {preview}")
        print()

    OUTPUT_DIR.mkdir(exist_ok=True)
    args.output.write_text(
        json.dumps(pages, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"  ✅ Saved {len(pages)} pages → {args.output}")
    print("=" * 60)


if __name__ == "__main__":
    main()
