"""
Step 1 — Environment Verification

Run this script once to verify that all API keys are correctly configured
and that the Gemini embedding endpoint is reachable.

Usage:
    python -m scripts.check_environment
"""

import os
import sys
from pathlib import Path

# Reconfigure stdout/stderr for Unicode support on Windows console
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv()


def main() -> None:
    print("=" * 60)
    print("  Pakistan Constitution RAG — Environment Check")
    print("=" * 60)

    # ── API Key checks ────────────────────────────────────────────
    gemini_key      = os.getenv("GEMINI_API_KEY", "")
    openrouter_key  = os.getenv("OPENROUTER_API_KEY", "")
    openrouter_model = os.getenv("OPENROUTER_MODEL", "mistralai/mistral-7b-instruct")

    errors = []

    if not gemini_key:
        errors.append("GEMINI_API_KEY is missing in .env")
    else:
        print(f"  ✅ GEMINI_API_KEY      found ({len(gemini_key)} chars)")

    if not openrouter_key:
        errors.append("OPENROUTER_API_KEY is missing in .env")
    else:
        print(f"  ✅ OPENROUTER_API_KEY  found ({len(openrouter_key)} chars)")

    print(f"  ℹ️  OPENROUTER_MODEL    = {openrouter_model}")

    if errors:
        print()
        for e in errors:
            print(f"  ❌ {e}")
        print("\nFix the above issues in your .env file before proceeding.")
        sys.exit(1)

    # ── Gemini embedding test ─────────────────────────────────────
    print("\nTesting Gemini embedding endpoint...")
    try:
        from google import genai  # type: ignore

        client = genai.Client(api_key=gemini_key)
        response = client.models.embed_content(
            model="gemini-embedding-001",
            contents="Pakistan Constitution embedding test.",
        )
        vector = response.embeddings[0].values
        print(f"  ✅ Gemini embedding OK — vector length: {len(vector)}")
        print(f"     First 5 values: {[round(v, 6) for v in vector[:5]]}")
    except Exception as exc:
        print(f"  ❌ Gemini embedding failed: {exc}")
        print("     Check your GEMINI_API_KEY and network connection.")
        sys.exit(1)

    print()
    print("All checks passed. You are ready to run the pipeline.")
    print("=" * 60)


if __name__ == "__main__":
    main()
