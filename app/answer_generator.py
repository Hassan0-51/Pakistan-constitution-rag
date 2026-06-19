"""
LLM-based answer synthesis for constitutional queries.

Responsibilities:
  - Pack retrieved chunks into a token-budgeted context string
  - Compose the system + user prompts
  - Call the OpenRouter LLM
  - Return a structured result dict
"""

from typing import Any, Dict, List, Optional

from openai import OpenAI

from app.config import (
    MAX_CONTEXT_TOKENS,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    OPENROUTER_MODEL,
)

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """
You are a specialized legal assistant for the Constitution of Pakistan.

Your strict rules:
1. Answer ONLY from the retrieved constitutional context provided below.
2. If the answer is not clearly present, respond exactly: "Not found in the Constitution."
3. Always cite the relevant Article number(s), e.g. "As per Article 25 of the Constitution..."
4. Never fabricate, infer, or extrapolate legal provisions not in the context.
5. Structure your answer clearly — use bullet points for multi-part answers.
6. If the context appears incomplete or noisy, explicitly state the answer may be partial.
7. Keep the answer concise, legally precise, and directly grounded in the text.
""".strip()


# ---------------------------------------------------------------------------
# Token budget helper
# ---------------------------------------------------------------------------

def approx_tokens(text: str) -> int:
    """
    Fast token-count estimate using the 1-token ≈ 4-characters rule of thumb.
    Sufficient for context packing decisions; not a true tokenizer count.
    """
    return max(1, len(text) // 4) if text else 0


# ---------------------------------------------------------------------------
# Context packing
# ---------------------------------------------------------------------------

def build_context(
    results: List[Dict[str, Any]],
    max_tokens: int = MAX_CONTEXT_TOKENS,
) -> str:
    """
    Pack the highest-ranked chunks into a single context string, respecting
    an approximate token budget.

    Each block includes article metadata so the LLM can cite properly.
    Blocks are added in score order (highest first) until the budget is full.

    Args:
        results: Sorted list of result dicts from hybrid_retrieve().
        max_tokens: Approximate token budget for the packed context.

    Returns:
        Multi-block context string delimited by "---" separators.
    """
    packed: List[str] = []
    used_tokens = 0

    for i, item in enumerate(results, start=1):
        meta = item["metadata"]
        text = item["text"].strip()

        block = (
            f"[Chunk {i}]\n"
            f"Article {meta.get('article_number')} "
            f"({meta.get('article_title', '')})\n"
            f"Pages {meta.get('page_start')}–{meta.get('page_end')}\n"
            f"Relevance score: {item['final_score']:.4f}\n\n"
            f"{text}"
        )

        block_tokens = approx_tokens(block)
        if used_tokens + block_tokens > max_tokens:
            break

        packed.append(block)
        used_tokens += block_tokens

    return "\n\n---\n\n".join(packed)


# ---------------------------------------------------------------------------
# LLM client factory
# ---------------------------------------------------------------------------

def get_llm_client() -> OpenAI:
    """
    Return an OpenAI-compatible client configured for OpenRouter.

    Raises:
        EnvironmentError: If OPENROUTER_API_KEY is not set.
    """
    if not OPENROUTER_API_KEY:
        raise EnvironmentError(
            "OPENROUTER_API_KEY is not set. "
            "Add it to your .env file and restart the server."
        )
    return OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=OPENROUTER_API_KEY,
    )


# ---------------------------------------------------------------------------
# Answer synthesis
# ---------------------------------------------------------------------------

def synthesize_answer(
    question: str,
    results: List[Dict[str, Any]],
    llm: Optional[OpenAI] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generate a grounded constitutional answer using the LLM and packed context.

    Args:
        question: The user's legal question.
        results: Retrieved and ranked chunks from hybrid_retrieve().
        llm: Optional pre-initialized OpenAI client (created if None).
        model: Optional model name override (uses OPENROUTER_MODEL if None).

    Returns:
        Dict with keys:
            answer           (str)  — the generated answer
            context          (str)  — the packed context string sent to the LLM
            context_tokens_est (int) — approximate token count of context
    """
    if not results:
        return {
            "answer": "Not found in the Constitution.",
            "context": "",
            "context_tokens_est": 0,
        }

    if llm is None:
        llm = get_llm_client()

    model_name = model or OPENROUTER_MODEL
    context    = build_context(results)

    user_prompt = (
        f"Question:\n{question}\n\n"
        f"Retrieved constitutional context:\n{context}"
    ).strip()

    response = llm.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_prompt},
        ],
        temperature=0.1,
    )

    answer = response.choices[0].message.content

    return {
        "answer":             answer,
        "context":            context,
        "context_tokens_est": approx_tokens(context),
    }
