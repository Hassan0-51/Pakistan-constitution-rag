# Architecture Overview

This project combines:
- A FastAPI backend for API requests.
- A ChromaDB vector store for chunk retrieval.
- A hybrid retriever that mixes semantic and keyword signals.
- An OpenRouter-based LLM for answer generation.

The main flow is:
1. Extract and chunk the constitution text.
2. Embed chunks into vector space.
3. Retrieve relevant context for a query.
4. Generate a grounded answer with citations.
