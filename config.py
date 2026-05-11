"""Project configuration constants.

Two LLM models are used; see `policies/llm.md`:

- `RAG_INGESTION_LLM_MODEL` powers offline RAG augmentation (chunk QA and
  completion generation). Pinned to nano with reasoning effort `none`.
- `USER_FACING_LLM_MODEL` powers SimpleChat and any future user-facing /
  agentic flow that needs more intelligence. Reasoning effort `low`.
"""

EMBEDDING_MODEL: str = "text-embedding-3-large"
EMBEDDING_MODEL_SLUG: str = f"openai/{EMBEDDING_MODEL}"

RAG_INGESTION_LLM_MODEL: str = "gpt-5.4-nano-2026-03-17"
USER_FACING_LLM_MODEL: str = "gpt-5.4-2026-03-05"
