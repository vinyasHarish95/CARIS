"""Project configuration constants.

Two LLM models are used; see `policies/llm.md`:

- `RAG_INGESTION_LLM_MODEL` powers offline RAG augmentation (chunk QA and
  completion generation). Pinned to nano with reasoning effort `none`.
- `USER_FACING_LLM_MODEL` powers SimpleChat and any future user-facing /
  agentic flow. Reasoning effort `medium`.
"""

EMBEDDING_MODEL: str = "text-embedding-3-large"
EMBEDDING_MODEL_SLUG: str = f"openai/{EMBEDDING_MODEL}"

RAG_INGESTION_LLM_MODEL: str = "gpt-5.4-nano-2026-03-17"
USER_FACING_LLM_MODEL: str = "gpt-5.4-2026-03-05"

ADMIN_LOW_CONFIDENCE_THRESHOLD: int = 60
ADMIN_LOW_AGREEMENT_THRESHOLD: int = 60
ADMIN_LOW_RETRIEVAL_SCORE_THRESHOLD: float = 0.70

MAX_REQUEST_BODY_BYTES: int = 1_000_000
MAX_REQUEST_HEADER_BYTES: int = 32_768
SESSION_REFRESH_DAYS: int = 30
