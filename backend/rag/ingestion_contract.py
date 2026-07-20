"""Stable constants that define the persisted multimodal ingestion contract."""

from config import RAG_INGESTION_SERVICE_TIER


PAGE_INGESTION_PROMPT_VERSION: str = "caris-rag-multimodal-page-v1"
PAGE_INGESTION_INPUT_TEMPLATE_VERSION: str = "caris-rag-page-input-v1"
PAGE_INGESTION_IMAGE_DETAIL: str = "high"
DEFAULT_PAGE_RENDER_SCALE: float = 2.0
PAGE_INGESTION_SERVICE_TIER: str = RAG_INGESTION_SERVICE_TIER
