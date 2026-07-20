"""Document draft preparation for RAG ingestion."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib import metadata
import logging

from backend.llm import (
	PAGE_INGESTION_MAX_OUTPUT_TOKENS,
	RAG_INGESTION_REASONING_EFFORT,
)
from backend.rag.augmentation import MAX_AUGMENTED_TEXTS_PER_TYPE
from backend.rag.chunking import DocumentChunkDraft, hash_text, new_rag_id
from backend.rag.ingestion_contract import (
	DEFAULT_PAGE_RENDER_SCALE,
	PAGE_INGESTION_IMAGE_DETAIL,
	PAGE_INGESTION_INPUT_TEMPLATE_VERSION,
	PAGE_INGESTION_PROMPT_VERSION,
	PAGE_INGESTION_SERVICE_TIER,
)
from backend.rag.manifest import ManifestEntry
from backend.rag.pdf_helper import PdfText
from config import EMBEDDING_MODEL_SLUG, RAG_INGESTION_LLM_MODEL
from constants import MAX_CHUNK_CHARS


EXTRACTOR_PACKAGE: str = "pdfminer.six"
RENDERER_PACKAGE: str = "pypdfium2"
# This slug is the persisted corpus-build contract. Any change that can alter
# source snippets or retrieval augmentations belongs here so startup replaces
# every active document instead of silently reusing an older corpus.
EXTRACTOR_SLUG: str = ";".join(
	(
		PAGE_INGESTION_PROMPT_VERSION,
		f"input_template={PAGE_INGESTION_INPUT_TEMPLATE_VERSION}",
		f"{EXTRACTOR_PACKAGE}=={metadata.version(EXTRACTOR_PACKAGE)}",
		f"{RENDERER_PACKAGE}=={metadata.version(RENDERER_PACKAGE)}",
		f"physical_page_count={RENDERER_PACKAGE}",
		f"render_scale={DEFAULT_PAGE_RENDER_SCALE:g}",
		f"image_detail={PAGE_INGESTION_IMAGE_DETAIL}",
		f"model={RAG_INGESTION_LLM_MODEL}",
		f"reasoning={RAG_INGESTION_REASONING_EFFORT}",
		f"service_tier={PAGE_INGESTION_SERVICE_TIER}",
		f"max_output_tokens={PAGE_INGESTION_MAX_OUTPUT_TOKENS}",
		f"max_chunk_chars={MAX_CHUNK_CHARS}",
		f"max_augmented_texts_per_type={MAX_AUGMENTED_TEXTS_PER_TYPE}",
	)
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DocumentDraft:
	doc_id: str
	emb_mod_slug: str
	extractor_slug: str
	name: str
	filename: str
	content_hash: str
	extracted_text_hash: str
	pdf_text: PdfText
	chunks: tuple[DocumentChunkDraft, ...]


def hash_bytes(content: bytes) -> str:
	return hashlib.sha3_256(content).hexdigest()


def build_document_draft(
	entry: ManifestEntry,
	pdf_text: PdfText,
	chunks: tuple[DocumentChunkDraft, ...],
) -> DocumentDraft:
	"""Build document metadata after multimodal page conversion completes."""
	logger.info(
		"Building RAG document draft: name=%s filename=%s",
		entry.name,
		entry.filename,
	)
	content = entry.source_path.read_bytes()

	document = DocumentDraft(
		doc_id=new_rag_id(),
		emb_mod_slug=EMBEDDING_MODEL_SLUG,
		extractor_slug=EXTRACTOR_SLUG,
		name=entry.name,
		filename=entry.filename,
		content_hash=hash_bytes(content),
		extracted_text_hash=hash_text(pdf_text.full_text),
		pdf_text=pdf_text,
		chunks=chunks,
	)
	logger.info(
		"Built RAG document draft: filename=%s chunks=%s extracted_chars=%s",
		document.filename,
		len(document.chunks),
		len(document.pdf_text.full_text),
	)
	return document
