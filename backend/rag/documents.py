"""Document draft preparation for RAG ingestion."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib import metadata
import logging

from backend.rag.chunking import DocumentChunkDraft, chunk_pdf_text, hash_text, new_rag_id
from backend.rag.manifest import ManifestEntry, load_manifest
from backend.rag.pdf_helper import PdfText, extract_pdf_text
from config import EMBEDDING_MODEL_SLUG


EXTRACTOR_PACKAGE: str = "pdfminer.six"
EXTRACTOR_SLUG: str = f"{EXTRACTOR_PACKAGE}=={metadata.version(EXTRACTOR_PACKAGE)}"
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


def prepare_document_from_manifest_entry(entry: ManifestEntry) -> DocumentDraft:
	logger.info(
		"Preparing RAG document draft: name=%s filename=%s",
		entry.name,
		entry.filename,
	)
	content = entry.source_path.read_bytes()
	pdf_text = extract_pdf_text(entry.source_path)
	chunks = chunk_pdf_text(pdf_text)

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
		"Prepared RAG document draft: filename=%s chunks=%s extracted_chars=%s",
		document.filename,
		len(document.chunks),
		len(document.pdf_text.full_text),
	)
	return document


def prepare_documents_from_manifest() -> tuple[DocumentDraft, ...]:
	return tuple(
		prepare_document_from_manifest_entry(entry)
		for entry in load_manifest()
	)
