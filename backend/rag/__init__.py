"""RAG helpers."""

from backend.rag.chunking import (
	ChunkingError,
	DocumentChunkDraft,
	EmptyChunksError,
	chunk_pdf_text,
	hash_text,
	new_rag_id,
	split_page_text,
)
from backend.rag.documents import (
	DocumentDraft,
	EXTRACTOR_PACKAGE,
	EXTRACTOR_SLUG,
	hash_bytes,
	prepare_document_from_manifest_entry,
	prepare_documents_from_manifest,
)
from backend.rag.manifest import (
	DEFAULT_RAG_DOCS_DIR,
	ManifestEntry,
	ManifestError,
	ManifestFormatError,
	load_manifest,
)
from backend.rag.pdf_helper import (
	EmptyPdfTextError,
	PdfExtractionError,
	PdfPageText,
	PdfText,
	UnsupportedPdfSourceError,
	extract_pdf_text,
	normalize_extracted_text,
)

__all__ = [
	"ChunkingError",
	"DEFAULT_RAG_DOCS_DIR",
	"DocumentDraft",
	"DocumentChunkDraft",
	"EmptyChunksError",
	"EmptyPdfTextError",
	"EXTRACTOR_PACKAGE",
	"EXTRACTOR_SLUG",
	"ManifestEntry",
	"ManifestError",
	"ManifestFormatError",
	"PdfExtractionError",
	"PdfPageText",
	"PdfText",
	"UnsupportedPdfSourceError",
	"chunk_pdf_text",
	"extract_pdf_text",
	"hash_bytes",
	"hash_text",
	"load_manifest",
	"new_rag_id",
	"normalize_extracted_text",
	"prepare_document_from_manifest_entry",
	"prepare_documents_from_manifest",
	"split_page_text",
]
