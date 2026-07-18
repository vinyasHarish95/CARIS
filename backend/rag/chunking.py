"""Page-local chunking helpers for RAG ingestion."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import logging
import secrets

from constants import MAX_CHUNK_CHARS


logger = logging.getLogger(__name__)


class ChunkingError(Exception):
	"""Base exception for RAG chunking failures."""


class EmptyChunksError(ChunkingError):
	"""Raised when multimodal page ingestion produces no substantive snippets."""


@dataclass(frozen=True)
class DocumentChunkDraft:
	dc_id: str
	chunk_idx: int
	content: str
	content_hash: str
	page_start: int
	page_end: int
	above_dc_id: str | None
	below_dc_id: str | None


def hash_text(text: str) -> str:
	return hashlib.sha3_256(text.encode("utf-8")).hexdigest()


def new_rag_id() -> str:
	return secrets.token_hex(32)


def build_page_local_chunks(
	page_snippets: tuple[tuple[int, str], ...],
	*,
	filename: str,
) -> tuple[DocumentChunkDraft, ...]:
	"""Build linked chunks from model-produced snippets without crossing pages."""
	if not isinstance(filename, str) or not filename.strip():
		raise ChunkingError("filename must be a non-empty string")
	chunk_specs: list[tuple[int, str]] = []
	previous_page_number = 0
	for page_number, raw_content in page_snippets:
		if (
			isinstance(page_number, bool)
			or not isinstance(page_number, int)
			or page_number < 1
		):
			raise ChunkingError("Snippet page numbers must be positive integers")
		if page_number < previous_page_number:
			raise ChunkingError("Page snippets must be in physical page order")
		if not isinstance(raw_content, str) or not raw_content.strip():
			raise ChunkingError("Snippet content must be a non-empty string")
		content = raw_content.strip()
		if len(content) > MAX_CHUNK_CHARS:
			raise ChunkingError(
				f"Snippet content exceeds {MAX_CHUNK_CHARS} characters"
			)
		chunk_specs.append((page_number, content))
		previous_page_number = page_number

	if not chunk_specs:
		logger.warning("RAG PDF has no substantive multimodal snippets: %s", filename)
		raise EmptyChunksError(
			f"PDF has no substantive multimodal snippets: {filename}"
		)

	chunks: list[DocumentChunkDraft] = []
	for chunk_idx, (page_number, content) in enumerate(chunk_specs):
		chunks.append(
			DocumentChunkDraft(
				dc_id=new_rag_id(),
				chunk_idx=chunk_idx,
				content=content,
				content_hash=hash_text(content),
				page_start=page_number,
				page_end=page_number,
				above_dc_id=None,
				below_dc_id=None,
			)
		)

	linked_chunks = _link_neighbors(chunks)
	logger.info(
		"Built page-local multimodal RAG chunks: filename=%s pages=%s "
		"chunks=%s max_chunk_chars=%s",
		filename,
		len({page_number for page_number, _content in chunk_specs}),
		len(linked_chunks),
		MAX_CHUNK_CHARS,
	)
	return linked_chunks


def _link_neighbors(
	chunks: list[DocumentChunkDraft],
) -> tuple[DocumentChunkDraft, ...]:
	linked_chunks: list[DocumentChunkDraft] = []
	for idx, chunk in enumerate(chunks):
		linked_chunks.append(
			DocumentChunkDraft(
				dc_id=chunk.dc_id,
				chunk_idx=chunk.chunk_idx,
				content=chunk.content,
				content_hash=chunk.content_hash,
				page_start=chunk.page_start,
				page_end=chunk.page_end,
				above_dc_id=chunks[idx - 1].dc_id if idx > 0 else None,
				below_dc_id=chunks[idx + 1].dc_id if idx + 1 < len(chunks) else None,
			)
		)
	return tuple(linked_chunks)
