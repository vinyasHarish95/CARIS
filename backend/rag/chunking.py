"""Page-local chunking helpers for RAG ingestion."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import logging
import secrets

from constants import MAX_CHUNK_CHARS
from backend.rag.pdf_helper import PdfText


logger = logging.getLogger(__name__)


class ChunkingError(Exception):
	"""Base exception for RAG chunking failures."""


class EmptyChunksError(ChunkingError):
	"""Raised when no chunks can be built from extracted PDF text."""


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


def split_page_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> tuple[str, ...]:
	if max_chars < 1:
		raise ValueError("max_chars must be at least 1")
	return tuple(_split_text(text.strip(), max_chars, separator_idx=0))


def chunk_pdf_text(pdf_text: PdfText) -> tuple[DocumentChunkDraft, ...]:
	chunk_specs: list[tuple[int, str]] = []
	for page in pdf_text.pages:
		for content in split_page_text(page.text):
			if content:
				chunk_specs.append((page.page_number, content))

	if not chunk_specs:
		logger.warning("RAG PDF text has no chunkable content: %s", pdf_text.filename)
		raise EmptyChunksError(f"PDF text has no chunkable content: {pdf_text.filename}")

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
		"Chunked RAG PDF text: filename=%s pages=%s chunks=%s max_chunk_chars=%s",
		pdf_text.filename,
		len(pdf_text.pages),
		len(linked_chunks),
		MAX_CHUNK_CHARS,
	)
	return linked_chunks


def _split_text(text: str, max_chars: int, separator_idx: int) -> list[str]:
	text = text.strip()
	if not text:
		return []
	if len(text) <= max_chars:
		return [text]

	separators = ("\n\n", "\n", " ")
	if separator_idx >= len(separators):
		return [
			text[start : start + max_chars]
			for start in range(0, len(text), max_chars)
		]

	separator = separators[separator_idx]
	parts = [part.strip() for part in text.split(separator) if part.strip()]
	if len(parts) <= 1:
		return _split_text(text, max_chars, separator_idx + 1)

	pieces: list[str] = []
	for part in parts:
		pieces.extend(_split_text(part, max_chars, separator_idx + 1))

	return _pack_pieces(pieces, separator, max_chars)


def _pack_pieces(pieces: list[str], separator: str, max_chars: int) -> list[str]:
	chunks: list[str] = []
	current = ""
	for piece in pieces:
		if not piece:
			continue
		if not current:
			current = piece
			continue

		candidate = f"{current}{separator}{piece}"
		if len(candidate) <= max_chars:
			current = candidate
		else:
			chunks.append(current)
			current = piece

	if current:
		chunks.append(current)
	return chunks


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
