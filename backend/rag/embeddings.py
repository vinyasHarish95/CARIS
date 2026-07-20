"""Embedding helpers for RAG ingestion and retrieval."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import logging
from typing import Literal

from backend.openai_client import get_openai_client
from backend.rag.chunking import DocumentChunkDraft, new_rag_id
from config import EMBEDDING_MODEL
from constants import N_EMBD


EmbeddingType = Literal["direct", "qa", "completion"]
Embedder = Callable[[Sequence[str]], tuple[tuple[float, ...], ...]]
EMBEDDING_MAX_RETRIES: int = 5
logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
	"""Base exception for RAG embedding failures."""


class EmptyEmbeddingTextError(EmbeddingError):
	"""Raised when attempting to embed empty text."""


class EmbeddingCountError(EmbeddingError):
	"""Raised when an embedder returns the wrong number of vectors."""


class EmbeddingDimensionError(EmbeddingError):
	"""Raised when an embedding vector has the wrong dimension."""


@dataclass(frozen=True)
class DocumentChunkEmbeddingDraft:
	dce_id: str
	source_dc_id: str
	embedded_text: str
	embedding: tuple[float, ...]
	typ: EmbeddingType


def embed_texts(texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
	clean_texts = _validate_embedding_texts(texts)
	if not clean_texts:
		logger.debug("Skipping empty RAG embedding batch")
		return ()

	logger.info("Embedding RAG text batch: count=%s model=%s", len(clean_texts), EMBEDDING_MODEL)
	client = get_openai_client()
	# Embedding ingestion is offline and highly parallel. Give each independent
	# batch enough room to honor provider Retry-After guidance and recover from
	# transient connection, 408, 409, 429, and 5xx failures without multiplying
	# retries again at the document-preparation layer.
	response = client.with_options(
		max_retries=EMBEDDING_MAX_RETRIES
	).embeddings.create(
		model=EMBEDDING_MODEL,
		input=list(clean_texts),
	)
	embeddings = tuple(
		_validate_embedding_vector(item.embedding)
		for item in response.data
	)
	_validate_embedding_count(expected=len(clean_texts), actual=len(embeddings))
	logger.info("Embedded RAG text batch: count=%s dimensions=%s", len(embeddings), N_EMBD)
	return embeddings


def build_direct_embedding_drafts(
	chunks: Sequence[DocumentChunkDraft],
	embedder: Embedder = embed_texts,
) -> tuple[DocumentChunkEmbeddingDraft, ...]:
	texts = tuple(chunk.content for chunk in chunks)
	logger.info("Building direct RAG embeddings: chunks=%s", len(chunks))
	embeddings = tuple(
		_validate_embedding_vector(embedding)
		for embedding in embedder(texts)
	)
	_validate_embedding_count(expected=len(chunks), actual=len(embeddings))

	drafts = tuple(
		DocumentChunkEmbeddingDraft(
			dce_id=new_rag_id(),
			source_dc_id=chunk.dc_id,
			embedded_text=chunk.content,
			embedding=embedding,
			typ="direct",
		)
		for chunk, embedding in zip(chunks, embeddings, strict=True)
	)
	logger.info("Built direct RAG embeddings: count=%s", len(drafts))
	return drafts


def _validate_embedding_texts(texts: Sequence[str]) -> tuple[str, ...]:
	clean_texts: list[str] = []
	for text in texts:
		if not isinstance(text, str) or not text.strip():
			raise EmptyEmbeddingTextError("Embedding text must be a non-empty string")
		clean_texts.append(text)
	return tuple(clean_texts)


def _validate_embedding_vector(embedding: Sequence[float]) -> tuple[float, ...]:
	if len(embedding) != N_EMBD:
		raise EmbeddingDimensionError(
			f"Expected embedding dimension {N_EMBD}, got {len(embedding)}"
		)
	return tuple(float(value) for value in embedding)


def _validate_embedding_count(expected: int, actual: int) -> None:
	if actual != expected:
		raise EmbeddingCountError(
			f"Expected {expected} embeddings, got {actual}"
		)
