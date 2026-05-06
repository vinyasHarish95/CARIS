"""Full in-memory RAG document preparation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging

from backend.rag.augmentation import (
	ChunkAugmentations,
	build_augmented_embedding_drafts,
	generate_chunk_augmentations,
)
from backend.rag.documents import DocumentDraft, prepare_document_from_manifest_entry
from backend.rag.embeddings import (
	DocumentChunkEmbeddingDraft,
	Embedder,
	build_direct_embedding_drafts,
	embed_texts,
)
from backend.rag.manifest import ManifestEntry, load_manifest
from constants import N_EMBD


AugmentationGenerator = Callable[[str], ChunkAugmentations]
logger = logging.getLogger(__name__)


class PreparationError(Exception):
	"""Raised when a prepared RAG document violates ingest invariants."""


@dataclass(frozen=True)
class PreparedRagDocument:
	document: DocumentDraft
	direct_embeddings: tuple[DocumentChunkEmbeddingDraft, ...]
	augmented_embeddings: tuple[DocumentChunkEmbeddingDraft, ...]

	@property
	def all_embeddings(self) -> tuple[DocumentChunkEmbeddingDraft, ...]:
		return self.direct_embeddings + self.augmented_embeddings


def prepare_rag_document(
	entry: ManifestEntry,
	direct_embedder: Embedder = embed_texts,
	augmentation_generator: AugmentationGenerator = generate_chunk_augmentations,
	augmentation_embedder: Embedder = embed_texts,
) -> PreparedRagDocument:
	logger.info("Preparing full RAG document: name=%s filename=%s", entry.name, entry.filename)
	document = prepare_document_from_manifest_entry(entry)
	direct_embeddings = build_direct_embedding_drafts(
		document.chunks,
		embedder=direct_embedder,
	)

	augmented_embeddings: list[DocumentChunkEmbeddingDraft] = []
	augmented_chunk_ids: set[str] = set()
	for chunk in document.chunks:
		augmentations = augmentation_generator(chunk.content)
		augmented_embeddings.extend(
			build_augmented_embedding_drafts(
				chunk,
				augmentations,
				embedder=augmentation_embedder,
			)
		)
		augmented_chunk_ids.add(chunk.dc_id)

	prepared_document = PreparedRagDocument(
		document=document,
		direct_embeddings=direct_embeddings,
		augmented_embeddings=tuple(augmented_embeddings),
	)
	validate_prepared_rag_document(prepared_document, augmented_chunk_ids)
	logger.info(
		"Prepared full RAG document: filename=%s chunks=%s direct_embeddings=%s augmented_embeddings=%s",
		document.filename,
		len(document.chunks),
		len(direct_embeddings),
		len(augmented_embeddings),
	)
	return prepared_document


def prepare_rag_documents() -> tuple[PreparedRagDocument, ...]:
	return tuple(prepare_rag_document(entry) for entry in load_manifest())


def validate_prepared_rag_document(
	prepared_document: PreparedRagDocument,
	augmented_chunk_ids: set[str] | None = None,
) -> None:
	chunk_ids = {chunk.dc_id for chunk in prepared_document.document.chunks}
	if not chunk_ids:
		raise PreparationError("Prepared document must have at least one chunk")

	direct_by_chunk: dict[str, int] = {chunk_id: 0 for chunk_id in chunk_ids}
	for embedding in prepared_document.direct_embeddings:
		if embedding.typ != "direct":
			raise PreparationError("Direct embedding collection contains a non-direct embedding")
		if embedding.source_dc_id not in chunk_ids:
			raise PreparationError("Direct embedding references an unknown chunk")
		direct_by_chunk[embedding.source_dc_id] += 1
		_validate_embedding_dimension(embedding)

	if any(count != 1 for count in direct_by_chunk.values()):
		raise PreparationError("Every chunk must have exactly one direct embedding")

	for embedding in prepared_document.augmented_embeddings:
		if embedding.typ not in {"qa", "completion"}:
			raise PreparationError(
				"Augmented embedding collection contains an invalid embedding type"
			)
		if embedding.source_dc_id not in chunk_ids:
			raise PreparationError("Augmented embedding references an unknown chunk")
		_validate_embedding_dimension(embedding)

	if augmented_chunk_ids is not None and augmented_chunk_ids != chunk_ids:
		raise PreparationError("Every chunk must complete augmented generation")


def _validate_embedding_dimension(embedding: DocumentChunkEmbeddingDraft) -> None:
	if len(embedding.embedding) != N_EMBD:
		raise PreparationError(
			f"Expected embedding dimension {N_EMBD}, got {len(embedding.embedding)}"
		)
