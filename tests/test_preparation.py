import pytest

from backend.rag import (
	ChunkAugmentations,
	DocumentChunkEmbeddingDraft,
	PreparationError,
	prepare_rag_document,
	validate_prepared_rag_document,
)
from backend.rag.manifest import load_manifest
from constants import N_EMBD


def _embedding(value: float = 0.0) -> tuple[float, ...]:
	return (value,) * N_EMBD


def _direct_embedder(texts):
	return tuple(_embedding(float(idx)) for idx, _text in enumerate(texts))


def _augmentation_generator(_content: str) -> ChunkAugmentations:
	return ChunkAugmentations(
		questions=("What should the patient know?",),
		completions=("The patient should know",),
		non_substantive=False,
	)


def _augmentation_embedder(texts):
	return tuple(_embedding(float(idx + 100)) for idx, _text in enumerate(texts))


def test_prepare_rag_document_builds_ingest_ready_document() -> None:
	entry = load_manifest()[0]

	prepared = prepare_rag_document(
		entry,
		direct_embedder=_direct_embedder,
		augmentation_generator=_augmentation_generator,
		augmentation_embedder=_augmentation_embedder,
	)

	assert prepared.document.name == entry.name
	assert prepared.document.filename == entry.filename
	assert prepared.document.chunks
	assert len(prepared.direct_embeddings) == len(prepared.document.chunks)
	assert len(prepared.augmented_embeddings) == len(prepared.document.chunks) * 2
	assert len(prepared.all_embeddings) == (
		len(prepared.direct_embeddings) + len(prepared.augmented_embeddings)
	)

	chunk_ids = {chunk.dc_id for chunk in prepared.document.chunks}
	assert {embedding.source_dc_id for embedding in prepared.all_embeddings} == chunk_ids
	assert {embedding.typ for embedding in prepared.direct_embeddings} == {"direct"}
	assert {embedding.typ for embedding in prepared.augmented_embeddings} == {
		"qa",
		"completion",
	}


def test_validate_prepared_rag_document_rejects_missing_direct_embedding() -> None:
	entry = load_manifest()[0]
	prepared = prepare_rag_document(
		entry,
		direct_embedder=_direct_embedder,
		augmentation_generator=_augmentation_generator,
		augmentation_embedder=_augmentation_embedder,
	)
	broken = type(prepared)(
		document=prepared.document,
		direct_embeddings=prepared.direct_embeddings[:-1],
		augmented_embeddings=prepared.augmented_embeddings,
	)

	with pytest.raises(PreparationError):
		validate_prepared_rag_document(broken)


def test_validate_prepared_rag_document_rejects_unknown_chunk_reference() -> None:
	entry = load_manifest()[0]
	prepared = prepare_rag_document(
		entry,
		direct_embedder=_direct_embedder,
		augmentation_generator=_augmentation_generator,
		augmentation_embedder=_augmentation_embedder,
	)
	bad_embedding = DocumentChunkEmbeddingDraft(
		dce_id="b" * 64,
		source_dc_id="c" * 64,
		embedded_text="bad",
		embedding=_embedding(),
		typ="direct",
	)
	broken = type(prepared)(
		document=prepared.document,
		direct_embeddings=prepared.direct_embeddings + (bad_embedding,),
		augmented_embeddings=prepared.augmented_embeddings,
	)

	with pytest.raises(PreparationError):
		validate_prepared_rag_document(broken)
