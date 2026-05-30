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


def test_prepare_rag_document_retries_flaky_augmented_embedding() -> None:
	entry = load_manifest()[0]
	generator_calls = 0
	embedder_calls = 0
	retry_events: list[tuple[int, int, str]] = []

	def counting_augmentation_generator(content: str) -> ChunkAugmentations:
		nonlocal generator_calls
		generator_calls += 1
		return _augmentation_generator(content)

	def flaky_augmentation_embedder(texts):
		nonlocal embedder_calls
		embedder_calls += 1
		if embedder_calls < 3:
			raise RuntimeError("flaky augmented embed")
		return _augmentation_embedder(texts)

	def retry_observer(_chunk, attempt: int, attempts: int, exc: Exception) -> None:
		retry_events.append((attempt, attempts, type(exc).__name__))

	prepared = prepare_rag_document(
		entry,
		direct_embedder=_direct_embedder,
		augmentation_generator=counting_augmentation_generator,
		augmentation_embedder=flaky_augmentation_embedder,
		augmented_chunk_retry_observer=retry_observer,
	)

	assert prepared.augmented_embeddings
	assert embedder_calls >= 3
	assert generator_calls >= 3
	assert retry_events == [
		(1, 3, "RuntimeError"),
		(2, 3, "RuntimeError"),
	]


def test_prepare_rag_document_aborts_after_augmented_chunk_retries() -> None:
	entry = load_manifest()[0]
	generator_calls = 0

	def failing_augmentation_generator(_content: str) -> ChunkAugmentations:
		nonlocal generator_calls
		generator_calls += 1
		raise RuntimeError("flaky augmentation")

	with pytest.raises(RuntimeError, match="flaky augmentation"):
		prepare_rag_document(
			entry,
			direct_embedder=_direct_embedder,
			augmentation_generator=failing_augmentation_generator,
			augmentation_embedder=_augmentation_embedder,
		)

	assert generator_calls == 3


def test_prepare_rag_document_rejects_invalid_retry_attempt_count() -> None:
	entry = load_manifest()[0]

	with pytest.raises(ValueError, match="positive integer"):
		prepare_rag_document(
			entry,
			direct_embedder=_direct_embedder,
			augmentation_generator=_augmentation_generator,
			augmentation_embedder=_augmentation_embedder,
			augmented_chunk_preparation_attempts=0,
		)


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


def test_validate_prepared_rag_document_rejects_invalid_embedding_types() -> None:
	entry = load_manifest()[0]
	prepared = prepare_rag_document(
		entry,
		direct_embedder=_direct_embedder,
		augmentation_generator=_augmentation_generator,
		augmentation_embedder=_augmentation_embedder,
	)
	bad_direct = DocumentChunkEmbeddingDraft(
		dce_id="b" * 64,
		source_dc_id=prepared.document.chunks[0].dc_id,
		embedded_text="bad",
		embedding=_embedding(),
		typ="qa",
	)
	bad_augmented = DocumentChunkEmbeddingDraft(
		dce_id="c" * 64,
		source_dc_id=prepared.document.chunks[0].dc_id,
		embedded_text="bad",
		embedding=_embedding(),
		typ="direct",
	)

	with pytest.raises(PreparationError, match="non-direct"):
		validate_prepared_rag_document(
			type(prepared)(
				document=prepared.document,
				direct_embeddings=(bad_direct,),
				augmented_embeddings=prepared.augmented_embeddings,
			)
		)
	with pytest.raises(PreparationError, match="invalid embedding type"):
		validate_prepared_rag_document(
			type(prepared)(
				document=prepared.document,
				direct_embeddings=prepared.direct_embeddings,
				augmented_embeddings=(bad_augmented,),
			)
		)


def test_validate_prepared_rag_document_requires_every_chunk_augmented() -> None:
	entry = load_manifest()[0]
	prepared = prepare_rag_document(
		entry,
		direct_embedder=_direct_embedder,
		augmentation_generator=_augmentation_generator,
		augmentation_embedder=_augmentation_embedder,
	)
	missing_chunk_id = prepared.document.chunks[-1].dc_id

	with pytest.raises(PreparationError, match="augmented generation"):
		validate_prepared_rag_document(
			prepared,
			{chunk.dc_id for chunk in prepared.document.chunks} - {missing_chunk_id},
		)
