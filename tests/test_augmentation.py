import json

import pytest

from backend.rag import (
	AugmentationValidationError,
	ChunkAugmentations,
	DocumentChunkDraft,
	MAX_AUGMENTED_TEXTS_PER_TYPE,
	build_augmented_embedding_drafts,
	generate_chunk_augmentations,
	hash_text,
	parse_chunk_augmentation_json,
	validate_chunk_augmentations,
)
from constants import N_EMBD


def _chunk(content: str = "Patients should call their care team for severe pain.") -> DocumentChunkDraft:
	return DocumentChunkDraft(
		dc_id="a" * 64,
		chunk_idx=0,
		content=content,
		content_hash=hash_text(content),
		page_start=1,
		page_end=1,
		above_dc_id=None,
		below_dc_id=None,
	)


def _embedding(value: float = 0.0) -> tuple[float, ...]:
	return (value,) * N_EMBD


def test_validate_chunk_augmentations_strips_and_deduplicates() -> None:
	augmentations = validate_chunk_augmentations(
		{
			"questions": [" What should patients do? ", "What should patients do?"],
			"completions": [" Patients should ", "Patients should"],
			"non_substantive": False,
		}
	)

	assert augmentations == ChunkAugmentations(
		questions=("What should patients do?",),
		completions=("Patients should",),
		non_substantive=False,
	)


def test_validate_chunk_augmentations_removes_nul_bytes(caplog) -> None:
	with caplog.at_level("WARNING"):
		augmentations = validate_chunk_augmentations(
			{
				"questions": ["What should\x00 patients do?"],
				"completions": ["Patients should\x00 call"],
				"non_substantive": False,
			}
		)

	assert augmentations.questions == ("What should  patients do?",)
	assert augmentations.completions == ("Patients should  call",)
	assert all("\x00" not in text for text in augmentations.questions)
	assert all("\x00" not in text for text in augmentations.completions)
	assert "Removing NUL bytes" in caplog.text


def test_validate_chunk_augmentations_allows_zero_only_when_non_substantive() -> None:
	augmentations = validate_chunk_augmentations(
		{"questions": [], "completions": [], "non_substantive": True}
	)

	assert augmentations.questions == ()
	assert augmentations.completions == ()
	assert augmentations.non_substantive is True


def test_validate_chunk_augmentations_rejects_zero_for_substantive_chunk() -> None:
	with pytest.raises(AugmentationValidationError):
		validate_chunk_augmentations(
			{"questions": [], "completions": [], "non_substantive": False}
		)


def test_validate_chunk_augmentations_warns_for_question_without_question_mark(caplog) -> None:
	with caplog.at_level("WARNING"):
		augmentations = validate_chunk_augmentations(
			{
				"questions": ["What should patients do"],
				"completions": ["Patients should"],
				"non_substantive": False,
			}
		)

	assert augmentations.questions == ("What should patients do",)
	assert "questions without trailing question marks" in caplog.text


def test_validate_chunk_augmentations_warns_for_completion_question(caplog) -> None:
	with caplog.at_level("WARNING"):
		augmentations = validate_chunk_augmentations(
			{
				"questions": ["What should patients do?"],
				"completions": ["Should patients call?"],
				"non_substantive": False,
			}
		)

	assert augmentations.completions == ("Should patients call?",)
	assert "completions that look like questions" in caplog.text


def test_validate_chunk_augmentations_warns_for_excessive_counts(caplog) -> None:
	questions = [
		f"What should patients do about item {idx}?"
		for idx in range(MAX_AUGMENTED_TEXTS_PER_TYPE + 1)
	]
	completions = [
		f"Patients should handle item {idx}"
		for idx in range(MAX_AUGMENTED_TEXTS_PER_TYPE + 1)
	]

	with caplog.at_level("WARNING"):
		augmentations = validate_chunk_augmentations(
			{
				"questions": questions,
				"completions": completions,
				"non_substantive": False,
			}
		)

	assert augmentations.questions == tuple(questions)
	assert augmentations.completions == tuple(completions)
	assert "more questions than expected" in caplog.text
	assert "more completions than expected" in caplog.text


def test_parse_chunk_augmentation_json_rejects_malformed_json() -> None:
	with pytest.raises(AugmentationValidationError):
		parse_chunk_augmentation_json("{")


def test_build_augmented_embedding_drafts() -> None:
	chunk = _chunk()
	augmentations = ChunkAugmentations(
		questions=("What should patients do?",),
		completions=("Patients should call",),
		non_substantive=False,
	)

	def fake_embedder(texts):
		assert tuple(texts) == ("What should patients do?", "Patients should call")
		return (_embedding(1.0), _embedding(2.0))

	embeddings = build_augmented_embedding_drafts(
		chunk,
		augmentations,
		embedder=fake_embedder,
	)

	assert len(embeddings) == 2
	assert embeddings[0].source_dc_id == chunk.dc_id
	assert embeddings[0].embedded_text == "What should patients do?"
	assert embeddings[0].typ == "qa"
	assert len(embeddings[0].embedding) == N_EMBD
	assert embeddings[1].source_dc_id == chunk.dc_id
	assert embeddings[1].embedded_text == "Patients should call"
	assert embeddings[1].typ == "completion"
	assert len(embeddings[1].embedding) == N_EMBD


def test_generate_chunk_augmentations_live_openai_smoke() -> None:
	augmentations = generate_chunk_augmentations(
		"Patients should contact their care team if pain suddenly worsens after surgery."
	)

	assert augmentations.questions or augmentations.completions
	json.dumps(
		{
			"questions": augmentations.questions,
			"completions": augmentations.completions,
			"non_substantive": augmentations.non_substantive,
		}
	)
