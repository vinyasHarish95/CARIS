"""Validation and embedding of page-ingestion retrieval augmentations."""

from __future__ import annotations
from dataclasses import dataclass
import logging
from typing import Any

from backend.rag.chunking import DocumentChunkDraft, new_rag_id
from backend.rag.embeddings import (
	DocumentChunkEmbeddingDraft,
	Embedder,
	embed_texts,
)


MAX_AUGMENTED_TEXTS_PER_TYPE: int = 32
logger = logging.getLogger(__name__)


class AugmentationError(Exception):
	"""Base exception for RAG augmentation failures."""


class AugmentationValidationError(AugmentationError):
	"""Raised when generated augmentation output is invalid."""


@dataclass(frozen=True)
class ChunkAugmentations:
	questions: tuple[str, ...]
	completions: tuple[str, ...]
	non_substantive: bool


def validate_chunk_augmentations(raw_data: Any) -> ChunkAugmentations:
	if not isinstance(raw_data, dict):
		raise AugmentationValidationError("Augmentation response must be an object")
	if set(raw_data) != {"questions", "completions", "non_substantive"}:
		raise AugmentationValidationError(
			"Augmentation response must contain exactly questions, completions, and non_substantive"
		)

	questions = _validate_text_list(raw_data["questions"], "questions")
	completions = _validate_text_list(raw_data["completions"], "completions")
	non_substantive = raw_data["non_substantive"]
	if not isinstance(non_substantive, bool):
		raise AugmentationValidationError("non_substantive must be a boolean")

	# The per-type maximum is a soft prompt target, not a hard cap; tolerate an
	# over-generating model by logging rather than rejecting the document.
	if len(questions) > MAX_AUGMENTED_TEXTS_PER_TYPE:
		logger.warning(
			"RAG augmentation generated more questions than expected: count=%s expected_max=%s",
			len(questions),
			MAX_AUGMENTED_TEXTS_PER_TYPE,
		)
	if len(completions) > MAX_AUGMENTED_TEXTS_PER_TYPE:
		logger.warning(
			"RAG augmentation generated more completions than expected: count=%s expected_max=%s",
			len(completions),
			MAX_AUGMENTED_TEXTS_PER_TYPE,
		)
	# Zero augmentations must be a deliberate non_substantive result, not a silent
	# generation failure; the explicit flag lets us tell the two apart.
	if not questions and not completions and not non_substantive:
		raise AugmentationValidationError(
			"Zero augmentations are allowed only for non-substantive chunks"
		)

	question_without_question_mark_count = sum(
		1
		for question in questions
		if not question.endswith("?")
	)
	if question_without_question_mark_count:
		logger.warning(
			"RAG augmentation generated questions without trailing question marks: count=%s",
			question_without_question_mark_count,
		)
	if question_without_question_mark_count > 10:
		raise AugmentationValidationError("suspiciously high question_without_question_mark_count")

	completion_question_count = sum(
		1
		for completion in completions
		if completion.endswith("?")
	)
	if completion_question_count:
		logger.warning(
			"RAG augmentation generated completions that look like questions: count=%s",
			completion_question_count,
		)
	if completion_question_count > 10:
		raise AugmentationValidationError("suspiciously high completion_question_count")

	return ChunkAugmentations(
		questions=questions,
		completions=completions,
		non_substantive=non_substantive,
	)


def build_augmented_embedding_drafts(
	chunk: DocumentChunkDraft,
	augmentations: ChunkAugmentations,
	embedder: Embedder = embed_texts,
) -> tuple[DocumentChunkEmbeddingDraft, ...]:
	typed_texts = tuple(
		[("qa", question) for question in augmentations.questions]
		+ [("completion", completion) for completion in augmentations.completions]
	)
	if not typed_texts:
		logger.info("RAG chunk has no augmented embeddings: dc_id=%s", chunk.dc_id)
		return ()

	logger.info(
		"Building augmented RAG embeddings: dc_id=%s count=%s",
		chunk.dc_id,
		len(typed_texts),
	)
	embeddings = embedder(tuple(text for _, text in typed_texts))
	if len(embeddings) != len(typed_texts):
		raise AugmentationValidationError(
			f"Expected {len(typed_texts)} augmented embeddings, got {len(embeddings)}"
		)

	drafts = tuple(
		DocumentChunkEmbeddingDraft(
			dce_id=new_rag_id(),
			source_dc_id=chunk.dc_id,
			embedded_text=text,
			embedding=embedding,
			typ=typ, # type: ignore # Literal
		)
		for (typ, text), embedding in zip(typed_texts, embeddings, strict=True)
	)
	logger.info("Built augmented RAG embeddings: dc_id=%s count=%s", chunk.dc_id, len(drafts))
	return drafts


def _validate_text_list(raw_value: Any, field_name: str) -> tuple[str, ...]:
	if not isinstance(raw_value, list):
		raise AugmentationValidationError(f"{field_name} must be a list")

	seen: set[str] = set()
	values: list[str] = []
	for raw_item in raw_value:
		if not isinstance(raw_item, str) or not raw_item.strip():
			raise AugmentationValidationError(
				f"{field_name} must contain only non-empty strings"
			)
		if "\x00" in raw_item:
			logger.warning(
				"Removing NUL bytes from RAG augmentation text: field=%s count=%s",
				field_name,
				raw_item.count("\x00"),
			)
		item = raw_item.replace("\x00", " ").strip()
		if not item:
			raise AugmentationValidationError(
				f"{field_name} must contain only non-empty strings"
			)
		if item not in seen:
			seen.add(item)
			values.append(item)
	return tuple(values)
