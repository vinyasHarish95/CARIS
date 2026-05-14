"""
LLM-generated retrieval augmentation for RAG chunks.

Idea: expand data chunks into different forms (Q&A, completion/generation) to expand coverage and RAG effectiveness.
"""

from __future__ import annotations
from dataclasses import dataclass
import logging
from typing import Any

from backend.llm import (
	AUGMENTATION_MAX_OUTPUT_TOKENS,
	LLMOutputParseError,
	generate_structured_llm_response,
	parse_strict_json_output,
)
from backend.rag.chunking import DocumentChunkDraft, new_rag_id
from backend.rag.embeddings import (
	DocumentChunkEmbeddingDraft,
	Embedder,
	embed_texts,
)
from config import RAG_INGESTION_LLM_MODEL


MAX_AUGMENTED_TEXTS_PER_TYPE: int = 32
logger = logging.getLogger(__name__)

_AUGMENTATION_SCHEMA: dict[str, object] = {
	"type": "object",
	"additionalProperties": False,
	"properties": {
		"questions": {
			"type": "array",
			"items": {"type": "string"},
		},
		"completions": {
			"type": "array",
			"items": {"type": "string"},
		},
		"non_substantive": {"type": "boolean"},
	},
	"required": ["questions", "completions", "non_substantive"],
}


class AugmentationError(Exception):
	"""Base exception for RAG augmentation failures."""


class AugmentationValidationError(AugmentationError):
	"""Raised when generated augmentation output is invalid."""


@dataclass(frozen=True)
class ChunkAugmentations:
	questions: tuple[str, ...]
	completions: tuple[str, ...]
	non_substantive: bool


def generate_chunk_augmentations(chunk_content: str) -> ChunkAugmentations:
	if not isinstance(chunk_content, str) or not chunk_content.strip():
		raise AugmentationValidationError("Chunk content must be a non-empty string")

	logger.info(
		"Generating RAG chunk augmentations: chars=%s model=%s",
		len(chunk_content),
		RAG_INGESTION_LLM_MODEL,
	)
	llm_response = generate_structured_llm_response(
		tier="rag_ingestion",
		instructions=(
			"You generate retrieval augmentation text for a medical RAG system. "
			"Use only the provided chunk content. Do not invent facts. "
			"The goal is to expand the chunk content into different forms, phrasing, etc. for better RAG coverage and effectiveness. "
			"Generate questions as questions ending in '?' that could be answered using the chunk's content or be reasonably related. "
			"Generate completion statements as non-question sentence fragments or "
			"statements that info from the chunk could be used to complete. "
			f"Return at most {MAX_AUGMENTED_TEXTS_PER_TYPE} items per list. "
			"Return zero items only when the chunk is genuinely non-substantive, and "
			"set non_substantive accordingly (e.g. an empty/whitespace-only chunk due to PDF ingestion quirks, etc.)."
		),
		input=f"Chunk:\n{chunk_content.strip()}",
		schema=_AUGMENTATION_SCHEMA,
		schema_name="rag_chunk_augmentations",
		max_output_tokens=AUGMENTATION_MAX_OUTPUT_TOKENS,
	)
	augmentations = parse_chunk_augmentation_json(llm_response.output_text)
	logger.info(
		"Generated RAG chunk augmentations: questions=%s completions=%s non_substantive=%s",
		len(augmentations.questions),
		len(augmentations.completions),
		augmentations.non_substantive,
	)
	return augmentations


def parse_chunk_augmentation_json(raw_json: str) -> ChunkAugmentations:
	# Same robust parser used by SimpleChat (`backend.llm.parse_strict_json_output`):
	# strips any stray triple-backtick fences and collapses byte-identical duplicate
	# objects in case a small model concatenates them in `output_text` (an odd observed behavior in early test). Even though
	# the `rag_ingestion` tier runs single-shot at `effort="none"` (where this is
	# unlikely), sharing the parser keeps both call sites uniform.
	try:
		raw_data = parse_strict_json_output(
			raw_json, context="augmentation response"
		)
	except LLMOutputParseError as exc:
		raise AugmentationValidationError(str(exc)) from exc
	return validate_chunk_augmentations(raw_data)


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

	if len(questions) > MAX_AUGMENTED_TEXTS_PER_TYPE:
		logger.warning(
			"RAG augmentation generated more questions than expected: count=%s expected_max=%s",
			len(questions),
			MAX_AUGMENTED_TEXTS_PER_TYPE,
		) # not a big problem, just warn and accept
	if len(completions) > MAX_AUGMENTED_TEXTS_PER_TYPE:
		logger.warning(
			"RAG augmentation generated more completions than expected: count=%s expected_max=%s",
			len(completions),
			MAX_AUGMENTED_TEXTS_PER_TYPE,
		) # not a big problem, just warn and accept
	if not questions and not completions and not non_substantive:
		raise AugmentationValidationError(
			"Zero augmentations are allowed only for non-substantive chunks"
		) # possibly some pathological error, hence non_substantive helps differentiate this

	question_without_question_mark_count = sum(
		1
		for question in questions
		if not question.endswith("?")
	)
	if question_without_question_mark_count:
		logger.warning(
			"RAG augmentation generated questions without trailing question marks: count=%s",
			question_without_question_mark_count,
		) # not a big problem, just warn and accept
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
		) # not a big problem, just warn and accept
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
