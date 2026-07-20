"""Runtime chat observability capture and persistence."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import re
import statistics
from typing import Any, Literal, TypeGuard, get_args

from psycopg import Connection, sql
from psycopg.types.json import Jsonb

from backend.rag import (
	DEFAULT_OBSERVABILITY_TABLES,
	DEFAULT_RAG_TABLES,
	ObservabilityTableNames,
	RagTableNames,
	hash_text,
	new_rag_id,
	run_rag_transaction,
	should_log_plaintext_user_inputs,
)
from backend.text_safety import replace_nul_chars, sanitize_nul_chars
from backend.themes import (
	MAX_THEMES_PER_TURN,
	normalize_theme_assignment,
	subtheme_label,
	theme_label,
)
from version import CARIS_VERSION


TextLoggingMode = Literal["sha3_256", "plaintext"]
ObservationStatus = Literal["started", "finished", "failed", "iteration_cap"]
ToolObservationStatus = Literal["started", "finished", "failed"]
# Escalation categories surfaced to admin/medical reviewers. The DB CHECK in
# backend/rag/db.py must stay in sync with this Literal.
EscalationType = Literal[
	"mental", "medical", "social", "security", "contact_request", "other"
]
# Canonical validation set, derived from EscalationType so the two cannot drift.
_ESCALATION_TYPES: frozenset[str] = frozenset(get_args(EscalationType))

_CITATION_RE = re.compile(r"\$cite\{([^}]+)\}")
_IMAGE_RE = re.compile(r"\$image\{([^}]+)\}")
_WORD_RE = re.compile(r"\b[\w']+\b")
_HEX_ID_RE = re.compile(r"^[0-9a-f]{64}$")
_TOOL_TYPES = {
	"rag_query",
	"rag_text_search",
	"rag_neighbor",
	"see_page_containing_chunk",
	"image_ids_from_page_by_chunk",
	"view_image_by_id",
	"recall_past_chat",
}


ObservationWriter = Callable[["ChatTurnObservation"], None]
ReferenceResolver = Callable[[str, str], str]


def _identity_reference_resolver(_reference_type: str, ref: str) -> str:
	return ref


@dataclass(frozen=True)
class TextStorage:
	text_hash: str
	chars: int
	logging_mode: TextLoggingMode
	text: str | None

	def as_details(self) -> dict[str, Any]:
		details: dict[str, Any] = {
			"mode": self.logging_mode,
			"sha3_256": self.text_hash,
			"chars": self.chars,
		}
		if self.text is not None:
			details["text"] = self.text
		return details


@dataclass(frozen=True)
class ObservedChunkSource:
	dc_id: str
	doc_id: str | None
	document_name: str
	filename: str
	page_start: int
	page_end: int
	score: float | None = None
	retrieval_id: str | None = None


@dataclass(frozen=True)
class ObservedRetrievalChunk:
	retrieval_chunk_id: str
	retrieval_id: str
	rank: int
	dc_id: str | None
	doc_id: str | None
	document_name: str
	filename: str
	page_start: int
	page_end: int
	chunk_idx: int
	chunk_chars: int
	chunk_content: str
	score: float | None
	matched_embedding_type: str | None
	matched_text: str | None


@dataclass(frozen=True)
class ObservedRagRetrieval:
	retrieval_id: str
	tool_call_id: str
	retrieval_kind: Literal["semantic", "text"]
	text_search_mode: Literal["literal", "regex"] | None
	case_sensitive: bool | None
	query: TextStorage
	range_start: int
	range_end: int
	document_name: str | None
	document_filename: str | None
	returned_count: int
	range_exhausted: bool
	candidate_embedding_count: int | None
	unique_chunk_count: int | None
	chunk_chars_avg: float | None
	score_top: float | None
	score_lowest: float | None
	score_avg: float | None
	score_median: float | None
	score_stddev: float | None
	top_source_documents: list[dict[str, Any]]
	embedding_duration_ms: float | None
	db_duration_ms: float | None
	details: dict[str, Any]
	chunks: list[ObservedRetrievalChunk]


@dataclass(frozen=True)
class ObservedToolCall:
	tool_call_id: str
	turn_id: str
	iteration: int
	sequence_idx: int
	batch_id: str | None
	tool_type: str
	started_at: datetime
	finished_at: datetime
	duration_ms: float
	status: ToolObservationStatus
	request_details: dict[str, Any]
	result_details: dict[str, Any]
	error_type: str | None
	error_message: str | None
	retrieval: ObservedRagRetrieval | None = None


@dataclass(frozen=True)
class ObservedCitation:
	turn_citation_id: str
	turn_id: str
	citation_idx: int
	dc_id: str | None
	doc_id: str | None
	retrieval_id: str | None
	score: float | None
	document_name: str
	filename: str
	page_start: int
	page_end: int


@dataclass(frozen=True)
class ObservedClaim:
	claim_id: str
	turn_id: str
	claim_idx: int
	claim: TextStorage
	citation_chunk_ids: list[str]
	details: dict[str, Any]


@dataclass(frozen=True)
class ObservedNote:
	note_id: str
	turn_id: str
	note_type: Literal["assumption", "open_question"]
	note_idx: int
	content: TextStorage


@dataclass(frozen=True)
class ObservedEvaluation:
	turn_id: str
	source_agreement_score: int | None
	source_agreement_reason: TextStorage | None
	confidence_score: int | None
	uncertainty_reasons: list[dict[str, Any]]
	details: dict[str, Any]


@dataclass(frozen=True)
class ObservedTheme:
	theme_id: str
	turn_id: str
	theme_idx: int
	theme_key: str
	subtheme_key: str | None
	confidence: int
	is_primary: bool


@dataclass(frozen=True)
class ObservedEscalation:
	escalation_id: str
	turn_id: str
	escalation_type: EscalationType
	# 0-100 severity-dominant review priority; see chat.md calibration.
	priority: int
	reason: TextStorage


@dataclass(frozen=True)
class ChatTurnObservation:
	turn_id: str
	user_id: str | None
	chat_id_hash: str
	turn_idx: int
	started_at: datetime
	responded_at: datetime | None
	status: ObservationStatus
	duration_ms: float | None
	tool_iterations: int
	user_message: TextStorage
	response: TextStorage | None
	response_word_count: int | None
	citation_count: int
	evidence_density_per_100_words: float | None
	details: dict[str, Any]
	tool_calls: list[ObservedToolCall] = field(default_factory=list)
	citations: list[ObservedCitation] = field(default_factory=list)
	claims: list[ObservedClaim] = field(default_factory=list)
	notes: list[ObservedNote] = field(default_factory=list)
	evaluation: ObservedEvaluation | None = None
	themes: list[ObservedTheme] = field(default_factory=list)
	escalations: list[ObservedEscalation] = field(default_factory=list)


class TurnObservationBuilder:
	"""Collects one SimpleChat user-turn observation in memory."""

	def __init__(
		self,
		*,
		user_id: str | None,
		chat_id: str,
		turn_idx: int,
		user_message: str,
		reference_resolver: ReferenceResolver | None = None,
	) -> None:
		self.turn_id = new_rag_id()
		self.user_id = user_id if _is_hex_id(user_id) else None
		self.chat_id_hash = hash_text(chat_id)
		self.turn_idx = max(0, turn_idx)
		self.started_at = datetime.now(timezone.utc)
		self.user_message = _text_storage(user_message, direct_user_input=True)
		self.tool_calls: list[ObservedToolCall] = []
		self._chunk_sources: dict[str, ObservedChunkSource] = {}
		self._reference_resolver = reference_resolver or _identity_reference_resolver

	def record_tool_call(
		self,
		*,
		iteration: int,
		request_data: Mapping[str, Any],
		model_content: str | list[dict[str, str]] | None,
		duration_ms: float,
		batch_id: str | None = None,
	) -> None:
		tool_type = request_data.get("type")
		if not isinstance(tool_type, str) or tool_type not in _TOOL_TYPES:
			return

		payload = _parse_model_payload(model_content)
		if payload is not None:
			payload = self._resolve_payload_refs(payload)
		tool_call_id = new_rag_id()
		finished_at = datetime.now(timezone.utc)
		started_at = finished_at - timedelta(milliseconds=max(0.0, duration_ms))
		error_type = _optional_str(payload.get("error_type")) if payload else None
		error_message = _optional_str(payload.get("message")) if payload else None
		status: ToolObservationStatus = (
			"failed" if payload and payload.get("type") == "tool_error" else "finished"
		)
		retrieval = (
			self._build_rag_retrieval(tool_call_id, request_data, payload)
			if tool_type in {"rag_query", "rag_text_search"} and payload is not None
			else None
		)
		if retrieval is not None:
			for chunk in retrieval.chunks:
				if chunk.dc_id is not None:
					self._chunk_sources[chunk.dc_id] = ObservedChunkSource(
						dc_id=chunk.dc_id,
						doc_id=chunk.doc_id,
						document_name=chunk.document_name,
						filename=chunk.filename,
						page_start=chunk.page_start,
						page_end=chunk.page_end,
						score=chunk.score,
						retrieval_id=retrieval.retrieval_id,
					)
		elif tool_type == "rag_neighbor" and payload is not None:
			source = _chunk_source_from_neighbor_payload(
				payload,
				self._resolve_chunk_ref,
			)
			if source is not None:
				self._chunk_sources[source.dc_id] = source
		elif tool_type == "see_page_containing_chunk" and payload is not None:
			source = _chunk_source_from_page_payload(
				payload,
				self._resolve_chunk_ref,
			)
			if source is not None:
				self._chunk_sources.setdefault(source.dc_id, source)

		self.tool_calls.append(
			ObservedToolCall(
				tool_call_id=tool_call_id,
				turn_id=self.turn_id,
				iteration=max(1, iteration),
				sequence_idx=len(self.tool_calls),
				batch_id=batch_id if _is_hex_id(batch_id) else None,
				tool_type=tool_type,
				started_at=started_at,
				finished_at=finished_at,
				duration_ms=max(0.0, duration_ms),
				status=status,
				request_details=_tool_request_details(
					self._resolve_tool_request_data(request_data)
				),
				result_details=_tool_result_details(tool_type, payload),
				error_type=error_type,
				error_message=error_message,
				retrieval=retrieval,
			)
		)

	def finish(
		self,
		*,
		response_tool_request: Mapping[str, Any],
		response_text: str,
		tool_iterations: int,
		duration_ms: float,
		llm_usage_records: Sequence[Mapping[str, Any]] = (),
	) -> ChatTurnObservation:
		responded_at = datetime.now(timezone.utc)
		response = _text_storage(response_text)
		word_count = _word_count(response_text)
		citation_count = len(_citation_ids(response_text))
		return ChatTurnObservation(
			turn_id=self.turn_id,
			user_id=self.user_id,
			chat_id_hash=self.chat_id_hash,
			turn_idx=self.turn_idx,
			started_at=self.started_at,
			responded_at=responded_at,
			status="finished",
			duration_ms=max(0.0, duration_ms),
			tool_iterations=max(0, tool_iterations),
			user_message=self.user_message,
			response=response,
			response_word_count=word_count,
			citation_count=citation_count,
			evidence_density_per_100_words=_evidence_density(citation_count, word_count),
			details=_turn_details(
				response_tool_request,
				response_text,
				llm_usage_records,
			),
			tool_calls=list(self.tool_calls),
			citations=self._build_citations(response_text),
			claims=self._build_claims(response_tool_request),
			notes=self._build_notes(response_tool_request),
			evaluation=self._build_evaluation(response_tool_request),
			themes=self._build_themes(response_tool_request),
			escalations=self._build_escalations(response_tool_request),
		)

	def iteration_cap(
		self,
		*,
		fallback_response: str,
		tool_iterations: int,
		duration_ms: float,
		llm_usage_records: Sequence[Mapping[str, Any]] = (),
	) -> ChatTurnObservation:
		response = _text_storage(fallback_response)
		word_count = _word_count(fallback_response)
		return ChatTurnObservation(
			turn_id=self.turn_id,
			user_id=self.user_id,
			chat_id_hash=self.chat_id_hash,
			turn_idx=self.turn_idx,
			started_at=self.started_at,
			responded_at=datetime.now(timezone.utc),
			status="iteration_cap",
			duration_ms=max(0.0, duration_ms),
			tool_iterations=max(0, tool_iterations),
			user_message=self.user_message,
			response=response,
			response_word_count=word_count,
			citation_count=0,
			evidence_density_per_100_words=0.0,
			details={
				"reason": "max_tool_iterations",
				**_llm_usage_details(llm_usage_records),
			},
			tool_calls=list(self.tool_calls),
		)

	def failed(
		self,
		*,
		exception: Exception,
		tool_iterations: int,
		duration_ms: float,
		llm_usage_records: Sequence[Mapping[str, Any]] = (),
	) -> ChatTurnObservation:
		return ChatTurnObservation(
			turn_id=self.turn_id,
			user_id=self.user_id,
			chat_id_hash=self.chat_id_hash,
			turn_idx=self.turn_idx,
			started_at=self.started_at,
			responded_at=datetime.now(timezone.utc),
			status="failed",
			duration_ms=max(0.0, duration_ms),
			tool_iterations=max(0, tool_iterations),
			user_message=self.user_message,
			response=None,
			response_word_count=None,
			citation_count=0,
			evidence_density_per_100_words=None,
			details={
				"exception_type": type(exception).__name__,
				"exception_message": _sensitive_text_details(str(exception)),
				**_llm_usage_details(llm_usage_records),
			},
			tool_calls=list(self.tool_calls),
		)

	def _build_rag_retrieval(
		self,
		tool_call_id: str,
		request_data: Mapping[str, Any],
		payload: Mapping[str, Any],
	) -> ObservedRagRetrieval | None:
		payload_type = payload.get("type")
		if payload_type not in {
			"rag_query_result",
			"rag_text_search_result",
		}:
			return None
		is_text_search = payload_type == "rag_text_search_result"
		retrieval_id = new_rag_id()
		results = payload.get("results")
		result_items = results if isinstance(results, list) else []
		chunks = [
			chunk
			for chunk in (
				_retrieval_chunk_from_payload(
					retrieval_id,
					item,
					self._resolve_chunk_ref,
				)
				for item in result_items
			)
			if chunk is not None
		]
		scores = [chunk.score for chunk in chunks if chunk.score is not None]
		chunk_lengths = [chunk.chunk_chars for chunk in chunks]
		document_counts = Counter(
			(chunk.document_name, chunk.filename) for chunk in chunks
		)
		document_filter = payload.get("document_filter")
		if not isinstance(document_filter, Mapping):
			document_filter = {}
		query = request_data.get("pattern" if is_text_search else "query")
		query_text = query if isinstance(query, str) else str(query or "")
		search_mode_value = payload.get("search_mode")
		text_search_mode = (
			search_mode_value
			if is_text_search and search_mode_value in {"literal", "regex"}
			else None
		)
		case_sensitive_value = payload.get("case_sensitive")
		case_sensitive = (
			case_sensitive_value
			if is_text_search and isinstance(case_sensitive_value, bool)
			else None
		)
		return ObservedRagRetrieval(
			retrieval_id=retrieval_id,
			tool_call_id=tool_call_id,
			retrieval_kind="text" if is_text_search else "semantic",
			text_search_mode=text_search_mode,
			case_sensitive=case_sensitive,
			query=_text_storage(query_text),
			range_start=_int_value(payload.get("range_start"), 0),
			range_end=max(
				_int_value(payload.get("range_end"), 1),
				_int_value(payload.get("range_start"), 0) + 1,
			),
			document_name=_optional_str(document_filter.get("name")),
			document_filename=_optional_str(document_filter.get("filename")),
			returned_count=_int_value(payload.get("returned_count"), len(chunks)),
			range_exhausted=bool(payload.get("range_exhausted")),
			candidate_embedding_count=(
				None
				if is_text_search
				else _optional_int(payload.get("candidate_embedding_count"))
			),
			unique_chunk_count=_optional_int(
				payload.get(
					"matched_chunk_count"
					if is_text_search
					else "unique_chunk_count"
				)
			),
			chunk_chars_avg=statistics.fmean(chunk_lengths) if chunk_lengths else None,
			score_top=max(scores) if scores else None,
			score_lowest=min(scores) if scores else None,
			score_avg=statistics.fmean(scores) if scores else None,
			score_median=statistics.median(scores) if scores else None,
			score_stddev=_score_stddev(scores),
			top_source_documents=[
				{
					"document_name": document_name,
					"filename": filename,
					"chunk_count": count,
				}
				for (document_name, filename), count in document_counts.most_common(10)
			],
			embedding_duration_ms=(
				None
				if is_text_search
				else _optional_float(payload.get("embedding_duration_ms"))
			),
			db_duration_ms=_optional_float(payload.get("db_duration_ms")),
			details={
				"requested_range_size": _int_value(payload.get("range_end"), 0)
				- _int_value(payload.get("range_start"), 0),
			},
			chunks=chunks,
		)

	def _build_citations(self, response_text: str) -> list[ObservedCitation]:
		citations: list[ObservedCitation] = []
		for idx, ref_id in enumerate(_citation_ids(response_text)):
			chunk_id = self._resolve_chunk_ref(ref_id)
			source = self._chunk_sources.get(chunk_id)
			if source is None:
				source = ObservedChunkSource(
					dc_id=chunk_id,
					doc_id=None,
					document_name="Unknown source",
					filename="unknown",
					page_start=1,
					page_end=1,
				)
			citations.append(
				ObservedCitation(
					turn_citation_id=new_rag_id(),
					turn_id=self.turn_id,
					citation_idx=idx,
					dc_id=source.dc_id,
					doc_id=source.doc_id,
					retrieval_id=source.retrieval_id,
					score=source.score,
					document_name=source.document_name,
					filename=source.filename,
					page_start=source.page_start,
					page_end=source.page_end,
				)
			)
		return citations

	def _build_claims(self, response_tool_request: Mapping[str, Any]) -> list[ObservedClaim]:
		raw_claims = response_tool_request.get("key_claims")
		if not isinstance(raw_claims, list):
			return []
		claims: list[ObservedClaim] = []
		for idx, item in enumerate(raw_claims):
			if not isinstance(item, Mapping):
				continue
			claim = item.get("claim")
			if not isinstance(claim, str) or not claim.strip():
				continue
			raw_citation_ids = item.get("citation_chunk_ids")
			citation_chunk_ids = (
				[
					value.strip()
					for value in raw_citation_ids
					if isinstance(value, str) and value.strip()
				]
				if isinstance(raw_citation_ids, list)
				else []
			)
			citation_chunk_ids = [
				self._resolve_chunk_ref(value) for value in citation_chunk_ids
			]
			claims.append(
				ObservedClaim(
					claim_id=new_rag_id(),
					turn_id=self.turn_id,
					claim_idx=len(claims),
					claim=_text_storage(claim.strip()),
					citation_chunk_ids=citation_chunk_ids,
					details={
						"source_index": idx,
						"citation_chunk_ids": citation_chunk_ids,
					},
				)
			)
		return claims

	def _build_notes(self, response_tool_request: Mapping[str, Any]) -> list[ObservedNote]:
		notes: list[ObservedNote] = []
		for field_name, note_type in (
			("assumptions", "assumption"),
			("open_questions", "open_question"),
		):
			raw_notes = response_tool_request.get(field_name)
			if not isinstance(raw_notes, list):
				continue
			for item in raw_notes:
				if not isinstance(item, str) or not item.strip():
					continue
				notes.append(
					ObservedNote(
						note_id=new_rag_id(),
						turn_id=self.turn_id,
						note_type=note_type,  # type: ignore[arg-type]
						note_idx=sum(1 for note in notes if note.note_type == note_type),
						content=_text_storage(item.strip()),
					)
				)
		return notes

	def _build_evaluation(
		self,
		response_tool_request: Mapping[str, Any],
	) -> ObservedEvaluation:
		source_agreement = response_tool_request.get("source_agreement")
		if not isinstance(source_agreement, Mapping):
			source_agreement = {}
		confidence = response_tool_request.get("confidence")
		if not isinstance(confidence, Mapping):
			confidence = {}
		source_applicable = source_agreement.get("applicable")
		source_reason = source_agreement.get("reason")
		confidence_reason = confidence.get("reason")
		details: dict[str, Any] = {}
		if isinstance(source_applicable, bool):
			details["source_agreement_applicable"] = source_applicable
		if isinstance(confidence_reason, str) and confidence_reason.strip():
			details["confidence_reason"] = _text_storage(
				confidence_reason.strip()
			).as_details()
		return ObservedEvaluation(
			turn_id=self.turn_id,
			source_agreement_score=None
			if source_applicable is False
			else _score_or_none(source_agreement.get("score")),
			source_agreement_reason=_text_storage(source_reason.strip())
			if isinstance(source_reason, str) and source_reason.strip()
			else None,
			confidence_score=_score_or_none(confidence.get("score")),
			uncertainty_reasons=_uncertainty_reasons(confidence),
			details=details,
		)

	def _build_escalations(
		self,
		response_tool_request: Mapping[str, Any],
	) -> list[ObservedEscalation]:
		raw_escalations = response_tool_request.get("escalations")
		if not isinstance(raw_escalations, list):
			return []
		escalations: list[ObservedEscalation] = []
		seen_types: set[str] = set()
		for item in raw_escalations:
			if not isinstance(item, Mapping):
				continue
			escalation_type = item.get("type")
			reason = item.get("reason")
			priority = _score_or_none(item.get("priority"))
			if (
				escalation_type not in _ESCALATION_TYPES
				or not isinstance(reason, str)
				or not reason.strip()
				or priority is None
				or escalation_type in seen_types
			):
				continue
			seen_types.add(escalation_type)
			escalations.append(
				ObservedEscalation(
					escalation_id=new_rag_id(),
					turn_id=self.turn_id,
					escalation_type=escalation_type,  # type: ignore[arg-type]
					priority=priority,
					reason=_text_storage(reason.strip()),
				)
			)
		return escalations

	def _build_themes(
		self,
		response_tool_request: Mapping[str, Any],
	) -> list[ObservedTheme]:
		raw_themes = response_tool_request.get("themes")
		if not isinstance(raw_themes, list):
			return []
		themes: list[ObservedTheme] = []
		seen: set[tuple[str, str | None]] = set()
		for item in raw_themes[:MAX_THEMES_PER_TURN]:
			normalized = normalize_theme_assignment(item)
			if normalized is None:
				continue
			theme_key, subtheme_key, confidence = normalized
			key = (theme_key, subtheme_key)
			if key in seen:
				continue
			seen.add(key)
			themes.append(
				ObservedTheme(
					theme_id=new_rag_id(),
					turn_id=self.turn_id,
					theme_idx=len(themes),
					theme_key=theme_key,
					subtheme_key=subtheme_key,
					confidence=confidence,
					is_primary=len(themes) == 0,
				)
			)
		return themes

	def _resolve_chunk_ref(self, ref: str) -> str:
		return self._reference_resolver("chunk", ref)

	def _resolve_image_ref(self, ref: str) -> str:
		return self._reference_resolver("image", ref)

	def _resolve_tool_request_data(
		self,
		request_data: Mapping[str, Any],
	) -> dict[str, Any]:
		resolved = dict(request_data)
		chunk_id = resolved.get("chunk_id")
		if isinstance(chunk_id, str) and chunk_id.strip():
			resolved["chunk_id"] = self._resolve_chunk_ref(chunk_id.strip())
		image_id = resolved.get("image_id")
		if isinstance(image_id, str) and image_id.strip():
			resolved["image_id"] = self._resolve_image_ref(image_id.strip())
		return resolved

	def _resolve_payload_refs(self, value: Any) -> Any:
		if isinstance(value, list):
			return [self._resolve_payload_refs(item) for item in value]
		if not isinstance(value, Mapping):
			return value
		resolved: dict[str, Any] = {}
		for key, item in value.items():
			if key == "chunk_id" and isinstance(item, str) and item.strip():
				resolved[key] = self._resolve_chunk_ref(item.strip())
			elif key == "image_id" and isinstance(item, str) and item.strip():
				resolved[key] = self._resolve_image_ref(item.strip())
			elif key == "image_ids" and isinstance(item, list):
				resolved[key] = [
					self._resolve_image_ref(image_ref.strip())
					if isinstance(image_ref, str) and image_ref.strip()
					else self._resolve_payload_refs(image_ref)
					for image_ref in item
				]
			elif key in {"citation", "embed", "reference"} and isinstance(item, str):
				resolved[key] = self._resolve_reference_text(item)
			else:
				resolved[key] = self._resolve_payload_refs(item)
		return resolved

	def _resolve_reference_text(self, text: str) -> str:
		text = _CITATION_RE.sub(
			lambda match: f"$cite{{{self._resolve_chunk_ref(match.group(1).strip())}}}",
			text,
		)
		return _IMAGE_RE.sub(
			lambda match: f"$image{{{self._resolve_image_ref(match.group(1).strip())}}}",
			text,
		)


def write_chat_turn_observation(
	observation: ChatTurnObservation,
	*,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
	rag_tables: RagTableNames = DEFAULT_RAG_TABLES,
) -> None:
	"""Persist a complete chat-turn observation in one transaction."""
	tables.validate()
	rag_tables.validate()
	def _write(conn: Connection) -> None:
		user_id = _existing_user_id(conn, tables, observation.user_id)
		existing_chunks = _existing_chunk_refs(conn, rag_tables, observation)
		existing_docs = _existing_doc_ids(conn, rag_tables, observation)
		_insert_turn(conn, tables, observation, user_id)
		for tool_call in observation.tool_calls:
			_insert_tool_call(conn, tables, tool_call)
			if tool_call.retrieval is not None:
				_insert_retrieval(
					conn,
					tables,
					tool_call.retrieval,
					existing_chunks,
					existing_docs,
				)
		for citation in observation.citations:
			_insert_citation(
				conn,
				tables,
				citation,
				existing_chunks,
				existing_docs,
			)
		for claim in observation.claims:
			_insert_claim(conn, tables, claim)
		_insert_claim_citations(conn, tables, observation)
		for note in observation.notes:
			_insert_note(conn, tables, note)
		if observation.evaluation is not None:
			_insert_evaluation(conn, tables, observation.evaluation)
		for theme in observation.themes:
			_insert_theme(conn, tables, theme)
		for escalation in observation.escalations:
			_insert_escalation(conn, tables, escalation)

	run_rag_transaction(_write)


def _insert_turn(
	conn: Connection,
	tables: ObservabilityTableNames,
	observation: ChatTurnObservation,
	user_id: str | None,
) -> None:
	response = observation.response
	conn.execute(
		sql.SQL(
			"""
			INSERT INTO {} (
				turn_id,
				user_id,
				chat_id_hash,
				turn_idx,
				started_at,
				responded_at,
				status,
				duration_ms,
				tool_iterations,
				user_message_hash,
				user_message_chars,
				user_message_logging_mode,
				user_message_text,
				response_hash,
				response_chars,
				response_word_count,
				response_logging_mode,
				response_text,
				citation_count,
				evidence_density_per_100_words,
				caris_version,
				details
			)
			VALUES (
				%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
				%s, %s, %s, %s, %s, %s, %s, %s, %s, %s
			)
			"""
		).format(sql.Identifier(tables.chat_turn_observations)),
		(
			observation.turn_id,
			user_id,
			observation.chat_id_hash,
			observation.turn_idx,
			observation.started_at,
			observation.responded_at,
			observation.status,
			observation.duration_ms,
			observation.tool_iterations,
			observation.user_message.text_hash,
			observation.user_message.chars,
			observation.user_message.logging_mode,
			_db_optional_text(observation.user_message.text),
			response.text_hash if response is not None else None,
			response.chars if response is not None else None,
			observation.response_word_count,
			response.logging_mode if response is not None else None,
			_db_optional_text(response.text if response is not None else None),
			observation.citation_count,
			observation.evidence_density_per_100_words,
			CARIS_VERSION,
			Jsonb(_json_safe(observation.details)),
		),
	)


def _insert_tool_call(
	conn: Connection,
	tables: ObservabilityTableNames,
	tool_call: ObservedToolCall,
) -> None:
	conn.execute(
		sql.SQL(
			"""
			INSERT INTO {} (
				tool_call_id,
				turn_id,
				iteration,
				sequence_idx,
				batch_id,
				tool_type,
				started_at,
				finished_at,
				duration_ms,
				status,
				request_details,
				result_details,
				error_type,
				error_message,
				caris_version
			)
			VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
			"""
		).format(sql.Identifier(tables.chat_tool_call_observations)),
		(
			tool_call.tool_call_id,
			tool_call.turn_id,
			tool_call.iteration,
			tool_call.sequence_idx,
			tool_call.batch_id,
			tool_call.tool_type,
			tool_call.started_at,
			tool_call.finished_at,
			tool_call.duration_ms,
			tool_call.status,
			Jsonb(_json_safe(tool_call.request_details)),
			Jsonb(_json_safe(tool_call.result_details)),
			tool_call.error_type,
			_db_optional_text(tool_call.error_message),
			CARIS_VERSION,
		),
	)


def _insert_retrieval(
	conn: Connection,
	tables: ObservabilityTableNames,
	retrieval: ObservedRagRetrieval,
	existing_chunks: Mapping[str, str],
	existing_docs: set[str],
) -> None:
	conn.execute(
		sql.SQL(
			"""
			INSERT INTO {} (
				retrieval_id,
				tool_call_id,
				retrieval_kind,
				text_search_mode,
				case_sensitive,
				query_hash,
				query_chars,
				query_logging_mode,
				query_text,
				range_start,
				range_end,
				document_name,
				document_filename,
				returned_count,
				range_exhausted,
				candidate_embedding_count,
				unique_chunk_count,
				chunk_chars_avg,
				score_top,
				score_lowest,
				score_avg,
				score_median,
				score_stddev,
				top_source_documents,
				embedding_duration_ms,
				db_duration_ms,
				caris_version,
				details
			)
			VALUES (
				%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
				%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
				%s, %s, %s
			)
			"""
		).format(sql.Identifier(tables.chat_rag_retrieval_observations)),
		(
			retrieval.retrieval_id,
			retrieval.tool_call_id,
			retrieval.retrieval_kind,
			retrieval.text_search_mode,
			retrieval.case_sensitive,
			retrieval.query.text_hash,
			retrieval.query.chars,
			retrieval.query.logging_mode,
			_db_optional_text(retrieval.query.text),
			retrieval.range_start,
			retrieval.range_end,
			_db_optional_text(retrieval.document_name),
			_db_optional_text(retrieval.document_filename),
			retrieval.returned_count,
			retrieval.range_exhausted,
			retrieval.candidate_embedding_count,
			retrieval.unique_chunk_count,
			retrieval.chunk_chars_avg,
			retrieval.score_top,
			retrieval.score_lowest,
			retrieval.score_avg,
			retrieval.score_median,
			retrieval.score_stddev,
			Jsonb(_json_safe(retrieval.top_source_documents)),
			retrieval.embedding_duration_ms,
			retrieval.db_duration_ms,
			CARIS_VERSION,
			Jsonb(_json_safe(retrieval.details)),
		),
	)
	for chunk in retrieval.chunks:
		clean_dc_id = chunk.dc_id if chunk.dc_id in existing_chunks else None
		clean_doc_id = existing_chunks.get(chunk.dc_id or "")
		if clean_doc_id is None and chunk.doc_id in existing_docs:
			clean_doc_id = chunk.doc_id
		_insert_retrieval_chunk(conn, tables, chunk, clean_dc_id, clean_doc_id)


def _insert_retrieval_chunk(
	conn: Connection,
	tables: ObservabilityTableNames,
	chunk: ObservedRetrievalChunk,
	dc_id: str | None,
	doc_id: str | None,
) -> None:
	conn.execute(
		sql.SQL(
			"""
			INSERT INTO {} (
				retrieval_chunk_id,
				retrieval_id,
				rank,
				dc_id,
				doc_id,
				document_name,
				filename,
				page_start,
				page_end,
				chunk_idx,
				chunk_chars,
				chunk_content,
				score,
				matched_embedding_type,
				matched_text,
				caris_version
			)
			VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
			"""
		).format(sql.Identifier(tables.chat_rag_retrieval_chunks)),
		(
			chunk.retrieval_chunk_id,
			chunk.retrieval_id,
			chunk.rank,
			dc_id,
			doc_id,
			replace_nul_chars(chunk.document_name),
			replace_nul_chars(chunk.filename),
			chunk.page_start,
			chunk.page_end,
			chunk.chunk_idx,
			chunk.chunk_chars,
			replace_nul_chars(chunk.chunk_content),
			chunk.score,
			_db_optional_text(chunk.matched_embedding_type),
			_db_optional_text(chunk.matched_text),
			CARIS_VERSION,
		),
	)


def _insert_citation(
	conn: Connection,
	tables: ObservabilityTableNames,
	citation: ObservedCitation,
	existing_chunks: Mapping[str, str],
	existing_docs: set[str],
) -> None:
	clean_dc_id = citation.dc_id if citation.dc_id in existing_chunks else None
	clean_doc_id = existing_chunks.get(citation.dc_id or "")
	if clean_doc_id is None and citation.doc_id in existing_docs:
		clean_doc_id = citation.doc_id
	conn.execute(
		sql.SQL(
			"""
			INSERT INTO {} (
				turn_citation_id,
				turn_id,
				citation_idx,
				dc_id,
				doc_id,
				retrieval_id,
				score,
				document_name,
				filename,
				page_start,
				page_end,
				caris_version
			)
			VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
			"""
		).format(sql.Identifier(tables.chat_turn_citations)),
		(
			citation.turn_citation_id,
			citation.turn_id,
			citation.citation_idx,
			clean_dc_id,
			clean_doc_id,
			citation.retrieval_id,
			citation.score,
			replace_nul_chars(citation.document_name),
			replace_nul_chars(citation.filename),
			citation.page_start,
			citation.page_end,
			CARIS_VERSION,
		),
	)


def _insert_claim(
	conn: Connection,
	tables: ObservabilityTableNames,
	claim: ObservedClaim,
) -> None:
	conn.execute(
		sql.SQL(
			"""
			INSERT INTO {} (
				claim_id,
				turn_id,
				claim_idx,
				claim_hash,
				claim_logging_mode,
				claim_text,
				details,
				caris_version
			)
			VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
			"""
		).format(sql.Identifier(tables.chat_response_claims)),
		(
			claim.claim_id,
			claim.turn_id,
			claim.claim_idx,
			claim.claim.text_hash,
			claim.claim.logging_mode,
			_db_optional_text(claim.claim.text),
			Jsonb(_json_safe(claim.details)),
			CARIS_VERSION,
		),
	)


def _insert_claim_citations(
	conn: Connection,
	tables: ObservabilityTableNames,
	observation: ChatTurnObservation,
) -> None:
	citation_ids_by_chunk: dict[str, list[str]] = {}
	for citation in observation.citations:
		if citation.dc_id is not None:
			citation_ids_by_chunk.setdefault(citation.dc_id, []).append(
				citation.turn_citation_id
			)
	for claim in observation.claims:
		linked_citation_ids: set[str] = set()
		linked_chunk_ids: list[str] = []
		unlinked_chunk_ids: list[str] = []
		for chunk_id in claim.citation_chunk_ids:
			turn_citation_ids = citation_ids_by_chunk.get(chunk_id, [])
			target_chunk_ids = linked_chunk_ids if turn_citation_ids else unlinked_chunk_ids
			if chunk_id not in target_chunk_ids:
				target_chunk_ids.append(chunk_id)
			for turn_citation_id in turn_citation_ids:
				if turn_citation_id in linked_citation_ids:
					continue
				linked_citation_ids.add(turn_citation_id)
				conn.execute(
					sql.SQL(
						"""
						INSERT INTO {} (claim_id, turn_citation_id)
						VALUES (%s, %s)
						ON CONFLICT DO NOTHING
						"""
					).format(
						sql.Identifier(tables.chat_response_claim_citations)
					),
					(claim.claim_id, turn_citation_id),
				)
		conn.execute(
			sql.SQL(
				"""
				UPDATE {}
				SET details = details || %s
				WHERE claim_id = %s
				"""
			).format(sql.Identifier(tables.chat_response_claims)),
			(
				Jsonb(
					_json_safe(
						{
							"linked_citation_chunk_ids": linked_chunk_ids,
							"unlinked_citation_chunk_ids": unlinked_chunk_ids,
						}
					)
				),
				claim.claim_id,
			),
		)


def _insert_note(
	conn: Connection,
	tables: ObservabilityTableNames,
	note: ObservedNote,
) -> None:
	conn.execute(
		sql.SQL(
			"""
			INSERT INTO {} (
				note_id,
				turn_id,
				note_type,
				note_idx,
				content_hash,
				content_logging_mode,
				content_text,
				caris_version
			)
			VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
			"""
		).format(sql.Identifier(tables.chat_turn_notes)),
		(
			note.note_id,
			note.turn_id,
			note.note_type,
			note.note_idx,
			note.content.text_hash,
			note.content.logging_mode,
			_db_optional_text(note.content.text),
			CARIS_VERSION,
		),
	)


def _insert_evaluation(
	conn: Connection,
	tables: ObservabilityTableNames,
	evaluation: ObservedEvaluation,
) -> None:
	reason = evaluation.source_agreement_reason
	conn.execute(
		sql.SQL(
			"""
			INSERT INTO {} (
				turn_id,
				source_agreement_score,
				source_agreement_reason_hash,
				source_agreement_reason_logging_mode,
				source_agreement_reason_text,
				confidence_score,
				uncertainty_reasons,
				details,
				caris_version
			)
			VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
			"""
		).format(sql.Identifier(tables.chat_turn_evaluations)),
		(
			evaluation.turn_id,
			evaluation.source_agreement_score,
			reason.text_hash if reason is not None else None,
			reason.logging_mode if reason is not None else None,
			_db_optional_text(reason.text if reason is not None else None),
			evaluation.confidence_score,
			Jsonb(_json_safe(evaluation.uncertainty_reasons)),
			Jsonb(_json_safe(evaluation.details)),
			CARIS_VERSION,
		),
	)


def _insert_theme(
	conn: Connection,
	tables: ObservabilityTableNames,
	theme: ObservedTheme,
) -> None:
	conn.execute(
		sql.SQL(
			"""
			INSERT INTO {} (
				theme_id,
				turn_id,
				theme_idx,
				theme_key,
				subtheme_key,
				confidence,
				is_primary,
				caris_version
			)
			VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
			"""
		).format(sql.Identifier(tables.chat_turn_themes)),
		(
			theme.theme_id,
			theme.turn_id,
			theme.theme_idx,
			theme.theme_key,
			theme.subtheme_key,
			theme.confidence,
			theme.is_primary,
			CARIS_VERSION,
		),
	)


def _insert_escalation(
	conn: Connection,
	tables: ObservabilityTableNames,
	escalation: ObservedEscalation,
) -> None:
	conn.execute(
		sql.SQL(
			"""
			INSERT INTO {} (
				escalation_id,
				turn_id,
				escalation_type,
				priority,
				reason_hash,
				reason_logging_mode,
				reason_text,
				caris_version
			)
			VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
			"""
		).format(sql.Identifier(tables.chat_turn_escalations)),
		(
			escalation.escalation_id,
			escalation.turn_id,
			escalation.escalation_type,
			escalation.priority,
			escalation.reason.text_hash,
			escalation.reason.logging_mode,
			_db_optional_text(escalation.reason.text),
			CARIS_VERSION,
		),
	)


def _existing_user_id(
	conn: Connection,
	tables: ObservabilityTableNames,
	user_id: str | None,
) -> str | None:
	if not _is_hex_id(user_id):
		return None
	row = conn.execute(
		sql.SQL("SELECT user_id FROM {} WHERE user_id = %s").format(
			sql.Identifier(tables.users)
		),
		(user_id,),
	).fetchone()
	return row[0] if row is not None else None


def _existing_chunk_refs(
	conn: Connection,
	rag_tables: RagTableNames,
	observation: ChatTurnObservation,
) -> dict[str, str]:
	dc_ids = sorted(
		{
			dc_id
			for dc_id in _observation_dc_ids(observation)
			if _is_hex_id(dc_id)
		}
	)
	if not dc_ids:
		return {}
	rows = conn.execute(
		sql.SQL(
			"""
			SELECT dc_id, source_doc_id
			FROM {}
			WHERE dc_id = ANY(%s)
			"""
		).format(sql.Identifier(rag_tables.document_chunks)),
		(dc_ids,),
	).fetchall()
	return {row[0]: row[1] for row in rows}


def _existing_doc_ids(
	conn: Connection,
	rag_tables: RagTableNames,
	observation: ChatTurnObservation,
) -> set[str]:
	doc_ids = sorted(
		{
			doc_id
			for doc_id in _observation_doc_ids(observation)
			if _is_hex_id(doc_id)
		}
	)
	if not doc_ids:
		return set()
	rows = conn.execute(
		sql.SQL("SELECT doc_id FROM {} WHERE doc_id = ANY(%s)").format(
			sql.Identifier(rag_tables.documents)
		),
		(doc_ids,),
	).fetchall()
	return {row[0] for row in rows}


def _observation_dc_ids(observation: ChatTurnObservation) -> list[str | None]:
	dc_ids: list[str | None] = [citation.dc_id for citation in observation.citations]
	for tool_call in observation.tool_calls:
		if tool_call.retrieval is not None:
			dc_ids.extend(chunk.dc_id for chunk in tool_call.retrieval.chunks)
	return dc_ids


def _observation_doc_ids(observation: ChatTurnObservation) -> list[str | None]:
	doc_ids: list[str | None] = [citation.doc_id for citation in observation.citations]
	for tool_call in observation.tool_calls:
		if tool_call.retrieval is not None:
			doc_ids.extend(chunk.doc_id for chunk in tool_call.retrieval.chunks)
	return doc_ids


def _text_storage(text: str, *, direct_user_input: bool = False) -> TextStorage:
	value = replace_nul_chars(text if isinstance(text, str) else str(text))
	plaintext = True
	if direct_user_input:
		plaintext = should_log_plaintext_user_inputs()
	return TextStorage(
		text_hash=hash_text(value),
		chars=len(value),
		logging_mode="plaintext" if plaintext else "sha3_256",
		text=value if plaintext else None,
	)


def _sensitive_text_details(text: str) -> dict[str, Any]:
	value = replace_nul_chars(text if isinstance(text, str) else str(text))
	return {
		"mode": "sha3_256",
		"sha3_256": hash_text(value),
		"chars": len(value),
	}


def _parse_model_payload(
	model_content: str | list[dict[str, str]] | None,
) -> dict[str, Any] | None:
	if isinstance(model_content, str):
		return _json_object(model_content)
	if not isinstance(model_content, list):
		return None
	for item in model_content:
		if not isinstance(item, Mapping) or item.get("type") != "input_text":
			continue
		payload = _json_object(item.get("text"))
		if payload is not None:
			return payload
	return None


def _json_object(value: Any) -> dict[str, Any] | None:
	if not isinstance(value, str) or not value.strip():
		return None
	try:
		parsed = json.loads(value)
	except json.JSONDecodeError:
		return None
	return dict(parsed) if isinstance(parsed, Mapping) else None


def _tool_request_details(request_data: Mapping[str, Any]) -> dict[str, Any]:
	tool_type = request_data.get("type")
	if tool_type == "rag_query":
		query = request_data.get("query")
		return {
			"type": "rag_query",
			"query": _text_storage(query if isinstance(query, str) else "").as_details(),
			"range_start": request_data.get("range_start"),
			"range_end": request_data.get("range_end"),
			"document_name": request_data.get("document_name"),
			"document_filename": request_data.get("document_filename"),
		}
	if tool_type == "rag_text_search":
		pattern = request_data.get("pattern")
		return {
			"type": "rag_text_search",
			"pattern": _text_storage(
				pattern if isinstance(pattern, str) else ""
			).as_details(),
			"search_mode": request_data.get("search_mode"),
			"case_sensitive": request_data.get("case_sensitive"),
			"range_start": request_data.get("range_start"),
			"range_end": request_data.get("range_end"),
			"document_name": request_data.get("document_name"),
			"document_filename": request_data.get("document_filename"),
		}
	if tool_type == "recall_past_chat":
		chat_id = request_data.get("chat_id")
		return {
			"type": "recall_past_chat",
			"chat_id_hash": hash_text(chat_id) if isinstance(chat_id, str) else None,
		}
	return _json_safe(
		{
			key: value
			for key, value in request_data.items()
			if key not in {"query", "pattern"}
		}
	)


def _tool_result_details(
	tool_type: str,
	payload: Mapping[str, Any] | None,
) -> dict[str, Any]:
	if payload is None:
		return {}
	if tool_type in {"rag_query", "rag_text_search"}:
		details = {
			"type": payload.get("type"),
			"returned_count": payload.get("returned_count"),
			"range_exhausted": payload.get("range_exhausted"),
			"document_filter": payload.get("document_filter"),
			"result_count": len(payload.get("results", []))
			if isinstance(payload.get("results"), list)
			else 0,
		}
		if tool_type == "rag_text_search":
			details.update(
				{
					"matched_chunk_count": payload.get("matched_chunk_count"),
					"search_mode": payload.get("search_mode"),
					"case_sensitive": payload.get("case_sensitive"),
				}
			)
		return details
	if tool_type == "recall_past_chat":
		return _recall_tool_result_details(payload)
	return _json_safe(payload)


def _recall_tool_result_details(payload: Mapping[str, Any]) -> dict[str, Any]:
	transcript = payload.get("transcript")
	transcript_items = transcript if isinstance(transcript, list) else []
	chat_id = payload.get("chat_id")
	chat_id_hash = payload.get("chat_id_hash")
	title = payload.get("title")
	summary = payload.get("summary")
	return {
		"type": payload.get("type"),
		"chat_id_hash": chat_id_hash
		if isinstance(chat_id_hash, str)
		else hash_text(chat_id)
		if isinstance(chat_id, str)
		else None,
		"title_chars": payload.get("title_chars")
		if isinstance(payload.get("title_chars"), int)
		else len(title)
		if isinstance(title, str)
		else None,
		"summary_chars": payload.get("summary_chars")
		if isinstance(payload.get("summary_chars"), int)
		else len(summary)
		if isinstance(summary, str)
		else None,
		"message_count": payload.get("message_count")
		if isinstance(payload.get("message_count"), int)
		else len(transcript_items),
		"transcript_chars": payload.get("transcript_chars")
		if isinstance(payload.get("transcript_chars"), int)
		else _transcript_char_count(transcript_items),
		"transcript_omitted": True,
	}


def _transcript_char_count(transcript: Sequence[Any]) -> int:
	total = 0
	for item in transcript:
		if not isinstance(item, Mapping):
			continue
		content = item.get("content")
		if isinstance(content, str):
			total += len(content)
	return total


def _retrieval_chunk_from_payload(
	retrieval_id: str,
	item: Any,
	resolve_chunk_ref: Callable[[str], str] = lambda value: value,
) -> ObservedRetrievalChunk | None:
	if not isinstance(item, Mapping):
		return None
	document = item.get("document")
	if not isinstance(document, Mapping):
		document = {}
	chunk_id = _optional_str(item.get("chunk_id"))
	if chunk_id is not None:
		chunk_id = resolve_chunk_ref(chunk_id)
	content = item.get("content")
	document_name = _optional_str(document.get("name")) or "Unknown source"
	filename = _optional_str(document.get("filename")) or "unknown"
	if not isinstance(content, str):
		content = ""
	page_start = max(1, _int_value(item.get("page_start"), 1))
	page_end = max(page_start, _int_value(item.get("page_end"), page_start))
	chunk_idx = max(0, _int_value(item.get("chunk_idx"), 0))
	rank = max(0, _int_value(item.get("rank"), 0))
	return ObservedRetrievalChunk(
		retrieval_chunk_id=new_rag_id(),
		retrieval_id=retrieval_id,
		rank=rank,
		dc_id=chunk_id,
		doc_id=_optional_str(document.get("doc_id")),
		document_name=document_name,
		filename=filename,
		page_start=page_start,
		page_end=page_end,
		chunk_idx=chunk_idx,
		chunk_chars=len(content),
		chunk_content=content,
		score=_optional_float(item.get("score")),
		matched_embedding_type=_optional_str(item.get("matched_embedding_type")),
		matched_text=_optional_text(item.get("matched_text")),
	)


def _chunk_source_from_neighbor_payload(
	payload: Mapping[str, Any],
	resolve_chunk_ref: Callable[[str], str] = lambda value: value,
) -> ObservedChunkSource | None:
	neighbor = payload.get("neighbor")
	if not isinstance(neighbor, Mapping):
		return None
	chunk_id = _optional_str(neighbor.get("chunk_id"))
	if chunk_id is None:
		return None
	chunk_id = resolve_chunk_ref(chunk_id)
	document = neighbor.get("document")
	if not isinstance(document, Mapping):
		document = {}
	return ObservedChunkSource(
		dc_id=chunk_id,
		doc_id=_optional_str(document.get("doc_id")),
		document_name=_optional_str(document.get("name")) or "Unknown source",
		filename=_optional_str(document.get("filename")) or "unknown",
		page_start=max(1, _int_value(neighbor.get("page_start"), 1)),
		page_end=max(
			_int_value(neighbor.get("page_start"), 1),
			_int_value(neighbor.get("page_end"), 1),
		),
	)


def _chunk_source_from_page_payload(
	payload: Mapping[str, Any],
	resolve_chunk_ref: Callable[[str], str] = lambda value: value,
) -> ObservedChunkSource | None:
	page = payload.get("page")
	if not isinstance(page, Mapping):
		return None
	chunk_id = _optional_str(payload.get("chunk_id")) or _optional_str(
		page.get("chunk_id")
	)
	if chunk_id is None:
		return None
	chunk_id = resolve_chunk_ref(chunk_id)
	page_start = max(1, _int_value(page.get("page_start"), 1))
	return ObservedChunkSource(
		dc_id=chunk_id,
		doc_id=_optional_str(page.get("document_id")),
		document_name=_optional_str(page.get("document_name")) or "Unknown source",
		filename=_optional_str(page.get("filename")) or "unknown",
		page_start=page_start,
		page_end=max(page_start, _int_value(page.get("page_end"), page_start)),
	)


def _citation_ids(response_text: str) -> list[str]:
	return [match.group(1) for match in _CITATION_RE.finditer(response_text)]


def _word_count(text: str) -> int:
	return len(_WORD_RE.findall(text))


def _evidence_density(citation_count: int, word_count: int) -> float | None:
	return citation_count * 100 / word_count if word_count > 0 else None


def _turn_details(
	response_tool_request: Mapping[str, Any],
	response_text: str,
	llm_usage_records: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
	details = {
		"image_count": len(_IMAGE_RE.findall(response_text)),
		"chat_summary_chars": len(response_tool_request.get("chat_summary"))
		if isinstance(response_tool_request.get("chat_summary"), str)
		else None,
		**_theme_details(response_tool_request.get("themes")),
		"key_claim_count": _list_count(response_tool_request.get("key_claims")),
		"assumption_count": _list_count(response_tool_request.get("assumptions")),
		"open_question_count": _list_count(response_tool_request.get("open_questions")),
		"escalation_count": _list_count(response_tool_request.get("escalations")),
		"global_memory_update_count": _mapping_count(
			response_tool_request.get("global_memory_updates")
		),
		"personal_memory_update_count": _mapping_count(
			response_tool_request.get("personal_memory_updates")
		),
		**_llm_usage_details(llm_usage_records),
	}
	new_chat_recommendation = _new_chat_recommendation_details(
		response_tool_request.get("new_chat_recommendation")
	)
	if new_chat_recommendation is not None:
		details["new_chat_recommendation"] = new_chat_recommendation
	return details


def _theme_details(value: Any) -> dict[str, Any]:
	if not isinstance(value, list):
		return {"theme_count": 0}
	themes: list[tuple[str, str | None, int]] = []
	seen: set[tuple[str, str | None]] = set()
	for item in value[:MAX_THEMES_PER_TURN]:
		normalized = normalize_theme_assignment(item)
		if normalized is None:
			continue
		theme_key, subtheme_key, confidence = normalized
		key = (theme_key, subtheme_key)
		if key in seen:
			continue
		seen.add(key)
		themes.append(normalized)
	details: dict[str, Any] = {"theme_count": len(themes)}
	if themes:
		primary_theme, primary_subtheme, primary_confidence = themes[0]
		details["primary_theme"] = {
			"theme_key": primary_theme,
			"theme_label": theme_label(primary_theme),
			"subtheme_key": primary_subtheme,
			"subtheme_label": subtheme_label(primary_theme, primary_subtheme),
			"confidence": primary_confidence,
		}
	return details


def _new_chat_recommendation_details(value: Any) -> dict[str, Any] | None:
	if not isinstance(value, Mapping):
		return None
	recommended = value.get("recommended")
	confidence = _score_or_none(value.get("confidence"))
	reason = value.get("user_facing_reason")
	if not isinstance(recommended, bool) or confidence is None:
		return None
	details: dict[str, Any] = {
		"recommended": recommended,
		"confidence": confidence,
	}
	if isinstance(reason, str) and reason.strip():
		reason_text = reason.strip()
		reason_storage = _text_storage(reason_text).as_details()
		details["user_facing_reason"] = reason_text
		details["user_facing_reason_storage"] = {
			key: value
			for key, value in reason_storage.items()
			if key != "text"
		}
	return details


def _llm_usage_details(
	llm_usage_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
	calls = [_json_safe(dict(record)) for record in llm_usage_records]
	if not calls:
		return {}
	total: dict[str, Any] = {
		"call_count": len(calls),
		"input_tokens": _sum_optional_numbers(calls, "input_tokens"),
		"cached_input_tokens": _sum_optional_numbers(calls, "cached_input_tokens"),
		"cache_write_input_tokens": _sum_optional_numbers(
			calls,
			"cache_write_input_tokens",
		),
		"output_tokens": _sum_optional_numbers(calls, "output_tokens"),
		"total_tokens": _sum_optional_numbers(calls, "total_tokens"),
		"estimated_cost_usd": _sum_optional_numbers(calls, "estimated_cost_usd"),
	}
	return {
		"llm_usage": {
			"calls": calls,
			"total": total,
		}
	}


def _sum_optional_numbers(
	rows: Sequence[Mapping[str, Any]],
	key: str,
) -> int | float | None:
	values: list[int | float] = []
	for row in rows:
		value = row.get(key)
		if isinstance(value, bool):
			continue
		if isinstance(value, int | float):
			values.append(value)
	if not values:
		return None
	total = sum(values)
	if all(isinstance(value, int) for value in values):
		return int(total)
	return round(float(total), 8)


def _uncertainty_reasons(confidence: Mapping[str, Any]) -> list[dict[str, Any]]:
	raw_reasons = confidence.get("uncertainty_reasons")
	if not isinstance(raw_reasons, list):
		return []
	reasons: list[dict[str, Any]] = []
	for item in raw_reasons:
		if not isinstance(item, Mapping):
			continue
		entry: dict[str, Any] = {
			"reason": _optional_str(item.get("reason")),
			"weight": _optional_float(item.get("weight")),
		}
		explanation = item.get("explanation")
		entry["explanation"] = (
			_text_storage(explanation).as_details()
			if isinstance(explanation, str) and explanation.strip()
			else None
		)
		reasons.append(entry)
	return reasons


def _score_or_none(value: Any) -> int | None:
	score = _optional_int(value)
	if score is None:
		return None
	return max(0, min(100, score))


def _score_stddev(scores: Sequence[float]) -> float | None:
	if not scores:
		return None
	return statistics.pstdev(scores) if len(scores) > 1 else 0.0


def _optional_str(value: Any) -> str | None:
	if isinstance(value, str):
		clean = replace_nul_chars(value).strip()
		return clean or None
	return None


def _optional_text(value: Any) -> str | None:
	if isinstance(value, str):
		clean = replace_nul_chars(value)
		return clean if clean.strip() else None
	return None


def _optional_int(value: Any) -> int | None:
	if isinstance(value, bool):
		return None
	if isinstance(value, int):
		return value
	if isinstance(value, str) and value.strip():
		try:
			return int(value)
		except ValueError:
			return None
	return None


def _int_value(value: Any, default: int) -> int:
	parsed = _optional_int(value)
	return default if parsed is None else parsed


def _optional_float(value: Any) -> float | None:
	if isinstance(value, bool):
		return None
	if isinstance(value, int | float):
		return float(value)
	if isinstance(value, str) and value.strip():
		try:
			return float(value)
		except ValueError:
			return None
	return None


def _list_count(value: Any) -> int | None:
	return len(value) if isinstance(value, list) else None


def _mapping_count(value: Any) -> int | None:
	return len(value) if isinstance(value, Mapping) else None


def _is_hex_id(value: Any) -> TypeGuard[str]:
	return isinstance(value, str) and _HEX_ID_RE.fullmatch(value) is not None


def _json_safe(value: Any) -> Any:
	return sanitize_nul_chars(json.loads(json.dumps(value, default=str)))


def _db_optional_text(value: str | None) -> str | None:
	return replace_nul_chars(value) if isinstance(value, str) else None
