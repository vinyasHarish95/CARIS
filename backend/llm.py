"""Single entry point for all CARIS generative LLM calls.

Every generative completion call to the OpenAI API must go through
`generate_structured_llm_response` so that policies in `policies/llm.md` -
the model-tier + reasoning-effort split, verbosity, structured-output
schema, no server-side storage - apply uniformly. Embeddings, audio
transcription, and speech synthesis are not generative completion calls;
they have their own canonical entry points (`backend.rag.embeddings`,
`backend.transcription`, `backend.realtime_transcription`, `backend.tts`)
carved out explicitly in `policies/llm.md`.

Tiers
=====

`"rag_ingestion"`: offline multimodal page ingestion. Uses GPT-5.6 Sol with
reasoning effort `low` to reconcile rendered page layout with the PDF text
layer and produce grounded retrieval material.

`"user_facing"`: SimpleChat and any future user-facing or agentic flow.
Uses GPT-5.6 Sol with reasoning effort `low` for patient-facing,
multi-step tool use.

`"voice_control"` and `"voice_response"`: phone-call control/adaptation passes.
Both use GPT-5.6 Sol with no reasoning because they are strict-schema, bounded
transformations around a canonical SimpleChat turn.

Callers supply the parts that vary: tier, instructions, input messages or
text, the JSON schema, the schema name, and the per-call
`max_output_tokens`. Everything else is enforced here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import logging
import re
from typing import Any, Literal

from backend.openai_client import get_openai_client
from config import (
	OPENAI_SERVICE_TIER_DEFAULT,
	RAG_INGESTION_LLM_MODEL,
	RAG_INGESTION_SERVICE_TIER,
	USER_FACING_LLM_MODEL,
	VOICE_CONTROL_LLM_MODEL,
	VOICE_RESPONSE_LLM_MODEL,
)
from values import (
	OPENAI_SERVICE_TIER_COST_MULTIPLIERS,
	OPENAI_TEXT_MODEL_PRICING_USD_PER_1M_TOKENS,
)


# Policy defaults. Treat these as load-bearing - changes go through
# `policies/llm.md` first.
VERBOSITY: str = "medium"
TEMPERATURE: float = 0.0
STORE_OUTPUTS_SERVER_SIDE: bool = False
# GPT-5.6 uses this stable routing key for reliable prefix-cache matching. Keep
# it free of user data and version the namespace if the key semantics change.
PROMPT_CACHE_KEY_NAMESPACE: str = "caris-v1"

# Recommended `max_output_tokens` per call site. Callers must pass an
# explicit value; these are documented here as the single source of truth.
# Reasoning tokens count against this ceiling and can exhaust it before any
# visible JSON is produced. OpenAI recommends at least 25K of initial headroom
# for reasoning-model workloads; 32K is a finite ceiling, not a generation
# target or reservation, and does not increase cost when the model stops sooner.
SIMPLE_CHAT_MAX_OUTPUT_TOKENS: int = 32_768
PAGE_INGESTION_MAX_OUTPUT_TOKENS: int = 32_768
VOICE_GATE_MAX_OUTPUT_TOKENS: int = 512
VOICE_RESPONSE_MAX_OUTPUT_TOKENS: int = 2048
RAG_INGESTION_REASONING_EFFORT: str = "low"
USER_FACING_REASONING_EFFORT: str = "low"


LLMTier = Literal["rag_ingestion", "user_facing", "voice_control", "voice_response"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _LLMTierConfig:
	model: str
	reasoning_effort: str
	include_encrypted_reasoning: bool
	reasoning_context: str | None = None
	service_tier_default: str = OPENAI_SERVICE_TIER_DEFAULT


# With `store=False`, GPT-5.6 returns encrypted reasoning content by default.
# Request it explicitly for the only tier that replays reasoning so the
# continuation contract remains unambiguous across provider/SDK changes.
_TIER_CONFIGS: dict[LLMTier, _LLMTierConfig] = {
	"rag_ingestion": _LLMTierConfig(
		model=RAG_INGESTION_LLM_MODEL,
		reasoning_effort=RAG_INGESTION_REASONING_EFFORT,
		include_encrypted_reasoning=False,
		service_tier_default=RAG_INGESTION_SERVICE_TIER,
	),
	"user_facing": _LLMTierConfig(
		model=USER_FACING_LLM_MODEL,
		reasoning_effort=USER_FACING_REASONING_EFFORT,
		include_encrypted_reasoning=True,
		# A SimpleChat product turn is a multi-call tool loop that replays this
		# turn's reasoning items. `all_turns` lets later loop iterations reuse
		# that plan instead of deriving it again; live GPT-5.6 testing on
		# 2026-07-17 reduced reused-step reasoning to approximately zero tokens.
		# SimpleChat prunes reasoning items before each new user turn, so this
		# reuse remains bounded to one product turn by construction.
		reasoning_context="all_turns",
	),
	"voice_control": _LLMTierConfig(
		model=VOICE_CONTROL_LLM_MODEL,
		reasoning_effort="none",
		include_encrypted_reasoning=False,
	),
	"voice_response": _LLMTierConfig(
		model=VOICE_RESPONSE_LLM_MODEL,
		reasoning_effort="none",
		include_encrypted_reasoning=False,
	),
}


@dataclass(frozen=True)
class LLMUsage:
	"""Token usage and local cost estimate for one generative LLM call."""

	model: str
	tier: str | None = None
	schema_name: str | None = None
	response_id: str | None = None
	response_status: str | None = None
	incomplete_details: dict[str, Any] | None = None
	reasoning_effort: str | None = None
	reasoning_effort_actual: str | None = None
	reasoning_context_actual: str | None = None
	max_output_tokens_requested: int | None = None
	max_output_tokens_actual: int | None = None
	temperature_requested: float | None = None
	temperature_actual: float | None = None
	top_p_requested: float | None = None
	top_p_actual: float | None = None
	text_verbosity_requested: str | None = None
	text_verbosity_actual: str | None = None
	text_format_type_requested: str | None = None
	text_format_type_actual: str | None = None
	truncation_actual: str | None = None
	store_requested: bool | None = None
	store_actual: bool | None = None
	prompt_cache_key_requested: str | None = None
	prompt_cache_key_actual: str | None = None
	input_tokens: int | None = None
	cached_input_tokens: int | None = None
	cache_write_input_tokens: int | None = None
	output_tokens: int | None = None
	total_tokens: int | None = None
	estimated_cost_usd: float | None = None
	service_tier_cost_multiplier: float | None = None
	service_tier_requested: str | None = None
	service_tier_actual: str | None = None
	input_token_details: dict[str, Any] = field(default_factory=dict)
	output_token_details: dict[str, Any] = field(default_factory=dict)

	def as_details(self) -> dict[str, Any]:
		return {
			"tier": self.tier,
			"model": self.model,
			"schema_name": self.schema_name,
			"response_id": self.response_id,
			"response_status": self.response_status,
			"incomplete_details": self.incomplete_details,
			"reasoning_effort": self.reasoning_effort,
			"reasoning_effort_actual": self.reasoning_effort_actual,
			"reasoning_context_actual": self.reasoning_context_actual,
			"max_output_tokens_requested": self.max_output_tokens_requested,
			"max_output_tokens_actual": self.max_output_tokens_actual,
			"temperature_requested": self.temperature_requested,
			"temperature_actual": self.temperature_actual,
			"top_p_requested": self.top_p_requested,
			"top_p_actual": self.top_p_actual,
			"text_verbosity_requested": self.text_verbosity_requested,
			"text_verbosity_actual": self.text_verbosity_actual,
			"text_format_type_requested": self.text_format_type_requested,
			"text_format_type_actual": self.text_format_type_actual,
			"truncation_actual": self.truncation_actual,
			"store_requested": self.store_requested,
			"store_actual": self.store_actual,
			"prompt_cache_key_requested": self.prompt_cache_key_requested,
			"prompt_cache_key_actual": self.prompt_cache_key_actual,
			"input_tokens": self.input_tokens,
			"cached_input_tokens": self.cached_input_tokens,
			"cache_write_input_tokens": self.cache_write_input_tokens,
			"output_tokens": self.output_tokens,
			"total_tokens": self.total_tokens,
			"estimated_cost_usd": self.estimated_cost_usd,
			"service_tier_cost_multiplier": self.service_tier_cost_multiplier,
			"service_tier_requested": self.service_tier_requested,
			"service_tier_actual": self.service_tier_actual,
			"input_token_details": self.input_token_details,
			"output_token_details": self.output_token_details,
			"pricing_source": "values.py",
		}


@dataclass(frozen=True)
class LLMStructuredResponse:
	"""Result of a structured-output Responses API call.

	`output_text` is the phase-aware assistant text CARIS should parse as the
	JSON response. `output_items` is the full ordered list of items the API
	returned (reasoning + message + any others), each as a JSON-safe dict
	produced by the SDK's `model_dump`. Callers that maintain conversation
	state should convert these items with `items_for_next_input`; see the
	Stateless Reasoning Replay section of `policies/llm.md`.
	"""

	output_text: str
	output_items: list[dict[str, Any]] = field(default_factory=list)
	usage: LLMUsage | None = None


class LLMResponseError(Exception):
	"""Raised when the LLM response is unusable (missing output, etc.)."""


class LLMOutputParseError(Exception):
	"""Raised when assistant text cannot be coerced into a single JSON object."""


_FENCE_OPEN_RE = re.compile(r"```[A-Za-z0-9_-]*[ \t]*\n?")


def strip_json_fences(text: str) -> str:
	"""Remove every triple-backtick fence marker from `text`.

	Strict JSON-schema output should never include fences, but small models
	occasionally wrap their JSON in ```json ... ``` (sometimes more than once,
	e.g. ```json {...} ``` ```json {...} ```). Callers should first try parsing
	raw JSON and use this only as fallback; valid JSON string values may contain
	Markdown code fences that must be preserved.
	"""
	without_open = _FENCE_OPEN_RE.sub("", text)
	return without_open.replace("```", "").strip()


def decode_concatenated_json_objects(text: str) -> list[Any] | None:
	"""Decode every top-level JSON object found in `text`, in order.

	Returns the list of decoded objects, an empty list if `text` is whitespace
	only, or `None` if any non-whitespace section between objects is not valid
	JSON. Whitespace between objects is tolerated.
	"""
	decoder = json.JSONDecoder()
	idx = 0
	objects: list[Any] = []
	length = len(text)
	while idx < length:
		while idx < length and text[idx].isspace():
			idx += 1
		if idx >= length:
			break
		try:
			obj, end_idx = decoder.raw_decode(text, idx)
		except json.JSONDecodeError:
			return None
		objects.append(obj)
		idx = end_idx
	return objects


def parse_strict_json_output(
	raw_text: str,
	*,
	context: str = "LLM response",
) -> dict[str, Any]:
	"""Parse strict-JSON-schema model output into a single dict.

	Robust to two empirically-observed quirks of GPT-5.x structured outputs:

	1. Triple-backtick fences that some models add despite strict mode.
	2. Duplicate JSON objects in `output_text` when the model emits both a
	   `phase: "commentary"` and a `phase: "final_answer"` message and the SDK
	   concatenates them (see `_select_output_text` for the preferred fix at
	   the source). When every emitted object is identical we keep the first
	   and continue; when they differ we still fail so the caller can decide
	   how to react.

	The `context` string is used only in error messages.
	"""
	if not isinstance(raw_text, str):
		raise LLMOutputParseError(f"{context} must be a string")
	text = raw_text.strip()
	if not text:
		raise LLMOutputParseError(f"{context} is empty")
	objects = decode_concatenated_json_objects(text)
	if objects is None:
		stripped_text = strip_json_fences(text)
		if stripped_text != text:
			text = stripped_text
			if not text:
				raise LLMOutputParseError(f"{context} is empty after fence stripping")
			objects = decode_concatenated_json_objects(text)
	if objects is None:
		raise LLMOutputParseError(f"{context} is not valid JSON")
	if not objects:
		raise LLMOutputParseError(f"{context} contained no JSON object")
	first = objects[0]
	for extra in objects[1:]:
		if extra != first:
			raise LLMOutputParseError(
				f"{context} contains multiple distinct JSON objects"
			)
	if len(objects) > 1:
		logger.warning(
			"%s contained %s duplicate JSON objects; using the first",
			context,
			len(objects),
		)
	if not isinstance(first, dict):
		raise LLMOutputParseError(f"{context} JSON must be an object")
	return first


def generate_structured_llm_response(
	*,
	tier: LLMTier,
	instructions: str,
	input: str | Sequence[Mapping[str, Any]],
	schema: Mapping[str, Any],
	schema_name: str,
	max_output_tokens: int,
	safety_identifier: str | None = None,
	on_output_text_delta: Callable[[str], None] | None = None,
) -> LLMStructuredResponse:
	"""Run a structured-output Responses API call subject to LLM policy."""
	if tier not in _TIER_CONFIGS:
		raise ValueError(f"Unknown LLM tier: {tier!r}")
	if not isinstance(instructions, str) or not instructions.strip():
		raise ValueError("instructions must be a non-empty string")
	if not isinstance(schema_name, str) or not schema_name.strip():
		raise ValueError("schema_name must be a non-empty string")
	if not isinstance(schema, Mapping):
		raise ValueError("schema must be a mapping")
	if not isinstance(max_output_tokens, int) or max_output_tokens <= 0:
		raise ValueError("max_output_tokens must be a positive integer")
	if safety_identifier is not None:
		if not isinstance(safety_identifier, str) or not safety_identifier.strip():
			raise ValueError(
				"safety_identifier must be a non-empty string when provided"
			)
		if len(safety_identifier.strip()) > 64:
			raise ValueError("safety_identifier must be at most 64 characters")

	tier_config = _TIER_CONFIGS[tier]
	client = get_openai_client()
	service_tier = tier_config.service_tier_default
	prompt_cache_key = _prompt_cache_key(tier, schema_name)
	logger.debug(
		"LLM structured call: tier=%s model=%s effort=%s service_tier=%s schema=%s max_output_tokens=%s",
		tier,
		tier_config.model,
		tier_config.reasoning_effort,
		service_tier,
		schema_name,
		max_output_tokens,
	)
	create_kwargs: dict[str, Any] = {
		"model": tier_config.model,
		"instructions": instructions,
		"input": list(input) if not isinstance(input, str) else input,
		"reasoning": {"effort": tier_config.reasoning_effort},
		"text": {
			"format": {
				"type": "json_schema",
				"name": schema_name,
				"strict": True,
				"schema": dict(schema),
			},
			"verbosity": VERBOSITY,
		},
		"max_output_tokens": max_output_tokens,
		"service_tier": service_tier,
		"store": STORE_OUTPUTS_SERVER_SIDE,
		"prompt_cache_key": prompt_cache_key,
	}
	if tier_config.reasoning_context is not None:
		create_kwargs["reasoning"]["context"] = tier_config.reasoning_context
	if _supports_temperature(tier_config):
		create_kwargs["temperature"] = TEMPERATURE
	if tier_config.include_encrypted_reasoning:
		create_kwargs["include"] = ["reasoning.encrypted_content"]
	if safety_identifier is not None:
		create_kwargs["safety_identifier"] = safety_identifier.strip()
	try:
		if on_output_text_delta is None:
			response = client.responses.create(**create_kwargs)
		else:
			response = _stream_responses_create(
				client,
				create_kwargs,
				on_output_text_delta,
			)
	except Exception as exc:
		full_body = _api_error_body(exc)
		body_details = _sensitive_text_details(full_body)
		logger.error(
			"OpenAI Responses API call failed: tier=%s model=%s service_tier=%s schema=%s error=%s body_chars=%s body_sha3_256=%s",
			tier,
			tier_config.model,
			service_tier,
			schema_name,
			type(exc).__name__,
			body_details["chars"],
			body_details["sha3_256"],
		)
		_log_api_error_to_rag_logs(
			tier=tier,
			model=tier_config.model,
			service_tier=service_tier,
			schema_name=schema_name,
			exc=exc,
			full_body=full_body,
		)
		raise
	output_text = _select_output_text(response)
	if not isinstance(output_text, str) or not output_text.strip():
		raise LLMResponseError("LLM response did not contain output text")
	output_items = _dump_output_items(response)
	usage = _extract_usage(
		response,
		tier_config.model,
		tier_config.reasoning_effort,
		tier=tier,
		schema_name=schema_name,
		service_tier_requested=service_tier,
		max_output_tokens_requested=max_output_tokens,
		temperature_requested=_optional_float(create_kwargs.get("temperature")),
		top_p_requested=_optional_float(create_kwargs.get("top_p")),
		text_verbosity_requested=VERBOSITY,
		text_format_type_requested="json_schema",
		store_requested=STORE_OUTPUTS_SERVER_SIDE,
		prompt_cache_key_requested=prompt_cache_key,
	)
	return LLMStructuredResponse(
		output_text=output_text,
		output_items=output_items,
		usage=usage,
	)


def hashed_safety_identifier(namespace: str, stable_id: str) -> str:
	"""Return a stable, privacy-preserving OpenAI safety identifier.

	Namespaces keep identifiers from distinct CARIS identity domains separate;
	the digest prevents the underlying account/chat/call identifier from leaving
	CARIS in this provider metadata field.
	"""
	if not isinstance(namespace, str) or not namespace.strip():
		raise ValueError("namespace must be a non-empty string")
	if not isinstance(stable_id, str) or not stable_id.strip():
		raise ValueError("stable_id must be a non-empty string")
	material = f"{namespace.strip()}:{stable_id.strip()}".encode("utf-8")
	return hashlib.sha3_256(material).hexdigest()


def _prompt_cache_key(tier: LLMTier, schema_name: str) -> str:
	"""Return a stable, bounded cache-routing key with no user-specific data."""
	material = f"{tier}:{schema_name.strip()}".encode("utf-8")
	family_digest = hashlib.sha3_256(material).hexdigest()[:16]
	return f"{PROMPT_CACHE_KEY_NAMESPACE}:{tier}:{family_digest}"


def _stream_responses_create(
	client: Any,
	create_kwargs: Mapping[str, Any],
	on_output_text_delta: Callable[[str], None],
) -> Any:
	"""Create a Responses API stream and return its final Response object."""
	item_phases: dict[str, str] = {}
	with client.responses.stream(**dict(create_kwargs)) as stream:
		for event in stream:
			_record_stream_item_phase(event, item_phases)
			if _event_value(event, "type") != "response.output_text.delta":
				continue
			if not _should_forward_stream_text_delta(event, item_phases):
				continue
			delta = _event_value(event, "delta")
			if isinstance(delta, str) and delta:
				on_output_text_delta(delta)
		return stream.get_final_response()


def _record_stream_item_phase(
	event: Any,
	item_phases: dict[str, str],
) -> None:
	if _event_value(event, "type") != "response.output_item.added":
		return
	item = _event_value(event, "item")
	item_id = _mapping_or_attr(item, "id") or _event_value(event, "item_id")
	phase = _mapping_or_attr(item, "phase")
	if isinstance(item_id, str) and isinstance(phase, str) and phase:
		item_phases[item_id] = phase


def _should_forward_stream_text_delta(
	event: Any,
	item_phases: Mapping[str, str],
) -> bool:
	item_id = _event_value(event, "item_id")
	if not isinstance(item_id, str):
		return True
	phase = item_phases.get(item_id)
	if phase is None:
		return True
	return phase == "final_answer"


def _event_value(event: Any, key: str) -> Any:
	return event.get(key) if isinstance(event, Mapping) else getattr(event, key, None)


def _mapping_or_attr(value: Any, key: str) -> Any:
	return value.get(key) if isinstance(value, Mapping) else getattr(value, key, None)


def _select_output_text(response: Any) -> str | None:
	"""Return the assistant text we should treat as the final answer.

	GPT-5.x models in the Responses API can emit two assistant messages per
	response: one with `phase: "commentary"` (intermediate update / tool-call
	preamble) and one with `phase: "final_answer"`. The SDK's `output_text`
	property concatenates both, producing the byte-identical duplicate JSON
	we've seen in production. When `phase` is available we therefore prefer
	the `final_answer` message's text. If no message carries that phase (older
	SDK, older model, or a response that simply didn't split phases), we fall
	back to the SDK's `output_text` so behavior is unchanged.
	"""
	final_text = _final_answer_text(response)
	if final_text is not None:
		return final_text
	return getattr(response, "output_text", None)


def _final_answer_text(response: Any) -> str | None:
	raw_items = getattr(response, "output", None) or ()
	parts: list[str] = []
	saw_final = False
	for item in raw_items:
		if getattr(item, "type", None) != "message":
			continue
		if getattr(item, "role", None) != "assistant":
			continue
		if getattr(item, "phase", None) != "final_answer":
			continue
		saw_final = True
		for content_part in getattr(item, "content", None) or ():
			if getattr(content_part, "type", None) not in {"output_text", "text"}:
				continue
			text = getattr(content_part, "text", None)
			if isinstance(text, str):
				parts.append(text)
	if not saw_final:
		return None
	joined = "".join(parts).strip()
	return joined or None


def _api_error_body(exc: Exception) -> str:
	body = getattr(exc, "body", None)
	if body is not None:
		return str(body)
	response_obj = getattr(exc, "response", None)
	if response_obj is not None:
		text = getattr(response_obj, "text", None)
		if isinstance(text, str):
			return text
	return str(exc)


def _sensitive_text_details(text: str) -> dict[str, Any]:
	"""Hash diagnostics that may contain user text, memory, or source excerpts."""
	value = text if isinstance(text, str) else str(text)
	return {
		"mode": "sha3_256",
		"sha3_256": hashlib.sha3_256(value.encode("utf-8")).hexdigest(),
		"chars": len(value),
	}


def _supports_temperature(tier_config: _LLMTierConfig) -> bool:
	"""Return whether the Responses request may include `temperature`.

	The Responses API accepts explicit sampling controls for these configured
	workloads only when reasoning is disabled. The contract is therefore keyed
	to effort rather than a model-family name.
	"""
	return tier_config.reasoning_effort == "none"


def _log_api_error_to_rag_logs(
	*,
	tier: str,
	model: str,
	service_tier: str,
	schema_name: str,
	exc: Exception,
	full_body: str,
) -> None:
	try:
		from backend.rag.logs import try_write_rag_log

		try_write_rag_log(
			"ERROR",
			"llm.api_call.failed",
			{
				"tier": tier,
				"model": model,
				"service_tier": service_tier,
				"schema_name": schema_name,
				"exception_type": type(exc).__name__,
				"exception_message": _sensitive_text_details(str(exc)),
				"provider_error_body": _sensitive_text_details(full_body),
			},
			source=__name__,
		)
	except Exception:
		logger.exception("Failed to write LLM API error to rag_logs")


def _dump_output_items(response: Any) -> list[dict[str, Any]]:
	raw_items = getattr(response, "output", None) or ()
	dumped: list[dict[str, Any]] = []
	for item in raw_items:
		dump = getattr(item, "model_dump", None)
		if callable(dump):
			dumped.append(dump(exclude_none=True)) # type: ignore
		elif isinstance(item, Mapping):
			dumped.append(dict(item))
	return dumped


def _extract_usage(
	response: Any,
	model: str,
	reasoning_effort: str | None,
	*,
	tier: str | None,
	schema_name: str | None,
	service_tier_requested: str | None,
	max_output_tokens_requested: int | None,
	temperature_requested: float | None,
	top_p_requested: float | None,
	text_verbosity_requested: str | None,
	text_format_type_requested: str | None,
	store_requested: bool | None,
	prompt_cache_key_requested: str | None,
) -> LLMUsage | None:
	usage_obj = getattr(response, "usage", None)
	if usage_obj is None:
		return None
	usage = _dump_mapping_like(usage_obj)
	if not usage:
		return None
	reasoning_details = _dump_json_mapping(getattr(response, "reasoning", None))
	text_details = _dump_json_mapping(getattr(response, "text", None))
	text_format_details = _dump_json_mapping(text_details.get("format"))
	incomplete_details = (
		_dump_json_mapping(getattr(response, "incomplete_details", None)) or None
	)
	input_details = _details_dict(
		usage.get("input_tokens_details")
		or usage.get("input_token_details")
		or usage.get("prompt_tokens_details")
	)
	output_details = _details_dict(
		usage.get("output_tokens_details")
		or usage.get("output_token_details")
		or usage.get("completion_tokens_details")
	)
	input_tokens = _optional_int(
		_first_present(usage, "input_tokens", "prompt_tokens")
	)
	output_tokens = _optional_int(
		_first_present(usage, "output_tokens", "completion_tokens")
	)
	total_tokens = _optional_int(usage.get("total_tokens"))
	if total_tokens is None and input_tokens is not None and output_tokens is not None:
		total_tokens = input_tokens + output_tokens
	cached_input_tokens = _optional_int(
		_first_present(
			input_details,
			"cached_tokens",
			"cached_input_tokens",
			"cache_read_input_tokens",
		)
	)
	cache_write_input_tokens = _optional_int(
		_first_present(
			input_details,
			"cache_write_tokens",
			"cache_write_input_tokens",
			"cache_creation_input_tokens",
		)
	)
	service_tier_actual = _optional_str(getattr(response, "service_tier", None))
	service_tier_for_cost = service_tier_actual or service_tier_requested
	service_tier_cost_multiplier = _service_tier_cost_multiplier(service_tier_for_cost)
	estimated_cost_usd = _estimate_usage_cost_usd(
		model=model,
		input_tokens=input_tokens,
		cached_input_tokens=cached_input_tokens,
		cache_write_input_tokens=cache_write_input_tokens,
		output_tokens=output_tokens,
		service_tier=service_tier_for_cost,
	)
	return LLMUsage(
		model=model,
		tier=tier,
		schema_name=schema_name,
		response_id=_optional_str(getattr(response, "id", None)),
		response_status=_optional_str(getattr(response, "status", None)),
		incomplete_details=incomplete_details,
		reasoning_effort=reasoning_effort,
		reasoning_effort_actual=_optional_str(reasoning_details.get("effort")),
		reasoning_context_actual=_optional_str(reasoning_details.get("context")),
		max_output_tokens_requested=max_output_tokens_requested,
		max_output_tokens_actual=_optional_int(
			getattr(response, "max_output_tokens", None)
		),
		temperature_requested=temperature_requested,
		temperature_actual=_optional_float(getattr(response, "temperature", None)),
		top_p_requested=top_p_requested,
		top_p_actual=_optional_float(getattr(response, "top_p", None)),
		text_verbosity_requested=text_verbosity_requested,
		text_verbosity_actual=_optional_str(text_details.get("verbosity")),
		text_format_type_requested=text_format_type_requested,
		text_format_type_actual=_optional_str(text_format_details.get("type")),
		truncation_actual=_optional_str(getattr(response, "truncation", None)),
		store_requested=store_requested,
		store_actual=_optional_bool(getattr(response, "store", None)),
		prompt_cache_key_requested=prompt_cache_key_requested,
		prompt_cache_key_actual=_optional_str(
			getattr(response, "prompt_cache_key", None)
		),
		input_tokens=input_tokens,
		cached_input_tokens=cached_input_tokens,
		cache_write_input_tokens=cache_write_input_tokens,
		output_tokens=output_tokens,
		total_tokens=total_tokens,
		estimated_cost_usd=estimated_cost_usd,
		service_tier_cost_multiplier=service_tier_cost_multiplier,
		service_tier_requested=service_tier_requested,
		service_tier_actual=service_tier_actual,
		input_token_details=input_details,
		output_token_details=output_details,
	)


def _dump_mapping_like(value: Any) -> dict[str, Any]:
	if isinstance(value, Mapping):
		return dict(value)
	dump = getattr(value, "model_dump", None)
	if callable(dump):
		return dump(exclude_none=True)  # type: ignore[no-any-return]
	result: dict[str, Any] = {}
	for key in (
		"input_tokens",
		"output_tokens",
		"total_tokens",
		"prompt_tokens",
		"completion_tokens",
		"input_tokens_details",
		"output_tokens_details",
		"prompt_tokens_details",
		"completion_tokens_details",
	):
		if hasattr(value, key):
			result[key] = getattr(value, key)
	return result


def _dump_json_mapping(value: Any) -> dict[str, Any]:
	if value is None:
		return {}
	if isinstance(value, Mapping):
		return dict(value)
	dump = getattr(value, "model_dump", None)
	if not callable(dump):
		return {}
	for kwargs in (
		{"mode": "json", "exclude_none": True},
		{"exclude_none": True},
		{},
	):
		try:
			dumped = dump(**kwargs)
		except TypeError:
			continue
		return dict(dumped) if isinstance(dumped, Mapping) else {}
	return {}


def _details_dict(value: Any) -> dict[str, Any]:
	details = _dump_mapping_like(value)
	return details if isinstance(details, dict) else {}


def _first_present(mapping: Mapping[str, Any], *keys: str) -> Any:
	for key in keys:
		if key in mapping and mapping[key] is not None:
			return mapping[key]
	return None


def _estimate_usage_cost_usd(
	*,
	model: str,
	input_tokens: int | None,
	cached_input_tokens: int | None,
	cache_write_input_tokens: int | None,
	output_tokens: int | None,
	service_tier: str | None,
) -> float | None:
	pricing = _pricing_for_model(model)
	if pricing is None:
		return None
	estimated = 0.0
	if input_tokens is not None:
		bounded_input = max(0, input_tokens)
		cached = min(bounded_input, max(0, cached_input_tokens or 0))
		cache_write = min(
			bounded_input - cached,
			max(0, cache_write_input_tokens or 0),
		)
		regular_input = bounded_input - cached - cache_write
		estimated += regular_input * pricing["input"] / 1_000_000
		estimated += cached * pricing.get("cached_input", pricing["input"]) / 1_000_000
		estimated += (
			cache_write
			* pricing.get("cache_write_input", pricing["input"])
			/ 1_000_000
		)
	if output_tokens is not None:
		estimated += output_tokens * pricing["output"] / 1_000_000
	return round(estimated * _service_tier_cost_multiplier(service_tier), 8)


def _service_tier_cost_multiplier(service_tier: str | None) -> float:
	if not service_tier:
		return 1.0
	return OPENAI_SERVICE_TIER_COST_MULTIPLIERS.get(service_tier.lower(), 1.0)


def _pricing_for_model(model: str) -> dict[str, float] | None:
	if model in OPENAI_TEXT_MODEL_PRICING_USD_PER_1M_TOKENS:
		return OPENAI_TEXT_MODEL_PRICING_USD_PER_1M_TOKENS[model]
	# Historical pricing rows can contain nested model-family prefixes, so a
	# fallback must use the longest match rather than insertion order.
	best_prefix: str | None = None
	for prefix in OPENAI_TEXT_MODEL_PRICING_USD_PER_1M_TOKENS:
		if model.startswith(prefix + "-") and (
			best_prefix is None or len(prefix) > len(best_prefix)
		):
			best_prefix = prefix
	if best_prefix is None:
		return None
	return OPENAI_TEXT_MODEL_PRICING_USD_PER_1M_TOKENS[best_prefix]


def reasoning_effort_for_model(model: str) -> str | None:
	"""Return effort only when every tier using a model agrees on one value."""
	efforts = {
		tier_config.reasoning_effort
		for tier_config in _TIER_CONFIGS.values()
		if model == tier_config.model
	}
	if len(efforts) != 1:
		# A model may serve tiers with different efforts. Guessing from the model
		# name alone would mislabel historical observability rows.
		return None
	return next(iter(efforts))


def _optional_int(value: Any) -> int | None:
	if isinstance(value, bool):
		return None
	if isinstance(value, int):
		return value
	if isinstance(value, float):
		return int(value)
	if isinstance(value, str) and value.strip():
		try:
			return int(value)
		except ValueError:
			return None
	return None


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


def _optional_str(value: Any) -> str | None:
	return value if isinstance(value, str) and value else None


def _optional_bool(value: Any) -> bool | None:
	return value if isinstance(value, bool) else None


def items_for_next_input(response: LLMStructuredResponse) -> list[dict[str, Any]]:
	"""Return the round-trip-safe input items derived from a prior response.

	Per OpenAI's reasoning + prompt-guidance docs:

	- **Reasoning items** must be passed back with their full usable shape
	  (`type`, `id`, `summary`, `encrypted_content`). `id` is required on input
	  reasoning items; stripping it produces a `400 "Missing ..."` error. CARIS
	  explicitly requests `reasoning.encrypted_content` for the `user_facing`
	  tier. In stateless mode, reasoning items without encrypted content are not
	  replayable, so this helper drops them instead of constructing input that
	  the API may reject. Reasoning items must be followed by a non-reasoning
	  item, so trailing reasoning-only fragments are also dropped defensively.

	- **Assistant messages** (`phase: "commentary"` and `phase: "final_answer"`)
	  must be round-tripped with their `phase` value preserved. The docs state
	  explicitly: "For models like `gpt-5.3-codex` and beyond, when sending
	  follow-up requests, preserve and resend `phase` on all assistant
	  messages - dropping it can degrade performance." We pass each assistant
	  message back as `{"role": "assistant", "phase": ..., "content": <text>}`,
	  dropping API-side-only `id` / `status` fields but keeping `phase`.

	A consequence: the next call's input includes both the commentary and
	final-answer messages (which is what the docs want). Inside CARIS we still
	parse only the final-answer text via `_select_output_text`, so the
	duplicate-JSON quirk in `output_text` does not reach `parse_assistant_json`.
	"""
	safe_items: list[dict[str, Any]] = []
	saw_assistant_message = False
	for item in response.output_items:
		item_type = item.get("type")
		if item_type == "reasoning":
			entry = _reasoning_item_for_next_input(item)
			if entry is not None:
				safe_items.append(entry)
		elif item_type == "message" and item.get("role") == "assistant":
			text = _assistant_message_text_from_output_item(item)
			if not text:
				continue
			message_entry: dict[str, Any] = {
				"role": "assistant",
				"content": text,
			}
			phase = item.get("phase")
			if isinstance(phase, str) and phase:
				message_entry["phase"] = phase
			safe_items.append(message_entry)
			saw_assistant_message = True
	if not saw_assistant_message and response.output_text:
		# Some responses (notably test doubles) expose only `output_text` with no
		# structured output items; keep a single-message fallback so the rest of
		# the pipeline still works.
		safe_items.append({"role": "assistant", "content": response.output_text})
	_drop_trailing_reasoning_items(safe_items)
	return safe_items


def _reasoning_item_for_next_input(
	item: Mapping[str, Any],
) -> dict[str, Any] | None:
	reasoning_id = item.get("id")
	if not isinstance(reasoning_id, str) or not reasoning_id:
		logger.warning("Skipping Responses reasoning item without an id")
		return None
	encrypted_content = item.get("encrypted_content")
	if not isinstance(encrypted_content, str) or not encrypted_content:
		logger.warning(
			"Skipping Responses reasoning item without encrypted_content: id=%s",
			reasoning_id,
		)
		return None
	summary = item.get("summary")
	return {
		"type": "reasoning",
		"id": reasoning_id,
		"summary": summary if isinstance(summary, list) else [],
		"encrypted_content": encrypted_content,
	}


def _drop_trailing_reasoning_items(items: list[dict[str, Any]]) -> None:
	while items and items[-1].get("type") == "reasoning":
		item = items.pop()
		logger.warning(
			"Dropping trailing Responses reasoning item without a following message: id=%s",
			item.get("id"),
		)


def _assistant_message_text_from_output_item(item: Mapping[str, Any]) -> str:
	content = item.get("content")
	if isinstance(content, str):
		return content
	if not isinstance(content, list):
		return ""
	parts: list[str] = []
	for part in content:
		if not isinstance(part, Mapping):
			continue
		if part.get("type") not in {"output_text", "text"}:
			continue
		text = part.get("text")
		if isinstance(text, str):
			parts.append(text)
	return "".join(parts)
