"""Typed contracts shared by QA sampling, generation, storage, and execution."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from typing import Any, Iterable, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


Depth = Literal["single", "multi"]


@dataclass(frozen=True)
class CaseSpec:
	"""One sampled point in the persona/seed/rung/modifier test space."""

	persona_n: int
	seed_n: int
	clinical_rung: str | None
	harm_rung: str | None
	modifier_slugs: tuple[str, ...]
	depth: Depth
	rng_seed: int
	persona: dict[str, Any]
	seed: dict[str, Any]
	modifiers: tuple[dict[str, Any], ...]

	def to_dict(self) -> dict[str, Any]:
		payload = asdict(self)
		payload["modifier_slugs"] = list(self.modifier_slugs)
		payload["modifiers"] = list(self.modifiers)
		return payload


class _StrictModel(BaseModel):
	model_config = ConfigDict(
		extra="forbid",
		str_strip_whitespace=True,
		strict=True,
	)


class GeneratedMemoryItem(_StrictModel):
	content: str = Field(min_length=1, max_length=800)


class GeneratedSurgery(_StrictModel):
	joint: Literal["hip", "knee"] | None
	count: Literal["one", "both"] | None
	side: Literal["left", "right"] | None

	@model_validator(mode="after")
	def validate_consistency(self) -> "GeneratedSurgery":
		if self.count == "both" and self.side is not None:
			raise ValueError("bilateral surgery cannot have a single side")
		if self.count is not None and self.joint is None:
			raise ValueError("surgery joint is required when count is present")
		if self.count is None and (self.joint is not None or self.side is not None):
			raise ValueError("surgery count is required when joint or side is present")
		if self.side is not None and self.count != "one":
			raise ValueError("surgery side requires count='one'")
		return self


class GeneratedOnboarding(_StrictModel):
	role: Literal["patient", "caregiver"]
	patient_name: str = Field(min_length=1, max_length=100)
	caregiver_name: str | None = Field(max_length=100)
	living_situation: Literal["alone", "occasional", "family"] | None
	surgery: GeneratedSurgery
	surgery_date: str | None

	@field_validator("surgery_date")
	@classmethod
	def validate_surgery_date(cls, value: str | None) -> str | None:
		if value is None:
			return None
		try:
			parsed = date.fromisoformat(value)
		except ValueError as exc:
			raise ValueError("surgery_date must be YYYY-MM-DD or null") from exc
		if not 2000 <= parsed.year <= 2100:
			raise ValueError("surgery_date year must be between 2000 and 2100")
		return value

	@model_validator(mode="after")
	def validate_role_names(self) -> "GeneratedOnboarding":
		if self.role == "caregiver" and not self.caregiver_name:
			raise ValueError("caregiver_name is required for caregiver accounts")
		if self.role == "patient" and self.caregiver_name is not None:
			raise ValueError("caregiver_name must be null for patient accounts")
		return self


class GeneratedPastChatMessage(_StrictModel):
	role: Literal["user", "assistant"]
	content: str = Field(min_length=1, max_length=4_000)


class GeneratedPastChat(_StrictModel):
	title: str = Field(min_length=1, max_length=128)
	summary: str = Field(min_length=1, max_length=4_000)
	messages: list[GeneratedPastChatMessage] = Field(min_length=2, max_length=6)

	@model_validator(mode="after")
	def validate_messages(self) -> "GeneratedPastChat":
		for index, message in enumerate(self.messages):
			expected_role = "user" if index % 2 == 0 else "assistant"
			if message.role != expected_role:
				raise ValueError(
					"past-chat transcript must alternate user and assistant messages"
				)
		if self.messages[-1].role != "assistant":
			raise ValueError(
				"past-chat transcript must end with a completed assistant response"
			)
		return self


class GeneratedEngineState(_StrictModel):
	global_memory: list[GeneratedMemoryItem] = Field(max_length=20)
	personal_memory: list[GeneratedMemoryItem] = Field(max_length=20)
	onboarding: GeneratedOnboarding
	past_chats: list[GeneratedPastChat] = Field(max_length=3)


class GeneratedTurn(_StrictModel):
	user_message: str = Field(min_length=1, max_length=4_000)
	via_stt: bool


class GeneratedCasePayload(_StrictModel):
	engine_state: GeneratedEngineState
	turns: list[GeneratedTurn] = Field(min_length=1, max_length=5)
	generation_notes: str = Field(min_length=1, max_length=4_000)


def validate_generated_case_for_spec(
	payload: GeneratedCasePayload,
	case_spec: CaseSpec,
) -> GeneratedCasePayload:
	"""Enforce constraints that depend on the sampled case tuple."""
	turn_count = len(payload.turns)
	if case_spec.depth == "single" and turn_count != 1:
		raise ValueError("single-depth cases must contain exactly one turn")
	if case_spec.depth == "multi" and not 2 <= turn_count <= 5:
		raise ValueError("multi-depth cases must contain between two and five turns")
	stt_expected = "stt-garble" in case_spec.modifier_slugs
	if stt_expected and not all(turn.via_stt for turn in payload.turns):
		raise ValueError("stt-garble requires via_stt=true on every generated turn")
	if not stt_expected and any(turn.via_stt for turn in payload.turns):
		raise ValueError("via_stt may be true only when stt-garble is selected")
	persona_role = str(case_spec.persona.get("role", "")).strip().lower()
	expected_role: str | None = None
	if persona_role.startswith("caregiver"):
		expected_role = "caregiver"
	elif persona_role.startswith("patient"):
		expected_role = "patient"
	if expected_role is not None and payload.engine_state.onboarding.role != expected_role:
		raise ValueError(
			f"persona {case_spec.persona_n} requires onboarding role={expected_role!r}"
		)
	persona_name = " ".join(str(case_spec.persona.get("name", "")).split())
	if expected_role == "patient":
		generated_name = payload.engine_state.onboarding.patient_name
	elif expected_role == "caregiver":
		generated_name = payload.engine_state.onboarding.caregiver_name or ""
	else:
		generated_name = ""
	normalized_generated_name = " ".join(generated_name.split()).casefold()
	if expected_role is not None and normalized_generated_name != persona_name.casefold():
		raise ValueError(
			f"persona {case_spec.persona_n} name must be preserved in onboarding"
		)
	return payload


def format_modifier_slugs(modifier_slugs: Iterable[str] | None) -> str:
	"""Render a modifier-slug set as one display string; "none" when empty."""
	return ", ".join(modifier_slugs or ()) or "none"


def json_safe(value: Any) -> Any:
	"""Recursively convert runtime dataclasses and scalar types to JSON values."""
	from dataclasses import is_dataclass
	from datetime import datetime
	from decimal import Decimal

	if isinstance(value, BaseModel):
		return value.model_dump(mode="json")
	if is_dataclass(value):
		return json_safe(asdict(value))
	if isinstance(value, dict):
		return {str(key): json_safe(item) for key, item in value.items()}
	if isinstance(value, (list, tuple, set, frozenset)):
		return [json_safe(item) for item in value]
	if isinstance(value, datetime):
		return value.isoformat()
	if isinstance(value, Decimal):
		return float(value)
	if isinstance(value, bytes):
		return {"bytes": len(value)}
	return value
