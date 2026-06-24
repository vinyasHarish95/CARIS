"""Initial onboarding survey: capture high-ROI patient context into memory.

The onboarding survey collects a small set of high-value facts the first time a
patient uses CARIS -- who the user is (patient or caregiver, and name), the
surgery (hip/knee, one/both, which side), the home/living situation, the surgery
date, and the fixed hospital shown read-only in the form. These facts are seeded
directly into per-user GlobalMemory (see `design_docs/memory.md`) so they shape
every future chat turn. Corrections can flow through normal chat memory
maintenance or a clean form re-submit; there is no structured profile editor.

Nothing here is mandatory. Every field is skippable, and the survey is surfaced
through a persistent `/home` nudge rather than a hard gate. A small
`user_onboarding` record tracks only *which* questions have been answered (and
the `memory_id` of the GlobalMemory item seeded for each answer and the fixed
hospital), the chosen role, and whether the optional follow-up was dismissed --
never the answers themselves. That metadata lets the nudge pick its state (amber
while core facts are missing, blue while optional facts remain, gone once
complete or dismissed) without reading free-text memory on every page load.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
import json
import secrets
from typing import Any

from psycopg import sql

from backend.memory import GlobalMemoryUpdate, PostgresGlobalMemoryStore
from backend.rag import (
	DEFAULT_OBSERVABILITY_TABLES,
	ObservabilityTableNames,
	run_rag_transaction,
)
from version import CARIS_VERSION


class OnboardingError(Exception):
	"""Base exception for onboarding failures."""


class OnboardingInputError(OnboardingError):
	"""Raised when onboarding inputs are invalid."""


# Role of the account holder relative to the patient.
ROLE_PATIENT = "patient"
ROLE_CAREGIVER = "caregiver"
_ROLES = (ROLE_PATIENT, ROLE_CAREGIVER)

# Home/living situation for the patient's recovery.
LIVING_ALONE = "alone"
LIVING_OCCASIONAL = "occasional"
LIVING_FAMILY = "family"
_LIVING_SITUATIONS = (LIVING_ALONE, LIVING_OCCASIONAL, LIVING_FAMILY)

JOINT_HIP = "hip"
JOINT_KNEE = "knee"
_JOINTS = (JOINT_HIP, JOINT_KNEE)

COUNT_ONE = "one"
COUNT_BOTH = "both"
_COUNTS = (COUNT_ONE, COUNT_BOTH)

SIDE_LEFT = "left"
SIDE_RIGHT = "right"
_SIDES = (SIDE_LEFT, SIDE_RIGHT)

# Progress field keys. Each maps to at most one seeded GlobalMemory item. The two
# "core" fields gate the amber nudge; the optional fields gate the blue nudge.
FIELD_ROLE = "role"
FIELD_NAME = "name"
FIELD_LIVING = "living"
FIELD_SURGERY = "surgery"
FIELD_SURGERY_DATE = "surgery_date"
FIELD_HOSPITAL = "hospital"
_CORE_FIELDS = (FIELD_ROLE, FIELD_NAME)
_OPTIONAL_FIELDS = (FIELD_LIVING, FIELD_SURGERY, FIELD_SURGERY_DATE)
_ALL_FIELDS = _CORE_FIELDS + _OPTIONAL_FIELDS

# Nudge states surfaced on /home (see templates/home.html).
NUDGE_AMBER = "amber"
NUDGE_BLUE = "blue"

_MAX_NAME_LENGTH = 100
# Sanity bounds on the surgery date so a typo'd year is rejected; past dates are
# allowed (the patient may have already had surgery) and so are near-future dates.
_MIN_SURGERY_YEAR = 2000
_MAX_SURGERY_YEAR = 2100

_MONTH_NAMES = (
	"January",
	"February",
	"March",
	"April",
	"May",
	"June",
	"July",
	"August",
	"September",
	"October",
	"November",
	"December",
)

_LIVING_MEMORY_TEXT = {
	LIVING_ALONE: "The patient lives alone.",
	LIVING_OCCASIONAL: "The patient lives alone but occasionally has someone visit.",
	LIVING_FAMILY: "The patient lives with family, or someone is usually at home.",
}
_FIXED_HOSPITAL_MEMORY_TEXT = (
	"The patient's surgery is at Women's College Hospital."
)


@dataclass(frozen=True)
class OnboardingAnswers:
	"""Validated onboarding survey answers; every field is optional."""

	role: str | None = None
	patient_name: str | None = None
	caregiver_name: str | None = None
	living_situation: str | None = None
	surgery_joint: str | None = None
	surgery_count: str | None = None
	surgery_side: str | None = None
	surgery_date: str | None = None

	@property
	def is_empty(self) -> bool:
		return not any(
			(
				self.role,
				self.patient_name,
				self.caregiver_name,
				self.living_situation,
				self.surgery_joint,
				self.surgery_count,
				self.surgery_side,
				self.surgery_date,
			)
		)


@dataclass(frozen=True)
class OnboardingProgress:
	"""Which onboarding questions are answered, derived from `user_onboarding`."""

	role: str | None
	answered_fields: frozenset[str]
	optional_dismissed: bool

	@property
	def core_complete(self) -> bool:
		return all(field in self.answered_fields for field in _CORE_FIELDS)

	@property
	def all_complete(self) -> bool:
		return all(field in self.answered_fields for field in _ALL_FIELDS)

	@property
	def nudge_state(self) -> str | None:
		if not self.core_complete:
			return NUDGE_AMBER
		if self.all_complete or self.optional_dismissed:
			return None
		return NUDGE_BLUE


_EMPTY_PROGRESS = OnboardingProgress(
	role=None,
	answered_fields=frozenset(),
	optional_dismissed=False,
)


def parse_onboarding_answers(raw: Mapping[str, Any] | Any) -> OnboardingAnswers:
	"""Validate raw form/JSON input into `OnboardingAnswers`.

	Blank or absent values become `None` (the field was skipped). Choice fields
	with an unexpected value, an over-long name, or an unparseable date raise
	`OnboardingInputError`.
	"""
	if not hasattr(raw, "get"):
		raw = {}
	role = _clean_choice(raw.get("role"), _ROLES, "role")
	patient_name = _clean_name(raw.get("patient_name"))
	caregiver_name = _clean_name(raw.get("caregiver_name"))
	living_situation = _clean_choice(
		raw.get("living_situation"), _LIVING_SITUATIONS, "living situation"
	)
	surgery_joint = _clean_choice(raw.get("surgery_joint"), _JOINTS, "surgery type")
	surgery_count = _clean_choice(raw.get("surgery_count"), _COUNTS, "number of joints")
	surgery_side = _clean_choice(raw.get("surgery_side"), _SIDES, "surgery side")
	surgery_date = _clean_date(raw.get("surgery_date"))
	# Side only applies to a single-joint replacement; a bilateral (both) answer
	# makes laterality meaningless, so drop any submitted side.
	if surgery_count != COUNT_ONE:
		surgery_side = None
	# A caregiver name is only meaningful when the account holder is the caregiver.
	if role != ROLE_CAREGIVER:
		caregiver_name = None
	return OnboardingAnswers(
		role=role,
		patient_name=patient_name,
		caregiver_name=caregiver_name,
		living_situation=living_situation,
		surgery_joint=surgery_joint,
		surgery_count=surgery_count,
		surgery_side=surgery_side,
		surgery_date=surgery_date,
	)


def onboarding_memory_contents(answers: OnboardingAnswers) -> dict[str, str]:
	"""Map onboarding facts to GlobalMemory text, including the fixed hospital."""
	contents: dict[str, str] = {FIELD_HOSPITAL: _FIXED_HOSPITAL_MEMORY_TEXT}
	role_text = _role_memory_text(answers.role)
	if role_text is not None:
		contents[FIELD_ROLE] = role_text
	name_text = _name_memory_text(answers)
	if name_text is not None:
		contents[FIELD_NAME] = name_text
	if answers.living_situation is not None:
		contents[FIELD_LIVING] = _LIVING_MEMORY_TEXT[answers.living_situation]
	surgery_text = _surgery_memory_text(answers)
	if surgery_text is not None:
		contents[FIELD_SURGERY] = surgery_text
	date_text = _surgery_date_memory_text(answers.surgery_date)
	if date_text is not None:
		contents[FIELD_SURGERY_DATE] = date_text
	return contents


def get_onboarding_progress(
	user_id: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> OnboardingProgress:
	tables.validate()
	if not _is_hex_id(user_id):
		return _EMPTY_PROGRESS

	def _load(conn):
		return _load_progress_row_in_transaction(conn, user_id, tables)

	return _progress_from_row(run_rag_transaction(_load))


def save_onboarding_answers(
	user_id: str,
	answers: OnboardingAnswers,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
	memory_store: PostgresGlobalMemoryStore | None = None,
) -> OnboardingProgress:
	"""Seed/update GlobalMemory for the answered fields and record progress.

	Memory seeding and the progress upsert happen in one transaction so they
	cannot diverge. Each answered field is mapped to a single GlobalMemory item:
	a field already seeded (its `memory_id` recorded in the progress record and
	still present in memory) is updated in place, so re-submitting the form never
	duplicates items, and a field left blank this time is left untouched -- chat
	edits to it survive. Onboarding-seeded rows are anchored (`deletable=False`)
	so a chat-requested delete redacts the row in place rather than invalidating
	the `memory_id` recorded here.
	"""
	tables.validate()
	if not _is_hex_id(user_id):
		raise OnboardingInputError("User not found.")
	store = memory_store or PostgresGlobalMemoryStore(tables=tables)
	if store.tables != tables:
		raise OnboardingInputError(
			"onboarding memory store tables must match onboarding tables"
		)
	desired = onboarding_memory_contents(answers)

	def _save(conn):
		row = conn.execute(
			sql.SQL("SELECT user_id FROM {} WHERE user_id = %s").format(
				sql.Identifier(tables.users)
			),
			(user_id,),
		).fetchone()
		if row is None:
			raise OnboardingInputError("User not found.")
		prior_row = _load_progress_row_in_transaction(conn, user_id, tables)
		prior_fields = _fields_from_progress_json(
			prior_row[0] if prior_row is not None else None
		)
		existing_memory_rows = store.load_in_transaction(conn, user_id)
		existing_ids = {memory_row[0] for memory_row in existing_memory_rows}
		existing_hospital_memory_id = _find_memory_id_with_content(
			existing_memory_rows,
			_FIXED_HOSPITAL_MEMORY_TEXT,
		)
		used_ids = set(existing_ids)
		updates: list[GlobalMemoryUpdate] = []
		new_fields = dict(prior_fields)
		for field_key, content in desired.items():
			prior_entry = prior_fields.get(field_key)
			prior_memory_id = (
				prior_entry.get("memory_id")
				if isinstance(prior_entry, dict)
				else None
			)
			if isinstance(prior_memory_id, str) and prior_memory_id in existing_ids:
				updates.append(
					GlobalMemoryUpdate(
						memory_id=prior_memory_id,
						operation="upd",
						content=content,
						deletable=False,
					)
				)
				memory_id = prior_memory_id
			elif (
				field_key == FIELD_HOSPITAL
				and existing_hospital_memory_id is not None
			):
				updates.append(
					GlobalMemoryUpdate(
						memory_id=existing_hospital_memory_id,
						operation="upd",
						content=content,
						deletable=False,
					)
				)
				memory_id = existing_hospital_memory_id
			else:
				memory_id = _new_memory_id(used_ids)
				used_ids.add(memory_id)
				updates.append(
					GlobalMemoryUpdate(
						memory_id=memory_id,
						operation="new",
						content=content,
						deletable=False,
					)
				)
			entry: dict[str, Any] = {"answered": True, "memory_id": memory_id}
			if field_key == FIELD_ROLE:
				entry["value"] = answers.role
			new_fields[field_key] = entry
		if updates:
			store.apply_updates_in_transaction(conn, user_id, updates)
		_upsert_progress_in_transaction(
			conn, user_id, {"fields": new_fields}, tables
		)
		return new_fields, bool(prior_row[1]) if prior_row is not None else False

	new_fields, optional_dismissed = run_rag_transaction(_save)
	return _progress_from_fields(new_fields, optional_dismissed)


def backfill_fixed_hospital_onboarding_memory(
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
	memory_store: PostgresGlobalMemoryStore | None = None,
) -> int:
	"""Ensure existing onboarding rows have the fixed hospital memory item."""
	tables.validate()
	store = memory_store or PostgresGlobalMemoryStore(tables=tables)
	if store.tables != tables:
		raise OnboardingInputError(
			"onboarding memory store tables must match onboarding tables"
		)

	def _backfill(conn) -> int:
		rows = conn.execute(
			sql.SQL("SELECT user_id, progress FROM {}").format(
				sql.Identifier(tables.user_onboarding)
			)
		).fetchall()
		updated_count = 0
		for user_id, progress_json in rows:
			fields = _fields_from_progress_json(progress_json)
			hospital_entry = fields.get(FIELD_HOSPITAL)
			hospital_memory_id = (
				hospital_entry.get("memory_id")
				if isinstance(hospital_entry, dict)
				else None
			)
			existing_memory_rows = store.load_in_transaction(conn, user_id)
			existing_ids = {memory_row[0] for memory_row in existing_memory_rows}
			if (
				isinstance(hospital_memory_id, str)
				and hospital_memory_id in existing_ids
			):
				continue

			existing_hospital_memory_id = _find_memory_id_with_content(
				existing_memory_rows,
				_FIXED_HOSPITAL_MEMORY_TEXT,
			)
			used_ids = set(existing_ids)
			for entry in fields.values():
				memory_id = entry.get("memory_id") if isinstance(entry, dict) else None
				if isinstance(memory_id, str):
					used_ids.add(memory_id)
			if existing_hospital_memory_id is not None:
				memory_id = existing_hospital_memory_id
				store.apply_updates_in_transaction(
					conn,
					user_id,
					(
						GlobalMemoryUpdate(
							memory_id=memory_id,
							operation="upd",
							content=_FIXED_HOSPITAL_MEMORY_TEXT,
							deletable=False,
						),
					),
				)
			else:
				memory_id = _new_memory_id(used_ids)
				store.apply_updates_in_transaction(
					conn,
					user_id,
					(
						GlobalMemoryUpdate(
							memory_id=memory_id,
							operation="new",
							content=_FIXED_HOSPITAL_MEMORY_TEXT,
							deletable=False,
						),
					),
				)
			fields[FIELD_HOSPITAL] = {"answered": True, "memory_id": memory_id}
			_upsert_progress_in_transaction(
				conn, user_id, {"fields": fields}, tables
			)
			updated_count += 1
		return updated_count

	return run_rag_transaction(_backfill)


def dismiss_onboarding_optional(
	user_id: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> None:
	"""Record the user's "don't ask about the rest" choice for optional fields."""
	tables.validate()
	if not _is_hex_id(user_id):
		raise OnboardingInputError("User not found.")

	def _dismiss(conn) -> None:
		row = conn.execute(
			sql.SQL("SELECT user_id FROM {} WHERE user_id = %s").format(
				sql.Identifier(tables.users)
			),
			(user_id,),
		).fetchone()
		if row is None:
			raise OnboardingInputError("User not found.")
		conn.execute(
			sql.SQL(
				"""
				INSERT INTO {} (
					user_id, progress, optional_dismissed, created_at, updated_at, caris_version
				)
				VALUES (%s, '{{}}'::jsonb, true, now(), now(), %s)
				ON CONFLICT (user_id) DO UPDATE
				SET optional_dismissed = true,
					updated_at = now(),
					caris_version = excluded.caris_version
				"""
			).format(sql.Identifier(tables.user_onboarding)),
			(user_id, CARIS_VERSION),
		)

	run_rag_transaction(_dismiss)


def _role_memory_text(role: str | None) -> str | None:
	if role == ROLE_PATIENT:
		return "The user is the patient -- the person having the joint replacement surgery."
	if role == ROLE_CAREGIVER:
		return (
			"The user is a caregiver supporting the patient; the user is not the "
			"patient themselves."
		)
	return None


def _name_memory_text(answers: OnboardingAnswers) -> str | None:
	patient_name = answers.patient_name
	if not patient_name:
		return None
	if answers.role == ROLE_CAREGIVER:
		if answers.caregiver_name:
			return (
				f"The patient's name is {patient_name}. "
				f"The user (the caregiver) is named {answers.caregiver_name}."
			)
		return f"The patient's name is {patient_name}."
	return f"The patient's name (the user) is {patient_name}."


def _surgery_memory_text(answers: OnboardingAnswers) -> str | None:
	joint = answers.surgery_joint
	if joint is None:
		return None
	if answers.surgery_count == COUNT_BOTH:
		return f"The patient is having both {joint}s replaced (bilateral {joint} replacement)."
	if answers.surgery_count == COUNT_ONE:
		if answers.surgery_side is not None:
			return (
				f"The patient is having a single {answers.surgery_side} {joint} "
				"replacement."
			)
		return f"The patient is having a single {joint} replacement."
	return f"The patient is having {joint} replacement surgery."


def _surgery_date_memory_text(surgery_date: str | None) -> str | None:
	if not surgery_date:
		return None
	parsed = date.fromisoformat(surgery_date)
	formatted = f"{_MONTH_NAMES[parsed.month - 1]} {parsed.day}, {parsed.year}"
	return f"The patient's surgery is scheduled for {formatted}."


def _clean_choice(
	value: Any,
	allowed: tuple[str, ...],
	label: str,
) -> str | None:
	if value is None:
		return None
	if not isinstance(value, str):
		raise OnboardingInputError(f"Invalid {label}.")
	cleaned = value.strip()
	if not cleaned:
		return None
	if cleaned not in allowed:
		raise OnboardingInputError(f"Invalid {label}.")
	return cleaned


def _clean_name(value: Any) -> str | None:
	if value is None:
		return None
	if not isinstance(value, str):
		raise OnboardingInputError("Name must be text.")
	cleaned = " ".join(value.split())
	if not cleaned:
		return None
	if len(cleaned) > _MAX_NAME_LENGTH:
		raise OnboardingInputError(
			f"Name must be at most {_MAX_NAME_LENGTH} characters."
		)
	return cleaned


def _clean_date(value: Any) -> str | None:
	if value is None:
		return None
	if not isinstance(value, str):
		raise OnboardingInputError("Enter a valid surgery date.")
	cleaned = value.strip()
	if not cleaned:
		return None
	try:
		parsed = date.fromisoformat(cleaned)
	except ValueError as exc:
		raise OnboardingInputError(
			"Enter a valid surgery date (YYYY-MM-DD)."
		) from exc
	if not (_MIN_SURGERY_YEAR <= parsed.year <= _MAX_SURGERY_YEAR):
		raise OnboardingInputError("Enter a realistic surgery date.")
	return parsed.isoformat()


def _new_memory_id(used_ids: set[str]) -> str:
	while True:
		candidate = secrets.token_hex(4)
		if candidate not in used_ids:
			return candidate


def _find_memory_id_with_content(memory_rows: list[Any], content: str) -> str | None:
	for memory_row in memory_rows:
		if len(memory_row) >= 2 and memory_row[1] == content:
			memory_id = memory_row[0]
			if isinstance(memory_id, str):
				return memory_id
	return None


def _load_progress_row_in_transaction(
	conn,
	user_id: str,
	tables: ObservabilityTableNames,
):
	return conn.execute(
		sql.SQL(
			"SELECT progress, optional_dismissed FROM {} WHERE user_id = %s"
		).format(sql.Identifier(tables.user_onboarding)),
		(user_id,),
	).fetchone()


def _upsert_progress_in_transaction(
	conn,
	user_id: str,
	progress_payload: dict[str, Any],
	tables: ObservabilityTableNames,
) -> None:
	# optional_dismissed is intentionally not overwritten here: saving answers
	# must not silently clear a prior "don't ask about the rest" choice.
	conn.execute(
		sql.SQL(
			"""
			INSERT INTO {} (
				user_id, progress, optional_dismissed, created_at, updated_at, caris_version
			)
			VALUES (%s, %s::jsonb, false, now(), now(), %s)
			ON CONFLICT (user_id) DO UPDATE
			SET progress = excluded.progress,
				updated_at = now(),
				caris_version = excluded.caris_version
			"""
		).format(sql.Identifier(tables.user_onboarding)),
		(user_id, json.dumps(progress_payload), CARIS_VERSION),
	)


def _fields_from_progress_json(progress_json: Any) -> dict[str, Any]:
	if not isinstance(progress_json, dict):
		return {}
	fields = progress_json.get("fields")
	return fields if isinstance(fields, dict) else {}


def _progress_from_fields(
	fields: Mapping[str, Any],
	optional_dismissed: bool,
) -> OnboardingProgress:
	answered = frozenset(
		key
		for key, entry in fields.items()
		if isinstance(entry, dict) and entry.get("answered")
	)
	role_entry = fields.get(FIELD_ROLE)
	role = role_entry.get("value") if isinstance(role_entry, dict) else None
	return OnboardingProgress(
		role=role if isinstance(role, str) else None,
		answered_fields=answered,
		optional_dismissed=bool(optional_dismissed),
	)


def _progress_from_row(row) -> OnboardingProgress:
	if row is None:
		return _EMPTY_PROGRESS
	return _progress_from_fields(
		_fields_from_progress_json(row[0]),
		bool(row[1]),
	)


def _is_hex_id(value: Any) -> bool:
	return (
		isinstance(value, str)
		and len(value) == 64
		and all(char in "0123456789abcdef" for char in value)
	)
