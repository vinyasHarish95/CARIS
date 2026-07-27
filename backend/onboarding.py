"""Initial onboarding survey: capture useful patient context into memory.

The optional survey collects the account holder's role and names, surgery
details, language preferences, education, housing and household context, social
support, surgery date, and the fixed hospital. Substantive answers are seeded
directly into per-user GlobalMemory (see `design_docs/memory.md`) so they shape
future chat turns. Corrections can flow through normal chat memory maintenance
or a clean form re-submit; there is no structured profile editor.

No individual question is mandatory: every field is skippable, and a survey
submitted entirely blank is valid. Submitting it once is required, though --
patient accounts reach the product surface only after the form has been saved,
and the remaining gaps are then chased by a persistent `/home` nudge instead of
a second gate.

A small `user_onboarding` record tracks only *which* questions have been
answered (and the `memory_id` of a seeded GlobalMemory item where one exists),
the chosen role, whether the optional follow-up was dismissed, and when the form
was first submitted -- never the answers themselves. That metadata lets the gate
and the nudge (amber while core facts are missing, blue while optional facts
remain, gone once complete or dismissed) resolve without reading free-text
memory on every page load.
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


# Shared non-answer values count as completed survey responses but are never
# stored as memory content.
PREFER_NOT = "prefer_not"
DO_NOT_KNOW = "do_not_know"

# Role of the account holder relative to the patient.
ROLE_PATIENT = "patient"
ROLE_CAREGIVER = "caregiver"
_ROLES = (ROLE_PATIENT, ROLE_CAREGIVER, PREFER_NOT)

JOINT_HIP = "hip"
JOINT_KNEE = "knee"
_JOINTS = (JOINT_HIP, JOINT_KNEE, PREFER_NOT)

SIDE_LEFT = "left"
SIDE_RIGHT = "right"
_SIDES = (SIDE_LEFT, SIDE_RIGHT, PREFER_NOT)

LANGUAGE_OPTIONS = (
	("english", "English (Canadian official language)"),
	("french", "French (Canadian official language)"),
	("albanian", "Albanian"),
	("amharic", "Amharic"),
	("arabic", "Arabic"),
	("asl", "ASL (American Sign Language)"),
	("bengali", "Bengali"),
	("bulgarian", "Bulgarian"),
	("burmese", "Burmese"),
	("georgian", "Georgian"),
	("greek", "Greek"),
	("cantonese", "Cantonese"),
	("czech", "Czech"),
	("dari", "Dari"),
	("farsi", "Farsi"),
	("gujarati", "Gujarati"),
	("hausa", "Hausa"),
	("hebrew", "Hebrew"),
	("hindi", "Hindi"),
	("hungarian", "Hungarian"),
	("italian", "Italian"),
	("karen", "Karen"),
	("korean", "Korean"),
	("mandarin", "Mandarin"),
	("nepali", "Nepali"),
	("pashto", "Pashto"),
	("polish", "Polish"),
	("portuguese", "Portuguese"),
	("punjabi", "Punjabi"),
	("rohingya", "Rohingya"),
	("romanian", "Romanian"),
	("russian", "Russian"),
	("serbian", "Serbian"),
	("slovak", "Slovak"),
	("tibetan", "Tibetan"),
	("tigrinya", "Tigrinya"),
	("taishanese_toishanese", "Taishanese/Toishanese"),
	("urdu", "Urdu"),
	("vietnamese", "Vietnamese"),
	("somali", "Somali"),
	("spanish", "Spanish"),
	("swahili", "Swahili"),
	("turkish", "Turkish"),
	("twi", "Twi"),
	("ukrainian", "Ukrainian"),
	("tagalog", "Tagalog"),
	("tamil", "Tamil"),
	("thai", "Thai"),
	("other", "Another language"),
	(DO_NOT_KNOW, "Do not know"),
	(PREFER_NOT, "Prefer not to answer"),
)
_LANGUAGE_LABELS = dict(LANGUAGE_OPTIONS)
_LANGUAGES = tuple(_LANGUAGE_LABELS)
# Memory prose uses the plain language name. The picker's parenthetical
# annotations orient someone filling in the form; official-language status is
# not durable context about the user and should not reach the chat prompt.
# Annotations that expand an abbreviation (e.g. ASL) stay, because they make the
# stored fact clearer on its own.
_LANGUAGE_MEMORY_NAMES = {
	"english": "English",
	"french": "French",
}

EDUCATION_OPTIONS = (
	("no_formal_schooling", "No formal schooling"),
	("grade_school", "Grade school (grades 1–8)"),
	("some_high_school", "Some high school, but did not graduate"),
	("high_school", "High school or high school equivalency certificate (grades 9–12)"),
	("trades", "Registered apprenticeship or other trades certificate or diploma (completed or ongoing)"),
	("college", "College, CEGEP, or other non-university certificate or diploma (completed or ongoing)"),
	("undergraduate", "Undergraduate degree or some university"),
	("postgraduate", "Postgraduate degree or professional designation (e.g., Master's, PhD, MD)"),
	(DO_NOT_KNOW, "Do not know"),
	(PREFER_NOT, "Prefer not to answer"),
)
_EDUCATION_LEVELS = tuple(value for value, _label in EDUCATION_OPTIONS)
_EDUCATION_MEMORY_TEXTS = {
	"no_formal_schooling": "The user reports having no formal schooling.",
	"grade_school": "The user reports completing grade school (grades 1-8).",
	"some_high_school": (
		"The user reports attending some high school without graduating."
	),
	"high_school": (
		"The user reports having a high school diploma or equivalency certificate "
		"(grades 9-12)."
	),
	"trades": (
		"The user reports completing or currently pursuing a registered "
		"apprenticeship or other trades certificate or diploma."
	),
	"college": (
		"The user reports completing or currently pursuing a college, CEGEP, or "
		"other non-university certificate or diploma."
	),
	"undergraduate": (
		"The user reports having an undergraduate degree or some university "
		"education."
	),
	"postgraduate": (
		"The user reports having a postgraduate degree or professional "
		"designation (e.g., Master's, PhD, or MD)."
	),
}

HOUSING_OPTIONS = (
	("owner", "A place you or your family owns"),
	("renter", "A place you or your family rents"),
	("social_housing", "Social housing, subsidized housing, or rent-geared-to-income housing"),
	("supportive_housing", "Supportive housing or a group home"),
	("long_term_care", "Long-term care facility"),
	("correctional_facility", "Correctional facility"),
	("staying_with_others", "Staying in someone else's place because you have no alternative"),
	("homelessness", "Experiencing homelessness (e.g., shelter, public place, or vehicle)"),
	("other", "Other"),
	(DO_NOT_KNOW, "Do not know"),
	(PREFER_NOT, "Prefer not to answer"),
)
_HOUSING_SITUATIONS = tuple(value for value, _label in HOUSING_OPTIONS)
_HOUSING_MEMORY_TEXTS = {
	"owner": "The user lives in a home that they or their family owns.",
	"renter": "The user lives in a home that they or their family rents.",
	"social_housing": (
		"The user lives in social, subsidized, or rent-geared-to-income housing."
	),
	"supportive_housing": (
		"The user lives in supportive housing or a group home."
	),
	"long_term_care": "The user lives in a long-term care facility.",
	"correctional_facility": "The user lives in a correctional facility.",
	"staying_with_others": (
		"The user is staying in someone else's home because they have no "
		"alternative."
	),
	"homelessness": (
		"The user is experiencing homelessness (e.g., staying in a shelter, "
		"public place, or vehicle)."
	),
}

LIVING_WITH_OPTIONS = (
	("parents_guardians", "Parent(s) or guardian(s)"),
	("spouse_partner", "Spouse or partner"),
	("children", "Child(ren)"),
	("grandparents", "Grandparent(s)"),
	("siblings", "Sibling(s)"),
	("other_family", "Other family"),
	("friends_roommates", "Friends or roommates"),
	("paid_caregiver", "Paid caregiver or attendant"),
	("alone", "Alone"),
	("other", "Other"),
	(PREFER_NOT, "Prefer not to answer"),
)
_LIVING_WITH = tuple(value for value, _label in LIVING_WITH_OPTIONS)
_LIVING_WITH_MEMORY_PHRASES = {
	"parents_guardians": "their parents or guardians",
	"spouse_partner": "a spouse or partner",
	"children": "their child or children",
	"grandparents": "their grandparents",
	"siblings": "their siblings",
	"other_family": "other family members",
	"friends_roommates": "friends or roommates",
	"paid_caregiver": "a paid caregiver or attendant",
}

SUPPORT_OPTIONS = (
	("yes", "Yes, I always or sometimes have someone"),
	("no", "No, I don't have anyone"),
	(DO_NOT_KNOW, "Do not know"),
	(PREFER_NOT, "Prefer not to answer"),
)
_SUPPORT_VALUES = tuple(value for value, _label in SUPPORT_OPTIONS)

# Progress field keys. Each maps to at most one seeded GlobalMemory item. The two
# "core" fields gate the amber nudge; the optional fields gate the blue nudge.
FIELD_ROLE = "role"
FIELD_NAME = "name"
FIELD_LIVING = "living"
FIELD_SURGERY = "surgery"
FIELD_SURGERY_DATE = "surgery_date"
FIELD_HOSPITAL = "hospital"
FIELD_LANGUAGES = "languages"
FIELD_EDUCATION = "education"
FIELD_HOUSING = "housing"
FIELD_CONFIDE = "confide"
FIELD_HELP_SUPPORT = "help_support"
_CORE_FIELDS = (FIELD_ROLE, FIELD_NAME)
_OPTIONAL_FIELDS = (
	FIELD_SURGERY,
	FIELD_HOSPITAL,
	FIELD_SURGERY_DATE,
	FIELD_LANGUAGES,
	FIELD_EDUCATION,
	FIELD_HOUSING,
	FIELD_LIVING,
	FIELD_CONFIDE,
	FIELD_HELP_SUPPORT,
)
_ALL_FIELDS = _CORE_FIELDS + _OPTIONAL_FIELDS

# Nudge states surfaced on /home (see templates/home.html).
NUDGE_AMBER = "amber"
NUDGE_BLUE = "blue"

_MAX_NAME_LENGTH = 100
_MAX_OTHER_LENGTH = 200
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

_FIXED_HOSPITAL_MEMORY_TEXT = (
	"The patient's surgery is at Women's College Hospital."
)


@dataclass(frozen=True)
class OnboardingAnswers:
	"""Validated onboarding survey answers; every field is optional."""

	role: str | None = None
	patient_name: str | None = None
	caregiver_name: str | None = None
	patient_name_declined: bool = False
	caregiver_name_declined: bool = False
	surgery_joint: str | None = None
	surgery_side: str | None = None
	surgery_date: str | None = None
	languages: tuple[str, ...] = ()
	other_language: str | None = None
	education_level: str | None = None
	housing_situation: str | None = None
	other_housing: str | None = None
	living_with: tuple[str, ...] = ()
	other_living_with: str | None = None
	confide_support: str | None = None
	help_support: str | None = None

	@property
	def is_empty(self) -> bool:
		return not any(
			(
				self.role,
				self.patient_name,
				self.caregiver_name,
				self.patient_name_declined,
				self.caregiver_name_declined,
				self.surgery_joint,
				self.surgery_side,
				self.surgery_date,
				self.languages,
				self.other_language,
				self.education_level,
				self.housing_situation,
				self.other_housing,
				self.living_with,
				self.other_living_with,
				self.confide_support,
				self.help_support,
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
	patient_name, patient_name_declined = _clean_name(raw.get("patient_name"))
	caregiver_name, caregiver_name_declined = _clean_name(
		raw.get("caregiver_name")
	)
	surgery_joint = _clean_choice(raw.get("surgery_joint"), _JOINTS, "surgery type")
	surgery_side = _clean_choice(raw.get("surgery_side"), _SIDES, "surgery side")
	surgery_date = _clean_date(raw.get("surgery_date"))
	languages = _clean_multi_choice(raw, "languages", _LANGUAGES, "language")
	other_language = _clean_other(raw.get("other_language"), "other language")
	education_level = _clean_choice(
		raw.get("education_level"), _EDUCATION_LEVELS, "education level"
	)
	housing_situation = _clean_choice(
		raw.get("housing_situation"), _HOUSING_SITUATIONS, "housing situation"
	)
	other_housing = _clean_other(raw.get("other_housing"), "other housing")
	living_with = _clean_multi_choice(
		raw, "living_with", _LIVING_WITH, "household member"
	)
	other_living_with = _clean_other(
		raw.get("other_living_with"), "other household member"
	)
	confide_support = _clean_choice(
		raw.get("confide_support"), _SUPPORT_VALUES, "confiding support"
	)
	help_support = _clean_choice(
		raw.get("help_support"), _SUPPORT_VALUES, "help support"
	)

	_validate_exclusive_multi(
		languages,
		exclusive=(DO_NOT_KNOW, PREFER_NOT),
		label="languages",
	)
	_validate_exclusive_multi(
		living_with,
		exclusive=("alone", PREFER_NOT),
		label="who you live with",
	)
	_validate_other("other" in languages, other_language, "other language")
	_validate_other(
		housing_situation == "other", other_housing, "other housing situation"
	)
	_validate_other(
		"other" in living_with,
		other_living_with,
		"other person you live with",
	)
	# Side only applies after a hip or knee has been selected.
	if surgery_joint in (None, PREFER_NOT):
		surgery_side = None
	# Names only have meaning inside the selected role branch.
	if role == ROLE_PATIENT:
		caregiver_name = None
		caregiver_name_declined = False
	elif role != ROLE_CAREGIVER:
		patient_name = None
		caregiver_name = None
		patient_name_declined = False
		caregiver_name_declined = False
	return OnboardingAnswers(
		role=role,
		patient_name=patient_name,
		caregiver_name=caregiver_name,
		patient_name_declined=patient_name_declined,
		caregiver_name_declined=caregiver_name_declined,
		surgery_joint=surgery_joint,
		surgery_side=surgery_side,
		surgery_date=surgery_date,
		languages=languages,
		other_language=other_language if "other" in languages else None,
		education_level=education_level,
		housing_situation=housing_situation,
		other_housing=other_housing if housing_situation == "other" else None,
		living_with=living_with,
		other_living_with=(
			other_living_with if "other" in living_with else None
		),
		confide_support=confide_support,
		help_support=help_support,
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
	surgery_text = _surgery_memory_text(answers)
	if surgery_text is not None:
		contents[FIELD_SURGERY] = surgery_text
	date_text = _surgery_date_memory_text(answers.surgery_date)
	if date_text is not None:
		contents[FIELD_SURGERY_DATE] = date_text
	languages_text = _languages_memory_text(answers)
	if languages_text is not None:
		contents[FIELD_LANGUAGES] = languages_text
	if answers.education_level not in (None, DO_NOT_KNOW, PREFER_NOT):
		contents[FIELD_EDUCATION] = _EDUCATION_MEMORY_TEXTS[
			answers.education_level
		]
	housing_text = _housing_memory_text(answers)
	if housing_text is not None:
		contents[FIELD_HOUSING] = housing_text
	living_text = _living_with_memory_text(answers)
	if living_text is not None:
		contents[FIELD_LIVING] = living_text
	confide_text = _support_memory_text(answers.confide_support, kind="confide")
	if confide_text is not None:
		contents[FIELD_CONFIDE] = confide_text
	help_text = _support_memory_text(answers.help_support, kind="help")
	if help_text is not None:
		contents[FIELD_HELP_SUPPORT] = help_text
	return contents


def onboarding_answered_fields(answers: OnboardingAnswers) -> frozenset[str]:
	"""Return questions explicitly completed, including non-answer choices."""
	answered = {FIELD_HOSPITAL}
	if answers.role is not None:
		answered.add(FIELD_ROLE)
	if answers.role == PREFER_NOT:
		answered.add(FIELD_NAME)
	elif answers.role == ROLE_PATIENT and (
		answers.patient_name is not None or answers.patient_name_declined
	):
		answered.add(FIELD_NAME)
	elif answers.role == ROLE_CAREGIVER and (
		answers.patient_name is not None or answers.patient_name_declined
	) and (
		answers.caregiver_name is not None or answers.caregiver_name_declined
	):
		answered.add(FIELD_NAME)
	if answers.surgery_joint == PREFER_NOT or (
		answers.surgery_joint in (JOINT_HIP, JOINT_KNEE)
		and answers.surgery_side is not None
	):
		answered.add(FIELD_SURGERY)
	if answers.surgery_date is not None:
		answered.add(FIELD_SURGERY_DATE)
	if answers.languages:
		answered.add(FIELD_LANGUAGES)
	if answers.education_level is not None:
		answered.add(FIELD_EDUCATION)
	if answers.housing_situation is not None:
		answered.add(FIELD_HOUSING)
	if answers.living_with:
		answered.add(FIELD_LIVING)
	if answers.confide_support is not None:
		answered.add(FIELD_CONFIDE)
	if answers.help_support is not None:
		answered.add(FIELD_HELP_SUPPORT)
	return frozenset(answered)


def onboarding_partial_fields(answers: OnboardingAnswers) -> frozenset[str]:
	"""Return fields that carry memory text from an incomplete question.

	A compound question (currently surgery: joint plus side) can produce useful
	but less specific memory before every part is answered. Such text is worth
	seeding when the field has nothing stored, but it must never replace a
	complete stored answer -- the same guarantee a fully blank field gets.
	"""
	answered = onboarding_answered_fields(answers)
	return frozenset(
		field
		for field in onboarding_memory_contents(answers)
		if field not in answered
	)


def onboarding_cleared_memory_fields(
	answers: OnboardingAnswers,
) -> frozenset[str]:
	"""Return completed fields whose explicit response must not enter memory."""
	cleared: set[str] = set()
	if answers.role == PREFER_NOT:
		cleared.update((FIELD_ROLE, FIELD_NAME))
	elif FIELD_NAME in onboarding_answered_fields(answers) and not _name_memory_text(
		answers
	):
		cleared.add(FIELD_NAME)
	if answers.surgery_joint == PREFER_NOT:
		cleared.add(FIELD_SURGERY)
	if any(value in (DO_NOT_KNOW, PREFER_NOT) for value in answers.languages):
		cleared.add(FIELD_LANGUAGES)
	if answers.education_level in (DO_NOT_KNOW, PREFER_NOT):
		cleared.add(FIELD_EDUCATION)
	if answers.housing_situation in (DO_NOT_KNOW, PREFER_NOT):
		cleared.add(FIELD_HOUSING)
	if PREFER_NOT in answers.living_with:
		cleared.add(FIELD_LIVING)
	if answers.confide_support in (DO_NOT_KNOW, PREFER_NOT):
		cleared.add(FIELD_CONFIDE)
	if answers.help_support in (DO_NOT_KNOW, PREFER_NOT):
		cleared.add(FIELD_HELP_SUPPORT)
	return frozenset(cleared)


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


def onboarding_survey_submitted(
	user_id: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> bool:
	"""Report whether the account has saved the onboarding survey at least once.

	This is the gate signal for patient-facing routes, so it stays a narrow
	existence query rather than reusing `get_onboarding_progress`: it runs on
	every request for a patient account, and none of the per-field progress it
	would otherwise load is relevant to the decision.
	"""
	tables.validate()
	if not _is_hex_id(user_id):
		return False

	def _load(conn) -> bool:
		row = conn.execute(
			sql.SQL(
				"SELECT submitted_at IS NOT NULL FROM {} WHERE user_id = %s"
			).format(sql.Identifier(tables.user_onboarding)),
			(user_id,),
		).fetchone()
		return bool(row[0]) if row is not None else False

	return run_rag_transaction(_load)


def save_onboarding_answers(
	user_id: str,
	answers: OnboardingAnswers,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
	memory_store: PostgresGlobalMemoryStore | None = None,
) -> OnboardingProgress:
	"""Seed/update GlobalMemory for the answered fields and record progress.

	Memory seeding and the progress upsert happen in one transaction so they
	cannot diverge. Each substantive field is mapped to one GlobalMemory item. A
	field already seeded (its `memory_id` recorded in progress and still present
	in memory) is updated in place, so re-submitting never duplicates items, and
	a field left blank is untouched, as is one whose question is only partly
	answered and would otherwise overwrite a complete stored answer with less
	specific text. Role-specific names are the exception: a patient/caregiver
	role change redacts stale name memory unless names for the new role are
	submitted. Explicit non-answers complete the progress field without storing
	that response and redact any prior item. Seeded rows are anchored
	(`deletable=False`) so redaction preserves the durable `memory_id`.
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
	answered_fields = onboarding_answered_fields(answers)
	cleared_fields = onboarding_cleared_memory_fields(answers)
	partial_fields = onboarding_partial_fields(answers)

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
		prior_role_entry = prior_fields.get(FIELD_ROLE)
		prior_role = (
			prior_role_entry.get("value")
			if isinstance(prior_role_entry, dict)
			else None
		)
		role_changed = (
			answers.role in (ROLE_PATIENT, ROLE_CAREGIVER)
			and prior_role in (ROLE_PATIENT, ROLE_CAREGIVER)
			and answers.role != prior_role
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
		for field_key in _ALL_FIELDS:
			content = desired.get(field_key)
			clear_stale_name = field_key == FIELD_NAME and role_changed
			if (
				content is None
				and field_key not in answered_fields
				and not clear_stale_name
			):
				continue
			prior_entry = prior_fields.get(field_key)
			prior_memory_id = (
				prior_entry.get("memory_id")
				if isinstance(prior_entry, dict)
				else None
			)
			memory_id: str | None = None
			if content is None:
				if (
					(field_key in cleared_fields or clear_stale_name)
					and isinstance(prior_memory_id, str)
					and prior_memory_id in existing_ids
				):
					updates.append(
						GlobalMemoryUpdate(
							memory_id=prior_memory_id,
							operation="del",
							content="",
							deletable=False,
						)
					)
					memory_id = prior_memory_id
			elif isinstance(prior_memory_id, str) and prior_memory_id in existing_ids:
				if field_key not in partial_fields:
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
			elif content is not None:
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
			entry: dict[str, Any] = {
				"answered": field_key in answered_fields,
			}
			if memory_id is not None:
				entry["memory_id"] = memory_id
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
	if answers.role == ROLE_CAREGIVER:
		patient_answered = bool(
			answers.patient_name or answers.patient_name_declined
		)
		caregiver_answered = bool(
			answers.caregiver_name or answers.caregiver_name_declined
		)
		if not (patient_answered and caregiver_answered):
			return None
		if answers.patient_name and answers.caregiver_name:
			return (
				f"The patient's name is {answers.patient_name}. "
				f"The user (the caregiver) is named {answers.caregiver_name}."
			)
		if answers.patient_name:
			return f"The patient's name is {answers.patient_name}."
		if answers.caregiver_name:
			return f"The user (the caregiver) is named {answers.caregiver_name}."
		return None
	if answers.role == ROLE_PATIENT and answers.patient_name:
		return f"The patient's name (the user) is {answers.patient_name}."
	return None


def _surgery_memory_text(answers: OnboardingAnswers) -> str | None:
	joint = answers.surgery_joint
	if joint not in (JOINT_HIP, JOINT_KNEE):
		return None
	if answers.surgery_side in (SIDE_LEFT, SIDE_RIGHT):
		return (
			f"The patient is having a {answers.surgery_side} {joint} replacement."
		)
	# A declined or skipped side still leaves the joint worth remembering. A
	# skipped side keeps the question incomplete, so `onboarding_partial_fields`
	# stops this less specific text from overwriting a stored complete answer.
	return f"The patient is having {joint} replacement surgery."


def _languages_memory_text(answers: OnboardingAnswers) -> str | None:
	labels: list[str] = []
	for language in answers.languages:
		if language in (DO_NOT_KNOW, PREFER_NOT):
			return None
		if language == "other":
			if answers.other_language:
				labels.append(answers.other_language)
			continue
		labels.append(
			_LANGUAGE_MEMORY_NAMES.get(language, _LANGUAGE_LABELS[language])
		)
	if not labels:
		return None
	return (
		"The user feels most comfortable speaking with their healthcare "
		f"provider in {_format_list(labels)}."
	)


def _housing_memory_text(answers: OnboardingAnswers) -> str | None:
	value = answers.housing_situation
	if value in (None, DO_NOT_KNOW, PREFER_NOT):
		return None
	if value == "other":
		if not answers.other_housing:
			return None
		return _description_sentence(
			"The user's description of their current housing situation is: ",
			answers.other_housing,
		)
	return _HOUSING_MEMORY_TEXTS[value]


def _living_with_memory_text(answers: OnboardingAnswers) -> str | None:
	if PREFER_NOT in answers.living_with:
		return None
	if "alone" in answers.living_with:
		return "The user lives alone."
	phrases: list[str] = []
	for value in answers.living_with:
		if value != "other":
			phrases.append(_LIVING_WITH_MEMORY_PHRASES[value])
	parts: list[str] = []
	if phrases:
		parts.append(f"The user lives with {_format_list(phrases)}.")
	if answers.other_living_with:
		prefix = (
			"The user also describes living with: "
			if phrases
			else "The user's description of who they live with is: "
		)
		parts.append(
			_description_sentence(
				prefix,
				answers.other_living_with,
			)
		)
	return " ".join(parts) or None


def _support_memory_text(value: str | None, *, kind: str) -> str | None:
	if value not in ("yes", "no"):
		return None
	if kind == "confide":
		return (
			"The user always or sometimes has someone they can confide in."
			if value == "yes"
			else "The user reports having no one they can confide in."
		)
	return (
		"The user always or sometimes has someone they can rely on for help."
		if value == "yes"
		else "The user reports having no one they can rely on for help."
	)


def _format_list(values: list[str]) -> str:
	if len(values) == 1:
		return values[0]
	if len(values) == 2:
		return f"{values[0]} and {values[1]}"
	return f"{', '.join(values[:-1])}, and {values[-1]}"


def _description_sentence(prefix: str, description: str) -> str:
	punctuation = "" if description.endswith((".", "!", "?")) else "."
	return f"{prefix}{description}{punctuation}"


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


def _clean_name(value: Any) -> tuple[str | None, bool]:
	if value is None:
		return None, False
	if not isinstance(value, str):
		raise OnboardingInputError("Name must be text.")
	cleaned = " ".join(value.split())
	if not cleaned:
		return None, False
	if len(cleaned) > _MAX_NAME_LENGTH:
		raise OnboardingInputError(
			f"Name must be at most {_MAX_NAME_LENGTH} characters."
		)
	if cleaned.casefold() == "n/a":
		return None, True
	return cleaned, False


def _clean_other(value: Any, label: str) -> str | None:
	if value is None:
		return None
	if not isinstance(value, str):
		raise OnboardingInputError(f"Invalid {label}.")
	cleaned = " ".join(value.split())
	if not cleaned:
		return None
	if len(cleaned) > _MAX_OTHER_LENGTH:
		raise OnboardingInputError(
			f"{label.capitalize()} must be at most {_MAX_OTHER_LENGTH} characters."
		)
	return cleaned


def _clean_multi_choice(
	raw: Any,
	field_name: str,
	allowed: tuple[str, ...],
	label: str,
) -> tuple[str, ...]:
	if hasattr(raw, "getlist"):
		values = raw.getlist(field_name)
	else:
		value = raw.get(field_name)
		values = value if isinstance(value, (list, tuple)) else [value]
	cleaned: list[str] = []
	for value in values:
		choice = _clean_choice(value, allowed, label)
		if choice is not None and choice not in cleaned:
			cleaned.append(choice)
	return tuple(cleaned)


def _validate_exclusive_multi(
	values: tuple[str, ...],
	*,
	exclusive: tuple[str, ...],
	label: str,
) -> None:
	if len(values) > 1 and any(value in exclusive for value in values):
		raise OnboardingInputError(
			f"Choose {label}, or choose the exclusive response by itself."
		)


def _validate_other(selected: bool, detail: str | None, label: str) -> None:
	if selected and detail is None:
		raise OnboardingInputError(f"Please specify {label}.")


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
	# submitted_at keeps its original value on re-submit via COALESCE, so it
	# records when the user first cleared the gate rather than their latest edit.
	conn.execute(
		sql.SQL(
			"""
			INSERT INTO {} (
				user_id, progress, optional_dismissed, submitted_at,
				created_at, updated_at, caris_version
			)
			VALUES (%s, %s::jsonb, false, now(), now(), now(), %s)
			ON CONFLICT (user_id) DO UPDATE
			SET progress = excluded.progress,
				submitted_at = COALESCE({}.submitted_at, excluded.submitted_at),
				updated_at = now(),
				caris_version = excluded.caris_version
			"""
		).format(
			sql.Identifier(tables.user_onboarding),
			sql.Identifier(tables.user_onboarding),
		),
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
