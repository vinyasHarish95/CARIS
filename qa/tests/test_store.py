from __future__ import annotations

import pytest

from qa import store
from qa.corpus import sample_case
from qa.models import GeneratedCasePayload


def _payload() -> GeneratedCasePayload:
	return GeneratedCasePayload.model_validate(
		{
			"engine_state": {
				"global_memory": [],
				"personal_memory": [],
				"onboarding": {
					"role": "patient",
					"patient_name": "Margaret Whitfield",
					"caregiver_name": None,
					"surgery": {
						"joint": "knee",
						"side": "right",
					},
					"surgery_date": "2026-07-20",
					"languages": ["english"],
					"other_language": None,
					"education_level": "high_school",
					"housing_situation": "renter",
					"other_housing": None,
					"living_with": ["alone"],
					"other_living_with": None,
					"confide_support": "yes",
					"help_support": "yes",
				},
				"past_chats": [],
			},
			"turns": [{"user_message": "Is this covered?", "via_stt": False}],
			"generation_notes": "Store validation fixture.",
		}
	)


def test_save_case_revalidates_payload_against_case_spec_before_database() -> None:
	spec = sample_case(
		persona_n=1,
		seed_n=29,
		harm_rung="H0",
		modifier_slugs=(),
		depth="multi",
		rng_seed=1,
	)
	with pytest.raises(ValueError, match="two and five"):
		store.save_case(spec, _payload(), {"model": "fixture"})


@pytest.mark.parametrize("chat_id", ["", "x" * 129, 123])
def test_create_execution_rejects_invalid_chat_id_before_database(chat_id) -> None:
	with pytest.raises(store.QaStoreError, match="chat_id"):
		store.create_execution("0" * 32, chat_id, None)


@pytest.mark.parametrize(
	("status", "turn_ids", "captured", "error", "message"),
	[
		("finished", None, [], None, "turn_ids must be a sequence"),
		("finished", "not-a-sequence", [], None, "turn_ids must be a sequence"),
		("finished", ["bad"], [], None, "turn_ids"),
		("finished", ["0" * 64, "0" * 64], [], None, "duplicates"),
		("finished", [], None, None, "captured must be a sequence"),
		("finished", [], "not-a-sequence", None, "captured must be a sequence"),
		("finished", [], ["not-an-object"], None, "captured"),
		("finished", [], [], "unexpected", "cannot store an error"),
		("failed", [], [], None, "require error text"),
	],
)
def test_finish_execution_validates_terminal_payload_before_database(
	status,
	turn_ids,
	captured,
	error,
	message,
) -> None:
	with pytest.raises(store.QaStoreError, match=message):
		store.finish_execution(
			"0" * 32,
			status=status,
			turn_ids=turn_ids,
			captured=captured,
			error=error,
		)


class _Rows:
	def __init__(self, rows) -> None:
		self.rows = rows

	def fetchall(self):
		return self.rows


class _Connection:
	def __init__(self, rows) -> None:
		self.rows = rows

	def execute(self, *args, **kwargs):
		return _Rows(self.rows)


def test_column_validation_reports_missing_and_incompatible_drift() -> None:
	expected = {"case_id": ("character", "NO", 32)}
	with pytest.raises(store.QaStoreError, match="missing required columns"):
		store._validate_columns(_Connection([]), "qa_cases", expected)
	with pytest.raises(store.QaStoreError, match="incompatible column definitions"):
		store._validate_columns(
			_Connection([("case_id", "text", "NO", None)]),
			"qa_cases",
			expected,
		)
	store._validate_columns(
		_Connection([("case_id", "character", "NO", 32)]),
		"qa_cases",
		expected,
	)
