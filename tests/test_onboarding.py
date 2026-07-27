import json
import re

import pytest
from psycopg import sql

from backend.auth import create_user, delete_user_account
from backend.entrypoint import create_app
from backend.memory import (
	ANCHORED_MEMORY_TOMBSTONE,
	GlobalMemoryStore,
	GlobalMemoryUpdate,
	PostgresGlobalMemoryStore,
)
from backend.onboarding import (
	FIELD_CONFIDE,
	FIELD_EDUCATION,
	FIELD_HOSPITAL,
	FIELD_HELP_SUPPORT,
	FIELD_HOUSING,
	FIELD_LANGUAGES,
	FIELD_LIVING,
	FIELD_NAME,
	FIELD_ROLE,
	FIELD_SURGERY,
	FIELD_SURGERY_DATE,
	NUDGE_AMBER,
	NUDGE_BLUE,
	OnboardingInputError,
	OnboardingProgress,
	backfill_fixed_hospital_onboarding_memory,
	dismiss_onboarding_optional,
	get_onboarding_progress,
	onboarding_answered_fields,
	onboarding_cleared_memory_fields,
	onboarding_memory_contents,
	onboarding_partial_fields,
	onboarding_survey_submitted,
	parse_onboarding_answers,
	save_onboarding_answers,
)
from backend.rag import (
	ObservabilityTableNames,
	RagTableNames,
	connect_rag,
	drop_observability_schema,
	drop_rag_schema,
	initialize_observability_schema,
	run_rag_transaction,
)


TEST_TABLES = RagTableNames(
	documents="test_onboarding_rag_documents",
	document_chunks="test_onboarding_rag_document_chunks",
	document_chunk_embeddings="test_onboarding_rag_document_chunk_embeddings",
	pdf_visual_assets="test_onboarding_pdf_visual_assets",
	rag_logs="test_onboarding_rag_logs",
)
TEST_OBSERVABILITY_TABLES = ObservabilityTableNames(
	users="test_onboarding_users",
	user_profiles="test_onboarding_user_profiles",
	user_emails="test_onboarding_user_emails",
	user_onboarding="test_onboarding_user_onboarding",
	fast_track_users="test_onboarding_fast_track_users",
	user_data_consents="test_onboarding_user_data_consents",
	user_phone_numbers="test_onboarding_user_phone_numbers",
	phone_number_link_attempts="test_onboarding_phone_number_link_attempts",
	user_global_memories="test_onboarding_user_global_memories",
	user_personal_memories="test_onboarding_user_personal_memories",
	simple_chats="test_onboarding_simple_chats",
	simple_chat_titles="test_onboarding_simple_chat_titles",
	simple_chat_summaries="test_onboarding_simple_chat_summaries",
	simple_chat_visible_messages="test_onboarding_simple_chat_visible_messages",
	chat_turn_observations="test_onboarding_chat_turn_observations",
	chat_tool_call_observations="test_onboarding_chat_tool_call_observations",
	chat_rag_retrieval_observations="test_onboarding_chat_rag_retrieval_observations",
	chat_rag_retrieval_chunks="test_onboarding_chat_rag_retrieval_chunks",
	chat_turn_citations="test_onboarding_chat_turn_citations",
	chat_response_claims="test_onboarding_chat_response_claims",
	chat_response_claim_citations="test_onboarding_chat_response_claim_citations",
	chat_turn_notes="test_onboarding_chat_turn_notes",
	chat_turn_evaluations="test_onboarding_chat_turn_evaluations",
	chat_turn_themes="test_onboarding_chat_turn_themes",
	chat_turn_escalations="test_onboarding_chat_turn_escalations",
	voice_call_sessions="test_onboarding_voice_call_sessions",
	voice_call_turns="test_onboarding_voice_call_turns",
	admin_dashboard_preferences="test_onboarding_admin_dashboard_preferences",
)


def _extract_csrf_token(html: bytes) -> str:
	match = re.search(rb'name="csrf_token" value="([^"]+)"', html)
	assert match is not None
	return match.group(1).decode("utf-8")


def _progress(role, fields, dismissed=False) -> OnboardingProgress:
	return OnboardingProgress(
		role=role,
		answered_fields=frozenset(fields),
		optional_dismissed=dismissed,
	)


def _count_onboarding_rows(user_id: str) -> int:
	def _count(conn):
		return conn.execute(
			sql.SQL("SELECT count(*) FROM {} WHERE user_id = %s").format(
				sql.Identifier(TEST_OBSERVABILITY_TABLES.user_onboarding)
			),
			(user_id,),
		).fetchone()

	return run_rag_transaction(_count)[0]


def _submitted_at(user_id: str):
	def _load(conn):
		return conn.execute(
			sql.SQL("SELECT submitted_at FROM {} WHERE user_id = %s").format(
				sql.Identifier(TEST_OBSERVABILITY_TABLES.user_onboarding)
			),
			(user_id,),
		).fetchone()

	row = run_rag_transaction(_load)
	return row[0] if row is not None else None


# ---------------------------------------------------------------------------
# Pure unit tests (no database)
# ---------------------------------------------------------------------------


def test_parse_onboarding_answers_cleans_and_validates() -> None:
	answers = parse_onboarding_answers(
		{
			"role": "patient",
			"patient_name": "  Pat   Lee  ",
			"surgery_joint": "knee",
			"surgery_side": "left",
			"surgery_date": "2026-07-03",
			"languages": ["english", "french"],
			"education_level": "college",
			"housing_situation": "renter",
			"living_with": ["spouse_partner", "children"],
			"confide_support": "yes",
			"help_support": "no",
		}
	)
	assert answers.role == "patient"
	assert answers.patient_name == "Pat Lee"  # whitespace collapsed
	assert answers.surgery_side == "left"
	assert answers.surgery_date == "2026-07-03"
	assert answers.languages == ("english", "french")
	assert answers.living_with == ("spouse_partner", "children")
	assert not answers.is_empty


def test_parse_drops_caregiver_name_for_patient() -> None:
	answers = parse_onboarding_answers(
		{
			"role": "patient",
			"surgery_joint": "hip",
			"surgery_side": "left",
			"caregiver_name": "Someone",
		}
	)
	assert answers.surgery_side == "left"
	assert answers.caregiver_name is None  # only kept for caregiver role


def test_parse_blank_inputs_are_skipped() -> None:
	answers = parse_onboarding_answers({"role": "", "patient_name": "   "})
	assert answers.role is None
	assert answers.patient_name is None
	assert answers.is_empty
	assert parse_onboarding_answers(None).is_empty


@pytest.mark.parametrize(
	"bad",
	[
		{"role": "doctor"},
		{"surgery_joint": "ankle"},
		{"surgery_side": "middle"},
		{"languages": ["klingon"]},
		{"education_level": "doctorate-ish"},
		{"housing_situation": "nomad"},
		{"living_with": ["neighbour"]},
		{"confide_support": "maybe"},
		{"surgery_date": "not-a-date"},
		{"surgery_date": "2026-13-40"},
		{"surgery_date": "1500-01-01"},
		{"patient_name": "x" * 101},
		{"languages": ["english", "prefer_not"]},
		{"living_with": ["alone", "friends_roommates"]},
		{"housing_situation": "other", "other_housing": ""},
	],
)
def test_parse_rejects_invalid_values(bad) -> None:
	with pytest.raises(OnboardingInputError):
		parse_onboarding_answers(bad)


def test_memory_contents_caregiver_phrasing() -> None:
	answers = parse_onboarding_answers(
		{
			"role": "caregiver",
			"patient_name": "Jane",
			"caregiver_name": "John",
			"surgery_joint": "knee",
			"surgery_side": "left",
			"surgery_date": "2026-07-03",
			"languages": ["english", "other"],
			"other_language": "Cree",
			"education_level": "college",
			"housing_situation": "owner",
			"living_with": ["spouse_partner"],
			"confide_support": "yes",
			"help_support": "yes",
		}
	)
	contents = onboarding_memory_contents(answers)
	assert "caregiver" in contents[FIELD_ROLE].lower()
	assert "Jane" in contents[FIELD_NAME] and "John" in contents[FIELD_NAME]
	assert "left knee" in contents[FIELD_SURGERY]
	assert "July 3, 2026" in contents[FIELD_SURGERY_DATE]
	assert "English" in contents[FIELD_LANGUAGES] and "Cree" in contents[FIELD_LANGUAGES]
	assert contents[FIELD_EDUCATION] == (
		"The user reports completing or currently pursuing a college, CEGEP, or "
		"other non-university certificate or diploma."
	)
	assert "owns" in contents[FIELD_HOUSING]
	assert contents[FIELD_LIVING] == "The user lives with a spouse or partner."
	assert "confide" in contents[FIELD_CONFIDE]
	assert "rely on" in contents[FIELD_HELP_SUPPORT]
	assert "Women's College Hospital" in contents[FIELD_HOSPITAL]


def test_memory_contents_patient_skips_unanswered() -> None:
	answers = parse_onboarding_answers(
		{
			"role": "patient",
			"patient_name": "Pat",
			"surgery_joint": "hip",
		}
	)
	contents = onboarding_memory_contents(answers)
	assert "patient" in contents[FIELD_ROLE].lower()
	assert "Pat" in contents[FIELD_NAME]
	assert FIELD_SURGERY_DATE not in contents  # date not provided
	assert FIELD_LIVING not in contents
	assert "Women's College Hospital" in contents[FIELD_HOSPITAL]


def test_joint_without_a_side_is_remembered_but_leaves_the_question_open() -> None:
	answers = parse_onboarding_answers({"surgery_joint": "hip"})

	contents = onboarding_memory_contents(answers)
	assert contents[FIELD_SURGERY] == "The patient is having hip replacement surgery."
	# The joint is worth keeping, but the question is not finished, so the nudge
	# keeps asking and the text must not overwrite a stored left/right answer.
	assert FIELD_SURGERY not in onboarding_answered_fields(answers)
	assert FIELD_SURGERY in onboarding_partial_fields(answers)


def test_declining_the_side_completes_the_surgery_question() -> None:
	answers = parse_onboarding_answers(
		{"surgery_joint": "knee", "surgery_side": "prefer_not"}
	)

	contents = onboarding_memory_contents(answers)
	assert contents[FIELD_SURGERY] == "The patient is having knee replacement surgery."
	assert FIELD_SURGERY in onboarding_answered_fields(answers)
	assert FIELD_SURGERY not in onboarding_partial_fields(answers)
	assert FIELD_SURGERY not in onboarding_cleared_memory_fields(answers)


def test_a_complete_side_is_never_treated_as_partial() -> None:
	answers = parse_onboarding_answers(
		{"surgery_joint": "hip", "surgery_side": "left"}
	)

	assert onboarding_partial_fields(answers) == frozenset()


def test_language_memory_drops_form_only_label_annotations() -> None:
	answers = parse_onboarding_answers({"languages": ["english", "french"]})

	contents = onboarding_memory_contents(answers)
	# "(Canadian official language)" orients someone filling in the picker; it is
	# not durable context and must not reach the chat prompt.
	assert contents[FIELD_LANGUAGES] == (
		"The user feels most comfortable speaking with their healthcare "
		"provider in English and French."
	)


def test_language_memory_keeps_abbreviation_expansions_and_free_text() -> None:
	answers = parse_onboarding_answers(
		{"languages": ["asl", "other"], "other_language": "Ilocano"}
	)

	contents = onboarding_memory_contents(answers)
	assert contents[FIELD_LANGUAGES] == (
		"The user feels most comfortable speaking with their healthcare "
		"provider in ASL (American Sign Language) and Ilocano."
	)


def test_memory_contents_use_standalone_prose_not_display_label_concatenation() -> None:
	answers = parse_onboarding_answers(
		{
			"education_level": "undergraduate",
			"housing_situation": "owner",
			"living_with": ["spouse_partner", "children"],
		}
	)
	contents = onboarding_memory_contents(answers)
	assert contents[FIELD_EDUCATION] == (
		"The user reports having an undergraduate degree or some university "
		"education."
	)
	assert contents[FIELD_HOUSING] == (
		"The user lives in a home that they or their family owns."
	)
	assert contents[FIELD_LIVING] == (
		"The user lives with a spouse or partner and their child or children."
	)


def test_memory_contents_preserve_user_supplied_other_details_as_descriptions() -> None:
	answers = parse_onboarding_answers(
		{
			"housing_situation": "other",
			"other_housing": "A housing co-operative.",
			"living_with": ["siblings", "other"],
			"other_living_with": "My cousin Sam.",
		}
	)
	contents = onboarding_memory_contents(answers)
	assert contents[FIELD_HOUSING] == (
		"The user's description of their current housing situation is: "
		"A housing co-operative."
	)
	assert contents[FIELD_LIVING] == (
		"The user lives with their siblings. "
		"The user also describes living with: My cousin Sam."
	)

	other_only = onboarding_memory_contents(
		parse_onboarding_answers(
			{
				"living_with": ["other"],
				"other_living_with": "My cousin Sam.",
			}
		)
	)
	assert other_only[FIELD_LIVING] == (
		"The user's description of who they live with is: My cousin Sam."
	)


def test_nonanswers_complete_questions_without_becoming_memory() -> None:
	answers = parse_onboarding_answers(
		{
			"role": "prefer_not",
			"surgery_joint": "prefer_not",
			"languages": ["do_not_know"],
			"education_level": "prefer_not",
			"housing_situation": "do_not_know",
			"living_with": ["prefer_not"],
			"confide_support": "prefer_not",
			"help_support": "do_not_know",
		}
	)
	contents = onboarding_memory_contents(answers)
	assert contents == {
		FIELD_HOSPITAL: "The patient's surgery is at Women's College Hospital."
	}
	assert onboarding_answered_fields(answers) == frozenset(
		{
			FIELD_ROLE,
			FIELD_NAME,
			FIELD_SURGERY,
			FIELD_HOSPITAL,
			FIELD_LANGUAGES,
			FIELD_EDUCATION,
			FIELD_HOUSING,
			FIELD_LIVING,
			FIELD_CONFIDE,
			FIELD_HELP_SUPPORT,
		}
	)


def test_name_na_counts_as_answered_without_memory() -> None:
	answers = parse_onboarding_answers({"role": "patient", "patient_name": " n/A "})
	assert answers.patient_name is None
	assert answers.patient_name_declined
	assert FIELD_NAME in onboarding_answered_fields(answers)
	assert FIELD_NAME not in onboarding_memory_contents(answers)


def test_memory_contents_always_seeds_fixed_hospital() -> None:
	contents = onboarding_memory_contents(parse_onboarding_answers({}))
	assert contents == {
		FIELD_HOSPITAL: "The patient's surgery is at Women's College Hospital."
	}


def test_nudge_state_matrix() -> None:
	assert _progress(None, []).nudge_state == NUDGE_AMBER
	assert _progress("patient", ["role"]).nudge_state == NUDGE_AMBER
	assert _progress("patient", ["role", "name"]).nudge_state == NUDGE_BLUE
	assert _progress("patient", ["role", "name"], dismissed=True).nudge_state is None
	full = [
		"role", "name", "surgery", "hospital", "surgery_date", "languages",
		"education", "housing", "living", "confide", "help_support",
	]
	assert _progress("patient", full).nudge_state is None


def test_in_memory_anchored_delete_tombstones() -> None:
	user_id = "a" * 64
	store = GlobalMemoryStore()
	store.apply_updates(
		user_id,
		(
			GlobalMemoryUpdate(
				memory_id="1234abcd",
				operation="new",
				content="The patient's name is Pat.",
				deletable=False,
			),
			GlobalMemoryUpdate(
				memory_id="deadbeef",
				operation="new",
				content="Temporary ordinary memory.",
			),
		),
	)

	items = store.apply_updates(
		user_id,
		(
			GlobalMemoryUpdate(
				memory_id="1234abcd",
				operation="del",
				content="",
			),
			GlobalMemoryUpdate(
				memory_id="deadbeef",
				operation="del",
				content="",
			),
		),
	)

	assert [(item.memory_id, item.content, item.deletable) for item in items] == [
		("1234abcd", ANCHORED_MEMORY_TOMBSTONE, False)
	]


# ---------------------------------------------------------------------------
# Live database tests
# ---------------------------------------------------------------------------


def test_save_get_and_nudge_progression_live_tables() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		user = create_user(
			"patient", "correct horse battery staple", "user", TEST_OBSERVABILITY_TABLES
		)

		# No onboarding yet: core facts missing -> amber.
		assert (
			get_onboarding_progress(user.user_id, TEST_OBSERVABILITY_TABLES).nudge_state
			== NUDGE_AMBER
		)

		# Saving the core facts seeds memory and relaxes the nudge to blue.
		save_onboarding_answers(
			user.user_id,
			parse_onboarding_answers({"role": "patient", "patient_name": "Pat Lee"}),
			TEST_OBSERVABILITY_TABLES,
		)
		progress = get_onboarding_progress(user.user_id, TEST_OBSERVABILITY_TABLES)
		assert progress.role == "patient"
		assert progress.core_complete and not progress.all_complete
		assert progress.nudge_state == NUDGE_BLUE

		store = PostgresGlobalMemoryStore(tables=TEST_OBSERVABILITY_TABLES)
		contents = [item.content for item in store.load(user.user_id)]
		assert any("Pat Lee" in c for c in contents)
		assert any("patient" in c.lower() for c in contents)
		assert any("Women's College Hospital" in c for c in contents)
		assert all(not item.deletable for item in store.load(user.user_id))

		# Filling in the optional facts completes onboarding -> no nudge.
		save_onboarding_answers(
			user.user_id,
			parse_onboarding_answers(
				{
					"surgery_joint": "knee",
					"surgery_side": "left",
					"surgery_date": "2026-07-03",
					"languages": ["english"],
					"education_level": "college",
					"housing_situation": "renter",
					"living_with": ["alone"],
					"confide_support": "yes",
					"help_support": "yes",
				}
			),
			TEST_OBSERVABILITY_TABLES,
		)
		final = get_onboarding_progress(user.user_id, TEST_OBSERVABILITY_TABLES)
		assert final.all_complete
		assert final.nudge_state is None
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_a_blank_submit_clears_the_gate_and_keeps_its_first_timestamp_live_tables() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		user = create_user(
			"patient", "correct horse battery staple", "user", TEST_OBSERVABILITY_TABLES
		)

		assert not onboarding_survey_submitted(
			user.user_id, TEST_OBSERVABILITY_TABLES
		)

		# Declining every question is a valid submission: the gate asks for the
		# form to be saved, not for any particular answer.
		save_onboarding_answers(
			user.user_id,
			parse_onboarding_answers({}),
			TEST_OBSERVABILITY_TABLES,
		)
		assert onboarding_survey_submitted(user.user_id, TEST_OBSERVABILITY_TABLES)
		first_submitted_at = _submitted_at(user.user_id)
		assert first_submitted_at is not None

		# The core facts are still unanswered, so the nudge stays amber even
		# though the account is now past the gate.
		assert (
			get_onboarding_progress(user.user_id, TEST_OBSERVABILITY_TABLES).nudge_state
			== NUDGE_AMBER
		)

		# A later edit is not a second submission; the recorded time is the first.
		save_onboarding_answers(
			user.user_id,
			parse_onboarding_answers({"role": "patient", "patient_name": "Pat Lee"}),
			TEST_OBSERVABILITY_TABLES,
		)
		assert _submitted_at(user.user_id) == first_submitted_at
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_dismissing_the_optional_follow_up_does_not_clear_the_gate_live_tables() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		user = create_user(
			"patient", "correct horse battery staple", "user", TEST_OBSERVABILITY_TABLES
		)

		# Dismissal creates the onboarding row, which is exactly why row existence
		# cannot stand in for a submitted survey.
		dismiss_onboarding_optional(user.user_id, TEST_OBSERVABILITY_TABLES)
		assert _count_onboarding_rows(user.user_id) == 1
		assert _submitted_at(user.user_id) is None
		assert not onboarding_survey_submitted(
			user.user_id, TEST_OBSERVABILITY_TABLES
		)

		# Saving afterwards clears the gate without disturbing the dismissal.
		save_onboarding_answers(
			user.user_id,
			parse_onboarding_answers({}),
			TEST_OBSERVABILITY_TABLES,
		)
		assert onboarding_survey_submitted(user.user_id, TEST_OBSERVABILITY_TABLES)
		assert get_onboarding_progress(
			user.user_id, TEST_OBSERVABILITY_TABLES
		).optional_dismissed
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_legacy_progress_rows_are_backfilled_past_the_gate_live_tables() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		completed = create_user(
			"completed", "correct horse battery staple", "user", TEST_OBSERVABILITY_TABLES
		)
		dismissed = create_user(
			"dismissed", "correct horse battery staple", "user", TEST_OBSERVABILITY_TABLES
		)
		save_onboarding_answers(
			completed.user_id,
			parse_onboarding_answers({"role": "patient", "patient_name": "Pat Lee"}),
			TEST_OBSERVABILITY_TABLES,
		)
		dismiss_onboarding_optional(dismissed.user_id, TEST_OBSERVABILITY_TABLES)

		# Reproduce rows as they existed before submitted_at was introduced, then
		# re-run schema initialization so the real migration backfills them.
		def _drop_submitted_at(conn) -> None:
			conn.execute(
				sql.SQL("UPDATE {} SET submitted_at = NULL").format(
					sql.Identifier(TEST_OBSERVABILITY_TABLES.user_onboarding)
				)
			)

		run_rag_transaction(_drop_submitted_at)
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)

		# An account that had really filled the survey is not sent back through the
		# gate; one that only dismissed the follow-up still has to submit it.
		assert onboarding_survey_submitted(
			completed.user_id, TEST_OBSERVABILITY_TABLES
		)
		assert not onboarding_survey_submitted(
			dismissed.user_id, TEST_OBSERVABILITY_TABLES
		)
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_backfill_fixed_hospital_memory_for_legacy_rows_live_tables() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		user = create_user(
			"patient", "correct horse battery staple", "user", TEST_OBSERVABILITY_TABLES
		)
		store = PostgresGlobalMemoryStore(tables=TEST_OBSERVABILITY_TABLES)
		store.apply_updates(
			user.user_id,
			(
				GlobalMemoryUpdate(
					memory_id="11111111",
					operation="new",
					content="The user is the patient.",
					deletable=False,
				),
			),
		)
		legacy_progress = {
			"fields": {
				FIELD_ROLE: {
					"answered": True,
					"memory_id": "11111111",
					"value": "patient",
				}
			}
		}

		def _insert_legacy_row(conn) -> None:
			conn.execute(
				sql.SQL(
					"""
					INSERT INTO {} (
						user_id, progress, optional_dismissed, created_at, updated_at, caris_version
					)
					VALUES (%s, %s::jsonb, false, now(), now(), 'legacy-test')
					"""
				).format(sql.Identifier(TEST_OBSERVABILITY_TABLES.user_onboarding)),
				(user.user_id, json.dumps(legacy_progress)),
			)

		run_rag_transaction(_insert_legacy_row)

		backfilled_count = backfill_fixed_hospital_onboarding_memory(
			TEST_OBSERVABILITY_TABLES
		)
		second_backfilled_count = backfill_fixed_hospital_onboarding_memory(
			TEST_OBSERVABILITY_TABLES
		)

		assert backfilled_count == 1
		assert second_backfilled_count == 0

		items = store.load(user.user_id)
		hospital_items = [
			item for item in items if "Women's College Hospital" in item.content
		]
		assert len(hospital_items) == 1
		assert not hospital_items[0].deletable
		progress = get_onboarding_progress(user.user_id, TEST_OBSERVABILITY_TABLES)
		assert FIELD_HOSPITAL in progress.answered_fields
		# The fixed hospital item must not satisfy missing role/name core fields.
		assert progress.nudge_state == NUDGE_AMBER
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_backfill_reuses_existing_fixed_hospital_memory_live_tables() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		user = create_user(
			"patient", "correct horse battery staple", "user", TEST_OBSERVABILITY_TABLES
		)
		store = PostgresGlobalMemoryStore(tables=TEST_OBSERVABILITY_TABLES)
		store.apply_updates(
			user.user_id,
			(
				GlobalMemoryUpdate(
					memory_id="22222222",
					operation="new",
					content="The patient's surgery is at Women's College Hospital.",
				),
			),
		)

		def _insert_legacy_row(conn) -> None:
			conn.execute(
				sql.SQL(
					"""
					INSERT INTO {} (
						user_id, progress, optional_dismissed, created_at, updated_at, caris_version
					)
					VALUES (%s, '{{}}'::jsonb, false, now(), now(), 'legacy-test')
					"""
				).format(sql.Identifier(TEST_OBSERVABILITY_TABLES.user_onboarding)),
				(user.user_id,),
			)

		run_rag_transaction(_insert_legacy_row)

		backfilled_count = backfill_fixed_hospital_onboarding_memory(
			TEST_OBSERVABILITY_TABLES
		)
		assert backfilled_count == 1

		items = store.load(user.user_id)
		hospital_items = [
			item for item in items if "Women's College Hospital" in item.content
		]
		assert [(item.memory_id, item.deletable) for item in hospital_items] == [
			("22222222", False)
		]
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_resubmit_updates_memory_in_place_live_tables() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		user = create_user(
			"patient", "correct horse battery staple", "user", TEST_OBSERVABILITY_TABLES
		)
		store = PostgresGlobalMemoryStore(tables=TEST_OBSERVABILITY_TABLES)

		save_onboarding_answers(
			user.user_id,
			parse_onboarding_answers(
				{"role": "patient", "patient_name": "Pat Lee", "surgery_date": "2026-07-03"}
			),
			TEST_OBSERVABILITY_TABLES,
		)
		items_before = store.load(user.user_id)
		date_items = [i for i in items_before if "scheduled for" in i.content]
		assert len(date_items) == 1
		assert "July 3, 2026" in date_items[0].content

		# Re-submitting only the date updates the same item -- no duplicate, and the
		# untouched role/name items are preserved.
		save_onboarding_answers(
			user.user_id,
			parse_onboarding_answers({"surgery_date": "2026-08-15"}),
			TEST_OBSERVABILITY_TABLES,
		)
		items_after = store.load(user.user_id)
		date_items_after = [i for i in items_after if "scheduled for" in i.content]
		assert len(date_items_after) == 1
		assert "August 15, 2026" in date_items_after[0].content
		assert len(items_after) == len(items_before)  # updated in place, none added
		assert any("Pat Lee" in i.content for i in items_after)
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_resubmit_with_joint_but_blank_side_preserves_prior_surgery_memory_live_tables() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		user = create_user(
			"patient", "correct horse battery staple", "user", TEST_OBSERVABILITY_TABLES
		)
		store = PostgresGlobalMemoryStore(tables=TEST_OBSERVABILITY_TABLES)

		save_onboarding_answers(
			user.user_id,
			parse_onboarding_answers(
				{"surgery_joint": "hip", "surgery_side": "left"}
			),
			TEST_OBSERVABILITY_TABLES,
		)
		before = next(
			item
			for item in store.load(user.user_id)
			if "left hip replacement" in item.content
		)

		# Joint and side are one survey question. Leaving only the dependent side
		# blank must preserve the prior complete answer, like every other blank field.
		save_onboarding_answers(
			user.user_id,
			parse_onboarding_answers({"surgery_joint": "hip"}),
			TEST_OBSERVABILITY_TABLES,
		)
		after = next(
			item
			for item in store.load(user.user_id)
			if item.memory_id == before.memory_id
		)
		assert after.content == before.content
		assert "left hip replacement" in after.content
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_switching_role_with_blank_names_redacts_stale_name_memory_live_tables() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		user = create_user(
			"patient", "correct horse battery staple", "user", TEST_OBSERVABILITY_TABLES
		)
		store = PostgresGlobalMemoryStore(tables=TEST_OBSERVABILITY_TABLES)

		save_onboarding_answers(
			user.user_id,
			parse_onboarding_answers(
				{"role": "patient", "patient_name": "Pat Lee"}
			),
			TEST_OBSERVABILITY_TABLES,
		)
		before = next(
			item for item in store.load(user.user_id) if "Pat Lee" in item.content
		)

		progress = save_onboarding_answers(
			user.user_id,
			parse_onboarding_answers({"role": "caregiver"}),
			TEST_OBSERVABILITY_TABLES,
		)
		after = {
			item.memory_id: item.content for item in store.load(user.user_id)
		}
		assert after[before.memory_id] == ANCHORED_MEMORY_TOMBSTONE
		assert progress.role == "caregiver"
		assert FIELD_NAME not in progress.answered_fields
		assert not progress.core_complete
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_switching_role_with_new_names_updates_name_memory_in_place_live_tables() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		user = create_user(
			"patient", "correct horse battery staple", "user", TEST_OBSERVABILITY_TABLES
		)
		store = PostgresGlobalMemoryStore(tables=TEST_OBSERVABILITY_TABLES)

		save_onboarding_answers(
			user.user_id,
			parse_onboarding_answers(
				{"role": "patient", "patient_name": "Pat Lee"}
			),
			TEST_OBSERVABILITY_TABLES,
		)
		before = next(
			item for item in store.load(user.user_id) if "Pat Lee" in item.content
		)

		# Supplying the names the new role needs is the ordinary update path: the
		# redaction safeguard must not fire, so the same anchored row is rewritten
		# rather than tombstoned or duplicated.
		progress = save_onboarding_answers(
			user.user_id,
			parse_onboarding_answers(
				{
					"role": "caregiver",
					"patient_name": "Pat Lee",
					"caregiver_name": "Jo Rivera",
				}
			),
			TEST_OBSERVABILITY_TABLES,
		)

		items = store.load(user.user_id)
		after = {item.memory_id: item.content for item in items}
		assert after[before.memory_id] == (
			"The patient's name is Pat Lee. "
			"The user (the caregiver) is named Jo Rivera."
		)
		assert ANCHORED_MEMORY_TOMBSTONE not in after.values()
		assert sum("Pat Lee" in item.content for item in items) == 1
		assert progress.role == "caregiver"
		assert FIELD_NAME in progress.answered_fields
		assert progress.core_complete
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_joint_without_a_side_seeds_memory_when_nothing_is_stored_live_tables() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		user = create_user(
			"patient", "correct horse battery staple", "user", TEST_OBSERVABILITY_TABLES
		)
		store = PostgresGlobalMemoryStore(tables=TEST_OBSERVABILITY_TABLES)

		# The complement of the no-overwrite guarantee: with nothing stored there
		# is no complete answer to protect, so a volunteered joint is kept even
		# though the question stays open until the side is given.
		progress = save_onboarding_answers(
			user.user_id,
			parse_onboarding_answers({"surgery_joint": "hip"}),
			TEST_OBSERVABILITY_TABLES,
		)
		seeded = next(
			item for item in store.load(user.user_id) if "hip replacement" in item.content
		)
		assert seeded.content == "The patient is having hip replacement surgery."
		assert FIELD_SURGERY not in progress.answered_fields

		# Completing the side later refines that same anchored row in place.
		progress = save_onboarding_answers(
			user.user_id,
			parse_onboarding_answers(
				{"surgery_joint": "hip", "surgery_side": "left"}
			),
			TEST_OBSERVABILITY_TABLES,
		)
		items = store.load(user.user_id)
		after = {item.memory_id: item.content for item in items}
		assert after[seeded.memory_id] == (
			"The patient is having a left hip replacement."
		)
		assert sum("hip replacement" in item.content for item in items) == 1
		assert FIELD_SURGERY in progress.answered_fields
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_anchored_delete_then_resubmit_updates_same_memory_live_tables() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		user = create_user(
			"patient", "correct horse battery staple", "user", TEST_OBSERVABILITY_TABLES
		)
		store = PostgresGlobalMemoryStore(tables=TEST_OBSERVABILITY_TABLES)

		save_onboarding_answers(
			user.user_id,
			parse_onboarding_answers({"role": "patient", "patient_name": "Pat Lee"}),
			TEST_OBSERVABILITY_TABLES,
		)
		name_item = next(
			item for item in store.load(user.user_id) if "Pat Lee" in item.content
		)
		assert not name_item.deletable

		store.apply_updates(
			user.user_id,
			(
				GlobalMemoryUpdate(
					memory_id=name_item.memory_id,
					operation="del",
					content="",
				),
			),
		)
		after_delete = store.load(user.user_id)
		tombstoned = [
			item for item in after_delete if item.memory_id == name_item.memory_id
		]
		assert len(tombstoned) == 1
		assert tombstoned[0].content == ANCHORED_MEMORY_TOMBSTONE
		assert not tombstoned[0].deletable

		save_onboarding_answers(
			user.user_id,
			parse_onboarding_answers(
				{"role": "patient", "patient_name": "Patricia Lee"}
			),
			TEST_OBSERVABILITY_TABLES,
		)
		after_resubmit = store.load(user.user_id)
		updated = [
			item for item in after_resubmit if item.memory_id == name_item.memory_id
		]
		assert len(updated) == 1
		assert "Patricia Lee" in updated[0].content
		assert not updated[0].deletable
		assert sum("Patricia Lee" in item.content for item in after_resubmit) == 1
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_explicit_nonanswers_redact_prior_memory_and_complete_fields_live_tables() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		user = create_user(
			"patient", "correct horse battery staple", "user", TEST_OBSERVABILITY_TABLES
		)
		store = PostgresGlobalMemoryStore(tables=TEST_OBSERVABILITY_TABLES)
		save_onboarding_answers(
			user.user_id,
			parse_onboarding_answers(
				{
					"role": "patient",
					"patient_name": "Pat Lee",
					"languages": ["english"],
				}
			),
			TEST_OBSERVABILITY_TABLES,
		)
		before = store.load(user.user_id)
		name_id = next(item.memory_id for item in before if "Pat Lee" in item.content)
		language_id = next(
			item.memory_id for item in before if "comfortable speaking" in item.content
		)

		progress = save_onboarding_answers(
			user.user_id,
			parse_onboarding_answers(
				{
					"role": "patient",
					"patient_name": "N/A",
					"languages": ["prefer_not"],
				}
			),
			TEST_OBSERVABILITY_TABLES,
		)
		after = {item.memory_id: item.content for item in store.load(user.user_id)}
		assert after[name_id] == ANCHORED_MEMORY_TOMBSTONE
		assert after[language_id] == ANCHORED_MEMORY_TOMBSTONE
		assert progress.core_complete
		assert FIELD_LANGUAGES in progress.answered_fields
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_dismiss_optional_persists_and_cascade_on_delete_live_tables() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		user = create_user(
			"patient", "correct horse battery staple", "user", TEST_OBSERVABILITY_TABLES
		)

		# Dismissing while core facts are still missing does not hide the amber nudge.
		dismiss_onboarding_optional(user.user_id, TEST_OBSERVABILITY_TABLES)
		assert (
			get_onboarding_progress(user.user_id, TEST_OBSERVABILITY_TABLES).nudge_state
			== NUDGE_AMBER
		)

		# Once the core facts are saved, the prior dismissal suppresses the blue nudge
		# rather than re-showing it.
		save_onboarding_answers(
			user.user_id,
			parse_onboarding_answers({"role": "patient", "patient_name": "Pat Lee"}),
			TEST_OBSERVABILITY_TABLES,
		)
		progress = get_onboarding_progress(user.user_id, TEST_OBSERVABILITY_TABLES)
		assert progress.core_complete
		assert progress.optional_dismissed
		assert progress.nudge_state is None

		# Deleting the account cascades the onboarding row away.
		assert _count_onboarding_rows(user.user_id) == 1
		delete_user_account(user.user_id, TEST_OBSERVABILITY_TABLES)
		assert _count_onboarding_rows(user.user_id) == 0
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_onboarding_nudge_flow_end_to_end_live_tables() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		app = create_app(
			auth_enabled=True,
			observability_tables=TEST_OBSERVABILITY_TABLES,
			rag_tables=TEST_TABLES,
		)
		with app.test_client() as client:
			signup_csrf = _extract_csrf_token(client.get("/signup").data)
			client.post(
				"/signup",
				data={
					"username": "new_patient",
					"password": "correct horse battery staple",
					"confirm_password": "correct horse battery staple",
					"csrf_token": signup_csrf,
				},
			)
			agree_csrf = _extract_csrf_token(client.get("/agree").data)
			client.post(
				"/agree", json={"agree": True}, headers={"X-CSRF-Token": agree_csrf}
			)

			# Fresh patient account: /home is gated until the survey is submitted.
			gated_home = client.get("/home")
			assert gated_home.status_code == 303
			assert gated_home.headers["Location"] == "/onboarding"

			# The onboarding form renders and an entirely blank submit clears the
			# gate, because the gate requires the form to be seen, not answered.
			onboarding_page = client.get("/onboarding")
			assert onboarding_page.status_code == 200
			assert b'name="role"' in onboarding_page.data
			blank_save = client.post(
				"/onboarding",
				data={"csrf_token": _extract_csrf_token(onboarding_page.data)},
			)
			assert blank_save.status_code == 303

			# Past the gate with the core facts still missing: the amber nudge
			# remains reachable and keeps asking for them.
			home_amber = client.get("/home")
			assert home_amber.status_code == 200
			assert b"onboarding-nudge-amber" in home_amber.data

			# Posting the core facts redirects home.
			onboarding_page = client.get("/onboarding")
			onboarding_csrf = _extract_csrf_token(onboarding_page.data)
			save_response = client.post(
				"/onboarding",
				data={
					"role": "patient",
					"patient_name": "Pat Lee",
					"csrf_token": onboarding_csrf,
				},
			)
			assert save_response.status_code == 303
			assert save_response.headers["Location"].startswith("/home")

			# Core saved, optional remaining: the blue (dismissable) nudge shows.
			home_blue = client.get("/home")
			assert b"onboarding-nudge-amber" not in home_blue.data
			assert b"Don't ask about the rest" in home_blue.data

			# Dismissing the optional follow-up clears the onboarding nudge.
			dismiss_csrf = _extract_csrf_token(home_blue.data)
			dismiss_response = client.post(
				"/onboarding/dismiss", data={"csrf_token": dismiss_csrf}
			)
			assert dismiss_response.status_code == 303
			home_done = client.get("/home")
			assert b"onboarding-nudge" not in home_done.data
			# The email nudge is commented out of templates/home.html, so it stays
			# absent even in the state that would otherwise surface it. Restoring
			# the banner should make this assertion fail and be reinstated as the
			# nudge-precedence check it used to be.
			assert b"email-nudge" not in home_blue.data
			assert b"email-nudge" not in home_done.data
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)
