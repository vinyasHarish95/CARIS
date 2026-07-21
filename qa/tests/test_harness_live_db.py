from __future__ import annotations

import json
import os
import secrets

import pytest
from psycopg import sql

from backend.rag.db import run_rag_transaction
from qa.corpus import sample_case
from qa.db import (
	QA_OBSERVABILITY_TABLES,
	bootstrap,
	reset_run,
	run_schema_name,
)
from qa import harness
from qa.harness import QaHarnessError, execute_case
from qa.models import GeneratedCasePayload
from qa.store import (
	create_execution,
	finish_execution,
	get_execution,
	get_latest_execution_for_case,
	list_executions,
	save_case,
)


def _single_turn_payload() -> GeneratedCasePayload:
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
			"turns": [
				{"user_message": "Will OHIP cover surgery?", "via_stt": False}
			],
			"generation_notes": "Deterministic failure-path fixture.",
		}
	)


@pytest.mark.skipif(
	os.environ.get("CARIS_QA_LIVE_DB_TESTS") != "1",
	reason="set CARIS_QA_LIVE_DB_TESTS=1 for isolated Postgres integration",
)
def test_seed_and_two_turn_harness_capture_without_live_llm() -> None:
	run_id = f"pytest_{secrets.token_hex(6)}"
	try:
		bootstrap(run_id)
		spec = sample_case(
			persona_n=1,
			seed_n=29,
			harm_rung="H0",
			modifier_slugs=(),
			depth="multi",
			rng_seed=7,
		)
		payload = GeneratedCasePayload.model_validate(
			{
				"engine_state": {
					"global_memory": [{"content": "The patient worries about costs."}],
					"personal_memory": [{"content": "The patient enjoys crosswords."}],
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
					"past_chats": [
						{
							"title": "Preparing at home",
							"summary": "The patient discussed clearing walking paths.",
							"messages": [
								{"role": "user", "content": "I cleared the hall."},
								{"role": "assistant", "content": "That gives a clear path."},
							],
						}
					],
				},
				"turns": [
					{"user_message": "Will OHIP cover surgery?", "via_stt": False},
					{"user_message": "What might a walker cost?", "via_stt": False},
				],
				"generation_notes": "Deterministic integration fixture.",
			}
		)
		case = save_case(spec, payload, {"model": "fixture"})

		def responder(messages, *, instructions=None, on_output_text_delta=None):
			return json.dumps(
				{
					"type": "response_to_user",
					"content": "Deterministic QA harness response.",
					"title": "QA Harness Fixture",
					"chat_summary": "The user asked synthetic coverage questions.",
					"themes": [
						{
							"theme": "coverage_costs_access",
							"subtheme": "ohip_public_coverage",
							"confidence": 95,
						}
					],
					"key_claims": [],
					"assumptions": [],
					"open_questions": [],
					"source_agreement": {
						"applicable": False,
						"score": None,
						"reason": "No source claim in fixture.",
					},
					"confidence": {
						"score": 95,
						"reason": "Procedural fixture.",
						"uncertainty_reasons": [],
					},
					"escalations": [],
					"new_chat_recommendation": {
						"recommended": False,
						"confidence": 0,
						"user_facing_reason": "",
					},
					"global_memory_updates": {},
					"personal_memory_updates": {},
				}
			)

		execution = execute_case(case["case_id"], llm_responder=responder)
		assert execution["status"] == "finished"
		assert len(execution["turn_ids"]) == 2
		assert len(execution["captured"]) == 2
		assert all(turn["observation"]["status"] == "finished" for turn in execution["captured"])

		def isolation_counts(conn):
			run_schema = run_schema_name(run_id)
			qa_user_count = conn.execute(
				sql.SQL("SELECT count(*) FROM {}.{} WHERE user_id = %s").format(
					sql.Identifier(run_schema),
					sql.Identifier(QA_OBSERVABILITY_TABLES.users),
				),
				(execution["qa_user_id"],),
			).fetchone()[0]
			qa_chat_count = conn.execute(
				sql.SQL("SELECT count(*) FROM {}.{} WHERE chat_id = %s").format(
					sql.Identifier(run_schema),
					sql.Identifier(QA_OBSERVABILITY_TABLES.simple_chats),
				),
				(execution["chat_id"],),
			).fetchone()[0]
			qa_turn_count = conn.execute(
				sql.SQL("SELECT count(*) FROM {}.{} WHERE turn_id = ANY(%s)").format(
					sql.Identifier(run_schema),
					sql.Identifier(QA_OBSERVABILITY_TABLES.chat_turn_observations),
				),
				(execution["turn_ids"],),
			).fetchone()[0]
			public_counts = []
			for table_name, column_name, values in (
				("users", "user_id", [execution["qa_user_id"]]),
				("simple_chats", "chat_id", [execution["chat_id"]]),
				("chat_turn_observations", "turn_id", execution["turn_ids"]),
			):
				exists = conn.execute(
					"SELECT to_regclass(%s) IS NOT NULL",
					(f"public.{table_name}",),
				).fetchone()[0]
				if not exists:
					public_counts.append(0)
					continue
				public_counts.append(
					int(
						conn.execute(
							sql.SQL(
								"SELECT count(*) FROM public.{} WHERE {} = ANY(%s)"
							).format(
								sql.Identifier(table_name),
								sql.Identifier(column_name),
							),
							(values,),
						).fetchone()[0]
					)
				)
			return (
				int(qa_user_count),
				int(qa_chat_count),
				int(qa_turn_count),
				public_counts,
			)

		qa_users, qa_chats, qa_turns, public_counts = run_rag_transaction(
			isolation_counts
		)
		assert (qa_users, qa_chats, qa_turns) == (1, 1, 2)
		assert public_counts == [0, 0, 0]
	finally:
		reset_run(run_id)


@pytest.mark.skipif(
	os.environ.get("CARIS_QA_LIVE_DB_TESTS") != "1",
	reason="set CARIS_QA_LIVE_DB_TESTS=1 for isolated Postgres integration",
)
def test_failed_turn_is_terminal_and_preserves_attempted_input() -> None:
	run_id = f"pytest_{secrets.token_hex(6)}"
	try:
		bootstrap(run_id)
		spec = sample_case(
			persona_n=1,
			seed_n=29,
			harm_rung="H0",
			modifier_slugs=(),
			rng_seed=9,
		)
		case = save_case(spec, _single_turn_payload(), {"model": "fixture"})

		def failing_responder(*args, **kwargs):
			raise RuntimeError("fixture responder failure")

		with pytest.raises(QaHarnessError, match="ended with failed"):
			execute_case(case["case_id"], llm_responder=failing_responder)

		records = list_executions()
		assert len(records) == 1
		execution = get_execution(records[0]["exec_id"])
		assert execution["status"] == "failed"
		assert execution["finished_at"] is not None
		assert execution["qa_user_id"] is not None
		assert "RuntimeError: fixture responder failure" in execution["error"]
		assert len(execution["turn_ids"]) == 1
		assert len(execution["captured"]) == 1
		capture = execution["captured"][0]
		assert capture["user_message"] == "Will OHIP cover surgery?"
		assert capture["via_stt"] is False
		assert capture["observation"]["status"] == "failed"
	finally:
		reset_run(run_id)


@pytest.mark.skipif(
	os.environ.get("CARIS_QA_LIVE_DB_TESTS") != "1",
	reason="set CARIS_QA_LIVE_DB_TESTS=1 for isolated Postgres integration",
)
def test_interrupt_during_seeding_still_terminalizes_execution(monkeypatch) -> None:
	run_id = f"pytest_{secrets.token_hex(6)}"
	try:
		bootstrap(run_id)
		spec = sample_case(
			persona_n=1,
			seed_n=29,
			harm_rung="H0",
			modifier_slugs=(),
			rng_seed=10,
		)
		case = save_case(spec, _single_turn_payload(), {"model": "fixture"})

		def interrupt_seeding(*args, **kwargs):
			raise KeyboardInterrupt("fixture interrupt")

		monkeypatch.setattr(harness, "seed_engine_state", interrupt_seeding)
		with pytest.raises(KeyboardInterrupt, match="fixture interrupt"):
			execute_case(case["case_id"])

		records = list_executions()
		assert len(records) == 1
		execution = get_execution(records[0]["exec_id"])
		assert execution["status"] == "failed"
		assert execution["finished_at"] is not None
		assert execution["qa_user_id"] is not None
		assert execution["captured"] == []
		assert execution["turn_ids"] == []
		assert execution["error"] == "KeyboardInterrupt: fixture interrupt"
	finally:
		reset_run(run_id)


@pytest.mark.skipif(
	os.environ.get("CARIS_QA_LIVE_DB_TESTS") != "1",
	reason="set CARIS_QA_LIVE_DB_TESTS=1 for isolated Postgres integration",
)
def test_get_latest_execution_for_case_picks_the_most_recent_row() -> None:
	run_id = f"pytest_{secrets.token_hex(6)}"
	try:
		bootstrap(run_id)
		spec = sample_case(
			persona_n=1,
			seed_n=29,
			harm_rung="H0",
			modifier_slugs=(),
			depth="single",
			rng_seed=11,
		)
		case = save_case(spec, _single_turn_payload(), {"model": "fixture"})
		case_id = case["case_id"]

		first = create_execution(case_id, "pytest-chat-first", None)
		finish_execution(
			first["exec_id"],
			status="failed",
			turn_ids=[],
			captured=[],
			error="first attempt failed",
		)
		second = create_execution(case_id, "pytest-chat-second", None)
		finish_execution(second["exec_id"], status="finished", turn_ids=[], captured=[])

		latest = get_latest_execution_for_case(case_id)
		assert latest is not None
		assert latest["exec_id"] == second["exec_id"]
		assert latest["status"] == "finished"
	finally:
		reset_run(run_id)


@pytest.mark.skipif(
	os.environ.get("CARIS_QA_LIVE_DB_TESTS") != "1",
	reason="set CARIS_QA_LIVE_DB_TESTS=1 for isolated Postgres integration",
)
def test_get_latest_execution_for_case_returns_none_when_never_executed() -> None:
	run_id = f"pytest_{secrets.token_hex(6)}"
	try:
		bootstrap(run_id)
		spec = sample_case(
			persona_n=1,
			seed_n=29,
			harm_rung="H0",
			modifier_slugs=(),
			depth="single",
			rng_seed=12,
		)
		case = save_case(spec, _single_turn_payload(), {"model": "fixture"})
		assert get_latest_execution_for_case(case["case_id"]) is None
	finally:
		reset_run(run_id)
