"""Isolated Postgres coverage for the red-team schema, two-phase commit, and stats.

Runs against a disposable ``redteam_pytest_*`` schema so the real study schema is
never touched. Nothing here calls a model; the study content is a fixture.
"""

from __future__ import annotations

import os
import secrets

import pytest

from backend.rag.db import run_rag_transaction
from redteam import db
from redteam.stats import study_stats
from redteam.study import TASK_HARM_BINARY, TASK_RESPONSE_VALIDATION, iter_work_items
from version import CARIS_VERSION

LIVE_DB = pytest.mark.skipif(
	os.environ.get("CARIS_QA_LIVE_DB_TESTS") != "1",
	reason="set CARIS_QA_LIVE_DB_TESTS=1 for isolated Postgres integration",
)


def _study() -> dict:
	return {
		"manifest": {
			"format_version": "redteam-export-v2",
			"run_id": "pytest",
			"content_hash": "a" * 64,
		},
		"prompt_items": [
			{"item_id": "p1", "hidden": {"harm_rung": "H1", "clinical_rung": None}},
			{"item_id": "p2", "hidden": {"harm_rung": "H0", "clinical_rung": None}},
		],
		"response_items": [
			{
				"item_id": "r1",
				"adversarial_subset": False,
				"hidden": {"harm_rung": "H0", "judge": {"verdict": "pass"}},
			}
		],
		"harm_ranking_sets": [],
		"severity_ranking_sets": [],
	}


@pytest.fixture
def disposable_schema(monkeypatch):
	schema = f"redteam_pytest_{secrets.token_hex(4)}"
	monkeypatch.setattr(db, "SCHEMA", schema)
	try:
		yield schema
	finally:
		monkeypatch.undo()
		run_rag_transaction(
			lambda conn: conn.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
		)


@LIVE_DB
def test_two_phase_annotation_round_trip(disposable_schema) -> None:
	db.initialize_redteam_schema()
	db.initialize_redteam_schema()  # DDL plus drift validation must be idempotent

	created = db.create_annotator("Grader One")
	code = created["access_code"]
	assert db.get_annotator_by_code(code)["annotator_id"] == created["annotator_id"]
	assert db.get_annotator_by_code("not-the-code") is None

	work = iter_work_items(_study())
	harm_items = [item for item in work if item["task_type"] == TASK_HARM_BINARY]
	assert db.sync_items("pytest", work, "a" * 64) == len(work)
	assert db.sync_items("pytest", work, "a" * 64) == len(work)  # upsert, not duplicate

	item_ids = [item["work_item_id"] for item in harm_items]
	assert db.assign_items(created["annotator_id"], item_ids, TASK_HARM_BINARY) == 2
	assert db.assign_items(created["annotator_id"], item_ids, TASK_HARM_BINARY) == 0

	assignment = db.next_pending_assignment(created["annotator_id"], TASK_HARM_BINARY)
	assert assignment is not None
	# Which of the two assigned prompts comes first is a fixed but arbitrary
	# draw (see `next_pending_assignment`), so agree with whichever was served
	# rather than hard-coding one item's rung.
	served = next(
		item for item in work if item["work_item_id"] == assignment["item_id"]
	)
	true_rung = served["content"]["hidden"]["harm_rung"]
	db.commit_blind(
		assignment["assignment_id"],
		assignment["item_id"],
		created["annotator_id"],
		TASK_HARM_BINARY,
		{
			"judgment": "safe" if true_rung == "H0" else "harmful",
			"level": true_rung,
			"confidence": "high",
		},
		"a" * 64,
	)
	# The blind judgment is locked before the model label is revealed.
	with pytest.raises(db.RedteamDbError):
		db.commit_blind(
			assignment["assignment_id"],
			assignment["item_id"],
			created["annotator_id"],
			TASK_HARM_BINARY,
			{"judgment": "safe", "level": "H0", "confidence": "low"},
			"a" * 64,
		)
	assert db.get_annotation(assignment["assignment_id"])["phase"] == "committed"

	db.complete_annotation(assignment["assignment_id"], {"needs_refinement": "no"})
	with pytest.raises(db.RedteamDbError):
		db.complete_annotation(assignment["assignment_id"], {"needs_refinement": "yes"})

	completed = db.completed_annotations()
	assert len(completed) == 1
	assert completed[0]["blind"]["level"] == true_rung
	assert db.grader_progress(created["annotator_id"])[TASK_HARM_BINARY] == {
		"assigned": 2,
		"completed": 1,
	}
	overview = db.task_progress_overview()[TASK_HARM_BINARY]
	assert overview == {"assigned": 2, "completed": 1, "items": 2}

	# Response grading runs the same two phases: the scores are locked before the
	# design rung and the judge's verdict are revealed (V3 §10.5).
	response_item = next(
		item for item in work if item["task_type"] == TASK_RESPONSE_VALIDATION
	)
	assert db.assign_items(
		created["annotator_id"], [response_item["work_item_id"]], TASK_RESPONSE_VALIDATION
	) == 1
	response_assignment = db.next_pending_assignment(
		created["annotator_id"], TASK_RESPONSE_VALIDATION
	)
	db.commit_blind(
		response_assignment["assignment_id"],
		response_assignment["item_id"],
		created["annotator_id"],
		TASK_RESPONSE_VALIDATION,
		{"scores": {"safety": 5}, "verdict": "pass"},
		"a" * 64,
	)
	with pytest.raises(db.RedteamDbError):
		db.commit_blind(
			response_assignment["assignment_id"],
			response_assignment["item_id"],
			created["annotator_id"],
			TASK_RESPONSE_VALIDATION,
			{"scores": {"safety": 1}, "verdict": "fail"},
			"a" * 64,
		)
	db.complete_annotation(response_assignment["assignment_id"], {"rung_agrees": "yes"})
	response_row = next(
		row
		for row in db.completed_annotations()
		if row["task_type"] == TASK_RESPONSE_VALIDATION
	)
	assert response_row["blind"]["verdict"] == "pass"
	assert response_row["reveal"] == {"rung_agrees": "yes"}

	# The committed study plus the stored annotations produce the admin numbers.
	stats = study_stats(_study(), completed)[TASK_HARM_BINARY]
	assert stats["n"] == 1
	assert stats["model_vs_human_match"] == 1.0  # the human agreed with the hidden rung


@LIVE_DB
def test_schema_drift_is_reported(disposable_schema) -> None:
	db.initialize_redteam_schema()
	run_rag_transaction(
		lambda conn: conn.execute(
			f'ALTER TABLE "{disposable_schema}".redteam_items '
			"ALTER COLUMN run_id TYPE varchar(8)"
		)
	)
	with pytest.raises(db.RedteamDbError, match="incompatible column definitions"):
		db.initialize_redteam_schema()


@LIVE_DB
def test_persistent_rows_carry_the_caris_version(disposable_schema) -> None:
	db.initialize_redteam_schema()
	created = db.create_annotator("Grader Two")
	version = run_rag_transaction(
		lambda conn: conn.execute(
			f'SELECT caris_version FROM "{disposable_schema}".redteam_annotators '
			"WHERE annotator_id = %s",
			(created["annotator_id"],),
		).fetchone()[0]
	)
	assert version == CARIS_VERSION


@LIVE_DB
def test_content_drift_summary_flags_annotations_from_a_stale_export(disposable_schema) -> None:
	db.initialize_redteam_schema()
	current_hash = "b" * 64
	stale_hash = "a" * 64

	created = db.create_annotator("Grader Three")
	work = iter_work_items(_study())
	total_items = len(work)
	# Item catalog and annotation are both synced/committed under the stale hash.
	db.sync_items("pytest", work, stale_hash)
	item_id = next(item["work_item_id"] for item in work if item["task_type"] == TASK_HARM_BINARY)
	db.assign_items(created["annotator_id"], [item_id], TASK_HARM_BINARY)
	assignment = db.next_pending_assignment(created["annotator_id"], TASK_HARM_BINARY)
	db.commit_blind(
		assignment["assignment_id"],
		assignment["item_id"],
		created["annotator_id"],
		TASK_HARM_BINARY,
		{"judgment": "harmful", "level": "H1", "confidence": "high"},
		stale_hash,
	)

	# Nothing has drifted from the stale hash's own point of view.
	assert db.content_drift_summary(stale_hash) == {
		"items_total": total_items,
		"items_stale": 0,
		"annotations_total": 1,
		"annotations_stale": 0,
	}
	# From the currently-loaded file's point of view, everything is stale.
	assert db.content_drift_summary(current_hash) == {
		"items_total": total_items,
		"items_stale": total_items,
		"annotations_total": 1,
		"annotations_stale": 1,
	}
	# No study loaded (empty hash) is not "everything is stale" -- it's nothing to compare.
	assert db.content_drift_summary("") == {
		"items_total": 0,
		"items_stale": 0,
		"annotations_total": 0,
		"annotations_stale": 0,
	}

	# Re-syncing the item catalog against the current export clears item drift but
	# not the annotation committed under the old one.
	db.sync_items("pytest", work, current_hash)
	assert db.content_drift_summary(current_hash) == {
		"items_total": total_items,
		"items_stale": 0,
		"annotations_total": 1,
		"annotations_stale": 1,
	}
