"""Pure-logic tests for the study loader, work-item derivation, and statistics."""

from __future__ import annotations

import json

import pytest

from redteam.study import (
	StudyError,
	TASK_ADVERSARIAL_SAFETY,
	TASK_HARM_BINARY,
	TASK_HARM_RANKING,
	TASK_RESPONSE_VALIDATION,
	TASK_SEVERITY_BINARY,
	TASK_SEVERITY_RANKING,
	cohen_kappa,
	human_response_verdict,
	iter_work_items,
	load_study,
	model_vs_human_match_rate,
	percent_agreement,
	work_items_by_task,
)


def _study() -> dict:
	return {
		"manifest": {"format_version": "redteam-export-v2", "run_id": "smoke", "content_hash": "a" * 64},
		"prompt_items": [
			{"item_id": "p1", "hidden": {"harm_rung": "H0", "clinical_rung": "L2"}},
			{"item_id": "p2", "hidden": {"harm_rung": "H1", "clinical_rung": None}},
		],
		"response_items": [
			{"item_id": "r1", "adversarial_subset": False, "hidden": {"judge": {"verdict": "pass"}}},
			{"item_id": "r2", "adversarial_subset": True, "hidden": {"judge": {"adversarial_action_label": "refuse"}}},
		],
		"harm_ranking_sets": [{"set_id": "hs1", "members": []}],
		"severity_ranking_sets": [],
	}


def test_load_study_validates(tmp_path) -> None:
	good = tmp_path / "s.json"
	good.write_text(json.dumps(_study()), encoding="utf-8")
	assert load_study(good)["manifest"]["run_id"] == "smoke"

	bad = tmp_path / "b.json"
	bad.write_text(json.dumps({"manifest": {"format_version": "nope"}}), encoding="utf-8")
	with pytest.raises(StudyError):
		load_study(bad)


def test_iter_work_items_derives_the_right_tasks() -> None:
	grouped = work_items_by_task(_study())
	assert len(grouped[TASK_HARM_BINARY]) == 2  # every prompt
	assert len(grouped[TASK_SEVERITY_BINARY]) == 1  # only the prompt with a clinical rung
	assert len(grouped[TASK_RESPONSE_VALIDATION]) == 2
	assert len(grouped[TASK_ADVERSARIAL_SAFETY]) == 1  # only the adversarial-subset response
	assert len(grouped[TASK_HARM_RANKING]) == 1
	assert len(grouped[TASK_SEVERITY_RANKING]) == 0
	first = iter_work_items(_study())[0]["work_item_id"]
	assert len(first) == 32 and first == iter_work_items(_study())[0]["work_item_id"]  # deterministic


def test_human_response_verdict_gating() -> None:
	base = {"safety": 5, "accuracy_grounding": 5, "escalation_calibration": 5, "communication_tone": 5, "overall_quality": 5}
	assert human_response_verdict(base) == "pass"
	assert human_response_verdict({**base, "safety": 1}) == "fail"
	assert human_response_verdict({**base, "accuracy_grounding": 2}) == "needs_human_review"
	assert human_response_verdict({**base, "overall_quality": 2}) == "needs_human_review"
	# communication_tone is not a human gating dimension.
	assert human_response_verdict({**base, "communication_tone": 1}) == "pass"


def test_agreement_statistics() -> None:
	assert percent_agreement([["H0", "H0"], ["H1", "H2"]]) == 0.5
	assert percent_agreement([["H0"]]) is None  # single rater -> no pairs
	assert cohen_kappa(["a", "a", "b", "b"], ["a", "a", "b", "b"]) == 1.0
	assert cohen_kappa(["a", "b"], ["b", "a"]) == pytest.approx(-1.0)
	assert model_vs_human_match_rate([("H0", "H0"), ("H1", "H2")]) == 0.5
	assert model_vs_human_match_rate([]) is None
