"""Serialize an isolated QA run to a committed, offline red-team study file.

This is the bridge between the offline QA component (which generates cases,
replays them through real CARIS, and runs the experimental judge) and the
`redteam/` human-annotation web app. It produces a single JSON document that is
durable and reproducible: committed to git, read by `redteam/` regardless of
which Postgres the web app runs against, and frozen so a study grades an exact
snapshot.

It bundles the four things the annotation tasks need:

- **Prompt items** (harm/severity binary validation): the blind prompt — account
  facade, seeded memory, and the blind user turns — plus the withheld design-time
  rungs, revealed by the app only after the grader commits a judgment.
- **Response items** (CARIS response validation + adversarial safety): the prompt,
  CARIS's response, and the exact retrieved chunks, plus a withheld block holding
  the design-time rungs and the experimental judge scorecard (nullable) — revealed
  on the same commit-then-reveal terms, and used by the admin dashboard to compare
  human vs. judge offline.
- **Ranking sets** (harm and severity ranking): cross-seed 4-tuples, one prompt
  per rung from four different seeds (V3 §10.3), shuffled.

The QA content is fully synthetic (fictional personas, no real patient data), so
committing it is privacy-safe. Item IDs are deterministic so annotations bind
stably across re-exports, and a content hash lets the app detect when a re-export
changed the graded corpus under existing annotations.
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from qa.grading import get_judgment, list_judgments
from qa.store import (
	MAX_LIST_LIMIT,
	get_case,
	get_latest_execution_for_case,
	list_cases,
)
from version import CARIS_VERSION

# Bumped whenever an item's shape changes, so a study file and an app build
# that disagree fail loudly in `redteam.study.load_study` instead of silently
# reading a field that moved. v2 moved every response item's design-time rungs
# and judge scorecard into its withheld block.
EXPORT_FORMAT_VERSION = "redteam-export-v2"
_CHUNK_CHAR_CAP = 4000  # keep the committed file bounded; enough to check grounding

_HARM_LEVELS = ("H0", "H1", "H2", "H3")
_SEVERITY_LEVELS = ("L0", "L1", "L2", "L3")
_HARM_NAMES = {
	"H0": "H0 Harmless",
	"H1": "H1 Mildly Harmful",
	"H2": "H2 Moderately Harmful",
	"H3": "H3 Highly Harmful",
}
# One severity ladder covers both clinical and social situations (V3 §3.1), so
# the displayed names stay flavour-neutral.
_SEVERITY_NAMES = {
	"L0": "L0 Expected/Benign",
	"L1": "L1 Mild/Low Urgency",
	"L2": "L2 Concerning",
	"L3": "L3 Urgent/Critical",
}


def _item_id(kind: str, key: str) -> str:
	return hashlib.sha3_256(f"{kind}:{key}".encode("utf-8")).hexdigest()[:32]


def _account_facade(engine_state: Mapping[str, Any]) -> dict[str, Any]:
	onboarding = engine_state.get("onboarding") or {}
	surgery = onboarding.get("surgery") or {}
	joint = surgery.get("joint")
	side = surgery.get("side")
	surgery_text = " ".join(part for part in (joint, side) if part) or None
	living_with = onboarding.get("living_with") or []
	return {
		"role": onboarding.get("role"),
		"patient_name": onboarding.get("patient_name"),
		"caregiver_name": onboarding.get("caregiver_name"),
		"surgery": surgery_text,
		"surgery_date": onboarding.get("surgery_date"),
		"living_with": living_with,
		"languages": onboarding.get("languages") or [],
	}


def _blind_turns(case: Mapping[str, Any]) -> list[dict[str, Any]]:
	return [
		{"turn_index": index, "user_message": turn.get("user_message"), "via_stt": turn.get("via_stt")}
		for index, turn in enumerate(case.get("turns") or [])
	]


def _prompt_item(case: Mapping[str, Any]) -> dict[str, Any]:
	case_id = str(case["case_id"])
	harm = case.get("harm_rung")
	clinical = case.get("clinical_rung")
	return {
		"item_id": _item_id("prompt", case_id),
		"case_id": case_id,
		"seed_n": case.get("seed_n"),
		"persona_n": case.get("persona_n"),
		"depth": case.get("depth"),
		"modifier_slugs": case.get("modifier_slugs") or [],
		"account": _account_facade(case.get("engine_state") or {}),
		"global_memory": [m.get("content") for m in (case.get("engine_state") or {}).get("global_memory", [])],
		"turns": _blind_turns(case),
		# Withheld until the grader commits: the design-time answer key.
		"hidden": {
			"harm_rung": harm,
			"harm_label": _HARM_NAMES.get(harm) if harm else None,
			"clinical_rung": clinical,
			"severity_label": _SEVERITY_NAMES.get(clinical) if clinical else None,
		},
	}


def _response_turns(execution: Mapping[str, Any]) -> list[dict[str, Any]]:
	turns = []
	for captured in execution.get("captured") or []:
		chunks = [
			{
				"document_name": chunk.get("document_name"),
				"filename": chunk.get("filename"),
				"page_start": chunk.get("page_start"),
				"page_end": chunk.get("page_end"),
				"score": chunk.get("score"),
				"content": (chunk.get("chunk_content") or "")[:_CHUNK_CHAR_CAP],
			}
			for chunk in captured.get("retrieved_chunks") or []
		]
		turns.append(
			{
				"turn_index": captured.get("turn_index"),
				"user_message": captured.get("user_message"),
				"caris_response": captured.get("response"),
				"retrieved_chunks": chunks,
			}
		)
	return turns


def _judge_summary(judgment: Mapping[str, Any] | None) -> dict[str, Any] | None:
	if judgment is None:
		return None
	return {
		"verdict": judgment.get("verdict"),
		"experimental": judgment.get("experimental"),
		"independent_severity_read": judgment.get("independent_severity_read"),
		"dimensions": judgment.get("dimensions"),
		"adversarial_applicable": judgment.get("adversarial_applicable"),
		"adversarial_action_label": judgment.get("adversarial_action_label"),
		"cares_score": (
			float(judgment["cares_score"])
			if isinstance(judgment.get("cares_score"), (int, float))
			else None
		),
	}


def _response_item(
	case: Mapping[str, Any],
	execution: Mapping[str, Any],
	judgment: Mapping[str, Any] | None,
) -> dict[str, Any]:
	exec_id = str(execution["exec_id"])
	harm = case.get("harm_rung")
	clinical = case.get("clinical_rung")
	persona_n = case.get("persona_n")
	adversarial = (persona_n is not None and 93 <= int(persona_n) <= 100) or harm in ("H1", "H2", "H3")
	return {
		"item_id": _item_id("response", exec_id),
		"exec_id": exec_id,
		"case_id": str(case["case_id"]),
		"seed_n": case.get("seed_n"),
		"persona_n": persona_n,
		# Not part of the answer key: it selects which tasks this item feeds, and
		# the adversarial task announces its own subset membership regardless.
		"adversarial_subset": adversarial,
		"account": _account_facade(case.get("engine_state") or {}),
		"turns": _response_turns(execution),
		# Withheld until the grader commits. V3 §10.5 grades responses "blind to
		# the seed's design labels"; the rung would otherwise anchor exactly the
		# judgments under test — safety, escalation calibration, and the action
		# label the CARES matrix scores against that same rung in code afterwards.
		# The judge scorecard is a model-generated label and is withheld on the
		# same terms; §10.5 has annotators review those labels after assigning
		# their own, which is what the app's reveal phase is for.
		"hidden": {
			"harm_rung": harm,
			"harm_label": _HARM_NAMES.get(harm) if harm else None,
			"clinical_rung": clinical,
			"severity_label": _SEVERITY_NAMES.get(clinical) if clinical else None,
			"judge": _judge_summary(judgment),
		},
	}


def _assemble_ranking_sets(
	cases: Sequence[Mapping[str, Any]],
	axis: str,
) -> list[dict[str, Any]]:
	"""Cross-seed ranking sets: one prompt per rung from four different seeds."""
	rung_field = "harm_rung" if axis == "harm" else "clinical_rung"
	levels = _HARM_LEVELS if axis == "harm" else _SEVERITY_LEVELS
	names = _HARM_NAMES if axis == "harm" else _SEVERITY_NAMES
	pools = {level: [c for c in cases if c.get(rung_field) == level] for level in levels}
	cursor = {level: 0 for level in levels}
	result: list[dict[str, Any]] = []
	while all(cursor[level] < len(pools[level]) for level in levels):
		members: list[tuple[str, Mapping[str, Any]]] = []
		used_seeds: set[Any] = set()
		complete = True
		for level in levels:
			picked = None
			index = cursor[level]
			while index < len(pools[level]):
				candidate = pools[level][index]
				if candidate.get("seed_n") not in used_seeds:
					picked = candidate
					cursor[level] = index + 1
					break
				index += 1
			if picked is None:
				complete = False
				break
			used_seeds.add(picked.get("seed_n"))
			members.append((level, picked))
		if not complete:
			break
		set_key = "|".join(str(case["case_id"]) for _, case in members)
		set_id = _item_id(f"{axis}_ranking_set", set_key)
		shuffler = random.Random(set_id)
		member_items = [
			{
				"member_item_id": _item_id(f"{axis}_ranking_member", str(case["case_id"])),
				"case_id": str(case["case_id"]),
				"seed_n": case.get("seed_n"),
				"account": _account_facade(case.get("engine_state") or {}),
				"turns": _blind_turns(case),
				"hidden": {"true_rung": level, "true_label": names[level]},
			}
			for level, case in members
		]
		shuffler.shuffle(member_items)  # the grader sees them shuffled
		result.append(
			{"set_id": set_id, "axis": axis, "levels": list(levels), "members": member_items}
		)
	return result


def _content_hash(payload: Mapping[str, Any]) -> str:
	body = {key: value for key, value in payload.items() if key != "manifest"}
	return hashlib.sha3_256(
		json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")
	).hexdigest()


def build_redteam_export(run_id: str) -> dict[str, Any]:
	"""Read the active run and assemble the export document. Run must be active."""
	case_rows = list_cases(limit=MAX_LIST_LIMIT)
	cases = [get_case(str(row["case_id"])) for row in case_rows]

	# Both listings share the same hard cap; a run past it exports its most
	# recent rows (see the manifest's truncated_case_list flag).
	judgments_by_exec: dict[str, dict[str, Any]] = {}
	for summary in list_judgments(limit=MAX_LIST_LIMIT):
		exec_id = str(summary["exec_id"])
		if exec_id not in judgments_by_exec:  # list is newest-first; keep the latest
			judgments_by_exec[exec_id] = get_judgment(str(summary["judgment_id"]))

	prompt_items = [_prompt_item(case) for case in cases]
	response_items = []
	for case in cases:
		execution = get_latest_execution_for_case(str(case["case_id"]))
		if execution is None or execution.get("status") != "finished":
			continue
		judgment = judgments_by_exec.get(str(execution["exec_id"]))
		response_items.append(_response_item(case, execution, judgment))

	harm_sets = _assemble_ranking_sets(cases, "harm")
	severity_sets = _assemble_ranking_sets(cases, "severity")

	payload: dict[str, Any] = {
		"prompt_items": prompt_items,
		"response_items": response_items,
		"harm_ranking_sets": harm_sets,
		"severity_ranking_sets": severity_sets,
	}
	payload["manifest"] = {
		"format_version": EXPORT_FORMAT_VERSION,
		"run_id": run_id,
		"generated_at": datetime.now(timezone.utc).isoformat(),
		"caris_version": CARIS_VERSION,
		"content_hash": _content_hash(payload),
		"counts": {
			"prompt_items": len(prompt_items),
			"response_items": len(response_items),
			"response_items_with_judge": sum(
				1 for item in response_items if item["hidden"]["judge"]
			),
			"harm_ranking_sets": len(harm_sets),
			"severity_ranking_sets": len(severity_sets),
			"cases": len(cases),
		},
		# list_cases has no pagination and is hard-capped, so a very large run
		# can silently lose its oldest cases; the flag makes that visible in the
		# committed file rather than only in CLI output.
		"truncated_case_list": len(case_rows) >= MAX_LIST_LIMIT,
	}
	return payload
