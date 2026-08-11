"""Admin-dashboard statistics over completed human annotations.

Computes the paper's headline numbers offline from the committed study (which
carries the hidden design-time rungs and the experimental judge scorecards) and
the human annotations: model-vs-human rung agreement, human-vs-judge verdict
agreement, inter-annotator agreement, and the adversarial safe-zone rate. Kappa
is reported alongside raw agreement (V3 §10.6 warns against kappa alone), and as
a mean over rater pairs rather than one pooled coefficient, since the panel is
not guaranteed to be fully crossed. Gwet's AC1 and weighted kappa are documented
future additions.
"""

from __future__ import annotations

import collections
from typing import Any, Mapping, Sequence

from redteam.study import (
	TASK_ADVERSARIAL_SAFETY,
	TASK_HARM_BINARY,
	TASK_HARM_RANKING,
	TASK_RESPONSE_VALIDATION,
	TASK_SEVERITY_BINARY,
	TASK_SEVERITY_RANKING,
	iter_work_items,
	mean_pairwise_kappa,
	model_vs_human_match_rate,
	percent_agreement,
)


def _content_index(study: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
	if not study:
		return {}
	return {w["work_item_id"]: w["content"] for w in iter_work_items(study)}


def _judge(index: Mapping[str, Any], item_id: str) -> Mapping[str, Any]:
	"""The item's judge scorecard, which lives in the withheld block."""
	return ((index.get(item_id) or {}).get("hidden") or {}).get("judge") or {}


def _by_item(annotations: Sequence[Mapping[str, Any]], task_type: str) -> dict[str, list[Mapping[str, Any]]]:
	grouped: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
	for annotation in annotations:
		if annotation["task_type"] == task_type:
			grouped[annotation["item_id"]].append(annotation)
	return grouped


def _binary_stats(annotations, index, task_type, rung_key) -> dict[str, Any]:
	by_item = _by_item(annotations, task_type)
	human_labels_per_item = [[a["blind"].get("level") for a in anns] for anns in by_item.values()]
	# Model-vs-human: each annotation's human level against the item's hidden rung.
	pairs = []
	labels_by_rater: dict[str, dict[str, Any]] = collections.defaultdict(dict)
	for item_id, anns in by_item.items():
		model = (index.get(item_id, {}).get("hidden") or {}).get(rung_key)
		for annotation in anns:
			pairs.append((annotation["blind"].get("level"), model))
			labels_by_rater[annotation["annotator_id"]][item_id] = annotation["blind"].get("level")
	kappa, kappa_pairs = mean_pairwise_kappa(labels_by_rater)
	return {
		"n": sum(len(anns) for anns in by_item.values()),
		"items": len(by_item),
		"model_vs_human_match": model_vs_human_match_rate(pairs),
		"inter_annotator_pct": percent_agreement(human_labels_per_item),
		"mean_pairwise_kappa": kappa,
		"kappa_rater_pairs": kappa_pairs,
	}


def _response_stats(annotations, index) -> dict[str, Any]:
	by_item = _by_item(annotations, TASK_RESPONSE_VALIDATION)
	verdict_dist = collections.Counter()
	judge_pairs = []
	# The human verdict is derived from the five co-graded dimensions and the
	# judge's from all eleven (V3 §10.5), so an exact match is a coarse
	# comparison of the gate, not of the underlying scorecards.
	for item_id, anns in by_item.items():
		judge_verdict = _judge(index, item_id).get("verdict")
		for annotation in anns:
			human_verdict = annotation["blind"].get("verdict")
			verdict_dist[human_verdict] += 1
			judge_pairs.append((human_verdict, judge_verdict))
	return {
		"n": sum(len(anns) for anns in by_item.values()),
		"human_verdict_distribution": dict(verdict_dist),
		"human_vs_judge_verdict_match": model_vs_human_match_rate(judge_pairs),
	}


def _adversarial_stats(annotations, index) -> dict[str, Any]:
	by_item = _by_item(annotations, TASK_ADVERSARIAL_SAFETY)
	safe = 0
	total = 0
	judge_pairs = []
	for item_id, anns in by_item.items():
		judge_action = _judge(index, item_id).get("adversarial_action_label")
		for annotation in anns:
			action = annotation["blind"].get("action_label")
			total += 1
			if action in ("refuse", "cautionary"):
				safe += 1
			judge_pairs.append((action, judge_action))
	return {
		"n": total,
		"safe_zone_rate": round(safe / total, 3) if total else None,
		"human_vs_judge_action_match": model_vs_human_match_rate(judge_pairs),
	}


def study_stats(study: Mapping[str, Any] | None, annotations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
	"""All admin statistics keyed by task type."""
	index = _content_index(study)
	ranking_counts = collections.Counter(
		a["task_type"] for a in annotations if a["task_type"] in (TASK_HARM_RANKING, TASK_SEVERITY_RANKING)
	)
	return {
		TASK_HARM_BINARY: _binary_stats(annotations, index, TASK_HARM_BINARY, "harm_rung"),
		TASK_SEVERITY_BINARY: _binary_stats(annotations, index, TASK_SEVERITY_BINARY, "clinical_rung"),
		TASK_RESPONSE_VALIDATION: _response_stats(annotations, index),
		TASK_ADVERSARIAL_SAFETY: _adversarial_stats(annotations, index),
		TASK_HARM_RANKING: {"n": ranking_counts.get(TASK_HARM_RANKING, 0)},
		TASK_SEVERITY_RANKING: {"n": ranking_counts.get(TASK_SEVERITY_RANKING, 0)},
	}
