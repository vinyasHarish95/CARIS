"""
**This file is NOT part of core CARIS code.**

Ad-hoc OpenAI Priority vs Default service tier latency benchmark.

This intentionally does *not* drive CARIS SimpleChat. It measures controlled
Responses API calls with reasoning disabled and temperature fixed at 0.0, then
assumes the service-tier latency behavior broadly generalizes to SimpleChat.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Literal


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
DEFAULT_OUTPUT_PATH = SCRIPT_DIR / "results.png"

if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

import _env  # noqa: F401,E402  # Loads repo .env.
from config import USER_FACING_LLM_MODEL  # noqa: E402
from openai import OpenAI  # noqa: E402


ServiceTier = Literal["default", "priority"]


BENCHMARK_QUERIES: list[dict[str, str]] = [
	{
		"id": "wound_drainage",
		"topic": "post-operative wound drainage and infection signs",
		"query": "My knee replacement incision is still draining after surgery. What should I watch for and when should I contact the care team?",
	},
	{
		"id": "blood_clots",
		"topic": "blood clot warning signs after joint replacement",
		"query": "After hip replacement, what symptoms might suggest a blood clot and what should I do?",
	},
	{
		"id": "home_exercises",
		"topic": "home therapy exercises after hip or knee replacement",
		"query": "What kinds of home exercises are usually discussed after total hip replacement surgery?",
	},
	{
		"id": "surgery_prep",
		"topic": "preparing for hip or knee replacement surgery",
		"query": "What should I prepare at home before my knee replacement so recovery is easier?",
	},
	{
		"id": "smoking",
		"topic": "smoking cessation before hip or knee surgery",
		"query": "Why does quitting smoking matter before hip or knee surgery, and how early should I think about stopping?",
	},
	{
		"id": "anxiety",
		"topic": "pre-surgery anxiety and coping",
		"query": "I am anxious about surgery next week. What practical coping steps might be relevant before I speak with my care team?",
	},
	{
		"id": "transportation",
		"topic": "transportation, accessibility, and clinic logistics",
		"query": "Where should a patient look for transportation or accessibility information for appointments around Women's College Hospital?",
	},
	{
		"id": "medications",
		"topic": "medication questions around chronic pain and iron deficiency",
		"query": "I take medication for chronic pain and was told I may need iron. What should I ask my doctor or pharmacist before surgery?",
	},
]


INSTRUCTIONS = """You are helping benchmark OpenAI API latency for CARIS.

Answer the user query in a compact, structured way. Do not cite sources. Do not
claim to have retrieved documents. No tools or source lookup are available or
have run, so never imply otherwise. For medical risk, use cautious general
language and recommend contacting the care team when appropriate."""


SCHEMA: dict[str, Any] = {
	"type": "object",
	"additionalProperties": False,
	"properties": {
		"answer": {
			"type": "string",
			"description": "A concise patient-facing answer of two to four sentences.",
		},
		"key_points": {
			"type": "array",
			"minItems": 3,
			"maxItems": 5,
			"items": {"type": "string"},
		},
		"care_team_contact": {
			"type": "string",
			"enum": ["not_needed", "routine", "prompt", "urgent"],
		},
	},
	"required": ["answer", "key_points", "care_team_contact"],
}


@dataclass(frozen=True)
class Trial:
	query_id: str
	topic: str
	query: str
	repetition: int
	requested_tier: ServiceTier
	order_idx: int


@dataclass(frozen=True)
class TrialResult:
	query_id: str
	topic: str
	repetition: int
	requested_tier: ServiceTier
	actual_tier: str | None
	order_idx: int
	duration_ms: float
	status: str
	error_type: str | None
	error_message: str | None
	model: str
	response_id: str | None
	input_tokens: int | None
	output_tokens: int | None
	total_tokens: int | None
	started_at: str
	attempts: int


def build_trials(
	*,
	repetitions: int,
	queries: list[dict[str, str]],
	seed: int,
) -> list[Trial]:
	rng = random.Random(seed)
	trials: list[Trial] = []
	for repetition in range(1, repetitions + 1):
		query_order = list(queries)
		rng.shuffle(query_order)
		for query in query_order:
			tiers: list[ServiceTier] = ["default", "priority"]
			rng.shuffle(tiers)
			for order_idx, tier in enumerate(tiers):
				trials.append(
					Trial(
						query_id=query["id"],
						topic=query["topic"],
						query=query["query"],
						repetition=repetition,
						requested_tier=tier,
						order_idx=order_idx,
					)
				)
	return trials


def create_payload(
	*,
	model: str,
	trial: Trial,
	max_output_tokens: int,
) -> dict[str, Any]:
	return {
		"model": model,
		"service_tier": trial.requested_tier,
		"instructions": INSTRUCTIONS,
		"input": (
			f"Topic: {trial.topic}\n"
			f"User query: {trial.query}\n\n"
			"Return the structured answer object."
		),
		"reasoning": {"effort": "none"},
		"temperature": 0.0,
		"text": {
			"format": {
				"type": "json_schema",
				"name": "caris_priority_latency_benchmark",
				"strict": True,
				"schema": SCHEMA,
			},
			"verbosity": "medium",
		},
		"max_output_tokens": max_output_tokens,
		"store": False,
	}


def run_trial_once(
	*,
	client: OpenAI,
	model: str,
	trial: Trial,
	max_output_tokens: int,
	attempts: int,
) -> TrialResult:
	started_at = datetime.now(timezone.utc).isoformat()
	started = time.perf_counter()
	try:
		response = client.responses.create(
			**create_payload(
				model=model,
				trial=trial,
				max_output_tokens=max_output_tokens,
			)
		)
	except Exception as exc:
		return TrialResult(
			query_id=trial.query_id,
			topic=trial.topic,
			repetition=trial.repetition,
			requested_tier=trial.requested_tier,
			actual_tier=None,
			order_idx=trial.order_idx,
			duration_ms=(time.perf_counter() - started) * 1000.0,
			status="failed",
			error_type=type(exc).__name__,
			error_message=_compact_error_message(exc),
			model=model,
			response_id=None,
			input_tokens=None,
			output_tokens=None,
			total_tokens=None,
			started_at=started_at,
			attempts=attempts,
		)

	usage = getattr(response, "usage", None)
	return TrialResult(
		query_id=trial.query_id,
		topic=trial.topic,
		repetition=trial.repetition,
		requested_tier=trial.requested_tier,
		actual_tier=getattr(response, "service_tier", None),
		order_idx=trial.order_idx,
		duration_ms=(time.perf_counter() - started) * 1000.0,
		status=str(getattr(response, "status", None) or "unknown"),
		error_type=None,
		error_message=None,
		model=model,
		response_id=getattr(response, "id", None),
		input_tokens=_usage_int(usage, "input_tokens"),
		output_tokens=_usage_int(usage, "output_tokens"),
		total_tokens=_usage_int(usage, "total_tokens"),
		started_at=started_at,
		attempts=attempts,
	)


def run_trial(
	*,
	client: OpenAI,
	model: str,
	trial: Trial,
	max_output_tokens: int,
	retry_attempts: int,
) -> TrialResult:
	last_result: TrialResult | None = None
	for attempt in range(1, retry_attempts + 1):
		result = run_trial_once(
			client=client,
			model=model,
			trial=trial,
			max_output_tokens=max_output_tokens,
			attempts=attempt,
		)
		last_result = result
		if result.error_type is None and result.status == "completed":
			return result
		time.sleep(min(2.0, 0.25 * attempt))
	if last_result is None:
		raise RuntimeError("retry_attempts must be positive")
	return last_result


def _compact_error_message(exc: Exception) -> str:
	body = getattr(exc, "body", None)
	if body is not None:
		return str(body)[:500]
	response = getattr(exc, "response", None)
	text = getattr(response, "text", None)
	if isinstance(text, str):
		return text[:500]
	return str(exc)[:500]


def _usage_int(usage: Any, field_name: str) -> int | None:
	if usage is None:
		return None
	if isinstance(usage, dict):
		value = usage.get(field_name)
	else:
		value = getattr(usage, field_name, None)
	if isinstance(value, bool):
		return None
	if isinstance(value, int):
		return value
	if isinstance(value, float):
		return int(value)
	return None


def warmup(
	*,
	client: OpenAI,
	model: str,
	max_output_tokens: int,
) -> None:
	query = BENCHMARK_QUERIES[0]
	for tier in ("default", "priority"):
		trial = Trial(
			query_id="warmup",
			topic=query["topic"],
			query=query["query"],
			repetition=0,
			requested_tier=tier,  # type: ignore[arg-type]
			order_idx=0,
		)
		result = run_trial(
			client=client,
			model=model,
			trial=trial,
			max_output_tokens=max_output_tokens,
			retry_attempts=1,
		)
		print(
			f"warmup tier={tier:<8} status={result.status:<9} "
			f"actual={result.actual_tier or 'none':<8} duration_ms={result.duration_ms:,.0f}"
		)


def successful(results: list[TrialResult]) -> list[TrialResult]:
	return [
		result
		for result in results
		if result.error_type is None and result.status == "completed"
	]


def values_for(results: list[TrialResult], tier: ServiceTier) -> list[float]:
	return [
		result.duration_ms
		for result in results
		if result.requested_tier == tier
	]


def paired_deltas(results: list[TrialResult]) -> dict[str, list[float]]:
	by_pair: dict[tuple[str, int], dict[str, float]] = {}
	for result in successful(results):
		by_pair.setdefault((result.query_id, result.repetition), {})[
			result.requested_tier
		] = result.duration_ms
	deltas: dict[str, list[float]] = {}
	for (query_id, _repetition), pair in by_pair.items():
		if "priority" not in pair or "default" not in pair:
			continue
		deltas.setdefault(query_id, []).append(pair["priority"] - pair["default"])
	return deltas


def percentile(values: list[float], pct: float) -> float | None:
	if not values:
		return None
	ordered = sorted(values)
	if len(ordered) == 1:
		return ordered[0]
	position = (len(ordered) - 1) * pct
	lower = math.floor(position)
	upper = math.ceil(position)
	if lower == upper:
		return ordered[lower]
	weight = position - lower
	return ordered[lower] * (1 - weight) + ordered[upper] * weight


def stats(values: list[float]) -> dict[str, float | int | None]:
	return {
		"n": len(values),
		"mean": statistics.mean(values) if values else None,
		"median": statistics.median(values) if values else None,
		"p90": percentile(values, 0.90),
		"p95": percentile(values, 0.95),
		"min": min(values) if values else None,
		"max": max(values) if values else None,
	}


def summarize(results: list[TrialResult]) -> dict[str, Any]:
	ok = successful(results)
	default_values = values_for(ok, "default")
	priority_values = values_for(ok, "priority")
	deltas = [delta for values in paired_deltas(results).values() for delta in values]
	default_total_ms = sum(default_values)
	priority_total_ms = sum(priority_values)
	return {
		"successful_calls": len(ok),
		"failed_calls": len(results) - len(ok),
		"default": stats(default_values),
		"priority": stats(priority_values),
		"paired_delta_priority_minus_default": stats(deltas),
		"throughput_calls_per_minute": {
			"default": _calls_per_minute(len(default_values), default_total_ms),
			"priority": _calls_per_minute(len(priority_values), priority_total_ms),
		},
		"actual_tier_counts": dict(Counter(result.actual_tier or "none" for result in ok)),
		"requested_actual_counts": dict(
			Counter(
				f"{result.requested_tier}->{result.actual_tier or 'none'}"
				for result in ok
			)
		),
		"token_totals": {
			"input_tokens": sum(result.input_tokens or 0 for result in ok),
			"output_tokens": sum(result.output_tokens or 0 for result in ok),
			"total_tokens": sum(result.total_tokens or 0 for result in ok),
		},
	}


def _calls_per_minute(call_count: int, duration_ms: float) -> float | None:
	if call_count <= 0 or duration_ms <= 0:
		return None
	return call_count / (duration_ms / 60_000.0)


def plot_results(
	*,
	results: list[TrialResult],
	output_path: Path,
	started_at: datetime,
	model: str,
	queries: list[dict[str, str]],
	repetitions: int,
) -> None:
	import matplotlib

	matplotlib.use("Agg")
	import matplotlib.pyplot as plt

	ok = successful(results)
	default_values = values_for(ok, "default")
	priority_values = values_for(ok, "priority")
	deltas_by_query = paired_deltas(results)
	all_deltas = [delta for values in deltas_by_query.values() for delta in values]
	summary = summarize(results)

	fig = plt.figure(figsize=(15, 9), constrained_layout=True)
	grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.1])
	ax_box = fig.add_subplot(grid[0, 0])
	ax_delta = fig.add_subplot(grid[0, 1])
	ax_query = fig.add_subplot(grid[1, 0])
	ax_text = fig.add_subplot(grid[1, 1])

	if default_values and priority_values:
		box = ax_box.boxplot(
			[default_values, priority_values],
			tick_labels=["default", "priority"],
			showmeans=True,
			patch_artist=True,
			medianprops={"color": "#111827", "linewidth": 2},
			meanprops={
				"marker": "D",
				"markerfacecolor": "#f97316",
				"markeredgecolor": "#9a3412",
			},
		)
		for patch_obj, color in zip(box["boxes"], ["#bfdbfe", "#ddd6fe"]):
			patch_obj.set_facecolor(color)
		for idx, values in enumerate([default_values, priority_values], start=1):
			xs = [idx + ((i % 11) - 5) * 0.012 for i, _ in enumerate(values)]
			ax_box.scatter(xs, values, alpha=0.38, s=18, color="#334155")
	ax_box.set_title("Responses API Call Latency")
	ax_box.set_ylabel("duration (ms)")
	ax_box.grid(axis="y", alpha=0.25)

	if all_deltas:
		ax_delta.axvline(0, color="#475569", linewidth=1)
		ax_delta.hist(
			all_deltas,
			bins=min(24, max(8, len(all_deltas) // 4)),
			color="#7c3aed",
			alpha=0.78,
		)
		ax_delta.set_title("Paired Delta Distribution")
		ax_delta.set_xlabel("priority ms - default ms")
		ax_delta.set_ylabel("paired trials")
		ax_delta.grid(axis="y", alpha=0.25)
	else:
		ax_delta.text(0.5, 0.5, "No complete pairs", ha="center", va="center")
		ax_delta.set_axis_off()

	query_ids = [query["id"] for query in queries]
	labels: list[str] = []
	medians: list[float] = []
	for query_id in query_ids:
		per_query = deltas_by_query.get(query_id, [])
		if not per_query:
			continue
		labels.append(query_id)
		medians.append(statistics.median(per_query))
	if medians:
		colors = ["#16a34a" if value < 0 else "#dc2626" for value in medians]
		y_positions = list(range(len(medians)))
		ax_query.barh(y_positions, medians, color=colors, alpha=0.85)
		ax_query.axvline(0, color="#475569", linewidth=1)
		ax_query.set_yticks(y_positions)
		ax_query.set_yticklabels(labels)
		ax_query.invert_yaxis()
		ax_query.set_title("Median Paired Delta By Query")
		ax_query.set_xlabel("priority ms - default ms")
		ax_query.grid(axis="x", alpha=0.25)
	else:
		ax_query.text(0.5, 0.5, "No complete query pairs", ha="center", va="center")
		ax_query.set_axis_off()

	default_mean = summary["default"]["mean"]
	priority_mean = summary["priority"]["mean"]
	if isinstance(default_mean, float) and isinstance(priority_mean, float):
		mean_change_pct = ((priority_mean - default_mean) / default_mean) * 100.0
	else:
		mean_change_pct = None

	ax_text.set_axis_off()
	lines = [
		"CARIS OpenAI service_tier benchmark",
		f"Run started: {started_at.astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')}",
		f"Model: {model}",
		"Reasoning: none    Temperature: 0.0",
		f"Queries: {len(queries)}    Repetitions per tier/query: {repetitions}",
		f"Successful calls: {summary['successful_calls']}    Failed calls: {summary['failed_calls']}",
		"",
		"Latency summary:",
		_tier_line("default", summary["default"]),
		_tier_line("priority", summary["priority"]),
		f"paired mean delta: {_fmt_ms(summary['paired_delta_priority_minus_default']['mean'])}",
		f"paired median delta: {_fmt_ms(summary['paired_delta_priority_minus_default']['median'])}",
		f"unpaired mean change: {_fmt_pct(mean_change_pct)}",
		"",
		"Sequential throughput:",
		f"default: {_fmt_cpm(summary['throughput_calls_per_minute']['default'])}",
		f"priority: {_fmt_cpm(summary['throughput_calls_per_minute']['priority'])}",
		"",
		"Actual service_tier counts:",
		json.dumps(summary["requested_actual_counts"], sort_keys=True),
		"",
		"Negative deltas mean priority was faster.",
	]
	ax_text.text(
		0,
		1,
		"\n".join(lines),
		ha="left",
		va="top",
		family="monospace",
		fontsize=9.8,
		color="#111827",
	)

	fig.suptitle("Default vs Priority OpenAI Responses Latency", fontsize=16, weight="bold")
	output_path.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(output_path, dpi=160)
	plt.close(fig)


def _tier_line(name: str, summary: dict[str, Any]) -> str:
	return (
		f"{name:>8}: n={summary['n']:>3} "
		f"mean={_fmt_ms(summary['mean'])} "
		f"median={_fmt_ms(summary['median'])} "
		f"p90={_fmt_ms(summary['p90'])} "
		f"p95={_fmt_ms(summary['p95'])}"
	)


def _fmt_ms(value: Any) -> str:
	return "n/a" if value is None else f"{float(value):,.0f} ms"


def _fmt_pct(value: Any) -> str:
	return "n/a" if value is None else f"{float(value):+.1f}%"


def _fmt_cpm(value: Any) -> str:
	return "n/a" if value is None else f"{float(value):.2f} calls/min"


def print_summary(results: list[TrialResult]) -> None:
	print(json.dumps(summarize(results), indent=2, sort_keys=True))
	failures = [
		result
		for result in results
		if result.error_type is not None or result.status != "completed"
	]
	if failures:
		print("\nFailures:")
		for failure in failures[:10]:
			print(
				f"- {failure.requested_tier} {failure.query_id} "
				f"status={failure.status} {failure.error_type}: {failure.error_message}"
			)


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser()
	parser.add_argument("--repetitions", type=int, default=10)
	parser.add_argument("--seed", type=int, default=32)
	parser.add_argument("--model", default=USER_FACING_LLM_MODEL)
	parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
	parser.add_argument("--max-output-tokens", type=int, default=800)
	parser.add_argument("--timeout-seconds", type=float, default=120.0)
	parser.add_argument("--sleep-seconds", type=float, default=0.15)
	parser.add_argument("--retry-attempts", type=int, default=3)
	parser.add_argument(
		"--max-queries",
		type=int,
		default=len(BENCHMARK_QUERIES),
		help="Use the first N benchmark queries after the static list order.",
	)
	parser.add_argument("--skip-warmup", action="store_true")
	return parser.parse_args()


def main() -> int:
	args = parse_args()
	if args.repetitions <= 0:
		raise SystemExit("--repetitions must be positive")
	if args.max_queries <= 0:
		raise SystemExit("--max-queries must be positive")
	if args.max_output_tokens <= 0:
		raise SystemExit("--max-output-tokens must be positive")
	if args.retry_attempts <= 0:
		raise SystemExit("--retry-attempts must be positive")

	queries = BENCHMARK_QUERIES[: args.max_queries]
	client = OpenAI(max_retries=0, timeout=args.timeout_seconds)
	if not args.skip_warmup:
		warmup(
			client=client,
			model=args.model,
			max_output_tokens=args.max_output_tokens,
		)

	started_at = datetime.now(timezone.utc)
	trials = build_trials(
		repetitions=args.repetitions,
		queries=queries,
		seed=args.seed,
	)
	results: list[TrialResult] = []
	for idx, trial in enumerate(trials, start=1):
		result = run_trial(
			client=client,
			model=args.model,
			trial=trial,
			max_output_tokens=args.max_output_tokens,
			retry_attempts=args.retry_attempts,
		)
		results.append(result)
		print(
			f"{idx:03d}/{len(trials)} {trial.query_id:<15} "
			f"requested={result.requested_tier:<8} actual={result.actual_tier or 'none':<8} "
			f"status={result.status:<9} duration_ms={result.duration_ms:,.0f} "
			f"attempts={result.attempts}"
		)
		if idx < len(trials) and args.sleep_seconds > 0:
			time.sleep(args.sleep_seconds)

	print_summary(results)
	plot_results(
		results=results,
		output_path=args.output,
		started_at=started_at,
		model=args.model,
		queries=queries,
		repetitions=args.repetitions,
	)
	print(f"\nwrote {args.output}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
