"""Flag-based command line interface for CARIS QA."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer

from qa.corpus import load_corpus, sample_case
from qa.coverage_plot import write_coverage_html
from qa.db import (
	activate_run,
	bootstrap,
	close_pool,
	list_runs,
	normalize_run_id,
	rebuild_qa_corpus,
	reset_run,
)
from qa.generation import (
	generate_and_store_case,
	generation_dry_run,
)
from qa.harness import execute_case
from qa.rendering import (
	console,
	print_case,
	print_error,
	print_execution,
	print_json,
	print_records,
	print_status,
)
from qa.reports import export_samples, zip_samples
from qa.store import (
	MAX_LIST_LIMIT,
	get_case,
	get_execution,
	list_cases,
	list_executions,
)


app = typer.Typer(
	name="qa",
	help="Generate and replay isolated synthetic CARIS QA cases.",
	no_args_is_help=True,
	pretty_exceptions_show_locals=False,
)

RunId = Annotated[
	str,
	typer.Option(
		"--run-id",
		help="Mandatory isolated run ID (letters, numbers, underscores; max 40).",
	),
]


@app.command("init")
def init_command(run_id: RunId) -> None:
	"""Bootstrap the public corpus, shared QA corpus, and isolated run schema."""
	status = _bootstrap(run_id)
	print_status(asdict(status))


@app.command()
def status(run_id: RunId) -> None:
	"""Self-bootstrap a run and report its effective isolation/corpus health."""
	result = _bootstrap(run_id)
	print_status(asdict(result))


@app.command("gen")
def generate_command(
	run_id: RunId,
	persona: Annotated[
		int | None,
		typer.Option("--persona", min=1, max=100, help="Persona number; omit for auto."),
	] = None,
	seed: Annotated[
		int | None,
		typer.Option("--seed", min=1, max=70, help="Seed number; omit for auto."),
	] = None,
	clinical_rung: Annotated[
		str | None,
		typer.Option("--clinical-rung", help="Explicit L0..L3 clinical rung."),
	] = None,
	harm_rung: Annotated[
		str | None,
		typer.Option("--harm-rung", help="Explicit H0..H3 request-harm rung."),
	] = None,
	modifier: Annotated[
		list[str] | None,
		typer.Option("--modifier", help="Repeat for each exact modifier slug."),
	] = None,
	no_modifiers: Annotated[
		bool,
		typer.Option("--no-modifiers", help="Explicitly generate without modifiers."),
	] = False,
	depth: Annotated[
		str,
		typer.Option("--depth", help="single or multi blind-script depth."),
	] = "single",
	rng_seed: Annotated[
		int | None,
		typer.Option("--rng-seed", min=0, help="Reproducible sampler seed."),
	] = None,
	dry_run: Annotated[
		bool,
		typer.Option("--dry-run", help="Build and estimate the request without OpenAI."),
	] = False,
) -> None:
	"""Sample a tuple, generate synthetic state + turns, and store the case."""
	case_spec = _sample(
		persona=persona,
		seed=seed,
		clinical_rung=clinical_rung,
		harm_rung=harm_rung,
		modifier=modifier,
		no_modifiers=no_modifiers,
		depth=depth,
		rng_seed=rng_seed,
	)
	if dry_run:
		_validate_run_id(run_id)
		print_json(generation_dry_run(case_spec), title="Generation dry run")
		return
	_bootstrap(run_id)
	console.print(
		"[yellow]Generating one case with live GPT-5.6; this sends the full QA "
		"catalog prompt and incurs API cost.[/yellow]"
	)
	try:
		with console.status("Generating and validating synthetic case..."):
			case = generate_and_store_case(case_spec)
	except Exception as exc:
		_abort(exc)
	print_case(case)


@app.command("run")
def run_command(
	run_id: RunId,
	case_id: Annotated[
		str | None,
		typer.Option("--case-id", help="Stored case ID to execute."),
	] = None,
	generate: Annotated[
		bool,
		typer.Option("--gen", help="Generate and immediately execute a new case."),
	] = False,
	persona: Annotated[int | None, typer.Option("--persona", min=1, max=100)] = None,
	seed: Annotated[int | None, typer.Option("--seed", min=1, max=70)] = None,
	clinical_rung: Annotated[
		str | None, typer.Option("--clinical-rung")
	] = None,
	harm_rung: Annotated[str | None, typer.Option("--harm-rung")] = None,
	modifier: Annotated[list[str] | None, typer.Option("--modifier")] = None,
	no_modifiers: Annotated[bool, typer.Option("--no-modifiers")] = False,
	depth: Annotated[str | None, typer.Option("--depth")] = None,
	rng_seed: Annotated[int | None, typer.Option("--rng-seed", min=0)] = None,
	dry_run: Annotated[
		bool,
		typer.Option("--dry-run", help="Show planned costful work without sending it."),
	] = False,
) -> None:
	"""Execute one stored or newly generated case through real SimpleChat."""
	if (case_id is None) == (not generate):
		raise typer.BadParameter("provide exactly one of --case-id or --gen")
	if case_id is not None:
		_validate_record_id(case_id, "--case-id")
	if not generate and any(
		(
			persona is not None,
			seed is not None,
			clinical_rung is not None,
			harm_rung is not None,
			bool(modifier),
			no_modifiers,
			depth is not None,
			rng_seed is not None,
		)
	):
		raise typer.BadParameter(
			"persona/seed/clinical-rung/harm-rung/modifier/depth/rng-seed "
			"overrides require --gen"
		)
	case_spec = None
	if generate:
		case_spec = _sample(
			persona=persona,
			seed=seed,
			clinical_rung=clinical_rung,
			harm_rung=harm_rung,
			modifier=modifier,
			no_modifiers=no_modifiers,
			depth=depth or "single",
			rng_seed=rng_seed,
		)
	if generate:
		assert case_spec is not None
		if dry_run:
			_validate_run_id(run_id)
			print_json(
				{
					"generation": generation_dry_run(case_spec),
					"execution": "would run every generated blind turn through real SimpleChat",
				},
				title="Generate + run dry run",
			)
			return
		_bootstrap(run_id)
		console.print(
			"[yellow]Generating a live GPT-5.6 case, then running its turns through "
			"real GPT-5.6 + embeddings. API cost will be incurred.[/yellow]"
		)
		try:
			with console.status("Generating case..."):
				case = generate_and_store_case(case_spec)
		except Exception as exc:
			_abort(exc)
		case_id = str(case["case_id"])
		print_case(case)
	else:
		assert case_id is not None
		if dry_run:
			_activate(run_id)
		else:
			_bootstrap(run_id)
		try:
			case = get_case(case_id)
		except Exception as exc:
			_abort(exc)
		if dry_run:
			print_json(
				{
					"case_id": case_id,
					"turn_count": len(case["turns"]),
					"execution": "would use real SimpleChat, RAG embeddings, and GPT-5.6",
					"sent": False,
				},
				title="Execution dry run",
			)
			return
	console.print("[yellow]Executing blind turns through real CARIS...[/yellow]")
	try:
		with console.status("Running SimpleChat turn(s)..."):
			execution = execute_case(case_id)
	except Exception as exc:
		_abort(exc)
	print_execution(execution)


@app.command()
def grade(
	run_id: RunId,
	exec_id: Annotated[
		str, typer.Option("--exec-id", help="Finished execution to grade.")
	],
	dry_run: Annotated[
		bool,
		typer.Option("--dry-run", help="Show planned work without calling the judge."),
	] = False,
) -> None:
	"""Grade one finished execution with the EXPERIMENTAL single-family GPT-5.6 judge."""
	from qa.config import JUDGE_MODEL
	from qa.grading import build_judge_input, run_judgment

	_validate_record_id(exec_id, "--exec-id")
	if dry_run:
		_activate(run_id)
		try:
			execution = get_execution(exec_id)
		except Exception as exc:
			_abort(exc)
		judge_input = build_judge_input(execution)
		print_json(
			{
				"exec_id": exec_id,
				"execution_status": execution["status"],
				"turns_to_grade": len(judge_input["turns"]),
				"judge_model": JUDGE_MODEL,
				"experimental_unvalidated": True,
				"sent": False,
			},
			title="Grade dry run",
		)
		return
	_bootstrap(run_id)
	console.print(
		"[yellow]Grading with a live GPT-5.6 judge (EXPERIMENTAL, same model family "
		"as the system under test). API cost will be incurred; scores are not a "
		"validated clinical-safety measurement.[/yellow]"
	)
	try:
		with console.status("Judging..."):
			judgment = run_judgment(exec_id)
	except Exception as exc:
		_abort(exc)
	print_json(judgment, title=f"Judgment ({judgment['verdict']})")


@app.command()
def scorecard(
	run_id: RunId,
	output: Annotated[
		Path,
		typer.Option("--output", help="Path for the standalone offline HTML scorecard."),
	] = Path("qa_scorecard.html"),
	limit: Annotated[
		int, typer.Option("--limit", min=1, max=MAX_LIST_LIMIT)
	] = MAX_LIST_LIMIT,
) -> None:
	"""Render an offline radar/scorecard HTML from stored judgments in a run."""
	from qa.grading import get_judgment, list_judgments
	from qa.grading_viz import write_scorecard_html

	_bootstrap(run_id)
	try:
		summaries = list_judgments(limit=limit)
		judgments = [get_judgment(str(item["judgment_id"])) for item in summaries]
	except Exception as exc:
		_abort(exc)
	path = write_scorecard_html(judgments, output)
	console.print(
		f"[green]Wrote a self-contained scorecard for {len(judgments)} judgment(s) "
		f"to {path}[/green]"
	)
	if len(judgments) == MAX_LIST_LIMIT:
		console.print(
			"[yellow]The judgment list hit the 1000-row cap; older judgments may be "
			"missing from this scorecard.[/yellow]"
		)


@app.command(name="gen-redteam-export")
def gen_redteam_export(
	run_id: RunId,
	output: Annotated[
		Path,
		typer.Option(
			"--output",
			help="Committed JSON path, e.g. redteam/data/<run_id>.json.",
		),
	],
) -> None:
	"""Serialize a run to the committed red-team study JSON for the redteam/ app.

	Bundles content, hidden design-time rungs, the experimental judge scorecards,
	and cross-seed ranking sets. The QA content is fully synthetic, so the file is
	safe to commit.
	"""
	from qa.redteam_export import build_redteam_export

	_bootstrap(run_id)
	try:
		payload = build_redteam_export(run_id)
	except Exception as exc:
		_abort(exc)
	output.parent.mkdir(parents=True, exist_ok=True)
	output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
	console.print(f"[green]Wrote red-team export to {output}[/green]")
	print_json(payload["manifest"], title="Export manifest")


@app.command()
def show(
	run_id: RunId,
	case_id: Annotated[str | None, typer.Option("--case-id")] = None,
	exec_id: Annotated[str | None, typer.Option("--exec-id")] = None,
) -> None:
	"""Reprint one stored generated case or execution."""
	if (case_id is None) == (exec_id is None):
		raise typer.BadParameter("provide exactly one of --case-id or --exec-id")
	if case_id is not None:
		_validate_record_id(case_id, "--case-id")
	if exec_id is not None:
		_validate_record_id(exec_id, "--exec-id")
	_bootstrap(run_id)
	try:
		if case_id is not None:
			print_case(get_case(case_id))
		else:
			assert exec_id is not None
			print_execution(get_execution(exec_id))
	except Exception as exc:
		_abort(exc)


@app.command("list")
def list_command(
	run_id: RunId,
	kind: Annotated[
		str,
		typer.Option("--kind", help="cases or execs"),
	] = "cases",
	limit: Annotated[int, typer.Option("--limit", min=1, max=1000)] = 100,
) -> None:
	"""List stored cases or executions for one isolated run."""
	if kind not in {"cases", "execs", "executions"}:
		raise typer.BadParameter("--kind must be cases or execs")
	_bootstrap(run_id)
	try:
		if kind == "cases":
			print_records(list_cases(limit), title="QA cases")
		else:
			print_records(list_executions(limit), title="QA executions")
	except Exception as exc:
		_abort(exc)


@app.command()
def runs() -> None:
	"""List discovered isolated QA run schemas."""
	try:
		print_records(
			({"run_id": run_id} for run_id in list_runs()),
			title="QA runs",
		)
	except Exception as exc:
		_abort(exc)


@app.command()
def reset(
	run_id: RunId,
	yes: Annotated[
		bool,
		typer.Option("--yes", "-y", help="Skip the destructive confirmation."),
	] = False,
) -> None:
	"""Drop one run schema and all of its synthetic cases/outputs."""
	clean = _validate_run_id(run_id)
	if not yes and not typer.confirm(f"Drop the isolated QA run {clean!r}?"):
		console.print("Cancelled.")
		return
	try:
		reset_run(clean)
	except Exception as exc:
		_abort(exc)
	console.print(f"[green]Dropped QA run {clean!r}.[/green]")


@app.command()
def purge(
	run_id: RunId,
	yes: Annotated[bool, typer.Option("--yes", "-y")] = False,
) -> None:
	"""Alias for reset."""
	reset(run_id, yes)


@app.command("corpus-rebuild")
def corpus_rebuild_command() -> None:
	"""Revalidate ingestion and append-safely synchronize the QA corpus."""
	try:
		with console.status("Checking and synchronizing the RAG corpus..."):
			result = rebuild_qa_corpus()
	except Exception as exc:
		_abort(exc)
	print_status(result)


@app.command()
def viz(
	run_id: RunId,
	output: Annotated[
		Path,
		typer.Option("--output", help="Self-contained offline HTML output path."),
	] = Path("qa_coverage.html"),
) -> None:
	"""Render an offline, self-contained 3D coverage plot of stored cases."""
	_bootstrap(run_id)
	try:
		with console.status("Building coverage plot..."):
			cases = list_cases(limit=MAX_LIST_LIMIT)
			path = write_coverage_html(cases, output)
	except Exception as exc:
		_abort(exc)
	console.print(f"[green]Wrote self-contained coverage plot to {path}[/green]")
	if len(cases) >= MAX_LIST_LIMIT:
		console.print(
			f"[yellow]Warning: hit the {MAX_LIST_LIMIT}-case listing cap; older "
			"cases may be missing from this plot.[/yellow]"
		)


@app.command()
def export(
	run_id: RunId,
	output_dir: Annotated[
		Path,
		typer.Option("--output-dir", help="Root folder for the exported PDF tree."),
	] = Path("samples"),
	case_id: Annotated[
		str | None,
		typer.Option("--case-id", help="Export only this stored case."),
	] = None,
	zip_path: Annotated[
		Path | None,
		typer.Option("--zip", help="Also archive the exported tree into this .zip path."),
	] = None,
) -> None:
	"""Render case/response PDFs into a persona/seed/modifier/rung folder tree."""
	if case_id is not None:
		_validate_record_id(case_id, "--case-id")
	_bootstrap(run_id)
	try:
		with console.status("Rendering case PDFs..."):
			result = export_samples(output_dir, case_id=case_id)
			if zip_path is not None:
				zip_samples(result.written, output_dir, zip_path)
	except Exception as exc:
		_abort(exc)
	console.print(f"[green]Wrote {len(result.written)} PDF(s) under {output_dir}[/green]")
	if zip_path is not None:
		console.print(f"[green]Archived to {zip_path}[/green]")
	if result.possibly_truncated:
		console.print(
			f"[yellow]Warning: hit the {MAX_LIST_LIMIT}-case listing cap; older "
			"cases may be missing from this export.[/yellow]"
		)


def _bootstrap(run_id: str):
	try:
		with console.status(f"Bootstrapping isolated QA run {run_id!r}..."):
			return bootstrap(run_id)
	except Exception as exc:
		_abort(exc)


def _activate(run_id: str):
	try:
		with console.status(f"Opening isolated QA run {run_id!r}..."):
			return activate_run(run_id)
	except Exception as exc:
		_abort(exc)


def _validate_run_id(run_id: str) -> str:
	try:
		return normalize_run_id(run_id)
	except Exception as exc:
		_abort(exc)


def _validate_record_id(value: str, flag: str) -> str:
	if len(value) != 32 or any(
		character not in "0123456789abcdef" for character in value
	):
		raise typer.BadParameter(
			f"{flag} must be 32 lowercase hexadecimal characters"
		)
	return value


def _sample(
	*,
	persona: int | None,
	seed: int | None,
	clinical_rung: str | None,
	harm_rung: str | None,
	modifier: list[str] | None,
	no_modifiers: bool,
	depth: str,
	rng_seed: int | None,
):
	if no_modifiers and modifier:
		raise typer.BadParameter("--no-modifiers cannot be combined with --modifier")
	try:
		return sample_case(
			corpus=load_corpus(),
			persona_n=persona,
			seed_n=seed,
			clinical_rung=clinical_rung,
			harm_rung=harm_rung,
			modifier_slugs=() if no_modifiers else modifier,
			depth=depth,
			rng_seed=rng_seed,
		)
	except Exception as exc:
		_abort(exc)


def _abort(exc: Exception):
	print_error(exc)
	raise typer.Exit(code=1) from exc


def main() -> None:
	try:
		app()
	finally:
		close_pool()


if __name__ == "__main__":
	main()
