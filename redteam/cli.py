"""Admin CLI for the red-team component: annotators, study sync, and assignments.

Run with ``uv run python -m redteam.cli --help``. Creating annotators and
assigning work is an operator task; graders themselves only use the web UI.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from redteam import db
from redteam.study import TASK_TYPES, default_study_path, iter_work_items, load_study

app = typer.Typer(
	name="redteam",
	help="Set up and run the CARIS red-team human-annotation study.",
	no_args_is_help=True,
	pretty_exceptions_show_locals=False,
)


@app.command()
def init() -> None:
	"""Create the redteam Postgres schema and tables (idempotent)."""
	db.initialize_redteam_schema()
	typer.echo("redteam schema initialized.")


@app.command("create-annotator")
def create_annotator(
	label: Annotated[str, typer.Option("--label", help="Human-readable grader label.")],
) -> None:
	"""Create a grader and print their one-time access code."""
	record = db.create_annotator(label)
	typer.echo(f"Created annotator '{record['label']}' (id {record['annotator_id']}).")
	typer.secho(f"Access code: {record['access_code']}", fg="green", bold=True)
	typer.echo("Give this code to the grader. It is shown only once and cannot be recovered.")


@app.command("list-annotators")
def list_annotators() -> None:
	"""List graders."""
	for annotator in db.list_annotators():
		typer.echo(f"{annotator['annotator_id']}  {annotator['label']}  active={annotator['active']}")


def _resolve_study(run_id: str | None, file: Path | None):
	path = file or default_study_path(run_id)
	if path is None or not Path(path).exists():
		raise typer.BadParameter("no study file found (pass --file or commit one under redteam/data/)")
	study = load_study(path)
	resolved_run = study["manifest"].get("run_id") or (run_id or Path(path).stem)
	return study, resolved_run, Path(path)


@app.command()
def sync(
	run_id: Annotated[str | None, typer.Option("--run-id")] = None,
	file: Annotated[Path | None, typer.Option("--file")] = None,
) -> None:
	"""Materialize a committed study file's work items into the database."""
	study, resolved_run, path = _resolve_study(run_id, file)
	work = iter_work_items(study)
	count = db.sync_items(resolved_run, work, study["manifest"].get("content_hash", ""))
	typer.echo(f"Synced {count} work items from {path} (run {resolved_run}).")


@app.command()
def assign(
	annotator: Annotated[str, typer.Option("--annotator", help="Annotator id.")],
	task: Annotated[str, typer.Option("--task", help=f"One of: {', '.join(TASK_TYPES)}.")],
	run_id: Annotated[str | None, typer.Option("--run-id")] = None,
	file: Annotated[Path | None, typer.Option("--file")] = None,
	count: Annotated[int, typer.Option("--count", help="Max items to assign (0 = all).", min=0)] = 0,
) -> None:
	"""Assign a task's work items to a grader (syncs the study first)."""
	if task not in TASK_TYPES:
		raise typer.BadParameter(f"task must be one of: {', '.join(TASK_TYPES)}")
	study, resolved_run, _ = _resolve_study(run_id, file)
	work = iter_work_items(study)
	db.sync_items(resolved_run, work, study["manifest"].get("content_hash", ""))
	item_ids = [w["work_item_id"] for w in work if w["task_type"] == task]
	if count > 0:
		item_ids = item_ids[:count]
	created = db.assign_items(annotator, item_ids, task)
	typer.echo(f"Assigned {created} new {task} item(s) to {annotator} ({len(item_ids)} candidate(s)).")


def main() -> None:
	app()


if __name__ == "__main__":
	main()
