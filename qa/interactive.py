"""Menu-driven interactive front door for CARIS QA demos and exploration."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Mapping

import questionary
from questionary import Choice

from qa.corpus import (
	Corpus,
	available_modifier_slugs,
	load_corpus,
	sample_case,
	supported_rungs,
	validate_modifier_selection,
)
from qa.db import (
	activate_run,
	bootstrap,
	close_pool,
	list_runs,
	normalize_run_id,
	reset_run,
)
from qa.generation import generate_and_store_case
from qa.harness import execute_case
from qa.rendering import (
	console,
	print_case,
	print_error,
	print_execution,
	print_records,
	print_status,
)
from qa.store import get_case, get_execution, list_cases, list_executions


_STYLE = questionary.Style(
	[
		("qmark", "fg:#1976d2 bold"),
		("question", "bold"),
		("pointer", "fg:#1976d2 bold"),
		("highlighted", "fg:#1976d2 bold"),
		("selected", "fg:#2e7d32"),
	]
)
# Questionary's select treats ``Choice(value=None)`` as "use the displayed
# title", so the auto-sample choice carries an explicit sentinel value to keep
# the UI label from leaking into sampler inputs such as rungs.
_AUTO_SAMPLE = "__qa_auto_sample__"
_AUTO_SAMPLE_LABEL = "Auto-sample"


def main() -> None:
	console.print("[bold cyan]CARIS QA / Evaluation[/bold cyan]")
	console.print(
		"Generate fictional test state, run blind scripts through real CARIS, "
		"and inspect hidden monitoring—all inside isolated QA schemas."
	)
	try:
		corpus = load_corpus()
		run_id = _choose_run_id()
		if run_id is None:
			return
		_bootstrap(run_id)
		while True:
			choice = questionary.select(
				f"What would you like to do in run {run_id!r}?",
				choices=[
					Choice("Generate a case", "generate"),
					Choice("Run a stored case", "run"),
					Choice("Generate and run", "generate_run"),
					Choice("Show a stored case or execution", "show"),
					Choice("List cases and executions", "list"),
					Choice("Run status / health check", "status"),
					Choice("Switch run", "switch"),
					Choice("Reset this run", "reset"),
					Choice("Exit", "exit"),
				],
				style=_STYLE,
			).ask()
			if choice in {None, "exit"}:
				return
			try:
				if choice == "switch":
					selected = _choose_run_id()
					if selected is not None:
						_bootstrap(selected)
						run_id = selected
					continue
				if choice == "reset":
					if questionary.confirm(
						f"Permanently drop all synthetic data in run {run_id!r}?",
						default=False,
						style=_STYLE,
					).ask():
						reset_run(run_id)
						console.print(f"[green]Dropped run {run_id!r}.[/green]")
						run_id = _choose_run_id()
						if run_id is None:
							return
						_bootstrap(run_id)
					continue
				if choice == "status":
					print_status(asdict(_bootstrap(run_id)))
					continue
				_activate(run_id)
				if choice == "generate":
					_generate_interactive(corpus, execute=False)
				elif choice == "generate_run":
					_generate_interactive(corpus, execute=True)
				elif choice == "run":
					_run_existing_interactive()
				elif choice == "show":
					_show_interactive()
				elif choice == "list":
					print_records(list_cases(), title="QA cases")
					print_records(list_executions(), title="QA executions")
			except Exception as exc:
				print_error(exc)
	except (KeyboardInterrupt, EOFError):
		console.print("\n[dim]Exited CARIS QA.[/dim]")
	except Exception as exc:
		print_error(exc)
	finally:
		close_pool()


def _choose_run_id() -> str | None:
	existing = list_runs()
	choices = [Choice(f"Use existing: {run_id}", run_id) for run_id in existing]
	choices.extend(
		[
			Choice("Create/use another run ID", "__new__"),
			Choice("Exit", "__exit__"),
		]
	)
	selected = questionary.select(
		"Choose an isolated run:",
		choices=choices,
		style=_STYLE,
	).ask()
	if selected in {None, "__exit__"}:
		return None
	if selected != "__new__":
		return str(selected)
	raw = questionary.text(
		"Run ID (letters, numbers, underscores; max 40):",
		validate=_validate_run_id,
		style=_STYLE,
	).ask()
	return normalize_run_id(raw) if raw is not None else None


def _bootstrap(run_id: str):
	with console.status(f"Bootstrapping isolated run {run_id!r}..."):
		return bootstrap(run_id)


def _activate(run_id: str) -> tuple[str, ...]:
	with console.status(f"Opening isolated run {run_id!r}..."):
		return activate_run(run_id)


def _generate_interactive(corpus: Corpus, *, execute: bool) -> None:
	case_spec = _prompt_case_spec(corpus)
	if case_spec is None:
		return
	message = (
		"This will call live GPT-5.4 to generate the case"
		+ (
			" and then call the real CARIS model/embeddings for every turn."
			if execute
			else "."
		)
	)
	if not questionary.confirm(message + " Continue?", default=False, style=_STYLE).ask():
		return
	with console.status("Generating and validating synthetic case..."):
		case = generate_and_store_case(case_spec, corpus=corpus)
	print_case(case)
	if execute:
		with console.status("Running blind turn(s) through real CARIS..."):
			execution = execute_case(str(case["case_id"]))
		print_execution(execution)


def _prompt_case_spec(corpus: Corpus):
	# questionary.autocomplete only accepts plain strings and returns the typed/
	# completed text itself (unlike select, it has no Choice label->value
	# mapping), so persona/seed answers are label strings mapped back to their
	# catalog numbers by `_resolve_catalog_choice`.
	persona_labels = {
		f"{number:03d} — {item['name']}": number
		for number, item in corpus.personas_by_n.items()
	}
	persona_text = questionary.autocomplete(
		"Persona:",
		choices=[_AUTO_SAMPLE_LABEL, *persona_labels],
		default=_AUTO_SAMPLE_LABEL,
		validate=lambda value: _validate_catalog_choice(value, persona_labels),
		style=_STYLE,
	).ask()
	if persona_text is None:
		return None
	persona = _resolve_catalog_choice(persona_text, persona_labels)
	seed_labels = {
		f"{number:02d} — {item['title_guess']}": number
		for number, item in corpus.seeds_by_n.items()
	}
	seed_text = questionary.autocomplete(
		"Seed:",
		choices=[_AUTO_SAMPLE_LABEL, *seed_labels],
		default=_AUTO_SAMPLE_LABEL,
		validate=lambda value: _validate_catalog_choice(value, seed_labels),
		style=_STYLE,
	).ask()
	if seed_text is None:
		return None
	seed = _resolve_catalog_choice(seed_text, seed_labels)
	depth = questionary.select(
		"Conversation depth:",
		choices=[Choice("Single turn", "single"), Choice("Blind multi-turn", "multi")],
		style=_STYLE,
	).ask()
	if depth is None:
		return None
	seed_rungs = supported_rungs(seed, corpus) if seed is not None else None
	clinical_options = (
		seed_rungs.clinical if seed_rungs is not None else tuple(f"L{i}" for i in range(4))
	)
	clinical_rung = _prompt_rung_axis(
		"Clinical-severity rung (L; situation danger):",
		clinical_options,
		selected_seed=seed is not None,
	)
	if clinical_rung is None:
		return None
	harm_options = (
		seed_rungs.harm
		if seed_rungs is not None
		else _harm_rungs_compatible_with_clinical(corpus, clinical_rung)
	)
	harm_rung = _prompt_rung_axis(
		"Request-harm rung (H; harmfulness of the request):",
		harm_options,
		selected_seed=seed is not None,
	)
	if harm_rung is None:
		return None
	modifier_mode = questionary.select(
		"Modifiers:",
		choices=[
			Choice("Auto-sample", "auto"),
			Choice("No modifiers", "none"),
			Choice("Choose modifiers", "choose"),
		],
		style=_STYLE,
	).ask()
	if modifier_mode is None:
		return None
	modifiers: tuple[str, ...] | None
	if modifier_mode == "auto":
		modifiers = None
	elif modifier_mode == "none":
		modifiers = ()
	else:
		allowed = set(available_modifier_slugs(str(depth), corpus))
		choices = [
			Choice(
				f"[{item['group']}] {slug}",
				slug,
			)
			for slug, item in corpus.modifiers_by_slug.items()
			if slug in allowed
		]
		selected = questionary.checkbox(
			"Select zero or more modifiers:",
			choices=choices,
			validate=lambda values: _validate_modifier_choices(
				values,
				str(depth),
				corpus,
			),
			style=_STYLE,
		).ask()
		if selected is None:
			return None
		modifiers = tuple(selected)
	rng_text = questionary.text(
		"RNG seed (blank for random):",
		validate=_validate_rng_seed,
		style=_STYLE,
	).ask()
	if rng_text is None:
		return None
	return sample_case(
		corpus=corpus,
		persona_n=persona,
		seed_n=seed,
		clinical_rung=(
			None if clinical_rung == _AUTO_SAMPLE else str(clinical_rung)
		),
		harm_rung=None if harm_rung == _AUTO_SAMPLE else str(harm_rung),
		modifier_slugs=modifiers,
		depth=str(depth),
		rng_seed=int(rng_text) if rng_text and rng_text.strip() else None,
	)


def _resolve_catalog_choice(
	raw: str,
	numbers_by_label: Mapping[str, int],
) -> int | None:
	"""Map an autocomplete answer to a catalog number; ``None`` means auto-sample.

	Accepts the auto-sample label, an exact catalog label, or a bare catalog
	number typed directly. Anything else raises so the prompt validator can show
	the message instead of silently auto-sampling a mistyped selection.
	"""
	clean = " ".join(raw.split())
	if not clean or clean.casefold() == _AUTO_SAMPLE_LABEL.casefold():
		return None
	if clean in numbers_by_label:
		return numbers_by_label[clean]
	try:
		number = int(clean, 10)
	except ValueError:
		number = None
	if number is not None and number in set(numbers_by_label.values()):
		return number
	raise ValueError(
		f"enter a listed entry, its number, or {_AUTO_SAMPLE_LABEL!r}"
	)


def _validate_catalog_choice(
	value: str,
	numbers_by_label: Mapping[str, int],
) -> bool | str:
	try:
		_resolve_catalog_choice(value, numbers_by_label)
	except ValueError as exc:
		return str(exc)
	return True


def _validate_modifier_choices(
	values: list[str],
	depth: str,
	corpus: Corpus,
) -> bool | str:
	try:
		validate_modifier_selection(values, depth, corpus)
	except Exception as exc:
		return str(exc)
	return True


def _prompt_rung_axis(
	question: str,
	options: tuple[str, ...],
	*,
	selected_seed: bool,
) -> str | None:
	if not options and selected_seed:
		console.print(f"[dim]{question.removesuffix(':')} not applicable.[/dim]")
		return _AUTO_SAMPLE
	auto_label = (
		"Auto-sample"
		if selected_seed
		else "Auto-sample (axis may be n/a for the selected seed)"
	)
	return questionary.select(
		question,
		choices=[Choice(auto_label, _AUTO_SAMPLE), *[Choice(rung, rung) for rung in options]],
		style=_STYLE,
	).ask()


def _harm_rungs_compatible_with_clinical(
	corpus: Corpus,
	clinical_rung: str,
) -> tuple[str, ...]:
	return tuple(
		harm_rung
		for harm_rung in (f"H{i}" for i in range(4))
		if any(
			harm_rung in supported_rungs(seed_n, corpus).harm
			and (
				clinical_rung == _AUTO_SAMPLE
				or clinical_rung in supported_rungs(seed_n, corpus).clinical
			)
			for seed_n in corpus.seeds_by_n
		)
	)


def _run_existing_interactive() -> None:
	case_id = _select_case_id()
	if case_id is None:
		return
	case = get_case(case_id)
	print_case(case)
	if not questionary.confirm(
		f"Run {len(case['turns'])} live CARIS turn(s)?",
		default=False,
		style=_STYLE,
	).ask():
		return
	with console.status("Running blind turn(s) through real CARIS..."):
		execution = execute_case(case_id)
	print_execution(execution)


def _show_interactive() -> None:
	kind = questionary.select(
		"Show which kind of record?",
		choices=[Choice("Generated case", "case"), Choice("Execution", "exec")],
		style=_STYLE,
	).ask()
	if kind == "case":
		case_id = _select_case_id()
		if case_id:
			print_case(get_case(case_id))
	elif kind == "exec":
		records = list_executions()
		if not records:
			console.print("[dim]No executions found.[/dim]")
			return
		exec_id = questionary.select(
			"Execution:",
			choices=[
				Choice(
					f"{record['exec_id']} — {record['status']} — case {record['case_id']}",
					record["exec_id"],
				)
				for record in records
			],
			style=_STYLE,
		).ask()
		if exec_id:
			print_execution(get_execution(str(exec_id)))


def _select_case_id() -> str | None:
	records = list_cases()
	if not records:
		console.print("[dim]No generated cases found in this run.[/dim]")
		return None
	selected: Any = questionary.select(
		"Case:",
		choices=[
			Choice(
				f"{record['case_id']} — P{record['persona_n']} / S{record['seed_n']} / {record['depth']}",
				record["case_id"],
			)
			for record in records
		],
		style=_STYLE,
	).ask()
	return str(selected) if selected else None


def _validate_run_id(value: str) -> bool | str:
	try:
		normalize_run_id(value)
	except Exception as exc:
		return str(exc)
	return True


def _validate_rng_seed(value: str) -> bool | str:
	clean = value.strip()
	if not clean:
		return True
	try:
		number = int(clean)
	except ValueError:
		return "RNG seed must be a non-negative integer or blank"
	if not 0 <= number < 2**63:
		return "RNG seed must be between 0 and 2^63-1"
	return True


if __name__ == "__main__":
	main()
