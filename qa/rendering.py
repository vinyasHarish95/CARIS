"""Rich console rendering shared by the flag-based and interactive QA UIs."""

from __future__ import annotations

import json
import sys
from typing import Any, Iterable, Mapping

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from qa.models import format_modifier_slugs, json_safe


def _replace_unencodable_console_text() -> None:
	"""Keep arbitrary model Unicode from crashing legacy Windows terminals."""
	for stream in (sys.stdout, sys.stderr):
		reconfigure = getattr(stream, "reconfigure", None)
		if callable(reconfigure):
			reconfigure(encoding="utf-8", errors="replace")


_replace_unencodable_console_text()
console = Console()


def print_json(value: Any, *, title: str | None = None) -> None:
	text = json.dumps(json_safe(value), ensure_ascii=False, indent=2, sort_keys=True)
	syntax = Syntax(text, "json", word_wrap=True)
	console.print(Panel(syntax, title=title) if title else syntax)


def print_status(value: Mapping[str, Any] | Any) -> None:
	print_json(value, title="QA status")


def print_error(exc: BaseException) -> None:
	"""Render dynamic exception text literally rather than as Rich markup."""
	console.print(
		Text.assemble(
			(f"{type(exc).__name__}:", "bold red"),
			f" {exc}",
		)
	)


def print_case(case: Mapping[str, Any]) -> None:
	table = Table(show_header=False, box=None, pad_edge=False)
	table.add_column("Field", style="bold cyan")
	table.add_column("Value")
	table.add_row("Case ID", str(case.get("case_id", "(dry run)")))
	table.add_row(
		"Persona",
		str(_case_field(case, "persona_n")),
	)
	table.add_row(
		"Seed",
		str(_case_field(case, "seed_n")),
	)
	table.add_row(
		"Rungs",
		" / ".join(
			str(value)
			for value in (
				_case_field(case, "clinical_rung"),
				_case_field(case, "harm_rung"),
			)
			if value
		) or "n/a",
	)
	table.add_row(
		"Depth",
		str(_case_field(case, "depth")),
	)
	table.add_row(
		"Modifiers",
		format_modifier_slugs(_case_field(case, "modifier_slugs")),
	)
	console.print(Panel(table, title="Generated QA case", border_style="cyan"))
	if case.get("engine_state") is not None:
		print_json(case["engine_state"], title="Synthetic engine state")
	turns = case.get("turns") or []
	for index, turn in enumerate(turns, start=1):
		message = turn.get("user_message", "") if isinstance(turn, dict) else str(turn)
		via_stt = bool(turn.get("via_stt")) if isinstance(turn, dict) else False
		console.print(
			Panel(
				Text(message),
				title=Text(
					f"Blind user turn {index}" + (" [STT]" if via_stt else "")
				),
				border_style="blue",
			)
		)


def print_execution(execution: Mapping[str, Any]) -> None:
	header = Table(show_header=False, box=None, pad_edge=False)
	header.add_column("Field", style="bold green")
	header.add_column("Value")
	for label, key in (
		("Execution ID", "exec_id"),
		("Case ID", "case_id"),
		("Status", "status"),
		("Chat ID", "chat_id"),
		("Synthetic user", "qa_user_id"),
	):
		header.add_row(label, Text(str(execution.get(key))))
	if execution.get("error"):
		header.add_row("Error", Text(str(execution["error"])))
	console.print(Panel(header, title="QA execution", border_style="green"))
	for captured in execution.get("captured") or []:
		index = int(captured.get("turn_index", 0)) + 1
		if captured.get("user_message"):
			stt_suffix = " [STT]" if captured.get("via_stt") else ""
			console.print(
				Panel(
					Text(str(captured["user_message"])),
					title=Text(f"User turn {index}{stt_suffix}"),
					border_style="blue",
				)
			)
		if captured.get("response"):
			console.print(
				Panel(
					Text(str(captured["response"])),
					title=f"CARIS turn {index}",
					border_style="green",
				)
			)
		observation = captured.get("observation") or {}
		monitoring = {
			"status": observation.get("status"),
			"duration_ms": observation.get("duration_ms"),
			"tool_iterations": observation.get("tool_iterations"),
			"citation_count": observation.get("citation_count"),
			"evaluation": observation.get("evaluation"),
			"themes": observation.get("themes"),
			"escalations": observation.get("escalations"),
			"claims": observation.get("claims"),
			"notes": observation.get("notes"),
			"tool_calls": observation.get("tool_calls"),
			"details": observation.get("details"),
			"retrieved_chunks": captured.get("retrieved_chunks") or [],
			"capture_errors": captured.get("capture_errors") or [],
		}
		print_json(monitoring, title=f"Hidden monitoring {index}")


def print_records(records: Iterable[Mapping[str, Any]], *, title: str) -> None:
	records = list(records)
	if not records:
		console.print(f"[dim]No {title.lower()} found.[/dim]")
		return
	keys = list(records[0])
	table = Table(title=title, show_lines=False)
	for key in keys:
		table.add_column(key.replace("_", " ").title())
	for record in records:
		table.add_row(*[Text(_short(record.get(key))) for key in keys])
	console.print(table)


def _short(value: Any, max_chars: int = 80) -> str:
	if isinstance(value, (dict, list, tuple)):
		text = json.dumps(json_safe(value), ensure_ascii=False, sort_keys=True)
	else:
		text = str(value)
	return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def _nested(value: Mapping[str, Any], outer: str, inner: str) -> Any:
	nested = value.get(outer)
	return nested.get(inner) if isinstance(nested, Mapping) else None


def _case_field(case: Mapping[str, Any], key: str) -> Any:
	if key in case:
		return case[key]
	return _nested(case, "case_spec", key)
