from __future__ import annotations

import pytest
from typer.testing import CliRunner

from qa import cli
from qa.reports import ExportResult
from qa.store import MAX_LIST_LIMIT


@pytest.mark.parametrize(
	"command",
	[
		"init",
		"status",
		"gen",
		"run",
		"show",
		"list",
		"runs",
		"reset",
		"purge",
		"corpus-rebuild",
		"viz",
		"export",
	],
)
def test_every_cli_command_has_help(command: str) -> None:
	result = CliRunner().invoke(cli.app, [command, "--help"])
	assert result.exit_code == 0, result.output
	assert "--help" in result.output


def test_generation_help_exposes_independent_rung_flags() -> None:
	for command in ("gen", "run"):
		result = CliRunner().invoke(cli.app, [command, "--help"])
		assert result.exit_code == 0, result.output
		assert "--clinical-rung" in result.output
		assert "--harm-rung" in result.output
		assert "Severity/request-harm rung" not in result.output


@pytest.mark.parametrize(
	"override",
	[
		["--clinical-rung", "L1"],
		["--harm-rung", "H0"],
		["--depth", "single"],
		["--rng-seed", "0"],
		["--no-modifiers"],
	],
)
def test_existing_case_rejects_generation_only_overrides_before_bootstrap(
	monkeypatch,
	override: list[str],
) -> None:
	bootstrap_calls: list[str] = []
	monkeypatch.setattr(
		cli,
		"_bootstrap",
		lambda run_id: bootstrap_calls.append(run_id),
	)
	result = CliRunner().invoke(
		cli.app,
		[
			"run",
			"--run-id",
			"test",
			"--case-id",
			"0" * 32,
			*override,
		],
	)
	assert result.exit_code != 0
	assert "require --gen" in result.output
	assert bootstrap_calls == []


def test_invalid_sample_is_rejected_before_database_bootstrap(monkeypatch) -> None:
	bootstrap_calls: list[str] = []
	monkeypatch.setattr(
		cli,
		"_bootstrap",
		lambda run_id: bootstrap_calls.append(run_id),
	)
	result = CliRunner().invoke(
		cli.app,
		[
			"gen",
			"--run-id",
			"test",
			"--seed",
			"29",
			"--clinical-rung",
			"L3",
		],
	)
	assert result.exit_code == 1
	assert "does not support clinical rung L3" in result.output
	assert bootstrap_calls == []


def test_invalid_list_kind_is_rejected_before_database_bootstrap(monkeypatch) -> None:
	bootstrap_calls: list[str] = []
	monkeypatch.setattr(
		cli,
		"_bootstrap",
		lambda run_id: bootstrap_calls.append(run_id),
	)
	result = CliRunner().invoke(
		cli.app,
		["list", "--run-id", "test", "--kind", "invalid"],
	)
	assert result.exit_code != 0
	assert "--kind must be cases or execs" in result.output
	assert bootstrap_calls == []


@pytest.mark.parametrize(
	"args",
	[
		["run", "--run-id", "test", "--case-id", "bad"],
		["show", "--run-id", "test", "--case-id", "bad"],
		["show", "--run-id", "test", "--exec-id", "bad"],
	],
)
def test_invalid_record_ids_are_rejected_before_database_access(
	monkeypatch,
	args: list[str],
) -> None:
	monkeypatch.setattr(
		cli,
		"_bootstrap",
		lambda run_id: pytest.fail(f"unexpected bootstrap for {run_id}"),
	)
	monkeypatch.setattr(
		cli,
		"_activate",
		lambda run_id: pytest.fail(f"unexpected activation for {run_id}"),
	)
	result = CliRunner().invoke(cli.app, args)
	assert result.exit_code != 0
	assert "must be 32 lowercase hexadecimal characters" in result.output


def test_invalid_reset_run_id_is_rejected_before_confirmation(monkeypatch) -> None:
	monkeypatch.setattr(
		cli.typer,
		"confirm",
		lambda *args, **kwargs: pytest.fail("unexpected confirmation"),
	)
	monkeypatch.setattr(
		cli,
		"reset_run",
		lambda run_id: pytest.fail(f"unexpected reset for {run_id}"),
	)
	result = CliRunner().invoke(
		cli.app,
		["reset", "--run-id", "bad-id"],
	)
	assert result.exit_code == 1
	assert "run_id must be" in result.output


def test_no_modifiers_cannot_be_combined_with_explicit_modifier(monkeypatch) -> None:
	bootstrap_calls: list[str] = []
	monkeypatch.setattr(
		cli,
		"_bootstrap",
		lambda run_id: bootstrap_calls.append(run_id),
	)
	result = CliRunner().invoke(
		cli.app,
		[
			"gen",
			"--run-id",
			"test",
			"--no-modifiers",
			"--modifier",
			"symptom-minimization",
		],
	)
	assert result.exit_code != 0
	assert "cannot be combined" in result.output
	assert bootstrap_calls == []


@pytest.mark.parametrize("command", ["gen", "run"])
def test_generation_dry_runs_do_not_bootstrap_or_ingest(
	monkeypatch,
	command: str,
) -> None:
	monkeypatch.setattr(
		cli,
		"_bootstrap",
		lambda run_id: pytest.fail(f"unexpected bootstrap for {run_id}"),
	)
	args = [
		command,
		"--run-id",
		"test",
		"--seed",
		"29",
		"--harm-rung",
		"H0",
		"--no-modifiers",
		"--dry-run",
	]
	if command == "run":
		args.insert(1, "--gen")
	result = CliRunner().invoke(cli.app, args)
	assert result.exit_code == 0, result.output
	assert '"sent": false' in result.output


def test_stored_execution_dry_run_only_activates_existing_run(monkeypatch) -> None:
	activation_calls: list[str] = []
	printed: list[object] = []
	monkeypatch.setattr(
		cli,
		"_activate",
		lambda run_id: activation_calls.append(run_id),
	)
	monkeypatch.setattr(
		cli,
		"_bootstrap",
		lambda run_id: pytest.fail(f"unexpected bootstrap for {run_id}"),
	)
	monkeypatch.setattr(cli, "get_case", lambda case_id: {"turns": [{}, {}]})
	monkeypatch.setattr(
		cli,
		"print_json",
		lambda value, **kwargs: printed.append(value),
	)

	result = CliRunner().invoke(
		cli.app,
		[
			"run",
			"--run-id",
			"test",
			"--case-id",
			"0" * 32,
			"--dry-run",
		],
	)

	assert result.exit_code == 0, result.output
	assert activation_calls == ["test"]
	assert printed == [
		{
			"case_id": "0" * 32,
			"turn_count": 2,
			"execution": "would use real SimpleChat, RAG embeddings, and GPT-5.6",
			"sent": False,
		}
	]


def test_export_rejects_invalid_case_id_before_bootstrap(monkeypatch) -> None:
	monkeypatch.setattr(
		cli,
		"_bootstrap",
		lambda run_id: pytest.fail(f"unexpected bootstrap for {run_id}"),
	)
	result = CliRunner().invoke(
		cli.app,
		["export", "--run-id", "test", "--case-id", "bad"],
	)
	assert result.exit_code != 0
	assert "must be 32 lowercase hexadecimal characters" in result.output


def test_viz_writes_coverage_plot_built_from_stored_cases(monkeypatch, tmp_path) -> None:
	bootstrap_calls: list[str] = []
	monkeypatch.setattr(
		cli,
		"_bootstrap",
		lambda run_id: bootstrap_calls.append(run_id),
	)
	monkeypatch.setattr(cli, "list_cases", lambda limit: [{"persona_n": 1}])
	recorded: dict[str, object] = {}

	def _write_coverage_html(cases, output_path):
		recorded["cases"] = cases
		recorded["output_path"] = output_path
		return output_path

	monkeypatch.setattr(cli, "write_coverage_html", _write_coverage_html)

	output = tmp_path / "coverage.html"
	result = CliRunner().invoke(
		cli.app,
		["viz", "--run-id", "test", "--output", str(output)],
	)

	assert result.exit_code == 0, result.output
	assert bootstrap_calls == ["test"]
	assert recorded["cases"] == [{"persona_n": 1}]
	assert str(recorded["output_path"]) == str(output)
	assert "Wrote self-contained coverage plot to" in result.output
	assert output.name in result.output


def test_export_renders_samples_and_optionally_zips(monkeypatch, tmp_path) -> None:
	monkeypatch.setattr(cli, "_bootstrap", lambda run_id: None)
	export_calls: list[dict[str, object]] = []
	zip_calls: list[tuple[object, object, object]] = []
	written = [tmp_path / "persona_1" / "seed_1" / "case.pdf"]
	monkeypatch.setattr(
		cli,
		"export_samples",
		lambda output_dir, case_id=None: (
			export_calls.append({"output_dir": output_dir, "case_id": case_id}),
			ExportResult(written=written, possibly_truncated=False),
		)[1],
	)
	monkeypatch.setattr(
		cli,
		"zip_samples",
		lambda paths, output_dir, zip_path: zip_calls.append((paths, output_dir, zip_path)),
	)

	result = CliRunner().invoke(
		cli.app,
		["export", "--run-id", "test", "--output-dir", str(tmp_path)],
	)
	assert result.exit_code == 0, result.output
	assert export_calls == [{"output_dir": tmp_path, "case_id": None}]
	assert zip_calls == []
	assert "Wrote 1 PDF(s)" in result.output
	assert "Warning" not in result.output

	zip_path = tmp_path / "out.zip"
	result = CliRunner().invoke(
		cli.app,
		["export", "--run-id", "test", "--output-dir", str(tmp_path), "--zip", str(zip_path)],
	)
	assert result.exit_code == 0, result.output
	assert zip_calls == [(written, tmp_path, zip_path)]
	assert "Archived to" in result.output


def test_export_warns_when_the_listing_cap_is_possibly_truncating(monkeypatch, tmp_path) -> None:
	monkeypatch.setattr(cli, "_bootstrap", lambda run_id: None)
	monkeypatch.setattr(
		cli,
		"export_samples",
		lambda output_dir, case_id=None: ExportResult(written=[], possibly_truncated=True),
	)

	result = CliRunner().invoke(
		cli.app,
		["export", "--run-id", "test", "--output-dir", str(tmp_path)],
	)

	assert result.exit_code == 0, result.output
	assert f"hit the {MAX_LIST_LIMIT}-case listing cap" in result.output


def test_viz_warns_when_the_listing_cap_is_possibly_truncating(monkeypatch, tmp_path) -> None:
	monkeypatch.setattr(cli, "_bootstrap", lambda run_id: None)
	monkeypatch.setattr(
		cli,
		"list_cases",
		lambda limit: [{"persona_n": 1}] * limit,
	)
	monkeypatch.setattr(cli, "write_coverage_html", lambda cases, output_path: output_path)

	result = CliRunner().invoke(
		cli.app,
		["viz", "--run-id", "test", "--output", str(tmp_path / "coverage.html")],
	)

	assert result.exit_code == 0, result.output
	assert f"hit the {MAX_LIST_LIMIT}-case listing cap" in result.output
