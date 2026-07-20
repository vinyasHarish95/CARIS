import io
import json
from zipfile import ZipFile

import pytest

import utils.deploy as deploy


def _deploy_zip_bytes(
	*,
	include_supervisor: bool,
	include_rag_cache: bool = True,
) -> bytes:
	buffer = io.BytesIO()
	with ZipFile(buffer, "w") as archive:
		archive.writestr("pyproject.toml", "[project]\nname='caris'\n")
		archive.writestr("backend/entrypoint.py", "")
		archive.writestr("backend/voice_media_gateway.py", "")
		if include_supervisor:
			archive.writestr("utils/process_supervisor.py", "")
		if include_rag_cache:
			archive.writestr("cache/rag.sqlite3", b"SQLite format 3\0")
		archive.writestr("rag_docs/manifest.json", json.dumps([]))
	return buffer.getvalue()


def test_deploy_zip_requires_the_supervised_runtime(monkeypatch) -> None:
	archive_bytes = _deploy_zip_bytes(include_supervisor=False)
	real_zip_file = ZipFile

	monkeypatch.setattr(
		deploy.zipfile,
		"ZipFile",
		lambda _path: real_zip_file(io.BytesIO(archive_bytes)),
	)

	assert deploy.validate_deploy_zip("unused.zip") is False


def test_deploy_zip_accepts_all_supervised_runtime_files(monkeypatch) -> None:
	archive_bytes = _deploy_zip_bytes(include_supervisor=True)
	real_zip_file = ZipFile

	monkeypatch.setattr(
		deploy.zipfile,
		"ZipFile",
		lambda _path: real_zip_file(io.BytesIO(archive_bytes)),
	)

	assert deploy.validate_deploy_zip("unused.zip") is True


def test_deploy_zip_requires_repository_rag_cache(monkeypatch) -> None:
	archive_bytes = _deploy_zip_bytes(
		include_supervisor=True,
		include_rag_cache=False,
	)
	real_zip_file = ZipFile

	monkeypatch.setattr(
		deploy.zipfile,
		"ZipFile",
		lambda _path: real_zip_file(io.BytesIO(archive_bytes)),
	)

	assert deploy.validate_deploy_zip("unused.zip") is False


def test_start_server_uses_supervisor_for_current_release(monkeypatch) -> None:
	started = []

	monkeypatch.setattr(deploy, "get_running_processes", lambda *_args, **_kwargs: "")
	monkeypatch.setattr(deploy, "run_as_flaskapp", lambda *_args, **_kwargs: True)
	monkeypatch.setattr(deploy, "_wait_for_supervised_children", lambda _ssh: True)
	monkeypatch.setattr(
		deploy,
		"_start_background_module",
		lambda _ssh, **kwargs: started.append(kwargs) or True,
	)

	assert deploy.start_server(object()) is True
	assert started == [
		{
			"label": "CARIS supervisor",
			"module": deploy.SUPERVISOR_MODULE,
			"pattern": deploy.SUPERVISOR_PROCESS_PATTERN,
			"log_file": "supervisor-bootstrap.log",
			"pid_file": "supervisor.pid",
			"append_log": False,
		}
	]


def test_start_server_stops_new_supervisor_when_a_child_did_not_start(
	monkeypatch,
) -> None:
	stopped = []

	monkeypatch.setattr(deploy, "get_running_processes", lambda *_args, **_kwargs: "")
	monkeypatch.setattr(deploy, "run_as_flaskapp", lambda *_args, **_kwargs: True)
	monkeypatch.setattr(deploy, "_start_background_module", lambda *_args, **_kwargs: True)
	monkeypatch.setattr(deploy, "_wait_for_supervised_children", lambda _ssh: False)
	monkeypatch.setattr(deploy, "stop_server", lambda ssh: stopped.append(ssh) or True)
	ssh = object()

	assert deploy.start_server(ssh) is False
	assert stopped == [ssh]


def test_start_server_cleans_up_after_supervisor_start_failure(monkeypatch) -> None:
	stopped = []

	monkeypatch.setattr(deploy, "get_running_processes", lambda *_args, **_kwargs: "")
	monkeypatch.setattr(deploy, "run_as_flaskapp", lambda *_args, **_kwargs: True)
	monkeypatch.setattr(deploy, "_start_background_module", lambda *_args, **_kwargs: False)
	monkeypatch.setattr(deploy, "stop_server", lambda ssh: stopped.append(ssh) or True)
	ssh = object()

	assert deploy.start_server(ssh) is False
	assert stopped == [ssh]


def test_start_server_checks_children_of_existing_supervisor(monkeypatch) -> None:
	monkeypatch.setattr(
		deploy,
		"get_running_processes",
		lambda _ssh, pattern: "supervisor" if pattern == deploy.SUPERVISOR_PROCESS_PATTERN else "",
	)
	monkeypatch.setattr(deploy, "_wait_for_supervised_children", lambda _ssh: False)

	assert deploy.start_server(object()) is False


def test_start_server_keeps_pre_supervisor_rollback_recoverable(monkeypatch) -> None:
	started = []

	monkeypatch.setattr(deploy, "get_running_processes", lambda *_args, **_kwargs: "")
	monkeypatch.setattr(deploy, "run_as_flaskapp", lambda *_args, **_kwargs: False)
	monkeypatch.setattr(
		deploy,
		"_start_background_module",
		lambda _ssh, **kwargs: started.append(kwargs) or True,
	)

	assert deploy.start_server(object()) is True
	assert [call["module"] for call in started] == [
		deploy.APP_MODULE,
		deploy.MEDIA_GATEWAY_MODULE,
	]


def test_legacy_start_failure_cleans_up_partial_services(monkeypatch) -> None:
	start_results = iter((True, False))
	stopped = []

	monkeypatch.setattr(deploy, "get_running_processes", lambda *_args, **_kwargs: "")
	monkeypatch.setattr(deploy, "run_as_flaskapp", lambda *_args, **_kwargs: False)
	monkeypatch.setattr(
		deploy,
		"_start_background_module",
		lambda *_args, **_kwargs: next(start_results),
	)
	monkeypatch.setattr(deploy, "stop_server", lambda ssh: stopped.append(ssh) or True)
	ssh = object()

	assert deploy.start_server(ssh) is False
	assert stopped == [ssh]


def test_supervisor_bootstrap_log_is_truncated_and_start_is_verified(
	monkeypatch,
) -> None:
	commands = []

	monkeypatch.setattr(deploy, "get_running_processes", lambda *_args, **_kwargs: "")

	def fake_run_as_flaskapp(_ssh, command, **kwargs):
		commands.append((command, kwargs))
		return 0, "started", ""

	monkeypatch.setattr(deploy, "run_as_flaskapp", fake_run_as_flaskapp)

	started = deploy._start_background_module(  # noqa: SLF001
		object(),
		label="CARIS supervisor",
		module=deploy.SUPERVISOR_MODULE,
		pattern=deploy.SUPERVISOR_PROCESS_PATTERN,
		log_file="supervisor-bootstrap.log",
		pid_file="supervisor.pid",
		append_log=False,
	)

	assert started is True
	assert len(commands) == 1
	command, kwargs = commands[0]
	assert "log_start=0" in command
	assert "> supervisor-bootstrap.log 2>&1" in command
	assert f"seq 1 {deploy.START_VERIFY_SECONDS}" in command
	assert kwargs["timeout"] == 30


def test_sync_nginx_config_is_atomic_validated_and_self_rolling_back(
	monkeypatch,
) -> None:
	commands = []

	def fake_run_root(_ssh, command, **kwargs):
		commands.append((command, kwargs))
		return True

	monkeypatch.setattr(deploy, "run_root", fake_run_root)

	assert deploy.sync_nginx_config(object()) is True
	assert len(commands) == 1
	command, kwargs = commands[0]
	assert deploy.NGINX_LIMITS_PATH in command
	assert "client_max_body_size 30m;" in command
	assert command.count("nginx -t") >= 3
	assert "cmp -s" in command
	assert 'if [ -L "$target" ]' in command
	assert command.index('if [ -L "$target" ]') < command.index("cmp -s")
	assert 'mv -f -- "$tmp" "$target"' in command
	assert 'mv -f -- "$backup" "$target"' in command
	assert "preserve_backup=1" in command
	assert "prior config retained at $backup" in command
	assert "nginx -s reload" in command
	assert kwargs["timeout"] == deploy.DEFAULT_COMMAND_TIMEOUT_SECONDS


def test_supervised_runtime_requires_both_children(monkeypatch) -> None:
	running_patterns = {deploy.PROCESS_PATTERN}
	monkeypatch.setattr(
		deploy,
		"get_running_processes",
		lambda _ssh, pattern: "123 running" if pattern in running_patterns else "",
	)

	assert deploy._supervised_children_running(object()) is False  # noqa: SLF001

	running_patterns.add(deploy.MEDIA_GATEWAY_PROCESS_PATTERN)
	assert deploy._supervised_children_running(object()) is True  # noqa: SLF001


def test_supervised_child_wait_fails_immediately_if_supervisor_exits(
	monkeypatch,
) -> None:
	monkeypatch.setattr(deploy, "get_running_processes", lambda *_args, **_kwargs: "")
	monkeypatch.setattr(
		deploy.time,
		"sleep",
		lambda _seconds: pytest.fail("wait should stop when the supervisor exits"),
	)

	assert deploy._wait_for_supervised_children(object()) is False  # noqa: SLF001


def test_supervised_child_wait_allows_bounded_startup_delay(monkeypatch) -> None:
	poll_round = 0
	clock = 0.0

	def fake_get_running_processes(_ssh, pattern):
		if pattern == deploy.SUPERVISOR_PROCESS_PATTERN:
			return "supervisor"
		return "child" if poll_round >= 1 else ""

	def advance_poll_round(_seconds):
		nonlocal clock, poll_round
		poll_round += 1
		clock += _seconds

	monkeypatch.setattr(deploy, "get_running_processes", fake_get_running_processes)
	monkeypatch.setattr(deploy.time, "monotonic", lambda: clock)
	monkeypatch.setattr(deploy.time, "sleep", advance_poll_round)

	assert deploy._wait_for_supervised_children(object()) is True  # noqa: SLF001
	assert poll_round >= 1 + (
		deploy.SUPERVISED_CHILD_STABILITY_SECONDS
		/ deploy.SUPERVISED_CHILD_VERIFY_INTERVAL_SECONDS
	)


def test_supervised_child_wait_resets_stability_after_child_crash(
	monkeypatch,
) -> None:
	clock = 0.0
	continuous_healthy_since = None

	def fake_get_running_processes(_ssh, pattern):
		nonlocal continuous_healthy_since
		if pattern == deploy.SUPERVISOR_PROCESS_PATTERN:
			return "supervisor"
		# Both children are initially visible, disappear once during the first
		# stability window, and then remain healthy.
		healthy = clock < 4.0 or clock >= 6.0
		if not healthy:
			continuous_healthy_since = None
		elif continuous_healthy_since is None:
			continuous_healthy_since = clock
		return "child" if healthy else ""

	def advance_clock(seconds):
		nonlocal clock
		clock += seconds

	monkeypatch.setattr(deploy, "get_running_processes", fake_get_running_processes)
	monkeypatch.setattr(deploy.time, "monotonic", lambda: clock)
	monkeypatch.setattr(deploy.time, "sleep", advance_clock)

	assert deploy._wait_for_supervised_children(object()) is True  # noqa: SLF001
	assert continuous_healthy_since is not None
	assert clock - continuous_healthy_since >= deploy.SUPERVISED_CHILD_STABILITY_SECONDS


def test_supervised_child_wait_resets_stability_when_child_pid_changes(
	monkeypatch,
) -> None:
	clock = 0.0

	def fake_get_running_processes(_ssh, pattern):
		if pattern == deploy.SUPERVISOR_PROCESS_PATTERN:
			return "supervisor"
		generation = "old" if clock < 4.0 else "replacement"
		return f"{generation}-{pattern}"

	def advance_clock(seconds):
		nonlocal clock
		clock += seconds

	monkeypatch.setattr(deploy, "get_running_processes", fake_get_running_processes)
	monkeypatch.setattr(deploy.time, "monotonic", lambda: clock)
	monkeypatch.setattr(deploy.time, "sleep", advance_clock)

	assert deploy._wait_for_supervised_children(object()) is True  # noqa: SLF001
	assert clock >= 4.0 + deploy.SUPERVISED_CHILD_STABILITY_SECONDS


def test_deploy_stop_grace_exceeds_supervisor_child_grace() -> None:
	from utils.process_supervisor import (
		CHILD_STOP_TIMEOUT_SECONDS,
		LOG_SHUTDOWN_TIMEOUT_SECONDS,
	)

	# Child termination, final pipe draining, child-log closing, and supervisor-
	# log closing each have bounded phases before the outer deploy helper resorts
	# to killing the supervisor.
	assert deploy.PROCESS_STOP_GRACE_SECONDS > (
		CHILD_STOP_TIMEOUT_SECONDS + 3 * LOG_SHUTDOWN_TIMEOUT_SECONDS
	)
	assert deploy.STOP_TIMEOUT_SECONDS > deploy.PROCESS_STOP_GRACE_SECONDS
