import io
from pathlib import Path
import subprocess
import sys
import threading
import uuid

import pytest

import utils.process_supervisor as process_supervisor
from utils.process_supervisor import RotatingBinaryLog, _restart_delay_seconds


def _test_log_path() -> Path:
	return Path(f".process-supervisor-test-{uuid.uuid4().hex}.log")


def _remove_test_logs(log_path: Path, backup_count: int) -> None:
	for candidate in (
		log_path,
		*(
			log_path.with_name(f"{log_path.name}.{backup_idx}")
			for backup_idx in range(1, backup_count + 1)
		),
	):
		candidate.unlink(missing_ok=True)


def test_rotating_binary_log_bounds_current_file_and_backups() -> None:
	log_path = _test_log_path()
	try:
		log = RotatingBinaryLog(log_path, max_bytes=8, backup_count=2)
		try:
			log.write(b"12345678")
			log.write(b"abc")
			log.write(b"defghijk")
		finally:
			log.close()

		assert log_path.read_bytes() == b"defghijk"
		assert log_path.with_name(f"{log_path.name}.1").read_bytes() == b"abc"
		assert (
			log_path.with_name(f"{log_path.name}.2").read_bytes() == b"12345678"
		)
		assert sum(
			candidate.stat().st_size
			for candidate in (
				log_path,
				log_path.with_name(f"{log_path.name}.1"),
				log_path.with_name(f"{log_path.name}.2"),
			)
		) <= 24
	finally:
		_remove_test_logs(log_path, 2)


def test_rotating_binary_log_keeps_tail_of_single_oversize_write() -> None:
	log_path = _test_log_path()
	try:
		log = RotatingBinaryLog(log_path, max_bytes=5, backup_count=1)
		try:
			log.write(b"0123456789")
		finally:
			log.close()

		assert log_path.read_bytes() == b"56789"
	finally:
		_remove_test_logs(log_path, 1)


def test_rotating_binary_log_close_is_bounded_by_writer_lock() -> None:
	log_path = _test_log_path()
	try:
		log = RotatingBinaryLog(log_path, max_bytes=8, backup_count=1)
		lock_held = threading.Event()
		release_lock = threading.Event()

		def hold_log_lock() -> None:
			with log._lock:  # noqa: SLF001
				lock_held.set()
				release_lock.wait(timeout=5)

		thread = threading.Thread(target=hold_log_lock)
		thread.start()
		assert lock_held.wait(timeout=1)
		try:
			assert log.close(timeout=0.01) is False
		finally:
			release_lock.set()
			thread.join(timeout=1)
		assert log.close(timeout=1) is True
	finally:
		_remove_test_logs(log_path, 1)


def test_async_supervisor_log_close_is_bounded_by_stuck_writer(
	monkeypatch,
) -> None:
	write_started = threading.Event()
	allow_write_to_finish = threading.Event()

	class BlockingLog:
		def __init__(self, _path: Path) -> None:
			pass

		def write(self, _data: bytes) -> None:
			write_started.set()
			allow_write_to_finish.wait(timeout=5)

		def close(self, timeout: float = 5.0) -> bool:
			del timeout
			return True

	monkeypatch.setattr(process_supervisor, "RotatingBinaryLog", BlockingLog)
	log = process_supervisor.AsyncRotatingBinaryLog(Path("unused.log"))
	log.write(b"event")
	assert write_started.wait(timeout=1)
	try:
		assert log.close(timeout=0.01) is False
	finally:
		allow_write_to_finish.set()
		log._thread.join(timeout=1)  # noqa: SLF001
		assert log.close(timeout=1) is True


def test_supervisor_log_failure_writes_only_one_bootstrap_fallback(
	monkeypatch,
	capsys,
) -> None:
	class FailingLog:
		def write(self, _data: bytes) -> None:
			raise OSError("log unavailable")

	monkeypatch.setattr(process_supervisor, "_SUPERVISOR_LOG", FailingLog())
	monkeypatch.setattr(
		process_supervisor,
		"_SUPERVISOR_LOG_FAILURE_REPORTED",
		False,
	)

	process_supervisor._supervisor_log("first event")  # noqa: SLF001
	process_supervisor._supervisor_log("second event")  # noqa: SLF001
	fallback_thread = process_supervisor._SUPERVISOR_LOG_FALLBACK_THREAD  # noqa: SLF001
	assert fallback_thread is not None
	fallback_thread.join(timeout=1)

	assert capsys.readouterr().err.count("Supervisor log unavailable") == 1


def test_child_log_writer_cannot_hold_supervisor_open(monkeypatch) -> None:
	class ExitedProcess:
		pid = 12_345
		stdout = io.BytesIO()

	class MemoryLog:
		def write(self, _data: bytes) -> None:
			pass

	state = process_supervisor._ServiceState(  # noqa: SLF001
		spec=process_supervisor.ServiceSpec("test child", "test.child", "child.log"),
		log=MemoryLog(),  # type: ignore[arg-type]
	)
	monkeypatch.setattr(
		process_supervisor.subprocess,
		"Popen",
		lambda *_args, **_kwargs: ExitedProcess(),
	)
	monkeypatch.setattr(process_supervisor, "_supervisor_log", lambda _message: None)

	process_supervisor._start_service(state, Path("."))  # noqa: SLF001

	assert state.child is not None
	assert state.child.log_thread.daemon is True
	state.child.log_thread.join(timeout=1)
	assert state.child.log_thread.is_alive() is False


def test_child_log_writer_forwards_flushed_output_while_child_is_alive() -> None:
	output_received = threading.Event()
	log_parts = []

	class MemoryLog:
		def write(self, data: bytes) -> None:
			log_parts.append(data)
			if b"ready" in b"".join(log_parts):
				output_received.set()

	process = subprocess.Popen(
		[
			sys.executable,
			"-c",
			(
				"import time; "
				"print('ready', flush=True); "
				"time.sleep(10)"
			),
		],
		stdout=subprocess.PIPE,
		stderr=subprocess.STDOUT,
	)
	assert process.stdout is not None
	log_thread = threading.Thread(
		target=process_supervisor._write_child_output,  # noqa: SLF001
		args=(process.stdout, MemoryLog(), "test child"),
	)
	log_thread.start()
	try:
		assert output_received.wait(timeout=5)
		assert process.poll() is None
	finally:
		process.terminate()
		try:
			process.wait(timeout=5)
		except subprocess.TimeoutExpired:
			process.kill()
			process.wait(timeout=5)
		log_thread.join(timeout=5)
	assert log_thread.is_alive() is False


def test_supervisor_restarts_an_exited_child(monkeypatch) -> None:
	class StopSupervisor(Exception):
		pass

	class ExitedProcess:
		def __init__(self, pid: int) -> None:
			self.pid = pid
			self.stdout = io.BytesIO(b"child output\n")

		def poll(self) -> int:
			return 1

		def wait(self, timeout: float | None = None) -> int:
			del timeout
			return 1

	started_processes = []
	logs = {}

	class MemoryLog:
		def __init__(self, path: Path) -> None:
			self.path = path
			self.parts = []
			logs[path.name] = self

		def write(self, data: bytes) -> None:
			self.parts.append(data)

		def close(self, timeout: float = 5.0) -> bool:
			del timeout
			return True

	def fake_popen(*_args, **_kwargs):
		process = ExitedProcess(10_000 + len(started_processes))
		started_processes.append(process)
		return process

	sleep_calls = 0

	def stop_after_one_monitor_cycle(_seconds: float) -> None:
		nonlocal sleep_calls
		sleep_calls += 1
		if sleep_calls >= 2:
			raise StopSupervisor

	monkeypatch.setattr(
		process_supervisor,
		"SERVICES",
		(process_supervisor.ServiceSpec("test child", "test.child", "child.log"),),
	)
	monkeypatch.setattr(process_supervisor.subprocess, "Popen", fake_popen)
	monkeypatch.setattr(process_supervisor, "RotatingBinaryLog", MemoryLog)
	monkeypatch.setattr(process_supervisor.signal, "signal", lambda *_args: None)
	monkeypatch.setattr(process_supervisor, "_restart_delay_seconds", lambda _count: 0.0)
	monkeypatch.setattr(process_supervisor.time, "sleep", stop_after_one_monitor_cycle)

	with pytest.raises(StopSupervisor):
		process_supervisor.run_supervisor(Path("."))
	log_text = b"".join(logs["supervisor.log"].parts).decode("utf-8")

	assert len(started_processes) == 2
	assert "test child exited with status 1" in log_text


@pytest.mark.parametrize(
	("failure_count", "expected"),
	[
		(0, 1.0),
		(1, 1.0),
		(2, 2.0),
		(5, 16.0),
		(20, 30.0),
		(1_000_000, 30.0),
	],
)
def test_restart_delay_is_exponential_and_capped(
	failure_count: int,
	expected: float,
) -> None:
	assert _restart_delay_seconds(failure_count) == expected
