"""Run and supervise CARIS' two production processes without system services.

The supervisor is intentionally process-local: it restarts either CARIS child
after a crash, but it does not install startup hooks or mutate the operating
system. A machine reboot or failure of the supervisor itself still requires an
operator (or a future external service manager) to start it again.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from datetime import UTC, datetime
import math
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
from typing import BinaryIO


LOG_MAX_BYTES = 20 * 1024 * 1024
LOG_BACKUP_COUNT = 2
MONITOR_INTERVAL_SECONDS = 1.0
STABLE_RUNTIME_SECONDS = 60.0
MAX_RESTART_DELAY_SECONDS = 30.0
CHILD_STOP_TIMEOUT_SECONDS = 30.0
# Five seconds preserves normal pipe/log flushing without letting a failed
# filesystem materially extend process shutdown.
LOG_SHUTDOWN_TIMEOUT_SECONDS = 5.0
# Supervisor events are short and normally sparse. This absorbs a substantial
# crash burst while keeping queued diagnostic memory to a small, fixed bound.
SUPERVISOR_LOG_QUEUE_MAX_ITEMS = 1_024


@dataclass(frozen=True)
class ServiceSpec:
	name: str
	module: str
	log_filename: str


@dataclass
class _Child:
	process: subprocess.Popen[bytes]
	log_thread: threading.Thread
	started_at: float


@dataclass
class _ServiceState:
	spec: ServiceSpec
	log: "RotatingBinaryLog"
	child: _Child | None = None
	consecutive_failures: int = 0
	next_start_at: float = 0.0


SERVICES = (
	ServiceSpec("Flask app", "backend.entrypoint", "server.log"),
	ServiceSpec(
		"ACS media gateway",
		"backend.voice_media_gateway",
		"media-gateway.log",
	),
)


class RotatingBinaryLog:
	"""Small binary rotating writer suitable for child stdout/stderr pipes."""

	def __init__(
		self,
		path: Path,
		*,
		max_bytes: int = LOG_MAX_BYTES,
		backup_count: int = LOG_BACKUP_COUNT,
	) -> None:
		if max_bytes < 1:
			raise ValueError("max_bytes must be positive")
		if backup_count < 1:
			raise ValueError("backup_count must be positive")
		self.path = path
		self.max_bytes = max_bytes
		self.backup_count = backup_count
		self._lock = threading.Lock()
		self._close_state_lock = threading.Lock()
		self._close_thread: threading.Thread | None = None
		self._closed = False
		self._close_error: Exception | None = None
		self.path.parent.mkdir(parents=True, exist_ok=True)
		for candidate in (
			self.path,
			*(
				self.path.with_name(f"{self.path.name}.{backup_idx}")
				for backup_idx in range(1, self.backup_count + 1)
			),
		):
			_trim_file_to_tail(candidate, self.max_bytes)
		self._stream: BinaryIO = self.path.open("ab", buffering=0)
		self._size = self.path.stat().st_size

	def write(self, data: bytes) -> None:
		if not data:
			return
		with self._close_state_lock:
			if self._close_thread is not None:
				raise ValueError("log is closing or closed")
		with self._lock:
			if len(data) > self.max_bytes:
				data = data[-self.max_bytes :]
			if self._size and self._size + len(data) > self.max_bytes:
				self._rotate_locked()
			self._stream.write(data)
			self._size += len(data)

	def close(self, timeout: float = LOG_SHUTDOWN_TIMEOUT_SECONDS) -> bool:
		"""Close without letting pathological filesystem I/O block shutdown."""
		if timeout < 0:
			raise ValueError("timeout must be nonnegative")
		with self._close_state_lock:
			if self._closed:
				return self._close_error is None
			if self._close_thread is None:
				self._close_thread = threading.Thread(
					target=self._close_stream,
					name=f"{self.path.name}-closer",
					daemon=True,
				)
				self._close_thread.start()
			close_thread = self._close_thread
		close_thread.join(timeout=timeout)
		with self._close_state_lock:
			return self._closed and self._close_error is None

	def _close_stream(self) -> None:
		error: Exception | None = None
		try:
			with self._lock:
				self._stream.close()
		except Exception as exc:
			error = exc
		finally:
			with self._close_state_lock:
				self._close_error = error
				self._closed = True

	def _rotate_locked(self) -> None:
		self._stream.close()
		for backup_idx in range(self.backup_count, 0, -1):
			source = (
				self.path
				if backup_idx == 1
				else self.path.with_name(f"{self.path.name}.{backup_idx - 1}")
			)
			target = self.path.with_name(f"{self.path.name}.{backup_idx}")
			if source.exists():
				os.replace(source, target)
		self._stream = self.path.open("ab", buffering=0)
		self._size = 0


def _trim_file_to_tail(path: Path, max_bytes: int) -> None:
	if not path.exists() or path.stat().st_size <= max_bytes:
		return
	with path.open("r+b") as stream:
		stream.seek(-max_bytes, os.SEEK_END)
		tail = stream.read(max_bytes)
		stream.seek(0)
		stream.write(tail)
		stream.truncate()


class AsyncRotatingBinaryLog:
	"""Bounded non-blocking front end for the supervisor's own log.

	Child output already reaches disk only from daemon drain threads. Supervisor
	control-flow events need the same isolation: a wedged filesystem must not
	freeze crash monitoring or signal handling on the main thread. The bounded
	queue intentionally drops further events after saturation rather than growing
	without limit.
	"""

	_STOP = object()

	def __init__(
		self,
		path: Path,
		*,
		max_queue_items: int = SUPERVISOR_LOG_QUEUE_MAX_ITEMS,
	) -> None:
		if max_queue_items < 1:
			raise ValueError("max_queue_items must be positive")
		self._log = RotatingBinaryLog(path)
		self._queue: queue.Queue[bytes | object] = queue.Queue(
			maxsize=max_queue_items
		)
		self._state_lock = threading.Lock()
		self._closed = False
		self._writer_error: Exception | None = None
		self._thread = threading.Thread(
			target=self._run_writer,
			name="supervisor-log-writer",
			daemon=True,
		)
		self._thread.start()

	def write(self, data: bytes) -> None:
		if not data:
			return
		with self._state_lock:
			if self._writer_error is not None:
				raise OSError("supervisor log writer failed") from self._writer_error
			if self._closed:
				return
		try:
			self._queue.put_nowait(data)
		except queue.Full as exc:
			raise OSError("supervisor log queue is full") from exc

	def close(self, timeout: float = LOG_SHUTDOWN_TIMEOUT_SECONDS) -> bool:
		"""Drain queued events when possible, with a hard bound on shutdown."""
		if timeout < 0:
			raise ValueError("timeout must be nonnegative")
		with self._state_lock:
			if self._closed:
				return not self._thread.is_alive()
			self._closed = True
		# Make room for the stop marker if the bounded queue is saturated. Losing
		# one oldest diagnostic during shutdown is preferable to leaving the daemon
		# writer waiting forever for a marker that was never enqueued.
		while True:
			try:
				self._queue.put_nowait(self._STOP)
				break
			except queue.Full:
				with contextlib.suppress(queue.Empty):
					self._queue.get_nowait()
		deadline = time.monotonic() + timeout
		self._thread.join(timeout=max(0.0, deadline - time.monotonic()))
		if self._thread.is_alive():
			return False
		return self._log.close(timeout=max(0.0, deadline - time.monotonic()))

	def _run_writer(self) -> None:
		discard_output = False
		try:
			while True:
				item = self._queue.get()
				if item is self._STOP:
					return
				if discard_output:
					continue
				try:
					self._log.write(item)  # type: ignore[arg-type]
				except Exception as exc:
					with self._state_lock:
						self._writer_error = exc
					discard_output = True
		finally:
			self._log.close(timeout=LOG_SHUTDOWN_TIMEOUT_SECONDS)


_SUPERVISOR_LOG: AsyncRotatingBinaryLog | RotatingBinaryLog | None = None
_SUPERVISOR_LOG_FAILURE_REPORTED = False
_SUPERVISOR_LOG_FAILURE_LOCK = threading.Lock()
_SUPERVISOR_LOG_FALLBACK_THREAD: threading.Thread | None = None


def _timestamp() -> str:
	return datetime.now(UTC).isoformat(timespec="seconds")


def _supervisor_log(message: str) -> None:
	global _SUPERVISOR_LOG_FAILURE_REPORTED, _SUPERVISOR_LOG_FALLBACK_THREAD
	line = f"{_timestamp()} {message}\n"
	if _SUPERVISOR_LOG is None:
		print(line, end="", flush=True)
		return
	try:
		_SUPERVISOR_LOG.write(line.encode("utf-8", errors="replace"))
	except Exception as exc:
		# A supervisor-log failure must not prevent child monitoring. Emit only
		# one fallback line: stderr is captured by the unrotated bootstrap log, so
		# repeating this during a child crash loop would reintroduce unbounded
		# disk growth precisely when normal rotation is unavailable.
		with _SUPERVISOR_LOG_FAILURE_LOCK:
			if _SUPERVISOR_LOG_FAILURE_REPORTED:
				return
			_SUPERVISOR_LOG_FAILURE_REPORTED = True
		fallback_message = (
			f"{_timestamp()} Supervisor log unavailable; further supervisor "
			f"events may be dropped: {type(exc).__name__}: {exc}"
		)
		# stderr is redirected to the bootstrap file. Keep even this one fallback
		# write off the monitor thread because the same filesystem failure that
		# broke normal logging could otherwise block the diagnostic itself.
		_SUPERVISOR_LOG_FALLBACK_THREAD = threading.Thread(
			target=print,
			args=(fallback_message,),
			kwargs={"file": sys.stderr, "flush": True},
			name="supervisor-log-fallback",
			daemon=True,
		)
		try:
			_SUPERVISOR_LOG_FALLBACK_THREAD.start()
		except Exception:
			# Logging failure must never terminate the supervisor, including the
			# rare case where the runtime cannot allocate the fallback thread.
			_SUPERVISOR_LOG_FALLBACK_THREAD = None


def _restart_delay_seconds(consecutive_failures: int) -> float:
	exponent = max(consecutive_failures - 1, 0)
	# Cap before exponentiation so an indefinitely crash-looping child cannot
	# eventually overflow the supervisor's backoff calculation.
	capped_exponent = min(
		exponent,
		math.ceil(math.log2(MAX_RESTART_DELAY_SECONDS)),
	)
	return min(MAX_RESTART_DELAY_SECONDS, float(2**capped_exponent))


def _write_child_output(pipe: BinaryIO, log: RotatingBinaryLog, name: str) -> None:
	write_failed = False
	try:
		try:
			log.write(
				f"\n{_timestamp()} supervisor starting {name}\n".encode("utf-8")
			)
		except Exception as exc:
			write_failed = True
			_supervisor_log(
				f"Could not write {name} log header; output will be discarded: "
				f"{type(exc).__name__}: {exc}"
			)
		# BufferedReader.read(size) waits for the whole requested size or EOF,
		# which can hide a live child's flushed output until 64 KiB accumulates.
		# read1() returns the bytes already available from one underlying pipe
		# read, preserving immediate log visibility without switching to tiny
		# reads. BytesIO and other narrow test doubles may only expose read().
		read_available = getattr(pipe, "read1", pipe.read)
		while True:
			chunk = read_available(64 * 1024)
			if not chunk:
				return
			if write_failed:
				continue
			try:
				log.write(chunk)
			except Exception as exc:
				# Continue draining the pipe so a log-filesystem failure cannot
				# deadlock the supervised service on a full stdout pipe.
				write_failed = True
				_supervisor_log(
					f"{name} log writer failed; output will be discarded: "
					f"{type(exc).__name__}: {exc}"
				)
	finally:
		pipe.close()


def _start_service(state: _ServiceState, working_directory: Path) -> None:
	try:
		process = subprocess.Popen(
			[sys.executable, "-m", state.spec.module],
			cwd=working_directory,
			stdin=subprocess.DEVNULL,
			stdout=subprocess.PIPE,
			stderr=subprocess.STDOUT,
			start_new_session=os.name == "posix",
			close_fds=True,
		)
	except Exception as exc:
		state.consecutive_failures += 1
		delay = _restart_delay_seconds(state.consecutive_failures)
		state.next_start_at = time.monotonic() + delay
		_supervisor_log(
			f"Could not start {state.spec.name}; retrying in {delay:.0f}s: "
			f"{type(exc).__name__}: {exc}"
		)
		return

	if process.stdout is None:
		process.kill()
		raise RuntimeError(f"{state.spec.name} stdout pipe was not created")
	log_thread = threading.Thread(
		target=_write_child_output,
		args=(process.stdout, state.log, state.spec.name),
		name=f"{state.spec.module}-log-writer",
		# Shutdown still joins for normal flushing, but pathological pipe or disk
		# I/O must not keep the supervisor alive beyond that bounded wait.
		daemon=True,
	)
	log_thread.start()
	state.child = _Child(
		process=process,
		log_thread=log_thread,
		started_at=time.monotonic(),
	)
	_supervisor_log(f"Started {state.spec.name} with PID {process.pid}.")


def _signal_child(process: subprocess.Popen[bytes], sig: signal.Signals) -> None:
	if process.poll() is not None:
		return
	if os.name == "posix":
		try:
			os.killpg(process.pid, sig)
			return
		except ProcessLookupError:
			return
	if sig == signal.SIGTERM:
		process.terminate()
	else:
		process.kill()


def _stop_children(states: list[_ServiceState]) -> None:
	live_children = [
		state.child
		for state in states
		if state.child is not None and state.child.process.poll() is None
	]
	for child in live_children:
		_signal_child(child.process, signal.SIGTERM)

	deadline = time.monotonic() + CHILD_STOP_TIMEOUT_SECONDS
	while (
		any(child.process.poll() is None for child in live_children)
		and time.monotonic() < deadline
	):
		time.sleep(0.1)

	for child in live_children:
		if child.process.poll() is None:
			_supervisor_log(
				f"Child PID {child.process.pid} did not stop after "
				f"{CHILD_STOP_TIMEOUT_SECONDS:.0f}s; killing it."
			)
			_signal_child(child.process, signal.SIGKILL)
	cleanup_deadline = time.monotonic() + LOG_SHUTDOWN_TIMEOUT_SECONDS
	for state in states:
		if state.child is not None:
			with contextlib.suppress(subprocess.TimeoutExpired):
				state.child.process.wait(
					timeout=max(0.0, cleanup_deadline - time.monotonic())
				)
	for state in states:
		if state.child is not None:
			state.child.log_thread.join(
				timeout=max(0.0, cleanup_deadline - time.monotonic())
			)


def run_supervisor(working_directory: Path | None = None) -> int:
	global _SUPERVISOR_LOG
	global _SUPERVISOR_LOG_FAILURE_REPORTED
	global _SUPERVISOR_LOG_FALLBACK_THREAD
	working_directory = (working_directory or Path.cwd()).resolve()
	shutdown_signal: int | None = None
	with _SUPERVISOR_LOG_FAILURE_LOCK:
		_SUPERVISOR_LOG_FAILURE_REPORTED = False
		_SUPERVISOR_LOG_FALLBACK_THREAD = None

	def request_shutdown(signum: int, _frame: object) -> None:
		nonlocal shutdown_signal
		# Signal handlers run on the main thread between arbitrary bytecodes. Only
		# assign a scalar here: logging or setting another synchronization object
		# could re-enter a lock held by interrupted supervisor code.
		shutdown_signal = signum

	for signal_name in (signal.SIGINT, signal.SIGTERM):
		signal.signal(signal_name, request_shutdown)

	states: list[_ServiceState] = []
	supervisor_log = AsyncRotatingBinaryLog(working_directory / "supervisor.log")
	_SUPERVISOR_LOG = supervisor_log
	try:
		for spec in SERVICES:
			states.append(
				_ServiceState(
					spec=spec,
					log=RotatingBinaryLog(working_directory / spec.log_filename),
				)
			)
		_supervisor_log(f"CARIS supervisor started in {working_directory}.")
		for state in states:
			_start_service(state, working_directory)
		while shutdown_signal is None:
			time.sleep(MONITOR_INTERVAL_SECONDS)
			if shutdown_signal is not None:
				break
			now = time.monotonic()
			for state in states:
				child = state.child
				if child is not None:
					exit_code = child.process.poll()
					if exit_code is None:
						continue
					child.log_thread.join(timeout=5)
					runtime = now - child.started_at
					state.consecutive_failures = (
						0
						if runtime >= STABLE_RUNTIME_SECONDS
						else state.consecutive_failures + 1
					)
					delay = _restart_delay_seconds(state.consecutive_failures)
					state.next_start_at = now + delay
					state.child = None
					_supervisor_log(
						f"{state.spec.name} exited with status {exit_code} after "
						f"{runtime:.1f}s; restarting in {delay:.0f}s."
					)
				if state.child is None and now >= state.next_start_at:
					_start_service(state, working_directory)
		if shutdown_signal is not None:
			_supervisor_log(
				f"Received signal {shutdown_signal}; stopping CARIS children."
			)
	finally:
		try:
			_stop_children(states)
		finally:
			log_close_deadline = time.monotonic() + LOG_SHUTDOWN_TIMEOUT_SECONDS
			for state in states:
				with contextlib.suppress(Exception):
					state.log.close(
						timeout=max(0.0, log_close_deadline - time.monotonic())
					)
			_supervisor_log("CARIS supervisor stopped.")
			supervisor_log.close(timeout=LOG_SHUTDOWN_TIMEOUT_SECONDS)
			_SUPERVISOR_LOG = None
	return 0


if __name__ == "__main__":
	raise SystemExit(run_supervisor())
