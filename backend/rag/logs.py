"""Persistent RAG observability logging.

`try_write_rag_log` enqueues rows to a bounded in-memory queue, drained by a
background daemon worker that inserts them through the pooled connection (see
`backend/rag/db.py`). This keeps log writes off the critical path.

This is a deferred-write queue for an append-only logging table, not a derived
data cache: the source of truth is `rag_logs` itself. Bounded queue size +
daemon thread ensures no unbounded growth, and `atexit` flushes pending rows on
shutdown.
"""

from __future__ import annotations

import atexit
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal
import json
import logging
import os
import queue
import threading

from psycopg import Connection, sql
from psycopg.types.json import Jsonb

from backend.rag.chunking import hash_text, new_rag_id
from backend.rag.db import DEFAULT_RAG_TABLES, RagTableNames, run_rag_transaction
from backend.text_safety import replace_nul_chars, sanitize_nul_chars
from version import CARIS_VERSION


RagLogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
RAG_LOG_USER_INPUTS_PLAINTEXT_ENV = "CARIS_RAG_LOG_USER_INPUTS_PLAINTEXT"
_LOG_QUEUE_MAX_SIZE = 10_000
_LOG_WORKER_BATCH_MAX = 64
_LOG_WORKER_JOIN_TIMEOUT_S = 5.0

logger = logging.getLogger(__name__)


class RagLogError(Exception):
	"""Raised when a RAG log row cannot be written."""


@dataclass(frozen=True)
class _QueuedLog:
	rl_id: str
	level: RagLogLevel
	event: str
	source: str
	run_id: str | None
	details: dict[str, Any]
	tables: RagTableNames


_queue: queue.Queue[_QueuedLog | None] = queue.Queue(maxsize=_LOG_QUEUE_MAX_SIZE)
_worker_lock = threading.Lock()
_worker_thread: threading.Thread | None = None
_dropped_log_count = 0
_dropped_log_lock = threading.Lock()


def should_log_plaintext_user_inputs() -> bool:
	raw_value = os.environ.get(RAG_LOG_USER_INPUTS_PLAINTEXT_ENV, "")
	return raw_value.strip().lower() in {"1", "true", "yes", "on"}


def user_input_log_details(text: str, plaintext: bool | None = None) -> dict[str, Any]:
	if not isinstance(text, str):
		raise TypeError("RAG user input log details require a string")
	clean_text = replace_nul_chars(text)
	should_store_plaintext = (
		should_log_plaintext_user_inputs()
		if plaintext is None
		else plaintext
	)
	details: dict[str, Any] = {
		"mode": "plaintext" if should_store_plaintext else "sha3_256",
		"sha3_256": hash_text(clean_text),
		"chars": len(clean_text),
	}
	if should_store_plaintext:
		details["text"] = clean_text
	return details


def write_rag_log(
	level: RagLogLevel,
	event: str,
	details: Mapping[str, Any] | None = None,
	tables: RagTableNames = DEFAULT_RAG_TABLES,
	source: str = "rag",
	run_id: str | None = None,
	conn: Connection | None = None,
) -> str:
	"""Insert a `rag_logs` row synchronously.

	Used directly only when the caller wants to block on the write (tests,
	ingestion paths). Most code should call `try_write_rag_log`, which enqueues
	the row to a background worker.
	"""
	tables.validate()
	_validate_rag_log(level, event, source, run_id)
	rl_id = new_rag_id()
	clean_details = _json_safe_details(details or {})

	if conn is not None:
		_insert_rag_log(conn, tables, rl_id, level, event, source, run_id, clean_details)
		return rl_id

	def _write(log_conn: Connection) -> None:
		_insert_rag_log(
			log_conn,
			tables,
			rl_id,
			level,
			event,
			source,
			run_id,
			clean_details,
		)

	run_rag_transaction(_write)
	return rl_id


def try_write_rag_log(
	level: RagLogLevel,
	event: str,
	details: Mapping[str, Any] | None = None,
	tables: RagTableNames = DEFAULT_RAG_TABLES,
	source: str = "rag",
	run_id: str | None = None,
) -> str | None:
	"""Enqueue a `rag_logs` row for asynchronous insert.

	Returns the new `rl_id` if successfully enqueued, `None` if validation
	failed or the queue is full. Validation errors are swallowed (logged) so
	that the critical path is never broken by observability.
	"""
	try:
		tables.validate()
		_validate_rag_log(level, event, source, run_id)
		clean_details = _json_safe_details(details or {})
	except Exception:
		logger.exception("Rejected RAG log enqueue: event=%s", event)
		return None

	rl_id = new_rag_id()
	queued = _QueuedLog(
		rl_id=rl_id,
		level=level,
		event=event,
		source=source,
		run_id=run_id,
		details=clean_details,
		tables=tables,
	)
	_ensure_worker_started()
	try:
		_queue.put_nowait(queued)
	except queue.Full:
		_record_dropped_log()
		return None
	return rl_id


def _ensure_worker_started() -> None:
	global _worker_thread
	if _worker_thread is not None and _worker_thread.is_alive():
		return
	with _worker_lock:
		if _worker_thread is not None and _worker_thread.is_alive():
			return
		thread = threading.Thread(
			target=_log_worker_loop,
			name="rag-log-worker",
			daemon=True,
		)
		thread.start()
		_worker_thread = thread
		atexit.register(_flush_log_queue_on_exit)


def _log_worker_loop() -> None:
	while True:
		first = _queue.get()
		if first is None:
			return
		batch: list[_QueuedLog] = [first]
		while len(batch) < _LOG_WORKER_BATCH_MAX:
			try:
				item = _queue.get_nowait()
			except queue.Empty:
				break
			if item is None:
				_flush_batch(batch)
				return
			batch.append(item)
		_flush_batch(batch)


def _flush_batch(batch: list[_QueuedLog]) -> None:
	if not batch:
		return
	by_tables: dict[RagTableNames, list[_QueuedLog]] = {}
	for entry in batch:
		by_tables.setdefault(entry.tables, []).append(entry)
	for tables, entries in by_tables.items():
		try:
			def _write(conn: Connection) -> None:
				for entry in entries:
					_insert_rag_log(
						conn,
						tables,
						entry.rl_id,
						entry.level,
						entry.event,
						entry.source,
						entry.run_id,
						entry.details,
					)

			run_rag_transaction(_write)
		except Exception:
			logger.exception(
				"Failed to flush RAG log batch: count=%s table=%s",
				len(entries),
				tables.rag_logs,
			)


def _flush_log_queue_on_exit() -> None:
	if _worker_thread is None:
		return
	try:
		_queue.put_nowait(None)
	except queue.Full:
		return
	_worker_thread.join(timeout=_LOG_WORKER_JOIN_TIMEOUT_S)


def _record_dropped_log() -> None:
	global _dropped_log_count
	with _dropped_log_lock:
		_dropped_log_count += 1
		count = _dropped_log_count
	if count == 1 or count % 100 == 0:
		logger.warning("Dropped RAG log entries due to full queue: total=%s", count)


def _insert_rag_log(
	conn: Connection,
	tables: RagTableNames,
	rl_id: str,
	level: RagLogLevel,
	event: str,
	source: str,
	run_id: str | None,
	details: Mapping[str, Any],
) -> None:
	conn.execute(
		sql.SQL(
			"""
			INSERT INTO {} (
				rl_id,
				level,
				event,
				source,
				run_id,
				details
			)
			VALUES (%s, %s, %s, %s, %s, %s)
			"""
		).format(sql.Identifier(tables.rag_logs)),
		(
			rl_id,
			level,
			event,
			source,
			run_id,
			Jsonb(details),
		),
	)


def _validate_rag_log(
	level: str,
	event: str,
	source: str,
	run_id: str | None,
) -> None:
	if level not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
		raise RagLogError(f"Invalid RAG log level: {level}")
	if not isinstance(event, str) or not event.strip():
		raise RagLogError("RAG log event must be a non-empty string")
	if not isinstance(source, str) or not source.strip():
		raise RagLogError("RAG log source must be a non-empty string")
	if run_id is not None and (
		not isinstance(run_id, str)
		or len(run_id) != 64
		or any(char not in "0123456789abcdef" for char in run_id)
	):
		raise RagLogError("RAG log run_id must be a 64-character lowercase hex string")


def _json_safe_details(details: Mapping[str, Any]) -> dict[str, Any]:
	if not isinstance(details, Mapping):
		raise RagLogError("RAG log details must be a mapping")
	versioned_details = dict(details)
	versioned_details["caris_version"] = CARIS_VERSION
	try:
		return sanitize_nul_chars(json.loads(json.dumps(versioned_details, default=str)))
	except (TypeError, ValueError) as exc:
		raise RagLogError("RAG log details must be JSON-serializable") from exc
