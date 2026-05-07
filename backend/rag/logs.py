"""Persistent RAG observability logging."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal
import json
import logging
import os

from psycopg import Connection, sql
from psycopg.types.json import Jsonb

from backend.rag.chunking import hash_text, new_rag_id
from backend.rag.db import DEFAULT_RAG_TABLES, RagTableNames, connect_rag


RagLogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
RAG_LOG_USER_INPUTS_PLAINTEXT_ENV = "CARIS_RAG_LOG_USER_INPUTS_PLAINTEXT"

logger = logging.getLogger(__name__)


class RagLogError(Exception):
	"""Raised when a RAG log row cannot be written."""


def should_log_plaintext_user_inputs() -> bool:
	raw_value = os.environ.get(RAG_LOG_USER_INPUTS_PLAINTEXT_ENV, "")
	return raw_value.strip().lower() in {"1", "true", "yes", "on"}


def user_input_log_details(text: str, plaintext: bool | None = None) -> dict[str, Any]:
	if not isinstance(text, str):
		raise TypeError("RAG user input log details require a string")
	should_store_plaintext = (
		should_log_plaintext_user_inputs()
		if plaintext is None
		else plaintext
	)
	details: dict[str, Any] = {
		"mode": "plaintext" if should_store_plaintext else "sha3_256",
		"sha3_256": hash_text(text),
		"chars": len(text),
	}
	if should_store_plaintext:
		details["text"] = text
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
	tables.validate()
	_validate_rag_log(level, event, source, run_id)
	rl_id = new_rag_id()
	clean_details = _json_safe_details(details or {})

	if conn is not None:
		_insert_rag_log(conn, tables, rl_id, level, event, source, run_id, clean_details)
		return rl_id

	with connect_rag() as log_conn:
		with log_conn.transaction():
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
	return rl_id


def try_write_rag_log(
	level: RagLogLevel,
	event: str,
	details: Mapping[str, Any] | None = None,
	tables: RagTableNames = DEFAULT_RAG_TABLES,
	source: str = "rag",
	run_id: str | None = None,
) -> str | None:
	try:
		return write_rag_log(
			level=level,
			event=event,
			details=details,
			tables=tables,
			source=source,
			run_id=run_id,
		)
	except Exception:
		logger.exception("Failed to persist RAG log: event=%s", event)
		return None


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
	try:
		return json.loads(json.dumps(dict(details), default=str))
	except (TypeError, ValueError) as exc:
		raise RagLogError("RAG log details must be JSON-serializable") from exc
