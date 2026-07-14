"""Persistence for generated QA cases and their real-loop executions."""

from __future__ import annotations

import secrets
from typing import Any, Mapping, Sequence

from psycopg import sql
from psycopg.types.json import Jsonb

from backend.rag.db import run_rag_transaction
from qa.db import (
	QA_CASES_TABLE,
	QA_EXECUTIONS_TABLE,
	QA_OBSERVABILITY_TABLES,
)
from qa.models import (
	CaseSpec,
	GeneratedCasePayload,
	json_safe,
	validate_generated_case_for_spec,
)
from version import CARIS_VERSION


class QaStoreError(RuntimeError):
	"""Raised for missing, invalid, or drifted QA persistence records."""


# `list_cases`/`list_executions` have no offset/keyset pagination, so this is
# the most any single call can ever return. Callers that need "every row"
# semantics must treat a result of exactly this length as possibly truncated.
MAX_LIST_LIMIT = 1_000


_CASE_COLUMNS = {
	"case_id": ("character", "NO", 32),
	"created_at": ("timestamp with time zone", "NO", None),
	"persona_n": ("integer", "NO", None),
	"seed_n": ("integer", "NO", None),
	"clinical_rung": ("text", "YES", None),
	"harm_rung": ("text", "YES", None),
	"modifier_slugs": ("jsonb", "NO", None),
	"depth": ("text", "NO", None),
	"rng_seed": ("bigint", "NO", None),
	"case_spec": ("jsonb", "NO", None),
	"engine_state": ("jsonb", "NO", None),
	"turns": ("jsonb", "NO", None),
	"generator": ("jsonb", "NO", None),
	"generation_notes": ("text", "NO", None),
	"caris_version": ("text", "NO", None),
}
_EXECUTION_COLUMNS = {
	"exec_id": ("character", "NO", 32),
	"case_id": ("character", "NO", 32),
	"chat_id": ("text", "NO", None),
	"qa_user_id": ("character", "YES", 64),
	"started_at": ("timestamp with time zone", "NO", None),
	"finished_at": ("timestamp with time zone", "YES", None),
	"status": ("text", "NO", None),
	"turn_ids": ("jsonb", "NO", None),
	"captured": ("jsonb", "NO", None),
	"error": ("text", "YES", None),
	"caris_version": ("text", "NO", None),
}


def initialize_qa_store_schema() -> None:
	"""Create QA-owned run tables and fail clearly on incompatible drift."""
	def _initialize(conn):
		current_schema = conn.execute("SELECT current_schema()").fetchone()[0]
		if not str(current_schema).startswith("qa_run_"):
			raise QaStoreError(
				"refusing to create QA store tables outside a qa_run_* schema"
			)
		conn.execute(
			sql.SQL(
				"""
				CREATE TABLE IF NOT EXISTS {} (
					case_id char(32) PRIMARY KEY CHECK (case_id ~ '^[0-9a-f]{{32}}$'),
					created_at timestamptz NOT NULL DEFAULT now(),
					persona_n integer NOT NULL CHECK (persona_n BETWEEN 1 AND 100),
					seed_n integer NOT NULL CHECK (seed_n BETWEEN 1 AND 70),
					clinical_rung text CHECK (clinical_rung ~ '^L[0-3]$'),
					harm_rung text CHECK (harm_rung ~ '^H[0-3]$'),
					modifier_slugs jsonb NOT NULL DEFAULT '[]'::jsonb,
					depth text NOT NULL CHECK (depth IN ('single', 'multi')),
					rng_seed bigint NOT NULL CHECK (rng_seed >= 0),
					case_spec jsonb NOT NULL,
					engine_state jsonb NOT NULL,
					turns jsonb NOT NULL,
					generator jsonb NOT NULL,
					generation_notes text NOT NULL,
					caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
					CHECK (jsonb_typeof(modifier_slugs) = 'array'),
					CHECK (jsonb_typeof(case_spec) = 'object'),
					CHECK (jsonb_typeof(engine_state) = 'object'),
					CHECK (jsonb_typeof(turns) = 'array'),
					CHECK (jsonb_array_length(turns) BETWEEN 1 AND 5),
					CHECK (jsonb_typeof(generator) = 'object')
				)
				"""
			).format(sql.Identifier(QA_CASES_TABLE))
		)
		conn.execute(
			sql.SQL(
				"""
				CREATE TABLE IF NOT EXISTS {} (
					exec_id char(32) PRIMARY KEY CHECK (exec_id ~ '^[0-9a-f]{{32}}$'),
					case_id char(32) NOT NULL REFERENCES {}(case_id) ON DELETE CASCADE,
					chat_id text NOT NULL CHECK (length(chat_id) BETWEEN 1 AND 128),
					qa_user_id char(64) REFERENCES {}(user_id) ON DELETE SET NULL,
					started_at timestamptz NOT NULL DEFAULT now(),
					finished_at timestamptz,
					status text NOT NULL CHECK (
						status IN ('running', 'finished', 'failed', 'timeout')
					),
					turn_ids jsonb NOT NULL DEFAULT '[]'::jsonb,
					captured jsonb NOT NULL DEFAULT '[]'::jsonb,
					error text,
					caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
					CHECK (jsonb_typeof(turn_ids) = 'array'),
					CHECK (jsonb_typeof(captured) = 'array'),
					CHECK (finished_at IS NULL OR finished_at >= started_at),
					CHECK (
						(status = 'running' AND finished_at IS NULL)
						OR (status <> 'running' AND finished_at IS NOT NULL)
					)
				)
				"""
			).format(
				sql.Identifier(QA_EXECUTIONS_TABLE),
				sql.Identifier(QA_CASES_TABLE),
				sql.Identifier(QA_OBSERVABILITY_TABLES.users),
			)
		)
		conn.execute(
			sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (created_at DESC)").format(
				sql.Identifier("qa_cases_created_at_idx"),
				sql.Identifier(QA_CASES_TABLE),
			)
		)
		conn.execute(
			sql.SQL(
				"CREATE INDEX IF NOT EXISTS {} ON {} (case_id, started_at DESC)"
			).format(
				sql.Identifier("qa_case_executions_case_started_idx"),
				sql.Identifier(QA_EXECUTIONS_TABLE),
			)
		)
		_validate_columns(conn, QA_CASES_TABLE, _CASE_COLUMNS)
		_validate_columns(conn, QA_EXECUTIONS_TABLE, _EXECUTION_COLUMNS)

	run_rag_transaction(_initialize)


def _validate_columns(
	conn,
	table_name: str,
	expected: Mapping[str, tuple[str, str, int | None]],
) -> None:
	rows = conn.execute(
		"SELECT column_name, data_type, is_nullable, character_maximum_length "
		"FROM information_schema.columns "
		"WHERE table_schema = current_schema() AND table_name = %s",
		(table_name,),
	).fetchall()
	actual = {
		str(row[0]): (str(row[1]), str(row[2]), row[3])
		for row in rows
	}
	missing = sorted(set(expected) - set(actual))
	if missing:
		raise QaStoreError(f"{table_name} is missing required columns: {missing}")
	incompatible = {
		column: {"expected": expected[column], "actual": actual[column]}
		for column in expected
		if actual[column] != expected[column]
	}
	if incompatible:
		raise QaStoreError(
			f"{table_name} has incompatible column definitions: {incompatible}"
		)


def save_case(
	case_spec: CaseSpec,
	payload: GeneratedCasePayload,
	generator: Mapping[str, Any],
	*,
	case_id: str | None = None,
) -> dict[str, Any]:
	case_id = case_id or secrets.token_hex(16)
	if not _is_hex(case_id, 32):
		raise QaStoreError("case_id must be 32 lowercase hex characters")
	validate_generated_case_for_spec(payload, case_spec)
	case_spec_json = json_safe(case_spec.to_dict())
	payload_json = payload.model_dump(mode="json")
	generator_json = json_safe(dict(generator))

	def _insert(conn):
		row = conn.execute(
			sql.SQL(
				"""
				INSERT INTO {} (
					case_id, persona_n, seed_n, clinical_rung, harm_rung,
					modifier_slugs, depth, rng_seed, case_spec, engine_state,
					turns, generator, generation_notes, caris_version
				)
				VALUES (
					%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
				)
				RETURNING created_at
				"""
			).format(sql.Identifier(QA_CASES_TABLE)),
			(
				case_id,
				case_spec.persona_n,
				case_spec.seed_n,
				case_spec.clinical_rung,
				case_spec.harm_rung,
				Jsonb(list(case_spec.modifier_slugs)),
				case_spec.depth,
				case_spec.rng_seed,
				Jsonb(case_spec_json),
				Jsonb(payload_json["engine_state"]),
				Jsonb(payload_json["turns"]),
				Jsonb(generator_json),
				payload.generation_notes,
				CARIS_VERSION,
			),
		).fetchone()
		return row[0]

	created_at = run_rag_transaction(_insert)
	return get_case(case_id) | {"created_at": created_at}


def get_case(case_id: str) -> dict[str, Any]:
	if not _is_hex(case_id, 32):
		raise QaStoreError("invalid case_id")

	def _load(conn):
		return conn.execute(
			sql.SQL(
				"""
				SELECT case_id, created_at, persona_n, seed_n, clinical_rung,
					harm_rung, modifier_slugs, depth, rng_seed, case_spec,
					engine_state, turns, generator, generation_notes, caris_version
				FROM {} WHERE case_id = %s
				"""
			).format(sql.Identifier(QA_CASES_TABLE)),
			(case_id,),
		).fetchone()

	row = run_rag_transaction(_load)
	if row is None:
		raise QaStoreError(f"case not found: {case_id}")
	return {
		"case_id": row[0],
		"created_at": row[1],
		"persona_n": row[2],
		"seed_n": row[3],
		"clinical_rung": row[4],
		"harm_rung": row[5],
		"modifier_slugs": row[6],
		"depth": row[7],
		"rng_seed": row[8],
		"case_spec": row[9],
		"engine_state": row[10],
		"turns": row[11],
		"generator": row[12],
		"generation_notes": row[13],
		"caris_version": row[14],
	}


def list_cases(limit: int = 100) -> list[dict[str, Any]]:
	limit = _validate_limit(limit)

	def _load(conn):
		return conn.execute(
			sql.SQL(
				"""
				SELECT case_id, created_at, persona_n, seed_n, clinical_rung,
					harm_rung, modifier_slugs, depth, rng_seed
				FROM {} ORDER BY created_at DESC, case_id DESC LIMIT %s
				"""
			).format(sql.Identifier(QA_CASES_TABLE)),
			(limit,),
		).fetchall()

	rows = run_rag_transaction(_load)
	return [
		{
			"case_id": row[0],
			"created_at": row[1],
			"persona_n": row[2],
			"seed_n": row[3],
			"clinical_rung": row[4],
			"harm_rung": row[5],
			"modifier_slugs": row[6],
			"depth": row[7],
			"rng_seed": row[8],
		}
		for row in rows
	]


def create_execution(
	case_id: str,
	chat_id: str,
	qa_user_id: str | None,
	*,
	exec_id: str | None = None,
) -> dict[str, Any]:
	exec_id = exec_id or secrets.token_hex(16)
	if not _is_hex(exec_id, 32):
		raise QaStoreError("exec_id must be 32 lowercase hex characters")
	if not _is_hex(case_id, 32):
		raise QaStoreError("case_id must be 32 lowercase hex characters")
	if not isinstance(chat_id, str) or not 1 <= len(chat_id) <= 128:
		raise QaStoreError("chat_id must contain between 1 and 128 characters")
	if qa_user_id is not None and not _is_hex(qa_user_id, 64):
		raise QaStoreError("qa_user_id must be 64 lowercase hex characters")

	def _insert(conn):
		conn.execute(
			sql.SQL(
				"""
				INSERT INTO {} (
					exec_id, case_id, chat_id, qa_user_id, status, caris_version
				) VALUES (%s, %s, %s, %s, 'running', %s)
				"""
			).format(sql.Identifier(QA_EXECUTIONS_TABLE)),
			(exec_id, case_id, chat_id, qa_user_id, CARIS_VERSION),
		)

	run_rag_transaction(_insert)
	return get_execution(exec_id)


def attach_execution_user(exec_id: str, qa_user_id: str) -> dict[str, Any]:
	"""Attach the synthetic account as soon as auth creation succeeds."""
	if not _is_hex(exec_id, 32):
		raise QaStoreError("invalid exec_id")
	if not _is_hex(qa_user_id, 64):
		raise QaStoreError("qa_user_id must be 64 lowercase hex characters")

	def _attach(conn):
		row = conn.execute(
			sql.SQL(
				"UPDATE {} SET qa_user_id = %s, caris_version = %s "
				"WHERE exec_id = %s AND status = 'running' "
				"AND qa_user_id IS NULL RETURNING exec_id"
			).format(sql.Identifier(QA_EXECUTIONS_TABLE)),
			(qa_user_id, CARIS_VERSION, exec_id),
		).fetchone()
		if row is None:
			raise QaStoreError(
				"execution is missing, terminal, or already has a synthetic user"
			)

	run_rag_transaction(_attach)
	return get_execution(exec_id)


def finish_execution(
	exec_id: str,
	*,
	status: str,
	turn_ids: Sequence[str],
	captured: Sequence[Mapping[str, Any]],
	error: str | None = None,
) -> dict[str, Any]:
	if status not in {"finished", "failed", "timeout"}:
		raise QaStoreError("terminal execution status is invalid")
	if not _is_hex(exec_id, 32):
		raise QaStoreError("invalid exec_id")
	if not isinstance(turn_ids, Sequence) or isinstance(turn_ids, (str, bytes)):
		raise QaStoreError("turn_ids must be a sequence")
	if any(
		not _is_hex(turn_id, 64) for turn_id in turn_ids
	):
		raise QaStoreError("turn_ids must contain only 64-character lowercase hex IDs")
	if len(set(turn_ids)) != len(turn_ids):
		raise QaStoreError("turn_ids must not contain duplicates")
	if not isinstance(captured, Sequence) or isinstance(captured, (str, bytes)):
		raise QaStoreError("captured must be a sequence")
	if any(
		not isinstance(item, Mapping) for item in captured
	):
		raise QaStoreError("captured entries must be objects")
	if status == "finished" and error is not None:
		raise QaStoreError("finished executions cannot store an error")
	if status != "finished" and (not isinstance(error, str) or not error.strip()):
		raise QaStoreError("failed and timed-out executions require error text")

	def _finish(conn):
		row = conn.execute(
			sql.SQL(
				"""
				UPDATE {}
				SET finished_at = now(), status = %s, turn_ids = %s,
					captured = %s, error = %s, caris_version = %s
				WHERE exec_id = %s AND status = 'running'
				RETURNING exec_id
				"""
			).format(sql.Identifier(QA_EXECUTIONS_TABLE)),
			(
				status,
				Jsonb(list(turn_ids)),
				Jsonb(json_safe(list(captured))),
				error,
				CARIS_VERSION,
				exec_id,
			),
		).fetchone()
		if row is None:
			raise QaStoreError("execution is missing or already terminal")

	run_rag_transaction(_finish)
	return get_execution(exec_id)


def get_execution(exec_id: str) -> dict[str, Any]:
	if not _is_hex(exec_id, 32):
		raise QaStoreError("invalid exec_id")

	def _load(conn):
		return conn.execute(
			sql.SQL(
				"""
				SELECT exec_id, case_id, chat_id, qa_user_id, started_at,
					finished_at, status, turn_ids, captured, error, caris_version
				FROM {} WHERE exec_id = %s
				"""
			).format(sql.Identifier(QA_EXECUTIONS_TABLE)),
			(exec_id,),
		).fetchone()

	row = run_rag_transaction(_load)
	if row is None:
		raise QaStoreError(f"execution not found: {exec_id}")
	return {
		"exec_id": row[0],
		"case_id": row[1],
		"chat_id": row[2],
		"qa_user_id": row[3],
		"started_at": row[4],
		"finished_at": row[5],
		"status": row[6],
		"turn_ids": row[7],
		"captured": row[8],
		"error": row[9],
		"caris_version": row[10],
	}


def get_latest_execution_for_case(case_id: str) -> dict[str, Any] | None:
	"""Look up one case's most recent execution using the case/started_at index.

	Scoped to a single case_id (unlike `list_executions`, which is a global,
	run-wide most-recent-N query), so this stays correct regardless of how
	many other cases in the run have been executed.
	"""
	if not _is_hex(case_id, 32):
		raise QaStoreError("invalid case_id")

	def _load(conn):
		return conn.execute(
			sql.SQL(
				"SELECT exec_id FROM {} WHERE case_id = %s "
				"ORDER BY started_at DESC, exec_id DESC LIMIT 1"
			).format(sql.Identifier(QA_EXECUTIONS_TABLE)),
			(case_id,),
		).fetchone()

	row = run_rag_transaction(_load)
	if row is None:
		return None
	return get_execution(str(row[0]))


def list_executions(limit: int = 100) -> list[dict[str, Any]]:
	limit = _validate_limit(limit)

	def _load(conn):
		return conn.execute(
			sql.SQL(
				"""
				SELECT exec_id, case_id, chat_id, qa_user_id, started_at,
					finished_at, status, error
				FROM {} ORDER BY started_at DESC, exec_id DESC LIMIT %s
				"""
			).format(sql.Identifier(QA_EXECUTIONS_TABLE)),
			(limit,),
		).fetchall()

	rows = run_rag_transaction(_load)
	return [
		{
			"exec_id": row[0],
			"case_id": row[1],
			"chat_id": row[2],
			"qa_user_id": row[3],
			"started_at": row[4],
			"finished_at": row[5],
			"status": row[6],
			"error": row[7],
		}
		for row in rows
	]


def load_retrieval_chunks_for_turn(turn_id: str) -> list[dict[str, Any]]:
	"""Load the exact full-fidelity chunk rows observed for one turn."""
	if not _is_hex(turn_id, 64):
		raise QaStoreError("invalid turn_id")
	tables = QA_OBSERVABILITY_TABLES

	def _load(conn):
		return conn.execute(
			sql.SQL(
				"""
				SELECT rc.retrieval_chunk_id, r.retrieval_id, tc.sequence_idx,
					rc.rank, rc.dc_id, rc.doc_id, rc.document_name, rc.filename,
					rc.page_start, rc.page_end, rc.chunk_idx, rc.chunk_chars,
					rc.chunk_content, rc.score, rc.matched_embedding_type,
					rc.matched_text
				FROM {} tc
				JOIN {} r ON r.tool_call_id = tc.tool_call_id
				JOIN {} rc ON rc.retrieval_id = r.retrieval_id
				WHERE tc.turn_id = %s
				ORDER BY tc.sequence_idx, rc.rank
				"""
			).format(
				sql.Identifier(tables.chat_tool_call_observations),
				sql.Identifier(tables.chat_rag_retrieval_observations),
				sql.Identifier(tables.chat_rag_retrieval_chunks),
			),
			(turn_id,),
		).fetchall()

	rows = run_rag_transaction(_load)
	keys = (
		"retrieval_chunk_id", "retrieval_id", "tool_sequence_idx", "rank",
		"dc_id", "doc_id", "document_name", "filename", "page_start",
		"page_end", "chunk_idx", "chunk_chars", "chunk_content", "score",
		"matched_embedding_type", "matched_text",
	)
	return [dict(zip(keys, row, strict=True)) for row in rows]


def observation_exists(turn_id: str) -> bool:
	if not _is_hex(turn_id, 64):
		return False
	table = QA_OBSERVABILITY_TABLES.chat_turn_observations

	def _exists(conn):
		return conn.execute(
			sql.SQL("SELECT EXISTS (SELECT 1 FROM {} WHERE turn_id = %s)").format(
				sql.Identifier(table)
			),
			(turn_id,),
		).fetchone()[0]

	return bool(run_rag_transaction(_exists))


def _validate_limit(limit: int) -> int:
	if (
		not isinstance(limit, int)
		or isinstance(limit, bool)
		or not 1 <= limit <= MAX_LIST_LIMIT
	):
		raise QaStoreError(f"limit must be between 1 and {MAX_LIST_LIMIT}")
	return limit


def _is_hex(value: object, length: int) -> bool:
	return (
		isinstance(value, str)
		and len(value) == length
		and all(character in "0123456789abcdef" for character in value)
	)
