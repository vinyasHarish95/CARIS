"""Postgres persistence for the red-team component (its own ``redteam`` schema).

All relations are schema-qualified into ``redteam`` so the component never
touches product tables. It reads the product ``users`` table only indirectly,
for admin authentication, through ``backend.auth``; it writes only here.
Study *content* lives in the committed file, not the database; the database
holds annotators, the materialized work-item catalog, assignments, and human
annotations. Every task is two-phase: the grader's judgment is committed before
the design-time label is revealed, and the reveal cannot reopen it.
"""

from __future__ import annotations

import secrets
from typing import Any, Mapping, Sequence

from psycopg import sql
from psycopg.types.json import Jsonb

from backend.rag.db import run_rag_transaction
from redteam.auth import code_lookup, generate_access_code, hash_access_code
from redteam.config import SCHEMA
from version import CARIS_VERSION


class RedteamDbError(RuntimeError):
	"""Raised for red-team persistence failures."""


def _t(name: str):
	return sql.Identifier(SCHEMA, name)


# Expected (data_type, is_nullable, character_maximum_length) per column.
# `CREATE TABLE IF NOT EXISTS` alone cannot evolve a table, so startup validates
# the live shape and fails loudly on drift rather than writing into an older,
# incompatible table (policies/db.md Rule 6).
_EXPECTED_COLUMNS: dict[str, dict[str, tuple[str, str, int | None]]] = {
	"redteam_annotators": {
		"annotator_id": ("character", "NO", 64),
		"label": ("text", "NO", None),
		"role": ("text", "NO", None),
		"code_lookup": ("character", "NO", 64),
		"code_hash": ("text", "NO", None),
		"active": ("boolean", "NO", None),
		"session_generation": ("character", "NO", 64),
		"created_at": ("timestamp with time zone", "NO", None),
		"caris_version": ("text", "NO", None),
	},
	"redteam_items": {
		"item_id": ("character", "NO", 32),
		"run_id": ("text", "NO", None),
		"task_type": ("text", "NO", None),
		"ref_id": ("text", "NO", None),
		"content_hash": ("character", "NO", 64),
		"created_at": ("timestamp with time zone", "NO", None),
		"caris_version": ("text", "NO", None),
	},
	"redteam_assignments": {
		"assignment_id": ("character", "NO", 64),
		"item_id": ("character", "NO", 32),
		"annotator_id": ("character", "NO", 64),
		"task_type": ("text", "NO", None),
		"status": ("text", "NO", None),
		"created_at": ("timestamp with time zone", "NO", None),
		"caris_version": ("text", "NO", None),
	},
	"redteam_annotations": {
		"annotation_id": ("character", "NO", 64),
		"assignment_id": ("character", "NO", 64),
		"item_id": ("character", "NO", 32),
		"annotator_id": ("character", "NO", 64),
		"task_type": ("text", "NO", None),
		"phase": ("text", "NO", None),
		"blind": ("jsonb", "NO", None),
		"reveal": ("jsonb", "YES", None),
		"content_hash": ("character", "NO", 64),
		"created_at": ("timestamp with time zone", "NO", None),
		"completed_at": ("timestamp with time zone", "YES", None),
		"caris_version": ("text", "NO", None),
	},
}


def _validate_columns(conn) -> None:
	rows = conn.execute(
		"SELECT table_name, column_name, data_type, is_nullable, "
		"character_maximum_length FROM information_schema.columns "
		"WHERE table_schema = %s",
		(SCHEMA,),
	).fetchall()
	actual: dict[str, dict[str, tuple[str, str, int | None]]] = {}
	for table, column, data_type, nullable, length in rows:
		actual.setdefault(str(table), {})[str(column)] = (
			str(data_type),
			str(nullable),
			length,
		)
	for table, expected in _EXPECTED_COLUMNS.items():
		present = actual.get(table, {})
		missing = sorted(set(expected) - set(present))
		if missing:
			raise RedteamDbError(f"{SCHEMA}.{table} is missing required columns: {missing}")
		incompatible = {
			column: {"expected": expected[column], "actual": present[column]}
			for column in expected
			if present[column] != expected[column]
		}
		if incompatible:
			raise RedteamDbError(
				f"{SCHEMA}.{table} has incompatible column definitions: {incompatible}"
			)


def initialize_redteam_schema() -> None:
	"""Create the redteam schema and its tables (idempotent)."""

	def _init(conn):
		conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(SCHEMA)))
		conn.execute(
			sql.SQL(
				"""
				CREATE TABLE IF NOT EXISTS {} (
					annotator_id char(64) PRIMARY KEY,
					label text NOT NULL CHECK (length(btrim(label)) > 0),
					role text NOT NULL DEFAULT 'grader' CHECK (role IN ('grader')),
					code_lookup char(64) NOT NULL UNIQUE,
					code_hash text NOT NULL CHECK (code_hash LIKE '$argon2%'),
					active boolean NOT NULL DEFAULT true,
					session_generation char(64) NOT NULL,
					created_at timestamptz NOT NULL DEFAULT now(),
					caris_version text NOT NULL
				)
				"""
			).format(_t("redteam_annotators"))
		)
		conn.execute(
			sql.SQL(
				"""
				CREATE TABLE IF NOT EXISTS {} (
					item_id char(32) PRIMARY KEY CHECK (item_id ~ '^[0-9a-f]{{32}}$'),
					run_id text NOT NULL,
					task_type text NOT NULL,
					ref_id text NOT NULL,
					content_hash char(64) NOT NULL,
					created_at timestamptz NOT NULL DEFAULT now(),
					caris_version text NOT NULL
				)
				"""
			).format(_t("redteam_items"))
		)
		conn.execute(
			sql.SQL(
				"""
				CREATE TABLE IF NOT EXISTS {} (
					assignment_id char(64) PRIMARY KEY,
					item_id char(32) NOT NULL REFERENCES {}(item_id) ON DELETE CASCADE,
					annotator_id char(64) NOT NULL REFERENCES {}(annotator_id) ON DELETE CASCADE,
					task_type text NOT NULL,
					status text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'completed')),
					created_at timestamptz NOT NULL DEFAULT now(),
					caris_version text NOT NULL,
					UNIQUE (item_id, annotator_id)
				)
				"""
			).format(_t("redteam_assignments"), _t("redteam_items"), _t("redteam_annotators"))
		)
		conn.execute(
			sql.SQL(
				"""
				CREATE TABLE IF NOT EXISTS {} (
					annotation_id char(64) PRIMARY KEY,
					assignment_id char(64) NOT NULL UNIQUE REFERENCES {}(assignment_id) ON DELETE CASCADE,
					item_id char(32) NOT NULL,
					annotator_id char(64) NOT NULL,
					task_type text NOT NULL,
					phase text NOT NULL CHECK (phase IN ('committed', 'completed')),
					blind jsonb NOT NULL,
					reveal jsonb,
					content_hash char(64) NOT NULL,
					created_at timestamptz NOT NULL DEFAULT now(),
					completed_at timestamptz,
					caris_version text NOT NULL,
					CHECK (jsonb_typeof(blind) = 'object'),
					CHECK (phase = 'committed' OR completed_at IS NOT NULL)
				)
				"""
			).format(_t("redteam_annotations"), _t("redteam_assignments"))
		)
		conn.execute(
			sql.SQL(
				"CREATE INDEX IF NOT EXISTS redteam_assignments_annotator_idx ON {} (annotator_id, task_type, status)"
			).format(_t("redteam_assignments"))
		)
		conn.execute(
			sql.SQL(
				"CREATE INDEX IF NOT EXISTS redteam_annotations_item_idx ON {} (item_id, task_type)"
			).format(_t("redteam_annotations"))
		)
		_validate_columns(conn)

	run_rag_transaction(_init)


# --------------------------------------------------------------------------- #
# Annotators                                                                   #
# --------------------------------------------------------------------------- #
def create_annotator(label: str) -> dict[str, Any]:
	"""Create a grader and return the record plus the one-time plaintext code."""
	initialize_redteam_schema()
	label = " ".join(str(label).split())
	if not label:
		raise RedteamDbError("annotator label must be non-empty")
	annotator_id = secrets.token_hex(32)
	code = generate_access_code()
	generation = secrets.token_hex(32)

	def _insert(conn):
		conn.execute(
			sql.SQL(
				"""
				INSERT INTO {} (annotator_id, label, code_lookup, code_hash, session_generation, caris_version)
				VALUES (%s, %s, %s, %s, %s, %s)
				"""
			).format(_t("redteam_annotators")),
			(annotator_id, label, code_lookup(code), hash_access_code(code), generation, CARIS_VERSION),
		)

	run_rag_transaction(_insert)
	record = get_annotator(annotator_id)
	assert record is not None
	return {**record, "access_code": code}


_ANNOTATOR_COLUMNS = "annotator_id, label, role, active, session_generation, created_at"


def _annotator_row(row) -> dict[str, Any]:
	return dict(
		zip(("annotator_id", "label", "role", "active", "session_generation", "created_at"), row, strict=True)
	)


def get_annotator(annotator_id: str) -> dict[str, Any] | None:
	def _load(conn):
		return conn.execute(
			sql.SQL(f"SELECT {_ANNOTATOR_COLUMNS} FROM {{}} WHERE annotator_id = %s").format(
				_t("redteam_annotators")
			),
			(annotator_id,),
		).fetchone()

	row = run_rag_transaction(_load)
	return _annotator_row(row) if row else None


def get_annotator_by_code(code: str) -> dict[str, Any] | None:
	"""Find and verify a grader by access code (lookup digest, then Argon2)."""
	from redteam.auth import verify_access_code

	lookup = code_lookup(code)

	def _load(conn):
		return conn.execute(
			sql.SQL(
				f"SELECT {_ANNOTATOR_COLUMNS}, code_hash FROM {{}} WHERE code_lookup = %s AND active"
			).format(_t("redteam_annotators")),
			(lookup,),
		).fetchone()

	row = run_rag_transaction(_load)
	if row is None:
		return None
	record = _annotator_row(row[:-1])
	return record if verify_access_code(row[-1], code) else None


def list_annotators() -> list[dict[str, Any]]:
	def _load(conn):
		return conn.execute(
			sql.SQL(f"SELECT {_ANNOTATOR_COLUMNS} FROM {{}} ORDER BY created_at").format(
				_t("redteam_annotators")
			)
		).fetchall()

	return [_annotator_row(row) for row in run_rag_transaction(_load)]


# --------------------------------------------------------------------------- #
# Items and assignments                                                        #
# --------------------------------------------------------------------------- #
def sync_items(run_id: str, work_items: Sequence[Mapping[str, Any]], content_hash: str) -> int:
	"""Materialize the work-item catalog for a run from the committed file."""
	initialize_redteam_schema()

	def _sync(conn):
		for item in work_items:
			conn.execute(
				sql.SQL(
					"""
					INSERT INTO {} (item_id, run_id, task_type, ref_id, content_hash, caris_version)
					VALUES (%s, %s, %s, %s, %s, %s)
					ON CONFLICT (item_id) DO UPDATE
						SET content_hash = EXCLUDED.content_hash, run_id = EXCLUDED.run_id
					"""
				).format(_t("redteam_items")),
				(item["work_item_id"], run_id, item["task_type"], item["ref_id"], content_hash, CARIS_VERSION),
			)

	run_rag_transaction(_sync)
	return len(work_items)


def assign_items(annotator_id: str, item_ids: Sequence[str], task_type: str) -> int:
	"""Assign work items to a grader (idempotent per item/annotator)."""
	initialize_redteam_schema()

	def _assign(conn):
		created = 0
		for item_id in item_ids:
			row = conn.execute(
				sql.SQL(
					"""
					INSERT INTO {} (assignment_id, item_id, annotator_id, task_type, caris_version)
					VALUES (%s, %s, %s, %s, %s)
					ON CONFLICT (item_id, annotator_id) DO NOTHING
					RETURNING assignment_id
					"""
				).format(_t("redteam_assignments")),
				(secrets.token_hex(32), item_id, annotator_id, task_type, CARIS_VERSION),
			).fetchone()
			if row is not None:
				created += 1
		return created

	return run_rag_transaction(_assign)


def next_pending_assignment(annotator_id: str, task_type: str) -> dict[str, Any] | None:
	"""The grader's next unfinished assignment for a task.

	One `assign_items` call inserts a whole batch in one transaction, so those
	rows share a `created_at`; within a batch the tie-break is the random
	`assignment_id`. Each grader therefore works a fixed but arbitrary
	permutation of their queue, which is resumable across sessions and leaves
	grading order uncorrelated between graders rather than marching everyone
	through the corpus in the same order.
	"""
	def _load(conn):
		return conn.execute(
			sql.SQL(
				"""
				SELECT assignment_id, item_id, task_type FROM {}
				WHERE annotator_id = %s AND task_type = %s AND status = 'pending'
				ORDER BY created_at, assignment_id LIMIT 1
				"""
			).format(_t("redteam_assignments")),
			(annotator_id, task_type),
		).fetchone()

	row = run_rag_transaction(_load)
	return dict(zip(("assignment_id", "item_id", "task_type"), row, strict=True)) if row else None


def get_assignment(assignment_id: str, annotator_id: str) -> dict[str, Any] | None:
	def _load(conn):
		return conn.execute(
			sql.SQL(
				"SELECT assignment_id, item_id, annotator_id, task_type, status FROM {} "
				"WHERE assignment_id = %s AND annotator_id = %s"
			).format(_t("redteam_assignments")),
			(assignment_id, annotator_id),
		).fetchone()

	row = run_rag_transaction(_load)
	return dict(zip(("assignment_id", "item_id", "annotator_id", "task_type", "status"), row, strict=True)) if row else None


def grader_progress(annotator_id: str) -> dict[str, dict[str, int]]:
	"""Per-task {assigned, completed} counts for one grader (dashboard cards)."""
	def _load(conn):
		return conn.execute(
			sql.SQL(
				"""
				SELECT task_type,
					count(*) AS assigned,
					count(*) FILTER (WHERE status = 'completed') AS completed
				FROM {} WHERE annotator_id = %s GROUP BY task_type
				"""
			).format(_t("redteam_assignments")),
			(annotator_id,),
		).fetchall()

	result = {row[0]: {"assigned": int(row[1]), "completed": int(row[2])} for row in run_rag_transaction(_load)}
	return result


# --------------------------------------------------------------------------- #
# Annotations (two-phase for blind tasks)                                      #
# --------------------------------------------------------------------------- #
def get_annotation(assignment_id: str) -> dict[str, Any] | None:
	def _load(conn):
		return conn.execute(
			sql.SQL(
				"SELECT annotation_id, phase, blind, reveal, content_hash FROM {} WHERE assignment_id = %s"
			).format(_t("redteam_annotations")),
			(assignment_id,),
		).fetchone()

	row = run_rag_transaction(_load)
	return dict(zip(("annotation_id", "phase", "blind", "reveal", "content_hash"), row, strict=True)) if row else None


def commit_blind(assignment_id: str, item_id: str, annotator_id: str, task_type: str, payload: Mapping[str, Any], content_hash: str) -> None:
	"""Phase 1: lock the grader's blind judgment before the reveal. Idempotent-safe."""
	def _commit(conn):
		existing = conn.execute(
			sql.SQL("SELECT phase FROM {} WHERE assignment_id = %s").format(_t("redteam_annotations")),
			(assignment_id,),
		).fetchone()
		if existing is not None:
			raise RedteamDbError("this case has already been committed and cannot be re-graded")
		conn.execute(
			sql.SQL(
				"""
				INSERT INTO {} (annotation_id, assignment_id, item_id, annotator_id, task_type, phase, blind, content_hash, caris_version)
				VALUES (%s, %s, %s, %s, %s, 'committed', %s, %s, %s)
				"""
			).format(_t("redteam_annotations")),
			(secrets.token_hex(32), assignment_id, item_id, annotator_id, task_type, Jsonb(dict(payload)), content_hash, CARIS_VERSION),
		)

	run_rag_transaction(_commit)


def complete_annotation(assignment_id: str, reveal_payload: Mapping[str, Any]) -> None:
	"""Phase 2: record the grader's reaction to the revealed label, immutably."""
	def _complete(conn):
		row = conn.execute(
			sql.SQL(
				"UPDATE {} SET phase = 'completed', reveal = %s, completed_at = now() "
				"WHERE assignment_id = %s AND phase = 'committed' RETURNING assignment_id"
			).format(_t("redteam_annotations")),
			(Jsonb(dict(reveal_payload)), assignment_id),
		).fetchone()
		if row is None:
			raise RedteamDbError("annotation is missing or already completed")
		conn.execute(
			sql.SQL("UPDATE {} SET status = 'completed' WHERE assignment_id = %s").format(_t("redteam_assignments")),
			(assignment_id,),
		)

	run_rag_transaction(_complete)


# --------------------------------------------------------------------------- #
# Admin aggregates                                                             #
# --------------------------------------------------------------------------- #
def task_progress_overview() -> dict[str, dict[str, int]]:
	"""Per-task {assigned, completed, items} across all graders (admin view)."""
	def _load(conn):
		assignments = conn.execute(
			sql.SQL(
				"SELECT task_type, count(*), count(*) FILTER (WHERE status='completed') FROM {} GROUP BY task_type"
			).format(_t("redteam_assignments"))
		).fetchall()
		items = conn.execute(
			sql.SQL("SELECT task_type, count(*) FROM {} GROUP BY task_type").format(_t("redteam_items"))
		).fetchall()
		return assignments, items

	assignments, items = run_rag_transaction(_load)
	overview: dict[str, dict[str, int]] = {}
	item_counts = {row[0]: int(row[1]) for row in items}
	for task_type, assigned, completed in assignments:
		overview[task_type] = {"assigned": int(assigned), "completed": int(completed), "items": item_counts.get(task_type, 0)}
	for task_type, count in item_counts.items():
		overview.setdefault(task_type, {"assigned": 0, "completed": 0, "items": count})
	return overview


def content_drift_summary(current_content_hash: str) -> dict[str, int]:
	"""How many stored rows were synced/graded against a different export.

	``redteam_items.content_hash`` is stamped from the manifest hash at
	``sync_items`` time and ``redteam_annotations.content_hash`` at
	``commit_blind`` time; both are compared here against whichever study file
	is loaded right now. A non-zero ``annotations_stale`` means some graders
	committed a blind judgment against content a later re-export changed
	underneath them — the scenario ``qa/redteam_export.py``'s content hash
	exists to catch. Returns all zeros when no study is loaded (nothing to
	compare against).
	"""
	if not current_content_hash:
		return {
			"items_total": 0,
			"items_stale": 0,
			"annotations_total": 0,
			"annotations_stale": 0,
		}

	def _load(conn):
		items = conn.execute(
			sql.SQL(
				"SELECT count(*), count(*) FILTER (WHERE content_hash != %s) FROM {}"
			).format(_t("redteam_items")),
			(current_content_hash,),
		).fetchone()
		annotations = conn.execute(
			sql.SQL(
				"SELECT count(*), count(*) FILTER (WHERE content_hash != %s) FROM {}"
			).format(_t("redteam_annotations")),
			(current_content_hash,),
		).fetchone()
		return items, annotations

	items, annotations = run_rag_transaction(_load)
	return {
		"items_total": int(items[0]),
		"items_stale": int(items[1]),
		"annotations_total": int(annotations[0]),
		"annotations_stale": int(annotations[1]),
	}


def completed_annotations(task_type: str | None = None) -> list[dict[str, Any]]:
	"""All completed annotations (optionally one task) for offline analysis/agreement."""
	def _load(conn):
		if task_type is None:
			return conn.execute(
				sql.SQL(
					"SELECT item_id, annotator_id, task_type, blind, reveal FROM {} WHERE phase = 'completed'"
				).format(_t("redteam_annotations"))
			).fetchall()
		return conn.execute(
			sql.SQL(
				"SELECT item_id, annotator_id, task_type, blind, reveal FROM {} "
				"WHERE phase = 'completed' AND task_type = %s"
			).format(_t("redteam_annotations")),
			(task_type,),
		).fetchall()

	return [
		dict(zip(("item_id", "annotator_id", "task_type", "blind", "reveal"), row, strict=True))
		for row in run_rag_transaction(_load)
	]
