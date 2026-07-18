"""Postgres isolation, bootstrap, corpus synchronization, and run lifecycle."""

from __future__ import annotations

from dataclasses import dataclass, fields
import os
import re
import threading
import urllib.parse
from typing import Any, Iterable

import _env  # noqa: F401  # Load the repository's validated .env once.
from psycopg import sql
from psycopg.errors import UndefinedColumn, UndefinedTable

from backend.entrypoint import (
	RagDatabaseSanityCheckError,
	_load_actual_rag_documents,
	_load_expected_rag_documents,
	_validate_rag_database_documents,
)
from backend.rag import db as ragdb
from backend.rag.db import (
	DEFAULT_OBSERVABILITY_TABLES,
	DEFAULT_RAG_TABLES,
	ObservabilityTableNames,
	RagTableNames,
)
from backend.rag.ingestion import ingest_rag_documents
from backend.rag.manifest import DEFAULT_RAG_DOCS_DIR
from qa.config import (
	QA_CORPUS_SCHEMA,
	QA_OPENAI_SERVICE_TIER,
	QA_OPENAI_SERVICE_TIER_ENV,
	QA_RUN_SCHEMA_PREFIX,
	QA_TABLE_PREFIX,
)


class QaDatabaseError(RuntimeError):
	"""Raised when QA cannot prove that its database operations are isolated."""


QA_RAG_TABLES = RagTableNames(
	documents=f"{QA_TABLE_PREFIX}{DEFAULT_RAG_TABLES.documents}",
	document_chunks=f"{QA_TABLE_PREFIX}{DEFAULT_RAG_TABLES.document_chunks}",
	document_chunk_embeddings=(
		f"{QA_TABLE_PREFIX}{DEFAULT_RAG_TABLES.document_chunk_embeddings}"
	),
	pdf_visual_assets=f"{QA_TABLE_PREFIX}{DEFAULT_RAG_TABLES.pdf_visual_assets}",
	# Some SimpleChat operational paths use the default rag_logs name without
	# accepting injected table names. Keeping that one name inside qa_corpus
	# deliberately shadows public.rag_logs for the entire QA process.
	rag_logs=DEFAULT_RAG_TABLES.rag_logs,
)
QA_OBSERVABILITY_TABLES = ObservabilityTableNames(
	**{
		field.name: f"{QA_TABLE_PREFIX}{getattr(DEFAULT_OBSERVABILITY_TABLES, field.name)}"
		for field in fields(ObservabilityTableNames)
	}
)
QA_CASES_TABLE = "qa_cases"
QA_EXECUTIONS_TABLE = "qa_case_executions"

_RUN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_]{0,39}$")
_SCHEMA_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
_URL_LOCK = threading.Lock()
_PATH_LOCK = threading.Lock()
_BASE_POSTGRES_URL: str | None = None


@dataclass(frozen=True)
class BootstrapStatus:
	run_id: str
	run_schema: str
	search_path: tuple[str, ...]
	public_corpus_rebuilt: bool
	corpus_counts: dict[str, int]


def normalize_run_id(run_id: str) -> str:
	"""Return a stable lowercase run ID or reject an unsafe/colliding value."""
	if not isinstance(run_id, str):
		raise QaDatabaseError("run_id must be a string")
	clean = run_id.strip().lower()
	if not _RUN_ID_RE.fullmatch(clean):
		raise QaDatabaseError(
			"run_id must be 1-40 lowercase letters, numbers, or underscores "
			"and must start with a letter or number"
		)
	return clean


def run_schema_name(run_id: str) -> str:
	return f"{QA_RUN_SCHEMA_PREFIX}{normalize_run_id(run_id)}"


def _base_postgres_url() -> str:
	global _BASE_POSTGRES_URL
	with _URL_LOCK:
		if _BASE_POSTGRES_URL is None:
			base = os.environ.get("POSTGRES_URL", "").strip()
			if not base:
				raise QaDatabaseError("POSTGRES_URL is not configured")
			_BASE_POSTGRES_URL = base
		return _BASE_POSTGRES_URL


def _with_search_path(base_url: str, schemas: Iterable[str]) -> str:
	"""Add a libpq search_path option without encoding spaces as literal pluses."""
	clean_schemas = tuple(schemas)
	if not clean_schemas or any(
		not _SCHEMA_RE.fullmatch(name) for name in clean_schemas
	):
		raise QaDatabaseError("search_path contains an invalid schema name")
	parts = urllib.parse.urlsplit(base_url)
	query_items = dict(
		urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
	)
	existing_options = query_items.get("options", "").strip()
	if re.search(r"(?:^|\s)-c\s*search_path(?:=|\s)", existing_options):
		raise QaDatabaseError("base POSTGRES_URL already configures search_path")
	search_option = "-c search_path=" + ",".join(clean_schemas)
	query_items["options"] = " ".join(
		part for part in (existing_options, search_option) if part
	)
	# urllib.urlencode's default quote_plus would encode the option's separating
	# space as '+'. libpq does not treat '+' as a space and would attempt to set a
	# parameter literally named '+search_path'. Percent-encoding is required.
	encoded_query = urllib.parse.urlencode(
		query_items,
		quote_via=urllib.parse.quote,
	)
	return urllib.parse.urlunsplit(parts._replace(query=encoded_query))


def use_search_path(schemas: Iterable[str]) -> tuple[str, ...]:
	"""Rebuild the backend pool so every connection uses the requested schemas."""
	clean_schemas = tuple(schemas)
	with _PATH_LOCK:
		os.environ["POSTGRES_URL"] = _with_search_path(
			_base_postgres_url(),
			clean_schemas,
		)
		ragdb._close_rag_pool()
		_assert_search_path(clean_schemas)
	return clean_schemas


def _assert_search_path(expected: tuple[str, ...]) -> None:
	def _load(conn):
		return conn.execute(
			"SELECT current_schema(), current_schemas(false), "
			"current_setting('transaction_isolation')"
		).fetchone()

	row = ragdb.run_rag_transaction(_load)
	if row is None:
		raise QaDatabaseError("could not inspect effective Postgres search_path")
	current_schema, current_schemas, isolation = row
	if current_schema != expected[0] or tuple(current_schemas) != expected:
		raise QaDatabaseError(
			f"effective search_path mismatch: expected={expected!r} "
			f"actual={tuple(current_schemas)!r}"
		)
	if str(isolation).lower() != "serializable":
		raise QaDatabaseError("QA database transactions must be SERIALIZABLE")


def _create_schema(schema_name: str) -> None:
	if not _SCHEMA_RE.fullmatch(schema_name):
		raise QaDatabaseError(f"invalid schema name: {schema_name!r}")
	use_search_path(("public",))

	def _create(conn):
		conn.execute(
			sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(
				sql.Identifier(schema_name)
			)
		)

	ragdb.run_rag_transaction(_create)


def _public_corpus_is_current() -> bool:
	use_search_path(("public",))
	try:
		expected = _load_expected_rag_documents(DEFAULT_RAG_DOCS_DIR)
		actual = _load_actual_rag_documents(DEFAULT_RAG_TABLES)
		_validate_rag_database_documents(expected, actual)
	except (RagDatabaseSanityCheckError, UndefinedColumn, UndefinedTable):
		return False
	return True


def ensure_public_corpus() -> bool:
	"""Populate the shared product corpus only when its read-only check fails."""
	if _public_corpus_is_current():
		return False
	use_search_path(("public",))
	ingest_rag_documents()
	expected = _load_expected_rag_documents(DEFAULT_RAG_DOCS_DIR)
	actual = _load_actual_rag_documents(DEFAULT_RAG_TABLES)
	_validate_rag_database_documents(expected, actual)
	return True


def _ensure_qa_corpus_schema() -> dict[str, int]:
	_create_schema(QA_CORPUS_SCHEMA)
	use_search_path((QA_CORPUS_SCHEMA, "public"))
	_initialize_qa_corpus_storage()
	_assert_tables_in_schema(
		QA_CORPUS_SCHEMA,
		_rag_table_names(),
		label="QA corpus",
	)
	_assert_no_public_qa_tables()
	counts = _sync_corpus_from_public()
	expected = _load_expected_rag_documents(DEFAULT_RAG_DOCS_DIR)
	actual = _load_actual_rag_documents(QA_RAG_TABLES)
	_validate_rag_database_documents(expected, actual)
	return counts


def _initialize_qa_corpus_storage() -> None:
	"""Create QA-owned metadata/log tables and a read-only embedding view.

	A physical copy of every 3,072-dimensional embedding nearly doubles the RAG
	corpus' database footprint and can leave too little Postgres temporary space
	for the exact cosine scan used by retrieval. Documents and chunks remain small
	QA-owned copies because observability foreign keys need real tables. Embeddings
	are instead exposed through a deliberately non-updatable view of the
	sanctioned shared corpus. All runtime logs and generated visual assets still
	resolve to QA-owned tables.
	"""
	tables = QA_RAG_TABLES

	def _initialize(conn):
		ragdb._ensure_pgvector_extension(conn)
		conn.execute(ragdb._create_documents_table_sql(tables))
		for statement in ragdb._migrate_documents_table_sql(tables):
			conn.execute(statement)
		conn.execute(ragdb._create_document_chunks_table_sql(tables))
		for statement in ragdb._migrate_document_chunks_table_sql(tables):
			conn.execute(statement)
		conn.execute(ragdb._create_pdf_visual_assets_table_sql(tables))
		conn.execute(ragdb._create_rag_logs_table_sql(tables))
		_ensure_embedding_view(conn)
		for statement in _create_qa_corpus_index_sql():
			conn.execute(statement)
		ragdb._validate_required_table_columns(
			conn,
			ragdb._rag_required_columns(tables),
		)

	ragdb.run_rag_transaction(_initialize)
	ragdb._enable_pgvector_adapter_registration()


def _ensure_embedding_view(conn) -> None:
	"""Migrate an old QA embedding copy to the shared read-only view."""
	row = conn.execute(
		"""
		SELECT c.relkind
		FROM pg_class c
		JOIN pg_namespace n ON n.oid = c.relnamespace
		WHERE n.nspname = %s AND c.relname = %s
		""",
		(QA_CORPUS_SCHEMA, QA_RAG_TABLES.document_chunk_embeddings),
	).fetchone()
	if row and row[0] in {"r", "p"}:
		# This exact schema/name pair is QA-owned. Dropping the legacy physical
		# copy releases its large vector payload without touching public corpus data.
		conn.execute(
			sql.SQL("DROP TABLE {}.{}").format(
				sql.Identifier(QA_CORPUS_SCHEMA),
				sql.Identifier(QA_RAG_TABLES.document_chunk_embeddings),
			)
		)
	elif row and row[0] != "v":
		raise QaDatabaseError(
			"QA embedding relation has an unsupported Postgres relation kind: "
			f"{row[0]!r}"
		)

	columns = ("dce_id", "source_dc_id", "embedded_text", "embedding", "typ")
	column_sql = sql.SQL(", ").join(sql.Identifier(column) for column in columns)
	conn.execute(
		sql.SQL(
			"CREATE OR REPLACE VIEW {}.{} AS "
			"SELECT {} FROM public.{} source "
			"CROSS JOIN (VALUES (true)) AS read_only_guard(enabled)"
		).format(
			sql.Identifier(QA_CORPUS_SCHEMA),
			sql.Identifier(QA_RAG_TABLES.document_chunk_embeddings),
			column_sql,
			sql.Identifier(DEFAULT_RAG_TABLES.document_chunk_embeddings),
		)
	)
	view_state = conn.execute(
		"""
		SELECT is_updatable
		FROM information_schema.views
		WHERE table_schema = %s AND table_name = %s
		""",
		(QA_CORPUS_SCHEMA, QA_RAG_TABLES.document_chunk_embeddings),
	).fetchone()
	if view_state is None or view_state[0] != "NO":
		raise QaDatabaseError("QA embedding view must be non-updatable")


def _create_qa_corpus_index_sql() -> tuple[sql.Composed, ...]:
	"""Indexes for QA-owned relations; the embedding view uses public's index."""
	tables = QA_RAG_TABLES
	definitions = (
		(f"{tables.documents}_name_idx", tables.documents, "name", None),
		(f"{tables.documents}_filename_idx", tables.documents, "filename", None),
		(
			f"{tables.documents}_active_name_idx",
			tables.documents,
			"name",
			"deleted_at IS NULL",
		),
		(
			f"{tables.documents}_active_filename_idx",
			tables.documents,
			"filename",
			"deleted_at IS NULL",
		),
		(f"{tables.documents}_deleted_at_idx", tables.documents, "deleted_at", None),
		(
			f"{tables.pdf_visual_assets}_source_dc_id_idx",
			tables.pdf_visual_assets,
			"source_dc_id",
			None,
		),
		(
			f"{tables.pdf_visual_assets}_source_doc_id_idx",
			tables.pdf_visual_assets,
			"source_doc_id",
			None,
		),
		(
			f"{tables.pdf_visual_assets}_asset_kind_idx",
			tables.pdf_visual_assets,
			"asset_kind",
			None,
		),
		(
			f"{tables.pdf_visual_assets}_updated_at_idx",
			tables.pdf_visual_assets,
			"updated_at",
			None,
		),
		(f"{tables.rag_logs}_created_at_idx", tables.rag_logs, "created_at", None),
	)
	statements: list[sql.Composed] = []
	for index_name, table_name, column_name, predicate in definitions:
		statement = sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} ({})").format(
			sql.Identifier(index_name),
			sql.Identifier(table_name),
			sql.Identifier(column_name),
		)
		if predicate:
			statement += sql.SQL(" WHERE ") + sql.SQL(predicate)
		statements.append(statement)
	return tuple(statements)


def _sync_corpus_from_public() -> dict[str, int]:
	"""Synchronize compact QA-owned corpus rows while embeddings remain shared."""
	doc_columns = (
		"doc_id", "emb_mod_slug", "extractor_slug", "name", "filename",
		"content_hash", "extracted_text_hash", "deleted_at", "deletion_reason",
	)
	chunk_columns = (
		"dc_id", "source_doc_id", "chunk_idx", "content", "content_hash",
		"page_start", "page_end", "above_dc_id", "below_dc_id",
		"augmented_generation_completed",
	)

	def _sync(conn):
		_insert_missing_rows(
			conn,
			QA_RAG_TABLES.documents,
			DEFAULT_RAG_TABLES.documents,
			doc_columns,
		)
		# Document lifecycle fields can change through product soft deletion.
		conn.execute(
			sql.SQL(
				"""
				UPDATE {}.{} q
				SET deleted_at = p.deleted_at,
					deletion_reason = p.deletion_reason
				FROM public.{} p
				WHERE q.doc_id = p.doc_id
				"""
			).format(
				sql.Identifier(QA_CORPUS_SCHEMA),
				sql.Identifier(QA_RAG_TABLES.documents),
				sql.Identifier(DEFAULT_RAG_TABLES.documents),
			)
		)
		# If public was hard-reset without the QA schema, retain referenced rows but
		# make them inactive so stale content cannot enter retrieval.
		conn.execute(
			sql.SQL(
				"""
				UPDATE {}.{} q
				SET deleted_at = COALESCE(q.deleted_at, now()),
					deletion_reason = COALESCE(
						q.deletion_reason,
						'missing_from_public_corpus'
					)
				WHERE NOT EXISTS (
					SELECT 1 FROM public.{} p WHERE p.doc_id = q.doc_id
				)
				"""
			).format(
				sql.Identifier(QA_CORPUS_SCHEMA),
				sql.Identifier(QA_RAG_TABLES.documents),
				sql.Identifier(DEFAULT_RAG_TABLES.documents),
			)
		)
		_insert_missing_rows(
			conn,
			QA_RAG_TABLES.document_chunks,
			DEFAULT_RAG_TABLES.document_chunks,
			chunk_columns,
		)
		# Visual assets are generated into qa_corpus when QA actually requests a
		# page/image. Copying the public byte payload would exceed the sanctioned
		# compact-metadata read boundary and is unnecessary for faithful replay.
		return {
			"documents": _table_count(conn, QA_RAG_TABLES.documents),
			"document_chunks": _table_count(
				conn,
				QA_RAG_TABLES.document_chunks,
			),
			"document_chunk_embeddings": _table_count(
				conn,
				QA_RAG_TABLES.document_chunk_embeddings,
			),
			"pdf_visual_assets": _table_count(
				conn,
				QA_RAG_TABLES.pdf_visual_assets,
			),
		}

	return ragdb.run_rag_transaction(_sync)


def _insert_missing_rows(
	conn,
	target_table: str,
	source_table: str,
	columns: tuple[str, ...],
) -> None:
	column_sql = sql.SQL(", ").join(sql.Identifier(column) for column in columns)
	conn.execute(
		sql.SQL(
			"INSERT INTO {}.{} ({}) SELECT {} FROM public.{} "
			"ON CONFLICT DO NOTHING"
		).format(
			sql.Identifier(QA_CORPUS_SCHEMA),
			sql.Identifier(target_table),
			column_sql,
			column_sql,
			sql.Identifier(source_table),
		)
	)


def _table_count(conn, table_name: str) -> int:
	row = conn.execute(
		sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(table_name))
	).fetchone()
	return int(row[0]) if row else 0


def _initialize_observability_only() -> None:
	"""Run current product observability DDL without cloning RAG into each run.

	The public initializer always invokes ``initialize_rag_schema`` first. With
	Postgres, ``CREATE TABLE IF NOT EXISTS`` creates in the first search-path
	schema even when a table of the same name is visible later, so using that
	initializer would create an empty, run-local corpus that shadows qa_corpus.
	This deliberately mirrors its orchestration while reusing every canonical
	DDL/migration builder from backend.rag.db.
	"""
	tables = QA_OBSERVABILITY_TABLES
	rag_tables = QA_RAG_TABLES

	def _initialize(conn):
		conn.execute(ragdb._create_users_table_sql(tables))
		for statement in ragdb._migrate_users_table_sql(tables):
			conn.execute(statement)
		conn.execute(ragdb._create_user_data_consents_table_sql(tables))
		conn.execute(ragdb._create_user_phone_numbers_table_sql(tables))
		conn.execute(ragdb._create_phone_number_link_attempts_table_sql(tables))
		conn.execute(ragdb._create_user_global_memories_table_sql(tables))
		conn.execute(ragdb._create_user_personal_memories_table_sql(tables))
		for statement in ragdb._migrate_user_memory_tables_sql(tables):
			conn.execute(statement)
		conn.execute(ragdb._create_user_profiles_table_sql(tables))
		conn.execute(ragdb._create_user_emails_table_sql(tables))
		conn.execute(ragdb._create_user_onboarding_table_sql(tables))
		conn.execute(ragdb._create_fast_track_users_table_sql(tables))
		conn.execute(ragdb._create_simple_chats_table_sql(tables))
		for statement in ragdb._migrate_simple_chats_table_sql(tables):
			conn.execute(statement)
		conn.execute(ragdb._create_simple_chat_titles_table_sql(tables))
		for statement in ragdb._migrate_simple_chat_titles_table_sql(tables):
			conn.execute(statement)
		conn.execute(ragdb._create_simple_chat_summaries_table_sql(tables))
		conn.execute(ragdb._create_simple_chat_visible_messages_table_sql(tables))
		for statement in ragdb._migrate_simple_chat_visible_messages_table_sql(tables):
			conn.execute(statement)
		conn.execute(ragdb._create_chat_turn_observations_table_sql(tables))
		conn.execute(ragdb._create_chat_tool_call_observations_table_sql(tables))
		for statement in ragdb._migrate_chat_tool_call_observations_sql(tables):
			conn.execute(statement)
		conn.execute(ragdb._create_chat_rag_retrieval_observations_table_sql(tables))
		for statement in ragdb._migrate_chat_rag_retrieval_observations_sql(tables):
			conn.execute(statement)
		conn.execute(
			ragdb._create_chat_rag_retrieval_chunks_table_sql(tables, rag_tables)
		)
		conn.execute(ragdb._create_chat_turn_citations_table_sql(tables, rag_tables))
		conn.execute(ragdb._create_chat_response_claims_table_sql(tables))
		conn.execute(ragdb._create_chat_response_claim_citations_table_sql(tables))
		conn.execute(ragdb._create_chat_turn_notes_table_sql(tables))
		conn.execute(ragdb._create_chat_turn_evaluations_table_sql(tables))
		conn.execute(ragdb._create_chat_turn_themes_table_sql(tables))
		conn.execute(ragdb._create_chat_turn_escalations_table_sql(tables))
		for statement in ragdb._migrate_chat_turn_escalations_sql(tables):
			conn.execute(statement)
		conn.execute(ragdb._create_voice_call_sessions_table_sql(tables))
		for statement in ragdb._migrate_voice_call_sessions_sql(tables):
			conn.execute(statement)
		conn.execute(ragdb._create_voice_call_turns_table_sql(tables))
		for statement in ragdb._migrate_voice_call_turns_sql(tables):
			conn.execute(statement)
		conn.execute(ragdb._create_admin_dashboard_preferences_table_sql(tables))
		for statement in ragdb._migrate_admin_dashboard_preferences_sql(tables):
			conn.execute(statement)
		for statement in ragdb._create_observability_index_sql(tables):
			conn.execute(statement)
		ragdb._validate_required_table_columns(
			conn,
			ragdb._observability_required_columns(tables),
		)

	ragdb.run_rag_transaction(_initialize)


def _ensure_run_schema(run_id: str) -> str:
	run_schema = run_schema_name(run_id)
	_create_schema(run_schema)
	use_search_path((run_schema, QA_CORPUS_SCHEMA, "public"))
	_initialize_observability_only()
	from qa.store import initialize_qa_store_schema

	initialize_qa_store_schema()
	_assert_tables_in_schema(
		run_schema,
		_observability_table_names() + (QA_CASES_TABLE, QA_EXECUTIONS_TABLE),
		label="QA run",
	)
	_assert_tables_absent_from_schema(
		run_schema,
		_rag_table_names(),
		label="run-local RAG shadow",
	)
	_assert_no_public_qa_tables()
	return run_schema


def bootstrap(run_id: str) -> BootstrapStatus:
	"""Self-bootstrap public corpus, QA corpus, and one isolated run schema."""
	clean_run_id = normalize_run_id(run_id)
	public_rebuilt = ensure_public_corpus()
	corpus_counts = _ensure_qa_corpus_schema()
	run_schema = _ensure_run_schema(clean_run_id)
	search_path = activate_run(clean_run_id)
	return BootstrapStatus(
		run_id=clean_run_id,
		run_schema=run_schema,
		search_path=search_path,
		public_corpus_rebuilt=public_rebuilt,
		corpus_counts=corpus_counts,
	)


def rebuild_qa_corpus() -> dict[str, Any]:
	"""Revalidate public ingestion and synchronize the shared QA projection."""
	public_rebuilt = ensure_public_corpus()
	counts = _ensure_qa_corpus_schema()
	return {
		"public_corpus_rebuilt": public_rebuilt,
		"corpus_counts": counts,
	}


def activate_run(run_id: str) -> tuple[str, ...]:
	run_schema = run_schema_name(run_id)
	if not schema_exists(run_schema):
		raise QaDatabaseError(f"QA run does not exist: {normalize_run_id(run_id)}")
	# Force full-fidelity plaintext capture of "user" inputs for this QA
	# process: every input in an active run is synthetic by construction, all
	# resulting observability rows land in QA-owned schemas, and later grading
	# needs the exact transcript, not a hash. backend.rag.logs reads the toggle
	# per write, so setting it here takes effect for the whole activation.
	os.environ["CARIS_RAG_LOG_USER_INPUTS_PLAINTEXT"] = "true"
	# The QA CLI is a dedicated offline process. Pinning its environment keeps
	# real SimpleChat replays on standard processing without changing the
	# production server's latency-sensitive Priority configuration.
	os.environ[QA_OPENAI_SERVICE_TIER_ENV] = QA_OPENAI_SERVICE_TIER
	return use_search_path((run_schema, QA_CORPUS_SCHEMA, "public"))


def schema_exists(schema_name: str) -> bool:
	if not _SCHEMA_RE.fullmatch(schema_name):
		return False
	use_search_path(("public",))

	def _exists(conn):
		return conn.execute(
			"SELECT EXISTS (SELECT 1 FROM pg_namespace WHERE nspname = %s)",
			(schema_name,),
		).fetchone()[0]

	return bool(ragdb.run_rag_transaction(_exists))


def list_runs() -> list[str]:
	use_search_path(("public",))

	def _list(conn):
		return conn.execute(
			"SELECT nspname FROM pg_namespace "
			"WHERE starts_with(nspname, %s) ORDER BY nspname",
			(QA_RUN_SCHEMA_PREFIX,),
		).fetchall()

	rows = ragdb.run_rag_transaction(_list)
	run_ids = [str(row[0]).removeprefix(QA_RUN_SCHEMA_PREFIX) for row in rows]
	# Schemas can be created outside QA. Do not surface malformed lookalikes that
	# the rest of the CLI would correctly reject when a user selects one.
	return [run_id for run_id in run_ids if _RUN_ID_RE.fullmatch(run_id)]


def reset_run(run_id: str) -> str:
	clean_run_id = normalize_run_id(run_id)
	run_schema = run_schema_name(clean_run_id)
	use_search_path(("public",))

	def _drop(conn):
		conn.execute(
			sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
				sql.Identifier(run_schema)
			)
		)

	ragdb.run_rag_transaction(_drop)
	return clean_run_id


def _assert_tables_in_schema(
	schema_name: str,
	table_names: tuple[str, ...],
	*,
	label: str,
) -> None:
	present = _tables_in_schema(schema_name, table_names)
	missing = sorted(set(table_names) - present)
	if missing:
		raise QaDatabaseError(f"{label} schema is missing tables: {missing}")


def _assert_tables_absent_from_schema(
	schema_name: str,
	table_names: tuple[str, ...],
	*,
	label: str,
) -> None:
	present = _tables_in_schema(schema_name, table_names)
	if present:
		raise QaDatabaseError(f"{label} tables unexpectedly exist: {sorted(present)}")


def _tables_in_schema(schema_name: str, table_names: tuple[str, ...]) -> set[str]:
	def _load(conn):
		return conn.execute(
			"SELECT table_name FROM information_schema.tables "
			"WHERE table_schema = %s AND table_name = ANY(%s)",
			(schema_name, list(table_names)),
		).fetchall()

	return {str(row[0]) for row in ragdb.run_rag_transaction(_load)}


def _assert_no_public_qa_tables() -> None:
	qa_names = set(_rag_table_names()) | set(_observability_table_names()) | {
		QA_CASES_TABLE,
		QA_EXECUTIONS_TABLE,
	}
	# public.rag_logs is a real product table and intentionally shares its name;
	# all other QA-prefixed names must be absent from public.
	qa_names.discard(DEFAULT_RAG_TABLES.rag_logs)
	present = _tables_in_schema("public", tuple(sorted(qa_names)))
	if present:
		raise QaDatabaseError(
			"QA-prefixed tables exist in public; refusing to continue: "
			f"{sorted(present)}"
		)


def _rag_table_names() -> tuple[str, ...]:
	return tuple(getattr(QA_RAG_TABLES, field.name) for field in fields(RagTableNames))


def _observability_table_names() -> tuple[str, ...]:
	return tuple(
		getattr(QA_OBSERVABILITY_TABLES, field.name)
		for field in fields(ObservabilityTableNames)
	)


def close_pool() -> None:
	"""Close the process-global backend pool after a CLI/test invocation."""
	ragdb._close_rag_pool()


def _reset_base_url_for_tests() -> None:
	global _BASE_POSTGRES_URL
	with _URL_LOCK:
		_BASE_POSTGRES_URL = None
