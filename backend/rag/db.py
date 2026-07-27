"""Postgres schema and connection helpers for RAG.

The module exposes `connect_rag()` as a context manager that hands out
connections from a process-wide `psycopg_pool.ConnectionPool`. Reusing pooled
connections avoids paying TCP+TLS+auth handshakes on every query.
"""

from __future__ import annotations

import atexit
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import logging
import os
import re
import threading
import time
from typing import TypeVar

from pgvector import Vector
from psycopg import (
	Connection,
	Error as PsycopgError,
	IsolationLevel,
	OperationalError,
	sql,
)
from psycopg.errors import (
	DeadlockDetected,
	LockNotAvailable,
	QueryCanceled,
	SerializationFailure,
)
from psycopg_pool import ConnectionPool, PoolTimeout
from pgvector.psycopg import register_vector

from backend.rag.preparation import PreparedRagDocument, validate_prepared_rag_document
from backend.themes import MAX_THEMES_PER_TURN, THEME_DEFINITIONS, THEME_KEYS
from config import (
	POSTGRES_CONNECT_TIMEOUT_SECONDS_DEFAULT,
	POSTGRES_CONNECT_TIMEOUT_SECONDS_ENV,
	POSTGRES_IDLE_TRANSACTION_TIMEOUT_SECONDS_DEFAULT,
	POSTGRES_IDLE_TRANSACTION_TIMEOUT_SECONDS_ENV,
	POSTGRES_LOCK_TIMEOUT_SECONDS_DEFAULT,
	POSTGRES_LOCK_TIMEOUT_SECONDS_ENV,
	POSTGRES_POOL_MAX_SIZE_DEFAULT,
	POSTGRES_POOL_MAX_SIZE_ENV,
	POSTGRES_POOL_MIN_SIZE_DEFAULT,
	POSTGRES_POOL_MIN_SIZE_ENV,
	POSTGRES_POOL_TIMEOUT_SECONDS_DEFAULT,
	POSTGRES_POOL_TIMEOUT_SECONDS_ENV,
	POSTGRES_STATEMENT_TIMEOUT_SECONDS_DEFAULT,
	POSTGRES_STATEMENT_TIMEOUT_SECONDS_ENV,
)
from constants import N_EMBD


_IDENTIFIER_RE = re.compile(r"^[a-z_][a-z0-9_]*$")
_POSTGRES_IDENTIFIER_MAX_CHARS = 63
_POOL_LOCK = threading.Lock()
_POOL: ConnectionPool | None = None
_PGVECTOR_LOCK = threading.Lock()
_PGVECTOR_ADAPTER_REGISTRATION_ENABLED = False
_SERIALIZABLE_TRANSACTION_ATTEMPTS: int = 5
_SERIALIZABLE_RETRY_BASE_DELAY_SECONDS: float = 0.05
logger = logging.getLogger(__name__)
_T = TypeVar("_T")


class RagDbError(Exception):
	"""Base exception for RAG database failures."""


class InvalidTableNameError(RagDbError):
	"""Raised when a configured table name is not a safe SQL identifier."""


class PgvectorExtensionError(RagDbError):
	"""Raised when the Postgres pgvector extension cannot be enabled."""


@dataclass(frozen=True)
class RagTableNames:
	documents: str = "documents"
	document_chunks: str = "document_chunks"
	document_chunk_embeddings: str = "document_chunk_embeddings"
	pdf_visual_assets: str = "pdf_visual_assets"
	rag_logs: str = "rag_logs"

	def validate(self) -> None:
		for table_name in (
			self.documents,
			self.document_chunks,
			self.document_chunk_embeddings,
			self.pdf_visual_assets,
			self.rag_logs,
		):
			if not _IDENTIFIER_RE.fullmatch(table_name):
				raise InvalidTableNameError(f"Invalid RAG table name: {table_name}")


DEFAULT_RAG_TABLES = RagTableNames()


@dataclass(frozen=True)
class ObservabilityTableNames:
	users: str = "users"
	user_profiles: str = "user_profiles"
	user_emails: str = "user_emails"
	user_onboarding: str = "user_onboarding"
	fast_track_users: str = "fast_track_users"
	user_data_consents: str = "user_data_consents"
	user_phone_numbers: str = "user_phone_numbers"
	phone_number_link_attempts: str = "phone_number_link_attempts"
	user_global_memories: str = "user_global_memories"
	user_personal_memories: str = "user_personal_memories"
	simple_chats: str = "simple_chats"
	simple_chat_titles: str = "simple_chat_titles"
	simple_chat_summaries: str = "simple_chat_summaries"
	simple_chat_visible_messages: str = "simple_chat_visible_messages"
	chat_turn_observations: str = "chat_turn_observations"
	chat_tool_call_observations: str = "chat_tool_call_observations"
	chat_rag_retrieval_observations: str = "chat_rag_retrieval_observations"
	chat_rag_retrieval_chunks: str = "chat_rag_retrieval_chunks"
	chat_turn_citations: str = "chat_turn_citations"
	chat_response_claims: str = "chat_response_claims"
	chat_response_claim_citations: str = "chat_response_claim_citations"
	chat_turn_notes: str = "chat_turn_notes"
	chat_turn_evaluations: str = "chat_turn_evaluations"
	chat_turn_themes: str = "chat_turn_themes"
	chat_turn_escalations: str = "chat_turn_escalations"
	voice_call_sessions: str = "voice_call_sessions"
	voice_call_turns: str = "voice_call_turns"
	admin_dashboard_preferences: str = "admin_dashboard_preferences"

	def validate(self) -> None:
		for table_name in (
			self.users,
			self.user_profiles,
			self.user_emails,
			self.user_onboarding,
			self.fast_track_users,
			self.user_data_consents,
			self.user_phone_numbers,
			self.phone_number_link_attempts,
			self.user_global_memories,
			self.user_personal_memories,
			self.simple_chats,
			self.simple_chat_titles,
			self.simple_chat_summaries,
			self.simple_chat_visible_messages,
			self.chat_turn_observations,
			self.chat_tool_call_observations,
			self.chat_rag_retrieval_observations,
			self.chat_rag_retrieval_chunks,
			self.chat_turn_citations,
			self.chat_response_claims,
			self.chat_response_claim_citations,
			self.chat_turn_notes,
			self.chat_turn_evaluations,
			self.chat_turn_themes,
			self.chat_turn_escalations,
			self.voice_call_sessions,
			self.voice_call_turns,
			self.admin_dashboard_preferences,
		):
			if not _IDENTIFIER_RE.fullmatch(table_name):
				raise InvalidTableNameError(
					f"Invalid observability table name: {table_name}"
				)


DEFAULT_OBSERVABILITY_TABLES = ObservabilityTableNames()


@dataclass(frozen=True)
class _SoftDeletedDocument:
	doc_id: str
	name: str
	filename: str
	reason: str


def get_postgres_url() -> str:
	import _env  # noqa: F401

	return os.environ["POSTGRES_URL"]


def _read_positive_int_env(env_var: str, default: int) -> int:
	raw_value = os.environ.get(env_var)
	if raw_value is None or not raw_value.strip():
		return default
	try:
		value = int(raw_value)
	except ValueError as exc:
		raise RagDbError(f"{env_var} must be an integer") from exc
	if value < 1:
		raise RagDbError(f"{env_var} must be at least 1")
	return value


def configure_rag_connection(conn: Connection) -> None:
	conn.set_isolation_level(IsolationLevel.SERIALIZABLE)
	_configure_session_timeouts(conn)
	if _pgvector_adapter_registration_enabled():
		_register_pgvector_adapter(conn)
	conn.commit()
	logger.debug("Configured RAG Postgres connection")


def _configure_session_timeouts(conn: Connection) -> None:
	for setting_name, seconds in _session_timeout_settings():
		conn.execute(
			"SELECT set_config(%s, %s, false)",
			(setting_name, f"{seconds}s"),
		)


def _session_timeout_settings() -> tuple[tuple[str, int], ...]:
	return (
		(
			"statement_timeout",
			_read_positive_int_env(
				POSTGRES_STATEMENT_TIMEOUT_SECONDS_ENV,
				POSTGRES_STATEMENT_TIMEOUT_SECONDS_DEFAULT,
			),
		),
		(
			"lock_timeout",
			_read_positive_int_env(
				POSTGRES_LOCK_TIMEOUT_SECONDS_ENV,
				POSTGRES_LOCK_TIMEOUT_SECONDS_DEFAULT,
			),
		),
		(
			"idle_in_transaction_session_timeout",
			_read_positive_int_env(
				POSTGRES_IDLE_TRANSACTION_TIMEOUT_SECONDS_ENV,
				POSTGRES_IDLE_TRANSACTION_TIMEOUT_SECONDS_DEFAULT,
			),
		),
	)


def _pgvector_adapter_registration_enabled() -> bool:
	with _PGVECTOR_LOCK:
		return _PGVECTOR_ADAPTER_REGISTRATION_ENABLED


def _enable_pgvector_adapter_registration() -> None:
	global _PGVECTOR_ADAPTER_REGISTRATION_ENABLED
	with _PGVECTOR_LOCK:
		if _PGVECTOR_ADAPTER_REGISTRATION_ENABLED:
			return
		_PGVECTOR_ADAPTER_REGISTRATION_ENABLED = True
	_close_rag_pool()
	logger.info("Enabled pgvector adapter registration for future RAG connections")


def _ensure_pgvector_extension(conn: Connection) -> None:
	try:
		conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
	except (SerializationFailure, DeadlockDetected, OperationalError):
		raise
	except PsycopgError as exc:
		raise PgvectorExtensionError(_pgvector_extension_error_message()) from exc
	_register_pgvector_adapter(conn)


def _register_pgvector_adapter(conn: Connection) -> None:
	try:
		register_vector(conn)
	except Exception as exc:
		raise PgvectorExtensionError(_pgvector_extension_error_message()) from exc


def _pgvector_extension_error_message() -> str:
	return (
		"Postgres pgvector is not available in this database. Install the "
		"pgvector server extension package for this Postgres instance and ensure "
		"the CARIS database user can run CREATE EXTENSION, or have a privileged "
		"database user run CREATE EXTENSION IF NOT EXISTS vector before starting "
		"CARIS."
	)


def create_rag_connection_pool() -> ConnectionPool:
	min_size = _read_positive_int_env(
		POSTGRES_POOL_MIN_SIZE_ENV,
		POSTGRES_POOL_MIN_SIZE_DEFAULT,
	)
	max_size = _read_positive_int_env(
		POSTGRES_POOL_MAX_SIZE_ENV,
		POSTGRES_POOL_MAX_SIZE_DEFAULT,
	)
	connect_timeout_seconds = _read_positive_int_env(
		POSTGRES_CONNECT_TIMEOUT_SECONDS_ENV,
		POSTGRES_CONNECT_TIMEOUT_SECONDS_DEFAULT,
	)
	pool_timeout_seconds = _read_positive_int_env(
		POSTGRES_POOL_TIMEOUT_SECONDS_ENV,
		POSTGRES_POOL_TIMEOUT_SECONDS_DEFAULT,
	)
	# Validate session settings synchronously. Otherwise an invalid value is
	# discovered only in the pool's background configure callback, which can
	# cause repeated failed connection creation until callers time out.
	_session_timeout_settings()
	if min_size > max_size:
		raise RagDbError(
			f"{POSTGRES_POOL_MIN_SIZE_ENV} must be less than or equal to "
			f"{POSTGRES_POOL_MAX_SIZE_ENV}"
		)
	logger.info(
		"Creating RAG Postgres connection pool: min_size=%s max_size=%s",
		min_size,
		max_size,
	)
	return ConnectionPool(
		get_postgres_url(),
		kwargs={
			"autocommit": False,
			"connect_timeout": connect_timeout_seconds,
		},
		min_size=min_size,
		max_size=max_size,
		timeout=pool_timeout_seconds,
		configure=configure_rag_connection,
		check=ConnectionPool.check_connection,
		open=True,
	)


def get_rag_pool() -> ConnectionPool:
	global _POOL
	if _POOL is None:
		with _POOL_LOCK:
			if _POOL is None:
				_POOL = create_rag_connection_pool()
				atexit.register(_close_rag_pool)
	return _POOL


def _close_rag_pool() -> None:
	global _POOL
	with _POOL_LOCK:
		pool = _POOL
		_POOL = None
	if pool is not None:
		try:
			pool.close()
		except Exception:
			logger.exception("Failed to close RAG Postgres pool")


@contextmanager
def connect_rag() -> Iterator[Connection]:
	"""Yield a pooled RAG Postgres connection.
	"""
	pool = get_rag_pool()
	with pool.connection() as conn:
		yield conn


def run_rag_transaction(
	work: Callable[[Connection], _T],
	*,
	attempts: int = _SERIALIZABLE_TRANSACTION_ATTEMPTS,
) -> _T:
	"""Run `work` inside a SERIALIZABLE transaction, retrying transient failures."""
	if attempts < 1:
		raise ValueError("attempts must be at least 1")
	for attempt in range(1, attempts + 1):
		work_completed = False
		try:
			with connect_rag() as conn:
				with conn.transaction():
					result = work(conn)
					work_completed = True
				return result
		except (SerializationFailure, DeadlockDetected) as exc:
			_retry_or_raise_transaction_error(
				exc,
				attempt,
				attempts,
				"transient concurrency failure",
			)
		except (QueryCanceled, LockNotAvailable, PoolTimeout):
			# Statement, lock, and pool-acquisition timeouts are OperationalError
			# subclasses, but they are explicit operation bounds rather than broken
			# connections. Retrying here would multiply the configured limit and run
			# an irrelevant pool health check. An entered transaction is rolled back
			# by its context manager before propagation.
			raise
		except OperationalError as exc:
			_refresh_rag_pool_after_connection_failure()
			if work_completed:
				logger.exception(
					"RAG transaction connection failure after work completed; "
					"commit status is unknown, so the transaction will not be retried: "
					"error=%s message=%s",
					type(exc).__name__,
					str(exc),
				)
				raise
			_retry_or_raise_transaction_error(
				exc,
				attempt,
				attempts,
				"database operational failure",
			)
	raise AssertionError("unreachable RAG transaction retry state")


def _retry_or_raise_transaction_error(
	exc: Exception,
	attempt: int,
	attempts: int,
	failure_kind: str,
) -> None:
	if attempt >= attempts:
		logger.exception(
			"RAG transaction failed after retries: "
			"kind=%s attempt=%s attempts=%s error=%s message=%s",
			failure_kind,
			attempt,
			attempts,
			type(exc).__name__,
			str(exc),
		)
		raise
	delay_seconds = _serializable_retry_delay_seconds(attempt)
	logger.warning(
		"Retrying RAG transaction after %s: "
		"attempt=%s attempts=%s delay_seconds=%.3f error=%s message=%s",
		failure_kind,
		attempt,
		attempts,
		delay_seconds,
		type(exc).__name__,
		str(exc),
	)
	time.sleep(delay_seconds)


def _refresh_rag_pool_after_connection_failure() -> None:
	with _POOL_LOCK:
		pool = _POOL
	if pool is None:
		return
	try:
		pool.check()
	except Exception:
		logger.warning(
			"Failed to check RAG connection pool after connection failure",
			exc_info=True,
		)


def _serializable_retry_delay_seconds(attempt: int) -> float:
	return _SERIALIZABLE_RETRY_BASE_DELAY_SECONDS * (2 ** max(attempt - 1, 0))


def _postgres_identifier(value: str) -> str:
	if len(value) <= _POSTGRES_IDENTIFIER_MAX_CHARS:
		return value
	digest = hashlib.sha3_256(value.encode("utf-8")).hexdigest()[:12]
	prefix_chars = _POSTGRES_IDENTIFIER_MAX_CHARS - len(digest) - 1
	return f"{value[:prefix_chars]}_{digest}"


def initialize_rag_schema(tables: RagTableNames = DEFAULT_RAG_TABLES) -> None:
	tables.validate()
	logger.info(
		"Initializing RAG schema: documents=%s chunks=%s embeddings=%s visual_assets=%s logs=%s",
		tables.documents,
		tables.document_chunks,
		tables.document_chunk_embeddings,
		tables.pdf_visual_assets,
		tables.rag_logs,
	)
	def _initialize(conn: Connection) -> None:
		_ensure_pgvector_extension(conn)
		conn.execute(_create_documents_table_sql(tables))
		for migration_sql in _migrate_documents_table_sql(tables):
			conn.execute(migration_sql)
		conn.execute(_create_document_chunks_table_sql(tables))
		for migration_sql in _migrate_document_chunks_table_sql(tables):
			conn.execute(migration_sql)
		conn.execute(_create_document_chunk_embeddings_table_sql(tables))
		conn.execute(_create_pdf_visual_assets_table_sql(tables))
		conn.execute(_create_rag_logs_table_sql(tables))
		for index_sql in _create_rag_index_sql(tables):
			conn.execute(index_sql)
		_validate_required_table_columns(conn, _rag_required_columns(tables))

	run_rag_transaction(_initialize)
	_enable_pgvector_adapter_registration()
	logger.info("Initialized RAG schema")


def initialize_observability_schema(
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
	rag_tables: RagTableNames = DEFAULT_RAG_TABLES,
) -> None:
	tables.validate()
	rag_tables.validate()
	initialize_rag_schema(rag_tables)
	logger.info(
		"Initializing observability schema: users=%s turns=%s tool_calls=%s",
		tables.users,
		tables.chat_turn_observations,
		tables.chat_tool_call_observations,
	)
	def _initialize(conn: Connection) -> None:
		conn.execute(_create_users_table_sql(tables))
		for migration_sql in _migrate_users_table_sql(tables):
			conn.execute(migration_sql)
		conn.execute(_create_user_data_consents_table_sql(tables))
		conn.execute(_create_user_phone_numbers_table_sql(tables))
		conn.execute(_create_phone_number_link_attempts_table_sql(tables))
		conn.execute(_create_user_global_memories_table_sql(tables))
		conn.execute(_create_user_personal_memories_table_sql(tables))
		for migration_sql in _migrate_user_memory_tables_sql(tables):
			conn.execute(migration_sql)
		conn.execute(_create_user_profiles_table_sql(tables))
		conn.execute(_create_user_emails_table_sql(tables))
		conn.execute(_create_user_onboarding_table_sql(tables))
		for migration_sql in _migrate_user_onboarding_table_sql(tables):
			conn.execute(migration_sql)
		conn.execute(_create_fast_track_users_table_sql(tables))
		conn.execute(_create_simple_chats_table_sql(tables))
		for migration_sql in _migrate_simple_chats_table_sql(tables):
			conn.execute(migration_sql)
		conn.execute(_create_simple_chat_titles_table_sql(tables))
		for migration_sql in _migrate_simple_chat_titles_table_sql(tables):
			conn.execute(migration_sql)
		conn.execute(_create_simple_chat_summaries_table_sql(tables))
		conn.execute(_create_simple_chat_visible_messages_table_sql(tables))
		for migration_sql in _migrate_simple_chat_visible_messages_table_sql(tables):
			conn.execute(migration_sql)
		conn.execute(_create_chat_turn_observations_table_sql(tables))
		conn.execute(_create_chat_tool_call_observations_table_sql(tables))
		for migration_sql in _migrate_chat_tool_call_observations_sql(tables):
			conn.execute(migration_sql)
		conn.execute(_create_chat_rag_retrieval_observations_table_sql(tables))
		for migration_sql in _migrate_chat_rag_retrieval_observations_sql(tables):
			conn.execute(migration_sql)
		conn.execute(
			_create_chat_rag_retrieval_chunks_table_sql(tables, rag_tables)
		)
		conn.execute(_create_chat_turn_citations_table_sql(tables, rag_tables))
		conn.execute(_create_chat_response_claims_table_sql(tables))
		conn.execute(_create_chat_response_claim_citations_table_sql(tables))
		conn.execute(_create_chat_turn_notes_table_sql(tables))
		conn.execute(_create_chat_turn_evaluations_table_sql(tables))
		conn.execute(_create_chat_turn_themes_table_sql(tables))
		conn.execute(_create_chat_turn_escalations_table_sql(tables))
		for migration_sql in _migrate_chat_turn_escalations_sql(tables):
			conn.execute(migration_sql)
		conn.execute(_create_voice_call_sessions_table_sql(tables))
		for migration_sql in _migrate_voice_call_sessions_sql(tables):
			conn.execute(migration_sql)
		conn.execute(_create_voice_call_turns_table_sql(tables))
		for migration_sql in _migrate_voice_call_turns_sql(tables):
			conn.execute(migration_sql)
		conn.execute(_create_admin_dashboard_preferences_table_sql(tables))
		for migration_sql in _migrate_admin_dashboard_preferences_sql(tables):
			conn.execute(migration_sql)
		for index_sql in _create_observability_index_sql(tables):
			conn.execute(index_sql)
		_validate_required_table_columns(conn, _observability_required_columns(tables))

	run_rag_transaction(_initialize)
	logger.info("Initialized observability schema")


def replace_rag_documents(
	prepared_documents: Sequence[PreparedRagDocument],
	configured_pairs: Sequence[tuple[str, str]],
	tables: RagTableNames = DEFAULT_RAG_TABLES,
) -> None:
	tables.validate()
	configured_pair_set = _validate_configured_pairs(configured_pairs)
	for prepared_document in prepared_documents:
		validate_prepared_rag_document(prepared_document)

	logger.info(
		"Replacing RAG documents: prepared=%s configured=%s",
		len(prepared_documents),
		len(configured_pair_set),
	)
	def _replace(conn: Connection) -> list[_SoftDeletedDocument]:
		soft_deleted_documents: list[_SoftDeletedDocument] = []
		for prepared_document in prepared_documents:
			soft_deleted_documents.extend(
				_soft_delete_matching_documents(
					conn,
					tables,
					name=prepared_document.document.name,
					filename=prepared_document.document.filename,
					reason="replaced_by_manifest_document",
				)
			)

		for prepared_document in prepared_documents:
			insert_prepared_rag_document(conn, prepared_document, tables)

		soft_deleted_documents.extend(
			_prune_unconfigured_documents(conn, configured_pair_set, tables)
		)
		return soft_deleted_documents

	soft_deleted_documents = run_rag_transaction(_replace)
	_log_soft_deleted_documents(soft_deleted_documents, tables)
	logger.info("Finished replacing RAG documents")


def insert_prepared_rag_document(
	conn: Connection,
	prepared_document: PreparedRagDocument,
	tables: RagTableNames = DEFAULT_RAG_TABLES,
) -> None:
	tables.validate()
	validate_prepared_rag_document(prepared_document)
	document = prepared_document.document
	logger.info(
		"Inserting prepared RAG document: name=%s filename=%s chunks=%s embeddings=%s",
		document.name,
		document.filename,
		len(document.chunks),
		len(prepared_document.all_embeddings),
	)

	conn.execute(
		sql.SQL(
			"""
			INSERT INTO {} (
				doc_id,
				emb_mod_slug,
				extractor_slug,
				name,
				filename,
				content_hash,
				extracted_text_hash
			)
			VALUES (%s, %s, %s, %s, %s, %s, %s)
			"""
		).format(sql.Identifier(tables.documents)),
		(
			document.doc_id,
			document.emb_mod_slug,
			document.extractor_slug,
			document.name,
			document.filename,
			document.content_hash,
			document.extracted_text_hash,
		),
	)

	for chunk in document.chunks:
		conn.execute(
			sql.SQL(
				"""
				INSERT INTO {} (
					dc_id,
					source_doc_id,
					chunk_idx,
					content,
					content_hash,
					page_start,
					page_end,
					above_dc_id,
					below_dc_id,
					augmented_generation_completed
				)
				VALUES (%s, %s, %s, %s, %s, %s, %s, NULL, NULL, true)
				"""
			).format(sql.Identifier(tables.document_chunks)),
			(
				chunk.dc_id,
				document.doc_id,
				chunk.chunk_idx,
				chunk.content,
				chunk.content_hash,
				chunk.page_start,
				chunk.page_end,
			),
		)

	for chunk in document.chunks:
		conn.execute(
			sql.SQL(
				"""
				UPDATE {}
				SET above_dc_id = %s, below_dc_id = %s
				WHERE dc_id = %s
				"""
			).format(sql.Identifier(tables.document_chunks)),
			(chunk.above_dc_id, chunk.below_dc_id, chunk.dc_id),
		)

	for embedding in prepared_document.all_embeddings:
		conn.execute(
			sql.SQL(
				"""
				INSERT INTO {} (
					dce_id,
					source_dc_id,
					embedded_text,
					embedding,
					typ
				)
				VALUES (%s, %s, %s, %s, %s)
				"""
			).format(sql.Identifier(tables.document_chunk_embeddings)),
			(
				embedding.dce_id,
				embedding.source_dc_id,
				embedding.embedded_text,
				Vector(embedding.embedding),
				embedding.typ,
			),
		)


def drop_rag_schema(tables: RagTableNames = DEFAULT_RAG_TABLES) -> None:
	tables.validate()
	logger.debug(
		"Dropping RAG schema if it exists: documents=%s chunks=%s embeddings=%s visual_assets=%s logs=%s",
		tables.documents,
		tables.document_chunks,
		tables.document_chunk_embeddings,
		tables.pdf_visual_assets,
		tables.rag_logs,
	)
	def _drop(conn: Connection) -> None:
		conn.execute(
			sql.SQL("DROP TABLE IF EXISTS {}").format(
				sql.Identifier(tables.rag_logs)
			)
		)
		conn.execute(
			sql.SQL("DROP TABLE IF EXISTS {}").format(
				sql.Identifier(tables.document_chunk_embeddings)
			)
		)
		conn.execute(
			sql.SQL("DROP TABLE IF EXISTS {}").format(
				sql.Identifier(tables.pdf_visual_assets)
			)
		)
		conn.execute(
			sql.SQL("DROP TABLE IF EXISTS {}").format(
				sql.Identifier(tables.document_chunks)
			)
		)
		conn.execute(
			sql.SQL("DROP TABLE IF EXISTS {}").format(
				sql.Identifier(tables.documents)
			)
		)

	run_rag_transaction(_drop)


def drop_observability_schema(
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> None:
	tables.validate()
	logger.debug(
		"Dropping observability schema if it exists: users=%s turns=%s tool_calls=%s",
		tables.users,
		tables.chat_turn_observations,
		tables.chat_tool_call_observations,
	)
	def _drop(conn: Connection) -> None:
		for table_name in (
			tables.admin_dashboard_preferences,
			tables.voice_call_turns,
			tables.voice_call_sessions,
			tables.chat_response_claim_citations,
			tables.chat_turn_escalations,
			tables.chat_turn_themes,
			tables.chat_turn_evaluations,
			tables.chat_turn_notes,
			tables.chat_response_claims,
			tables.chat_turn_citations,
			tables.chat_rag_retrieval_chunks,
			tables.chat_rag_retrieval_observations,
			tables.chat_tool_call_observations,
			tables.chat_turn_observations,
			tables.simple_chat_summaries,
			tables.simple_chat_titles,
			tables.simple_chat_visible_messages,
			tables.simple_chats,
			tables.user_personal_memories,
			tables.user_global_memories,
			tables.user_data_consents,
			tables.phone_number_link_attempts,
			tables.user_phone_numbers,
			tables.fast_track_users,
			tables.user_onboarding,
			tables.user_emails,
			tables.user_profiles,
			tables.users,
		):
			conn.execute(
				sql.SQL("DROP TABLE IF EXISTS {}").format(
					sql.Identifier(table_name)
				)
			)

	run_rag_transaction(_drop)


def rag_schema_exists(tables: RagTableNames = DEFAULT_RAG_TABLES) -> bool:
	tables.validate()
	def _exists(conn: Connection) -> bool:
		rows = conn.execute(
			"""
			SELECT
				to_regclass(%s),
				to_regclass(%s),
				to_regclass(%s),
				to_regclass(%s),
				to_regclass(%s)
			""",
			(
				tables.documents,
				tables.document_chunks,
				tables.document_chunk_embeddings,
				tables.pdf_visual_assets,
				tables.rag_logs,
			),
		).fetchone()
		if rows is None:
			return False
		return all(row is not None for row in rows)

	return run_rag_transaction(_exists)


def observability_schema_exists(
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> bool:
	tables.validate()
	table_names = (
		tables.users,
		tables.user_profiles,
		tables.user_emails,
		tables.user_onboarding,
		tables.fast_track_users,
		tables.user_data_consents,
		tables.user_phone_numbers,
		tables.phone_number_link_attempts,
		tables.user_global_memories,
		tables.user_personal_memories,
		tables.simple_chats,
		tables.simple_chat_titles,
		tables.simple_chat_summaries,
		tables.simple_chat_visible_messages,
		tables.chat_turn_observations,
		tables.chat_tool_call_observations,
		tables.chat_rag_retrieval_observations,
		tables.chat_rag_retrieval_chunks,
		tables.chat_turn_citations,
		tables.chat_response_claims,
		tables.chat_response_claim_citations,
		tables.chat_turn_notes,
		tables.chat_turn_evaluations,
		tables.chat_turn_themes,
		tables.chat_turn_escalations,
		tables.voice_call_sessions,
		tables.voice_call_turns,
		tables.admin_dashboard_preferences,
	)
	def _exists(conn: Connection) -> bool:
		rows = conn.execute(
			"SELECT to_regclass(name) FROM unnest(%s::text[]) AS names(name)",
			(list(table_names),),
		).fetchall()
		return len(rows) == len(table_names) and all(
			row[0] is not None for row in rows
		)

	return run_rag_transaction(_exists)


def vector_extension_exists() -> bool:
	def _exists(conn: Connection) -> bool:
		row = conn.execute(
			"SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')"
		).fetchone()
		return bool(row[0]) if row is not None else False

	return run_rag_transaction(_exists)


def _validate_required_table_columns(
	conn: Connection,
	required_columns_by_table: Mapping[str, tuple[str, ...]],
) -> None:
	for table_name, required_columns in required_columns_by_table.items():
		rows = conn.execute(
			"""
			SELECT column_name
			FROM information_schema.columns
			WHERE table_schema = current_schema()
			AND table_name = %s
			""",
			(table_name,),
		).fetchall()
		actual_columns = {row[0] for row in rows}
		missing_columns = sorted(set(required_columns) - actual_columns)
		if missing_columns:
			missing = ", ".join(missing_columns)
			raise RagDbError(f"{table_name} is missing required columns: {missing}")


def _rag_required_columns(tables: RagTableNames) -> dict[str, tuple[str, ...]]:
	return {
		tables.documents: (
			"doc_id",
			"emb_mod_slug",
			"extractor_slug",
			"name",
			"filename",
			"content_hash",
			"extracted_text_hash",
			"deleted_at",
			"deletion_reason",
		),
		tables.document_chunks: (
			"dc_id",
			"source_doc_id",
			"chunk_idx",
			"content",
			"content_hash",
			"page_start",
			"page_end",
			"above_dc_id",
			"below_dc_id",
			"augmented_generation_completed",
		),
		tables.document_chunk_embeddings: (
			"dce_id",
			"source_dc_id",
			"embedded_text",
			"embedding",
			"typ",
		),
		tables.pdf_visual_assets: (
			"asset_id",
			"source_doc_id",
			"source_dc_id",
			"asset_kind",
			"image_index",
			"page_number",
			"page_start",
			"page_end",
			"document_name",
			"filename",
			"name",
			"mime_type",
			"width",
			"height",
			"data",
			"data_hash",
			"data_url",
			"data_url_hash",
			"generator_slug",
			"details",
			"created_at",
			"updated_at",
			"caris_version",
		),
		tables.rag_logs: (
			"rl_id",
			"created_at",
			"level",
			"event",
			"source",
			"run_id",
			"details",
		),
	}


def _observability_required_columns(
	tables: ObservabilityTableNames,
) -> dict[str, tuple[str, ...]]:
	return {
		tables.users: (
			"user_id",
			"username",
			"password_hash",
			"role",
			"session_generation",
		),
		tables.user_profiles: (
			"user_id",
			"first_name",
			"last_name",
			"created_at",
			"updated_at",
		),
		tables.user_emails: (
			"user_id",
			"email",
			"created_at",
			"updated_at",
			"caris_version",
		),
		tables.user_onboarding: (
			"user_id",
			"progress",
			"optional_dismissed",
			"submitted_at",
			"created_at",
			"updated_at",
			"caris_version",
		),
		tables.fast_track_users: ("user_id", "created_at", "password_set_at"),
		tables.user_data_consents: (
			"user_id",
			"agreed_at",
			"agreement_version",
			"agreement_text",
			"caris_version",
		),
		tables.user_phone_numbers: (
			"phone_id",
			"user_id",
			"phone_number_digest",
			"phone_number_mask",
			"verified_at",
			"created_at",
			"updated_at",
			"caris_version",
		),
		tables.phone_number_link_attempts: (
			"attempt_id",
			"user_id",
			"phone_number_digest",
			"phone_number_mask",
			"code_hash",
			"expires_at",
			"verified_at",
			"created_at",
			"caris_version",
		),
		tables.user_global_memories: (
			"user_id",
			"memory_id",
			"content",
			"deletable",
			"created_at",
			"updated_at",
			"caris_version",
		),
		tables.user_personal_memories: (
			"user_id",
			"memory_id",
			"content",
			"deletable",
			"created_at",
			"updated_at",
			"caris_version",
		),
		tables.simple_chats: (
			"chat_id",
			"user_id",
			"created_at",
			"updated_at",
			"pinned_at",
			"archived_at",
			"model_messages",
			"reference_aliases",
			"caris_version",
		),
		tables.simple_chat_titles: (
			"chat_id",
			"title",
			"source",
			"auto_update_enabled",
			"created_at",
			"updated_at",
			"caris_version",
		),
		tables.simple_chat_summaries: (
			"chat_id",
			"summary",
			"created_at",
			"updated_at",
			"caris_version",
		),
		tables.simple_chat_visible_messages: (
			"chat_id",
			"message_idx",
			"role",
			"content",
			"metadata",
			"created_at",
			"caris_version",
		),
		tables.chat_turn_observations: (
			"turn_id",
			"user_id",
			"chat_id_hash",
			"turn_idx",
			"started_at",
			"responded_at",
			"status",
			"duration_ms",
			"tool_iterations",
			"user_message_hash",
			"user_message_chars",
			"user_message_logging_mode",
			"user_message_text",
			"response_hash",
			"response_chars",
			"response_word_count",
			"response_logging_mode",
			"response_text",
			"citation_count",
			"evidence_density_per_100_words",
			"caris_version",
			"details",
		),
		tables.chat_tool_call_observations: (
			"tool_call_id",
			"turn_id",
			"iteration",
			"sequence_idx",
			"batch_id",
			"tool_type",
			"started_at",
			"finished_at",
			"duration_ms",
			"status",
			"request_details",
			"result_details",
			"error_type",
			"error_message",
			"caris_version",
		),
		tables.chat_rag_retrieval_observations: (
			"retrieval_id",
			"tool_call_id",
			"retrieval_kind",
			"text_search_mode",
			"case_sensitive",
			"query_hash",
			"query_chars",
			"query_logging_mode",
			"query_text",
			"range_start",
			"range_end",
			"document_name",
			"document_filename",
			"returned_count",
			"range_exhausted",
			"candidate_embedding_count",
			"unique_chunk_count",
			"chunk_chars_avg",
			"score_top",
			"score_lowest",
			"score_avg",
			"score_median",
			"score_stddev",
			"top_source_documents",
			"embedding_duration_ms",
			"db_duration_ms",
			"caris_version",
			"details",
		),
		tables.chat_rag_retrieval_chunks: (
			"retrieval_chunk_id",
			"retrieval_id",
			"rank",
			"dc_id",
			"doc_id",
			"document_name",
			"filename",
			"page_start",
			"page_end",
			"chunk_idx",
			"chunk_chars",
			"chunk_content",
			"score",
			"matched_embedding_type",
			"matched_text",
			"caris_version",
		),
		tables.chat_turn_citations: (
			"turn_citation_id",
			"turn_id",
			"citation_idx",
			"dc_id",
			"doc_id",
			"retrieval_id",
			"score",
			"document_name",
			"filename",
			"page_start",
			"page_end",
			"caris_version",
		),
		tables.chat_response_claims: (
			"claim_id",
			"turn_id",
			"claim_idx",
			"claim_hash",
			"claim_logging_mode",
			"claim_text",
			"details",
			"caris_version",
		),
		tables.chat_response_claim_citations: (
			"claim_id",
			"turn_citation_id",
			"support_role",
		),
		tables.chat_turn_notes: (
			"note_id",
			"turn_id",
			"note_type",
			"note_idx",
			"content_hash",
			"content_logging_mode",
			"content_text",
			"caris_version",
		),
		tables.chat_turn_evaluations: (
			"turn_id",
			"source_agreement_score",
			"source_agreement_reason_hash",
			"source_agreement_reason_logging_mode",
			"source_agreement_reason_text",
			"confidence_score",
			"uncertainty_reasons",
			"details",
			"caris_version",
		),
		tables.chat_turn_themes: (
			"theme_id",
			"turn_id",
			"theme_idx",
			"theme_key",
			"subtheme_key",
			"confidence",
			"is_primary",
			"created_at",
			"caris_version",
		),
		tables.chat_turn_escalations: (
			"escalation_id",
			"turn_id",
			"escalation_type",
			"priority",
			"reason_hash",
			"reason_logging_mode",
			"reason_text",
			"review_status",
			"reviewed_at",
			"reviewer_user_id",
			"review_notes",
			"created_at",
			"caris_version",
		),
		tables.voice_call_sessions: (
			"voice_call_id",
			"user_id",
			"chat_id",
			"phone_id",
			"caller_phone_digest",
			"caller_phone_mask",
			"acs_event_id",
			"acs_incoming_call_context",
			"acs_incoming_call_context_hash",
			"acs_server_call_id",
			"acs_call_connection_id",
			"acs_correlation_id",
			"status",
			"link_status",
			"consent_status",
			"started_at",
			"answered_at",
			"ended_at",
			"details",
			"caris_version",
		),
		tables.voice_call_turns: (
			"voice_turn_id",
			"voice_call_id",
			"turn_id",
			"turn_idx",
			"transcript_hash",
			"transcript_logging_mode",
			"transcript_text",
			"spoken_response_hash",
			"spoken_response_logging_mode",
			"spoken_response_text",
			"spoken_response_interrupted",
			"spoken_response_delivered_chars",
			"spoken_response_delivered_text",
			"started_at",
			"completed_at",
			"details",
			"caris_version",
		),
		tables.admin_dashboard_preferences: (
			"user_id",
			"dashboard_view",
			"time_window_key",
			"escalation_priority_threshold",
			"escalation_type_filter",
			"details",
			"created_at",
			"updated_at",
			"caris_version",
		),
	}


def _validate_configured_pairs(
	configured_pairs: Sequence[tuple[str, str]],
) -> set[tuple[str, str]]:
	validated_pairs: set[tuple[str, str]] = set()
	for name, filename in configured_pairs:
		if not isinstance(name, str) or not name.strip():
			raise RagDbError("Configured document name must be a non-empty string")
		if not isinstance(filename, str) or not filename.strip():
			raise RagDbError("Configured document filename must be a non-empty string")
		validated_pairs.add((name, filename))
	return validated_pairs


def _prune_unconfigured_documents(
	conn: Connection,
	configured_pairs: set[tuple[str, str]],
	tables: RagTableNames,
) -> tuple[_SoftDeletedDocument, ...]:
	rows = conn.execute(
		sql.SQL(
			"""
			SELECT doc_id, name, filename
			FROM {}
			WHERE deleted_at IS NULL
			"""
		).format(sql.Identifier(tables.documents))
	).fetchall()
	soft_deleted_documents: list[_SoftDeletedDocument] = []
	for doc_id, name, filename in rows:
		if (name, filename) not in configured_pairs:
			logger.warning(
				"Soft-deleting unconfigured RAG document: name=%s filename=%s",
				name,
				filename,
			)
			soft_deleted_documents.extend(
				_soft_delete_document_by_id(
					conn,
					tables,
					doc_id=doc_id,
					reason="removed_from_manifest",
				)
			)
	return tuple(soft_deleted_documents)


def _soft_delete_matching_documents(
	conn: Connection,
	tables: RagTableNames,
	*,
	name: str,
	filename: str,
	reason: str,
) -> tuple[_SoftDeletedDocument, ...]:
	rows = conn.execute(
		sql.SQL(
			"""
			UPDATE {}
			SET deleted_at = now(),
				deletion_reason = %s
			WHERE deleted_at IS NULL
			AND (name = %s OR filename = %s)
			RETURNING doc_id, name, filename
			"""
		).format(sql.Identifier(tables.documents)),
		(reason, name, filename),
	).fetchall()
	return tuple(
		_SoftDeletedDocument(
			doc_id=row[0],
			name=row[1],
			filename=row[2],
			reason=reason,
		)
		for row in rows
	)


def _soft_delete_document_by_id(
	conn: Connection,
	tables: RagTableNames,
	*,
	doc_id: str,
	reason: str,
) -> tuple[_SoftDeletedDocument, ...]:
	rows = conn.execute(
		sql.SQL(
			"""
			UPDATE {}
			SET deleted_at = now(),
				deletion_reason = %s
			WHERE deleted_at IS NULL
			AND doc_id = %s
			RETURNING doc_id, name, filename
			"""
		).format(sql.Identifier(tables.documents)),
		(reason, doc_id),
	).fetchall()
	return tuple(
		_SoftDeletedDocument(
			doc_id=row[0],
			name=row[1],
			filename=row[2],
			reason=reason,
		)
		for row in rows
	)


def _log_soft_deleted_documents(
	soft_deleted_documents: Sequence[_SoftDeletedDocument],
	tables: RagTableNames,
) -> None:
	if not soft_deleted_documents:
		return
	logger.info("Soft-deleted RAG documents: count=%s", len(soft_deleted_documents))
	try:
		from backend.rag.logs import write_rag_log

		write_rag_log(
			"INFO",
			"documents.soft_deleted",
			{
				"count": len(soft_deleted_documents),
				"documents": [
					{
						"doc_id": document.doc_id,
						"name": document.name,
						"filename": document.filename,
						"reason": document.reason,
					}
					for document in soft_deleted_documents
				],
			},
			tables=tables,
			source=__name__,
		)
	except Exception:
		logger.exception("Failed to write RAG document soft-delete log")


def _create_users_table_sql(tables: ObservabilityTableNames) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			user_id char(64) PRIMARY KEY,
			username text NOT NULL CHECK (
				length(username) BETWEEN 3 AND 64
				AND username = lower(username)
				AND username ~ '^[a-z0-9_]+$'
				AND username !~ '^_|_$|__'
			),
			password_hash text NOT NULL CHECK (password_hash LIKE '$argon2%'),
			role text NOT NULL CHECK (role IN ('user', 'admin')),
			session_generation char(64) NOT NULL CHECK (
				session_generation ~ '^[0-9a-f]{{64}}$'
			)
		)
		"""
	).format(sql.Identifier(tables.users))


def _migrate_users_table_sql(
	tables: ObservabilityTableNames,
) -> tuple[sql.Composed, ...]:
	constraint_name = f"{tables.users}_username_policy_check"
	session_generation_constraint = _postgres_identifier(
		f"{tables.users}_session_generation_check"
	)
	return (
		sql.SQL(
			"""
			ALTER TABLE {}
			ADD COLUMN IF NOT EXISTS session_generation char(64)
			"""
		).format(sql.Identifier(tables.users)),
		sql.SQL(
			"""
			UPDATE {}
			SET session_generation =
				lower(
					md5(random()::text || clock_timestamp()::text || user_id)
					|| md5(random()::text || clock_timestamp()::text || user_id)
				)
			WHERE session_generation IS NULL
			"""
		).format(sql.Identifier(tables.users)),
		sql.SQL(
			"""
			ALTER TABLE {}
			ALTER COLUMN session_generation SET NOT NULL
			"""
		).format(sql.Identifier(tables.users)),
		sql.SQL(
			"""
			DO $$
			BEGIN
				IF NOT EXISTS (
					SELECT 1
					FROM pg_constraint
					WHERE conrelid = {}::regclass
					AND conname = {}
				) THEN
					ALTER TABLE {} ADD CONSTRAINT {} CHECK (
						session_generation ~ '^[0-9a-f]{{64}}$'
					);
				END IF;
			END $$;
			"""
		).format(
			sql.Literal(tables.users),
			sql.Literal(session_generation_constraint),
			sql.Identifier(tables.users),
			sql.Identifier(session_generation_constraint),
		),
		sql.SQL(
			"""
			DO $$
			BEGIN
				IF NOT EXISTS (
					SELECT 1
					FROM pg_constraint
					WHERE conname = {}
				) THEN
					EXECUTE format(
						'ALTER TABLE %I ADD CONSTRAINT %I CHECK (
							length(username) BETWEEN 3 AND 64
							AND username = lower(username)
							AND username ~ ''^[a-z0-9_]+$''
							AND username !~ ''^_|_$|__''
						) NOT VALID',
						{},
						{}
					);
				END IF;
			END $$;
			"""
		).format(
			sql.Literal(constraint_name),
			sql.Literal(tables.users),
			sql.Literal(constraint_name),
		),
	)


def _create_user_data_consents_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			user_id char(64) PRIMARY KEY REFERENCES {}(user_id) ON DELETE CASCADE,
			agreed_at timestamptz NOT NULL DEFAULT now(),
			agreement_version text NOT NULL CHECK (
				length(btrim(agreement_version)) > 0
			),
			agreement_text text NOT NULL CHECK (length(btrim(agreement_text)) > 0),
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0)
		)
		"""
	).format(
		sql.Identifier(tables.user_data_consents),
		sql.Identifier(tables.users),
	)


def _create_user_phone_numbers_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			phone_id char(64) PRIMARY KEY,
			user_id char(64) NOT NULL REFERENCES {}(user_id) ON DELETE CASCADE,
			phone_number_digest char(64) NOT NULL UNIQUE,
			phone_number_mask text NOT NULL CHECK (
				length(btrim(phone_number_mask)) > 0
			),
			verified_at timestamptz NOT NULL,
			created_at timestamptz NOT NULL DEFAULT now(),
			updated_at timestamptz NOT NULL DEFAULT now(),
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
			CHECK (updated_at >= created_at)
		)
		"""
	).format(sql.Identifier(tables.user_phone_numbers), sql.Identifier(tables.users))


def _create_phone_number_link_attempts_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			attempt_id char(64) PRIMARY KEY,
			user_id char(64) NOT NULL REFERENCES {}(user_id) ON DELETE CASCADE,
			phone_number_digest char(64) NOT NULL,
			phone_number_mask text NOT NULL CHECK (
				length(btrim(phone_number_mask)) > 0
			),
			code_hash char(64) NOT NULL,
			expires_at timestamptz NOT NULL,
			verified_at timestamptz,
			created_at timestamptz NOT NULL DEFAULT now(),
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
			CHECK (expires_at > created_at),
			CHECK (verified_at IS NULL OR verified_at >= created_at)
		)
		"""
	).format(
		sql.Identifier(tables.phone_number_link_attempts),
		sql.Identifier(tables.users),
	)


def _create_user_global_memories_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	return _create_user_memory_table_sql(tables.user_global_memories, tables)


def _create_user_personal_memories_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	return _create_user_memory_table_sql(tables.user_personal_memories, tables)


def _create_user_memory_table_sql(
	table_name: str,
	tables: ObservabilityTableNames,
) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			user_id char(64) NOT NULL REFERENCES {}(user_id) ON DELETE CASCADE,
			memory_id char(8) NOT NULL CHECK (memory_id ~ '^[0-9a-f]{{8}}$'),
			content text NOT NULL CHECK (length(btrim(content)) > 0),
			deletable boolean NOT NULL DEFAULT true,
			created_at timestamptz NOT NULL DEFAULT now(),
			updated_at timestamptz NOT NULL DEFAULT now(),
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
			PRIMARY KEY (user_id, memory_id),
			CHECK (updated_at >= created_at)
		)
		"""
	).format(
		sql.Identifier(table_name),
		sql.Identifier(tables.users),
	)


def _migrate_user_memory_tables_sql(
	tables: ObservabilityTableNames,
) -> tuple[sql.Composed, ...]:
	return (
		_migrate_user_memory_deletable_sql(tables.user_global_memories),
		_migrate_user_memory_deletable_sql(tables.user_personal_memories),
	)


def _migrate_user_memory_deletable_sql(table_name: str) -> sql.Composed:
	# Existing memory rows remain normally deletable. Onboarding-seeded rows are
	# explicitly inserted/updated with deletable=false so their IDs stay durable.
	return sql.SQL(
		"""
		ALTER TABLE {}
		ADD COLUMN IF NOT EXISTS deletable boolean NOT NULL DEFAULT true
		"""
	).format(sql.Identifier(table_name))


def _create_user_profiles_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			user_id char(64) PRIMARY KEY REFERENCES {}(user_id) ON DELETE CASCADE,
			first_name text NOT NULL CHECK (length(btrim(first_name)) > 0),
			last_name text NOT NULL CHECK (length(btrim(last_name)) > 0),
			created_at timestamptz NOT NULL DEFAULT now(),
			updated_at timestamptz NOT NULL DEFAULT now()
		)
		"""
	).format(
		sql.Identifier(tables.user_profiles),
		sql.Identifier(tables.users),
	)


def _create_user_emails_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	# Optional per-user contact email, kept separate from `users` (login/authz
	# only) and `user_profiles` (which requires first/last name and so cannot hold
	# email for fast-track accounts that have no name). One row per account that
	# has supplied an email; absence of a row is what the account-page nudge keys
	# on. The regex is a deliberately permissive shape check (single '@', a dotted
	# domain, no whitespace), with Python `_validate_email` as the primary guard;
	# a raw Python string keeps the POSIX `\.` literal-dot intact.
	return sql.SQL(
		r"""
		CREATE TABLE IF NOT EXISTS {} (
			user_id char(64) PRIMARY KEY REFERENCES {}(user_id) ON DELETE CASCADE,
			email text NOT NULL CHECK (
				length(btrim(email)) > 0
				AND length(email) <= 320
				AND email ~ '^[^[:space:]@]+@[^[:space:]@]+\.[^[:space:]@]+$'
			),
			created_at timestamptz NOT NULL DEFAULT now(),
			updated_at timestamptz NOT NULL DEFAULT now(),
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
			CHECK (updated_at >= created_at)
		)
		"""
	).format(
		sql.Identifier(tables.user_emails),
		sql.Identifier(tables.users),
	)


def _create_user_onboarding_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	# Onboarding flow metadata only: which initial-survey questions the user has
	# answered (and the memory_id of the GlobalMemory item seeded for each answer
	# plus the fixed hospital), the chosen patient/caregiver role, whether they
	# dismissed the optional follow-up, and when they first submitted the survey.
	# The actual answers live in per-user GlobalMemory, not here; this record
	# exists so the /home onboarding nudge can choose its state cheaply without
	# reading free-text memory. One row per account that has started onboarding;
	# absence of a row means nothing has been answered yet. See
	# backend/onboarding.py and design_docs/users.md.
	#
	# submitted_at records the first successful Save and is what gates the
	# patient-facing product surface. It is a real column rather than something
	# inferred from `progress` because dismissing the optional follow-up also
	# creates a row, so row existence alone would let an account past the gate
	# without ever opening the survey.
	submitted_at_check_name = _postgres_identifier(
		f"{tables.user_onboarding}_submitted_at_check"
	)
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			user_id char(64) PRIMARY KEY REFERENCES {}(user_id) ON DELETE CASCADE,
			progress jsonb NOT NULL DEFAULT '{{}}'::jsonb,
			optional_dismissed boolean NOT NULL DEFAULT false,
			submitted_at timestamptz,
			created_at timestamptz NOT NULL DEFAULT now(),
			updated_at timestamptz NOT NULL DEFAULT now(),
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
			CHECK (jsonb_typeof(progress) = 'object'),
			CHECK (updated_at >= created_at),
			CONSTRAINT {} CHECK (
				submitted_at IS NULL OR submitted_at >= created_at
			)
		)
		"""
	).format(
		sql.Identifier(tables.user_onboarding),
		sql.Identifier(tables.users),
		sql.Identifier(submitted_at_check_name),
	)


def _migrate_user_onboarding_table_sql(
	tables: ObservabilityTableNames,
) -> tuple[sql.Composed, ...]:
	submitted_at_check_name = _postgres_identifier(
		f"{tables.user_onboarding}_submitted_at_check"
	)
	return (
		sql.SQL(
			"""
			ALTER TABLE {}
			ADD COLUMN IF NOT EXISTS submitted_at timestamptz
			"""
		).format(sql.Identifier(tables.user_onboarding)),
		# Rows predating this column that already carry per-field progress were
		# written by save_onboarding_answers, the only writer that populates
		# `progress.fields`. Those accounts completed the survey before the gate
		# existed and must not be sent back through it. `updated_at` is the closest
		# recorded submission time and already satisfies the >= created_at bound. A
		# row created only by dismissing the optional follow-up has an empty
		# `fields` object and correctly stays null.
		sql.SQL(
			"""
			UPDATE {}
			SET submitted_at = updated_at
			WHERE submitted_at IS NULL
			AND jsonb_typeof(progress -> 'fields') = 'object'
			AND progress -> 'fields' <> '{{}}'::jsonb
			"""
		).format(sql.Identifier(tables.user_onboarding)),
		sql.SQL(
			"""
			DO $$
			BEGIN
				IF NOT EXISTS (
					SELECT 1
					FROM pg_constraint
					WHERE conrelid = {}::regclass
					AND conname = {}
				) THEN
					ALTER TABLE {} ADD CONSTRAINT {} CHECK (
						submitted_at IS NULL OR submitted_at >= created_at
					);
				END IF;
			END $$;
			"""
		).format(
			sql.Literal(tables.user_onboarding),
			sql.Literal(submitted_at_check_name),
			sql.Identifier(tables.user_onboarding),
			sql.Identifier(submitted_at_check_name),
		),
	)


def _create_fast_track_users_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			user_id char(64) PRIMARY KEY REFERENCES {}(user_id) ON DELETE CASCADE,
			created_at timestamptz NOT NULL DEFAULT now(),
			password_set_at timestamptz,
			CHECK (password_set_at IS NULL OR password_set_at >= created_at)
		)
		"""
	).format(
		sql.Identifier(tables.fast_track_users),
		sql.Identifier(tables.users),
	)


def _create_simple_chats_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	reference_aliases_constraint = _postgres_identifier(
		f"{tables.simple_chats}_reference_aliases_object_check"
	)
	pin_archive_constraint = _postgres_identifier(
		f"{tables.simple_chats}_archived_not_pinned_check"
	)
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			chat_id text PRIMARY KEY CHECK (
				length(chat_id) BETWEEN 1 AND 128
				AND chat_id ~ '^[A-Za-z0-9_-]+$'
			),
			user_id char(64) REFERENCES {}(user_id) ON DELETE CASCADE,
			created_at timestamptz NOT NULL DEFAULT now(),
			updated_at timestamptz NOT NULL DEFAULT now(),
			pinned_at timestamptz,
			archived_at timestamptz,
			model_messages jsonb NOT NULL DEFAULT '[]'::jsonb,
			reference_aliases jsonb NOT NULL DEFAULT
				'{{"chunks":{{}},"images":{{}},"next_chunk":1,"next_image":1}}'::jsonb,
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
			CHECK (jsonb_typeof(model_messages) = 'array'),
			CONSTRAINT {} CHECK (jsonb_typeof(reference_aliases) = 'object'),
			CONSTRAINT {} CHECK (archived_at IS NULL OR pinned_at IS NULL)
		)
		"""
	).format(
		sql.Identifier(tables.simple_chats),
		sql.Identifier(tables.users),
		sql.Identifier(reference_aliases_constraint),
		sql.Identifier(pin_archive_constraint),
	)


def _migrate_simple_chats_table_sql(
	tables: ObservabilityTableNames,
) -> tuple[sql.Composed, ...]:
	constraint_name = _postgres_identifier(
		f"{tables.simple_chats}_reference_aliases_object_check"
	)
	pin_archive_constraint = _postgres_identifier(
		f"{tables.simple_chats}_archived_not_pinned_check"
	)
	return (
		sql.SQL(
			"""
			ALTER TABLE {}
			ADD COLUMN IF NOT EXISTS pinned_at timestamptz
			"""
		).format(sql.Identifier(tables.simple_chats)),
		sql.SQL(
			"""
			ALTER TABLE {}
			ADD COLUMN IF NOT EXISTS archived_at timestamptz
			"""
		).format(sql.Identifier(tables.simple_chats)),
		sql.SQL(
			"""
			UPDATE {}
			SET pinned_at = NULL
			WHERE archived_at IS NOT NULL
			AND pinned_at IS NOT NULL
			"""
		).format(sql.Identifier(tables.simple_chats)),
		sql.SQL(
			"""
			ALTER TABLE {}
			ADD COLUMN IF NOT EXISTS reference_aliases jsonb NOT NULL DEFAULT
				'{{"chunks":{{}},"images":{{}},"next_chunk":1,"next_image":1}}'::jsonb
			"""
		).format(sql.Identifier(tables.simple_chats)),
		sql.SQL(
			"""
			ALTER TABLE {}
			ALTER COLUMN reference_aliases SET DEFAULT
				'{{"chunks":{{}},"images":{{}},"next_chunk":1,"next_image":1}}'::jsonb
			"""
		).format(sql.Identifier(tables.simple_chats)),
		sql.SQL(
			"""
			UPDATE {}
			SET reference_aliases =
				'{{"chunks":{{}},"images":{{}},"next_chunk":1,"next_image":1}}'::jsonb
			WHERE reference_aliases IS NULL
			"""
		).format(sql.Identifier(tables.simple_chats)),
		sql.SQL(
			"""
			ALTER TABLE {}
			ALTER COLUMN reference_aliases SET NOT NULL
			"""
		).format(sql.Identifier(tables.simple_chats)),
		sql.SQL(
			"""
			DO $$
			BEGIN
				IF NOT EXISTS (
					SELECT 1
					FROM pg_constraint
					WHERE conrelid = {}::regclass
					AND conname = {}
				) THEN
					ALTER TABLE {} ADD CONSTRAINT {} CHECK (
						jsonb_typeof(reference_aliases) = 'object'
					);
				END IF;
			END $$;
			"""
		).format(
			sql.Literal(tables.simple_chats),
			sql.Literal(constraint_name),
			sql.Identifier(tables.simple_chats),
			sql.Identifier(constraint_name),
		),
		sql.SQL(
			"""
			DO $$
			BEGIN
				IF NOT EXISTS (
					SELECT 1
					FROM pg_constraint
					WHERE conrelid = {}::regclass
					AND conname = {}
				) THEN
					ALTER TABLE {} ADD CONSTRAINT {} CHECK (
						archived_at IS NULL OR pinned_at IS NULL
					);
				END IF;
			END $$;
			"""
		).format(
			sql.Literal(tables.simple_chats),
			sql.Literal(pin_archive_constraint),
			sql.Identifier(tables.simple_chats),
			sql.Identifier(pin_archive_constraint),
		),
	)


def _create_simple_chat_titles_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	title_length_constraint = _postgres_identifier(
		f"{tables.simple_chat_titles}_title_length_check"
	)
	source_auto_constraint = _postgres_identifier(
		f"{tables.simple_chat_titles}_source_auto_update_check"
	)
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			chat_id text PRIMARY KEY REFERENCES {}(chat_id) ON DELETE CASCADE,
			title text NOT NULL,
			CONSTRAINT {} CHECK (
				length(btrim(title)) BETWEEN 1 AND 128
			),
			source text NOT NULL CHECK (source IN ('llm', 'manual')),
			auto_update_enabled boolean NOT NULL DEFAULT true,
			created_at timestamptz NOT NULL DEFAULT now(),
			updated_at timestamptz NOT NULL DEFAULT now(),
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
			CONSTRAINT {} CHECK (
				(source = 'llm' AND auto_update_enabled = true)
				OR (source = 'manual' AND auto_update_enabled = false)
			)
		)
		"""
	).format(
		sql.Identifier(tables.simple_chat_titles),
		sql.Identifier(tables.simple_chats),
		sql.Identifier(title_length_constraint),
		sql.Identifier(source_auto_constraint),
	)


def _migrate_simple_chat_titles_table_sql(
	tables: ObservabilityTableNames,
) -> tuple[sql.Composed, ...]:
	title_length_constraint = _postgres_identifier(
		f"{tables.simple_chat_titles}_title_length_check"
	)
	return (
		sql.SQL(
			"""
			DO $$
			DECLARE constraint_record record;
			BEGIN
				FOR constraint_record IN
					SELECT conname
					FROM pg_constraint
					WHERE conrelid = {}::regclass
					AND contype = 'c'
					AND pg_get_constraintdef(oid) LIKE '%btrim(title)%'
				LOOP
					EXECUTE format(
						'ALTER TABLE %I DROP CONSTRAINT %I',
						{},
						constraint_record.conname
					);
				END LOOP;
			END $$;
			"""
		).format(
			sql.Literal(tables.simple_chat_titles),
			sql.Literal(tables.simple_chat_titles),
		),
		sql.SQL(
			"""
			ALTER TABLE {}
			ADD CONSTRAINT {} CHECK (length(btrim(title)) BETWEEN 1 AND 128)
			"""
		).format(
			sql.Identifier(tables.simple_chat_titles),
			sql.Identifier(title_length_constraint),
		),
	)


def _create_simple_chat_summaries_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			chat_id text PRIMARY KEY REFERENCES {}(chat_id) ON DELETE CASCADE,
			summary text NOT NULL CHECK (length(btrim(summary)) > 0),
			created_at timestamptz NOT NULL DEFAULT now(),
			updated_at timestamptz NOT NULL DEFAULT now(),
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
			CHECK (updated_at >= created_at)
		)
		"""
	).format(
		sql.Identifier(tables.simple_chat_summaries),
		sql.Identifier(tables.simple_chats),
	)


def _create_simple_chat_visible_messages_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	metadata_constraint = _postgres_identifier(
		f"{tables.simple_chat_visible_messages}_metadata_object_check"
	)
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			chat_id text NOT NULL REFERENCES {}(chat_id) ON DELETE CASCADE,
			message_idx integer NOT NULL CHECK (message_idx >= 0),
			role text NOT NULL CHECK (role IN ('user', 'assistant')),
			content text NOT NULL,
			metadata jsonb NOT NULL DEFAULT '{{}}'::jsonb,
			created_at timestamptz NOT NULL DEFAULT now(),
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
			CONSTRAINT {} CHECK (jsonb_typeof(metadata) = 'object'),
			PRIMARY KEY (chat_id, message_idx)
		)
		"""
	).format(
		sql.Identifier(tables.simple_chat_visible_messages),
		sql.Identifier(tables.simple_chats),
		sql.Identifier(metadata_constraint),
	)


def _migrate_simple_chat_visible_messages_table_sql(
	tables: ObservabilityTableNames,
) -> tuple[sql.Composed, ...]:
	constraint_name = _postgres_identifier(
		f"{tables.simple_chat_visible_messages}_metadata_object_check"
	)
	return (
		sql.SQL(
			"""
			ALTER TABLE {}
			ADD COLUMN IF NOT EXISTS metadata jsonb NOT NULL DEFAULT '{{}}'::jsonb
			"""
		).format(sql.Identifier(tables.simple_chat_visible_messages)),
		sql.SQL(
			"""
			UPDATE {}
			SET metadata = '{{}}'::jsonb
			WHERE metadata IS NULL
			"""
		).format(sql.Identifier(tables.simple_chat_visible_messages)),
		sql.SQL(
			"""
			ALTER TABLE {}
			ALTER COLUMN metadata SET DEFAULT '{{}}'::jsonb
			"""
		).format(sql.Identifier(tables.simple_chat_visible_messages)),
		sql.SQL(
			"""
			ALTER TABLE {}
			ALTER COLUMN metadata SET NOT NULL
			"""
		).format(sql.Identifier(tables.simple_chat_visible_messages)),
		sql.SQL(
			"""
			DO $$
			BEGIN
				IF NOT EXISTS (
					SELECT 1
					FROM pg_constraint
					WHERE conrelid = {}::regclass
					AND conname = {}
				) THEN
					ALTER TABLE {} ADD CONSTRAINT {} CHECK (
						jsonb_typeof(metadata) = 'object'
					);
				END IF;
			END $$;
			"""
		).format(
			sql.Literal(tables.simple_chat_visible_messages),
			sql.Literal(constraint_name),
			sql.Identifier(tables.simple_chat_visible_messages),
			sql.Identifier(constraint_name),
		),
	)


def _create_chat_turn_observations_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			turn_id char(64) PRIMARY KEY,
			user_id char(64) REFERENCES {}(user_id) ON DELETE SET NULL,
			chat_id_hash char(64) NOT NULL,
			turn_idx integer NOT NULL CHECK (turn_idx >= 0),
			started_at timestamptz NOT NULL DEFAULT now(),
			responded_at timestamptz,
			status text NOT NULL CHECK (
				status IN ('started', 'finished', 'failed', 'iteration_cap')
			),
			duration_ms numeric CHECK (duration_ms >= 0),
			tool_iterations integer NOT NULL DEFAULT 0 CHECK (tool_iterations >= 0),
			user_message_hash char(64) NOT NULL,
			user_message_chars integer NOT NULL CHECK (user_message_chars >= 0),
			user_message_logging_mode text NOT NULL CHECK (
				user_message_logging_mode IN ('sha3_256', 'plaintext')
			),
			user_message_text text,
			response_hash char(64),
			response_chars integer CHECK (response_chars >= 0),
			response_word_count integer CHECK (response_word_count >= 0),
			response_logging_mode text CHECK (
				response_logging_mode IN ('sha3_256', 'plaintext')
			),
			response_text text,
			citation_count integer NOT NULL DEFAULT 0 CHECK (citation_count >= 0),
			evidence_density_per_100_words numeric CHECK (
				evidence_density_per_100_words >= 0
			),
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
			details jsonb NOT NULL DEFAULT '{{}}'::jsonb,
			CHECK (
				user_message_logging_mode = 'plaintext'
				OR user_message_text IS NULL
			),
			CHECK (
				response_logging_mode = 'plaintext'
				OR response_text IS NULL
			),
			UNIQUE (chat_id_hash, turn_idx)
		)
		"""
	).format(
		sql.Identifier(tables.chat_turn_observations),
		sql.Identifier(tables.users),
	)


def _create_chat_tool_call_observations_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	tool_type_constraint = _postgres_identifier(
		f"{tables.chat_tool_call_observations}_tool_type_check"
	)
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			tool_call_id char(64) PRIMARY KEY,
			turn_id char(64) NOT NULL REFERENCES {}(turn_id) ON DELETE CASCADE,
			iteration integer NOT NULL CHECK (iteration >= 1),
			sequence_idx integer NOT NULL CHECK (sequence_idx >= 0),
			batch_id char(64),
			tool_type text NOT NULL CONSTRAINT {} CHECK (
				tool_type IN (
					'rag_query',
					'rag_text_search',
					'rag_neighbor',
					'see_page_containing_chunk',
					'image_ids_from_page_by_chunk',
					'view_image_by_id',
					'recall_past_chat'
				)
			),
			started_at timestamptz NOT NULL DEFAULT now(),
			finished_at timestamptz,
			duration_ms numeric CHECK (duration_ms >= 0),
			status text NOT NULL CHECK (status IN ('started', 'finished', 'failed')),
			request_details jsonb NOT NULL DEFAULT '{{}}'::jsonb,
			result_details jsonb NOT NULL DEFAULT '{{}}'::jsonb,
			error_type text,
			error_message text,
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
			UNIQUE (turn_id, sequence_idx)
		)
		"""
	).format(
		sql.Identifier(tables.chat_tool_call_observations),
		sql.Identifier(tables.chat_turn_observations),
		sql.Identifier(tool_type_constraint),
	)


def _migrate_chat_tool_call_observations_sql(
	tables: ObservabilityTableNames,
) -> tuple[sql.Composed, ...]:
	tool_type_constraint = _postgres_identifier(
		f"{tables.chat_tool_call_observations}_tool_type_check"
	)
	return (
		sql.SQL(
			"""
			DO $$
			DECLARE constraint_record record;
			BEGIN
				FOR constraint_record IN
					SELECT conname
					FROM pg_constraint
					WHERE conrelid = {}::regclass
					AND contype = 'c'
					AND pg_get_constraintdef(oid) LIKE '%tool_type%'
					AND pg_get_constraintdef(oid) LIKE '%rag_query%'
				LOOP
					EXECUTE format(
						'ALTER TABLE %I DROP CONSTRAINT %I',
						{},
						constraint_record.conname
					);
				END LOOP;
				ALTER TABLE {} ADD CONSTRAINT {} CHECK (
					tool_type IN (
						'rag_query',
						'rag_text_search',
						'rag_neighbor',
						'see_page_containing_chunk',
						'image_ids_from_page_by_chunk',
						'view_image_by_id',
						'recall_past_chat'
					)
				);
			END $$;
			"""
		).format(
			sql.Literal(tables.chat_tool_call_observations),
			sql.Literal(tables.chat_tool_call_observations),
			sql.Identifier(tables.chat_tool_call_observations),
			sql.Identifier(tool_type_constraint),
		),
	)


def _create_chat_rag_retrieval_observations_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	retrieval_kind_constraint = _postgres_identifier(
		f"{tables.chat_rag_retrieval_observations}_kind_check"
	)
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			retrieval_id char(64) PRIMARY KEY,
			tool_call_id char(64) NOT NULL UNIQUE REFERENCES {}(tool_call_id)
				ON DELETE CASCADE,
			retrieval_kind text NOT NULL DEFAULT 'semantic',
			text_search_mode text,
			case_sensitive boolean,
			query_hash char(64) NOT NULL,
			query_chars integer NOT NULL CHECK (query_chars >= 0),
			query_logging_mode text NOT NULL CHECK (
				query_logging_mode IN ('sha3_256', 'plaintext')
			),
			query_text text,
			range_start integer NOT NULL CHECK (range_start >= 0),
			range_end integer NOT NULL CHECK (range_end > range_start),
			document_name text,
			document_filename text,
			returned_count integer NOT NULL CHECK (returned_count >= 0),
			range_exhausted boolean NOT NULL,
			candidate_embedding_count integer CHECK (candidate_embedding_count >= 0),
			unique_chunk_count integer CHECK (unique_chunk_count >= 0),
			chunk_chars_avg numeric CHECK (chunk_chars_avg >= 0),
			score_top double precision,
			score_lowest double precision,
			score_avg double precision,
			score_median double precision,
			score_stddev double precision,
			top_source_documents jsonb NOT NULL DEFAULT '[]'::jsonb,
			embedding_duration_ms numeric CHECK (embedding_duration_ms >= 0),
			db_duration_ms numeric CHECK (db_duration_ms >= 0),
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
			details jsonb NOT NULL DEFAULT '{{}}'::jsonb,
			CHECK (query_logging_mode = 'plaintext' OR query_text IS NULL),
			CONSTRAINT {} CHECK (
				(
					retrieval_kind = 'semantic'
					AND text_search_mode IS NULL
					AND case_sensitive IS NULL
				)
				OR (
					retrieval_kind = 'text'
					AND text_search_mode IN ('literal', 'regex')
					AND case_sensitive IS NOT NULL
				)
			)
		)
		"""
	).format(
		sql.Identifier(tables.chat_rag_retrieval_observations),
		sql.Identifier(tables.chat_tool_call_observations),
		sql.Identifier(retrieval_kind_constraint),
	)


def _migrate_chat_rag_retrieval_observations_sql(
	tables: ObservabilityTableNames,
) -> tuple[sql.Composed, ...]:
	retrieval_kind_constraint = _postgres_identifier(
		f"{tables.chat_rag_retrieval_observations}_kind_check"
	)
	return (
		sql.SQL("ALTER TABLE {} ADD COLUMN IF NOT EXISTS retrieval_kind text").format(
			sql.Identifier(tables.chat_rag_retrieval_observations)
		),
		sql.SQL(
			"ALTER TABLE {} ADD COLUMN IF NOT EXISTS text_search_mode text"
		).format(sql.Identifier(tables.chat_rag_retrieval_observations)),
		sql.SQL(
			"ALTER TABLE {} ADD COLUMN IF NOT EXISTS case_sensitive boolean"
		).format(sql.Identifier(tables.chat_rag_retrieval_observations)),
		sql.SQL(
			"""
			UPDATE {}
			SET retrieval_kind = 'semantic'
			WHERE retrieval_kind IS NULL
			"""
		).format(sql.Identifier(tables.chat_rag_retrieval_observations)),
		sql.SQL(
			"""
			ALTER TABLE {}
				ALTER COLUMN retrieval_kind SET DEFAULT 'semantic',
				ALTER COLUMN retrieval_kind SET NOT NULL
			"""
		).format(sql.Identifier(tables.chat_rag_retrieval_observations)),
		sql.SQL(
			"""
			ALTER TABLE {} DROP CONSTRAINT IF EXISTS {}
			"""
		).format(
			sql.Identifier(tables.chat_rag_retrieval_observations),
			sql.Identifier(retrieval_kind_constraint),
		),
		sql.SQL(
			"""
			ALTER TABLE {} ADD CONSTRAINT {} CHECK (
				(
					retrieval_kind = 'semantic'
					AND text_search_mode IS NULL
					AND case_sensitive IS NULL
				)
				OR (
					retrieval_kind = 'text'
					AND text_search_mode IN ('literal', 'regex')
					AND case_sensitive IS NOT NULL
				)
			)
			"""
		).format(
			sql.Identifier(tables.chat_rag_retrieval_observations),
			sql.Identifier(retrieval_kind_constraint),
		),
	)


def _create_chat_rag_retrieval_chunks_table_sql(
	tables: ObservabilityTableNames,
	rag_tables: RagTableNames,
) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			retrieval_chunk_id char(64) PRIMARY KEY,
			retrieval_id char(64) NOT NULL REFERENCES {}(retrieval_id)
				ON DELETE CASCADE,
			rank integer NOT NULL CHECK (rank >= 0),
			dc_id char(64) REFERENCES {}(dc_id) ON DELETE SET NULL,
			doc_id char(64) REFERENCES {}(doc_id) ON DELETE SET NULL,
			document_name text NOT NULL CHECK (length(btrim(document_name)) > 0),
			filename text NOT NULL CHECK (length(btrim(filename)) > 0),
			page_start integer NOT NULL CHECK (page_start >= 1),
			page_end integer NOT NULL CHECK (page_end >= page_start),
			chunk_idx integer NOT NULL CHECK (chunk_idx >= 0),
			chunk_chars integer NOT NULL CHECK (chunk_chars >= 0),
			chunk_content text NOT NULL,
			score double precision,
			matched_embedding_type text CHECK (
				matched_embedding_type IN ('direct', 'qa', 'completion')
			),
			matched_text text,
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
			UNIQUE (retrieval_id, rank)
		)
		"""
	).format(
		sql.Identifier(tables.chat_rag_retrieval_chunks),
		sql.Identifier(tables.chat_rag_retrieval_observations),
		sql.Identifier(rag_tables.document_chunks),
		sql.Identifier(rag_tables.documents),
	)


def _create_chat_turn_citations_table_sql(
	tables: ObservabilityTableNames,
	rag_tables: RagTableNames,
) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			turn_citation_id char(64) PRIMARY KEY,
			turn_id char(64) NOT NULL REFERENCES {}(turn_id) ON DELETE CASCADE,
			citation_idx integer NOT NULL CHECK (citation_idx >= 0),
			dc_id char(64) REFERENCES {}(dc_id) ON DELETE SET NULL,
			doc_id char(64) REFERENCES {}(doc_id) ON DELETE SET NULL,
			retrieval_id char(64) REFERENCES {}(retrieval_id) ON DELETE SET NULL,
			score double precision,
			document_name text NOT NULL CHECK (length(btrim(document_name)) > 0),
			filename text NOT NULL CHECK (length(btrim(filename)) > 0),
			page_start integer NOT NULL CHECK (page_start >= 1),
			page_end integer NOT NULL CHECK (page_end >= page_start),
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
			UNIQUE (turn_id, citation_idx)
		)
		"""
	).format(
		sql.Identifier(tables.chat_turn_citations),
		sql.Identifier(tables.chat_turn_observations),
		sql.Identifier(rag_tables.document_chunks),
		sql.Identifier(rag_tables.documents),
		sql.Identifier(tables.chat_rag_retrieval_observations),
	)


def _create_chat_response_claims_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			claim_id char(64) PRIMARY KEY,
			turn_id char(64) NOT NULL REFERENCES {}(turn_id) ON DELETE CASCADE,
			claim_idx integer NOT NULL CHECK (claim_idx >= 0),
			claim_hash char(64) NOT NULL,
			claim_logging_mode text NOT NULL CHECK (
				claim_logging_mode IN ('sha3_256', 'plaintext')
			),
			claim_text text,
			details jsonb NOT NULL DEFAULT '{{}}'::jsonb,
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
			CHECK (claim_logging_mode = 'plaintext' OR claim_text IS NULL),
			UNIQUE (turn_id, claim_idx)
		)
		"""
	).format(
		sql.Identifier(tables.chat_response_claims),
		sql.Identifier(tables.chat_turn_observations),
	)


def _create_chat_response_claim_citations_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			claim_id char(64) NOT NULL REFERENCES {}(claim_id) ON DELETE CASCADE,
			turn_citation_id char(64) NOT NULL REFERENCES {}(turn_citation_id)
				ON DELETE CASCADE,
			support_role text NOT NULL DEFAULT 'supporting' CHECK (
				support_role IN ('supporting', 'context', 'contradicting')
			),
			PRIMARY KEY (claim_id, turn_citation_id)
		)
		"""
	).format(
		sql.Identifier(tables.chat_response_claim_citations),
		sql.Identifier(tables.chat_response_claims),
		sql.Identifier(tables.chat_turn_citations),
	)


def _create_chat_turn_notes_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			note_id char(64) PRIMARY KEY,
			turn_id char(64) NOT NULL REFERENCES {}(turn_id) ON DELETE CASCADE,
			note_type text NOT NULL CHECK (
				note_type IN ('assumption', 'open_question')
			),
			note_idx integer NOT NULL CHECK (note_idx >= 0),
			content_hash char(64) NOT NULL,
			content_logging_mode text NOT NULL CHECK (
				content_logging_mode IN ('sha3_256', 'plaintext')
			),
			content_text text,
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
			CHECK (content_logging_mode = 'plaintext' OR content_text IS NULL),
			UNIQUE (turn_id, note_type, note_idx)
		)
		"""
	).format(
		sql.Identifier(tables.chat_turn_notes),
		sql.Identifier(tables.chat_turn_observations),
	)


def _create_chat_turn_evaluations_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			turn_id char(64) PRIMARY KEY REFERENCES {}(turn_id) ON DELETE CASCADE,
			source_agreement_score smallint CHECK (
				source_agreement_score BETWEEN 0 AND 100
			),
			source_agreement_reason_hash char(64),
			source_agreement_reason_logging_mode text CHECK (
				source_agreement_reason_logging_mode IN ('sha3_256', 'plaintext')
			),
			source_agreement_reason_text text,
			confidence_score smallint CHECK (confidence_score BETWEEN 0 AND 100),
			uncertainty_reasons jsonb NOT NULL DEFAULT '[]'::jsonb,
			details jsonb NOT NULL DEFAULT '{{}}'::jsonb,
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
			CHECK (
				source_agreement_reason_logging_mode = 'plaintext'
				OR source_agreement_reason_text IS NULL
			)
		)
		"""
	).format(
		sql.Identifier(tables.chat_turn_evaluations),
		sql.Identifier(tables.chat_turn_observations),
	)


def _sql_literal_list(values: Sequence[str]) -> sql.Composed:
	return sql.SQL(", ").join(sql.Literal(value) for value in values)


def _theme_subtheme_check_sql() -> sql.Composed:
	conditions: list[sql.Composable] = []
	for theme in THEME_DEFINITIONS:
		if not theme.subthemes:
			continue
		conditions.append(
			sql.SQL("(theme_key = {} AND subtheme_key IN ({}))").format(
				sql.Literal(theme.key),
				_sql_literal_list(tuple(subtheme.key for subtheme in theme.subthemes)),
			)
		)
	if not conditions:
		return sql.SQL("subtheme_key IS NULL")
	return sql.SQL("subtheme_key IS NULL OR ({})").format(
		sql.SQL(" OR ").join(conditions)
	)


def _create_chat_turn_themes_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	# Themes are fixed research/observability vocabulary, not user-facing
	# labels. Keep the database strict so analysis exports remain comparable
	# across code versions and a prompt drift cannot introduce ad hoc tags.
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			theme_id char(64) PRIMARY KEY,
			turn_id char(64) NOT NULL REFERENCES {}(turn_id) ON DELETE CASCADE,
			theme_idx integer NOT NULL CHECK (
				theme_idx BETWEEN 0 AND {}
			),
			theme_key text NOT NULL CHECK (theme_key IN ({})),
			subtheme_key text,
			confidence smallint NOT NULL CHECK (confidence BETWEEN 0 AND 100),
			is_primary boolean NOT NULL DEFAULT false,
			created_at timestamptz NOT NULL DEFAULT now(),
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
			CHECK ({}),
			CHECK (is_primary = false OR theme_idx = 0),
			UNIQUE (turn_id, theme_idx)
		)
		"""
	).format(
		sql.Identifier(tables.chat_turn_themes),
		sql.Identifier(tables.chat_turn_observations),
		sql.Literal(MAX_THEMES_PER_TURN - 1),
		_sql_literal_list(THEME_KEYS),
		_theme_subtheme_check_sql(),
	)


def _create_chat_turn_escalations_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			escalation_id char(64) PRIMARY KEY,
			turn_id char(64) NOT NULL REFERENCES {}(turn_id) ON DELETE CASCADE,
			escalation_type text NOT NULL CHECK (
				escalation_type IN (
					'mental', 'medical', 'social', 'security',
					'contact_request', 'other'
				)
			),
			-- The escalation score is named `priority` because it measures
			-- review urgency, distinct from response confidence and
			-- new-chat-recommendation confidence.
			priority smallint NOT NULL CHECK (priority BETWEEN 0 AND 100),
			reason_hash char(64) NOT NULL,
			reason_logging_mode text NOT NULL CHECK (
				reason_logging_mode IN ('sha3_256', 'plaintext')
			),
			reason_text text,
			review_status text NOT NULL DEFAULT 'new' CHECK (
				review_status IN ('new', 'read')
			),
			reviewed_at timestamptz,
			reviewer_user_id char(64) REFERENCES {}(user_id) ON DELETE SET NULL,
			review_notes text,
			created_at timestamptz NOT NULL DEFAULT now(),
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
			CHECK (reason_logging_mode = 'plaintext' OR reason_text IS NULL),
			UNIQUE (turn_id, escalation_type)
		)
		"""
	).format(
		sql.Identifier(tables.chat_turn_escalations),
		sql.Identifier(tables.chat_turn_observations),
		sql.Identifier(tables.users),
	)


def _migrate_chat_turn_escalations_sql(
	tables: ObservabilityTableNames,
) -> tuple[sql.Composed, ...]:
	constraint_name = f"{tables.chat_turn_escalations}_review_status_check"
	escalation_type_constraint_name = (
		f"{tables.chat_turn_escalations}_escalation_type_check"
	)
	confidence_check_name = f"{tables.chat_turn_escalations}_confidence_check"
	priority_check_name = f"{tables.chat_turn_escalations}_priority_check"
	return (
		sql.SQL(
			"""
			DO $$
			DECLARE constraint_record record;
			BEGIN
				FOR constraint_record IN
					SELECT conname
					FROM pg_constraint
					WHERE conrelid = {}::regclass
					AND contype = 'c'
					AND pg_get_constraintdef(oid) LIKE '%review_status%'
				LOOP
					EXECUTE format(
						'ALTER TABLE %I DROP CONSTRAINT %I',
						{},
						constraint_record.conname
					);
				END LOOP;
			END $$;
			"""
		).format(
			sql.Literal(tables.chat_turn_escalations),
			sql.Literal(tables.chat_turn_escalations),
		),
		sql.SQL(
			"""
			UPDATE {}
			SET review_status = 'read'
			WHERE review_status IN ('acknowledged', 'resolved', 'dismissed')
			"""
		).format(sql.Identifier(tables.chat_turn_escalations)),
		sql.SQL(
			"""
			ALTER TABLE {}
			ADD CONSTRAINT {} CHECK (review_status IN ('new', 'read'))
			"""
		).format(
			sql.Identifier(tables.chat_turn_escalations),
			sql.Identifier(constraint_name),
		),
		# Widen the escalation_type CHECK to the full set. We drop only CHECK
		# constraints (contype = 'c') whose definition mentions escalation_type,
		# which targets the legacy inline 3-value check (or a prior named one)
		# WITHOUT touching the UNIQUE (turn_id, escalation_type) constraint
		# (contype = 'u'), then re-add the widened named check. Existing rows
		# only ever hold the legacy subset, so no data backfill is needed.
		sql.SQL(
			"""
			DO $$
			DECLARE constraint_record record;
			BEGIN
				FOR constraint_record IN
					SELECT conname
					FROM pg_constraint
					WHERE conrelid = {}::regclass
					AND contype = 'c'
					AND pg_get_constraintdef(oid) LIKE '%escalation_type%'
				LOOP
					EXECUTE format(
						'ALTER TABLE %I DROP CONSTRAINT %I',
						{},
						constraint_record.conname
					);
				END LOOP;
			END $$;
			"""
		).format(
			sql.Literal(tables.chat_turn_escalations),
			sql.Literal(tables.chat_turn_escalations),
		),
		sql.SQL(
			"""
			ALTER TABLE {}
			ADD CONSTRAINT {} CHECK (
				escalation_type IN (
					'mental', 'medical', 'social', 'security',
					'contact_request', 'other'
				)
			)
			"""
		).format(
			sql.Identifier(tables.chat_turn_escalations),
			sql.Identifier(escalation_type_constraint_name),
		),
		# Upgrade the legacy escalation score column only when that shape is
		# present. Fresh databases create `priority` directly. Postgres rewrites
		# the dependent CHECK expression but keeps its existing name, so the
		# constraint name is updated for schema consistency.
		sql.SQL(
			"""
			DO $$
			BEGIN
				IF EXISTS (
					SELECT 1 FROM pg_attribute
					WHERE attrelid = {table}::regclass
					AND attname = 'confidence'
					AND NOT attisdropped
				) AND NOT EXISTS (
					SELECT 1 FROM pg_attribute
					WHERE attrelid = {table}::regclass
					AND attname = 'priority'
					AND NOT attisdropped
				) THEN
					EXECUTE format(
						'ALTER TABLE %I RENAME COLUMN confidence TO priority',
						{table}
					);
				END IF;

				IF EXISTS (
					SELECT 1 FROM pg_constraint
					WHERE conrelid = {table}::regclass
					AND conname = {confidence_check}
				) AND NOT EXISTS (
					SELECT 1 FROM pg_constraint
					WHERE conrelid = {table}::regclass
					AND conname = {priority_check}
				) THEN
					EXECUTE format(
						'ALTER TABLE %I RENAME CONSTRAINT %I TO %I',
						{table},
						{confidence_check},
						{priority_check}
					);
				END IF;
			END $$;
			"""
		).format(
			table=sql.Literal(tables.chat_turn_escalations),
			confidence_check=sql.Literal(confidence_check_name),
			priority_check=sql.Literal(priority_check_name),
		),
	)


def _create_voice_call_sessions_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			voice_call_id char(64) PRIMARY KEY,
			user_id char(64) REFERENCES {}(user_id) ON DELETE SET NULL,
			chat_id text REFERENCES {}(chat_id) ON DELETE SET NULL,
			phone_id char(64) REFERENCES {}(phone_id) ON DELETE SET NULL,
			caller_phone_digest char(64),
			caller_phone_mask text,
			acs_event_id text,
			acs_incoming_call_context text,
			acs_incoming_call_context_hash char(64),
			acs_server_call_id text,
			acs_call_connection_id text,
			acs_correlation_id text,
			status text NOT NULL CHECK (
				status IN (
					'incoming', 'answered', 'media_connected', 'active',
					'ending', 'ended', 'failed'
				)
			),
			link_status text NOT NULL CHECK (link_status IN ('linked', 'unlinked')),
			consent_status text NOT NULL CHECK (
				consent_status IN ('account', 'spoken', 'declined', 'pending')
			),
			started_at timestamptz NOT NULL DEFAULT now(),
			answered_at timestamptz,
			ended_at timestamptz,
			details jsonb NOT NULL DEFAULT '{{}}'::jsonb,
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
			CHECK (ended_at IS NULL OR ended_at >= started_at)
		)
		"""
	).format(
		sql.Identifier(tables.voice_call_sessions),
		sql.Identifier(tables.users),
		sql.Identifier(tables.simple_chats),
		sql.Identifier(tables.user_phone_numbers),
	)


def _migrate_voice_call_sessions_sql(
	tables: ObservabilityTableNames,
) -> tuple[sql.Composed, ...]:
	return (
		sql.SQL("ALTER TABLE {} ADD COLUMN IF NOT EXISTS acs_event_id text").format(
			sql.Identifier(tables.voice_call_sessions)
		),
		sql.SQL(
			"ALTER TABLE {} ADD COLUMN IF NOT EXISTS acs_incoming_call_context text"
		).format(sql.Identifier(tables.voice_call_sessions)),
		sql.SQL(
			"ALTER TABLE {} ADD COLUMN IF NOT EXISTS acs_incoming_call_context_hash char(64)"
		).format(sql.Identifier(tables.voice_call_sessions)),
		sql.SQL("DROP INDEX IF EXISTS {}").format(
			sql.Identifier(f"{tables.voice_call_sessions}_incoming_context_key")
		),
		# Replace a consent_status CHECK that still allows the retired
		# 'not_required' value. Guarded by pg_constraint introspection so
		# steady-state startups do not re-validate the table.
		sql.SQL(
			"""
			DO $do$
			BEGIN
				IF EXISTS (
					SELECT 1
					FROM pg_constraint
					WHERE conrelid = {}::regclass
					AND conname = {}
					AND pg_get_constraintdef(oid) LIKE '%not_required%'
				) THEN
					EXECUTE format(
						'ALTER TABLE %I DROP CONSTRAINT %I',
						{},
						{}
					);
					EXECUTE format(
						'ALTER TABLE %I ADD CONSTRAINT %I CHECK '
						'(consent_status IN '
						'(''account'', ''spoken'', ''declined'', ''pending''))',
						{},
						{}
					);
				END IF;
			END
			$do$
			"""
		).format(
			sql.Literal(tables.voice_call_sessions),
			sql.Literal(f"{tables.voice_call_sessions}_consent_status_check"),
			sql.Literal(tables.voice_call_sessions),
			sql.Literal(f"{tables.voice_call_sessions}_consent_status_check"),
			sql.Literal(tables.voice_call_sessions),
			sql.Literal(f"{tables.voice_call_sessions}_consent_status_check"),
		),
	)


def _migrate_voice_call_turns_sql(
	tables: ObservabilityTableNames,
) -> tuple[sql.Composed, ...]:
	return (
		# The UNIQUE (voice_call_id, turn_idx) constraint already provides this
		# index; the separate one was redundant.
		sql.SQL("DROP INDEX IF EXISTS {}").format(
			sql.Identifier(f"{tables.voice_call_turns}_call_turn_idx")
		),
	)


def _create_voice_call_turns_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			voice_turn_id char(64) PRIMARY KEY,
			voice_call_id char(64) NOT NULL REFERENCES {}(voice_call_id)
				ON DELETE CASCADE,
			turn_id char(64) REFERENCES {}(turn_id) ON DELETE SET NULL,
			turn_idx integer NOT NULL CHECK (turn_idx >= 0),
			transcript_hash char(64) NOT NULL,
			transcript_logging_mode text NOT NULL CHECK (
				transcript_logging_mode IN ('sha3_256', 'plaintext')
			),
			transcript_text text,
			spoken_response_hash char(64),
			spoken_response_logging_mode text CHECK (
				spoken_response_logging_mode IN ('sha3_256', 'plaintext')
			),
			spoken_response_text text,
			spoken_response_interrupted boolean NOT NULL DEFAULT false,
			spoken_response_delivered_chars integer CHECK (
				spoken_response_delivered_chars IS NULL
				OR spoken_response_delivered_chars >= 0
			),
			spoken_response_delivered_text text,
			started_at timestamptz NOT NULL DEFAULT now(),
			completed_at timestamptz,
			details jsonb NOT NULL DEFAULT '{{}}'::jsonb,
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
			CHECK (transcript_logging_mode = 'plaintext' OR transcript_text IS NULL),
			CHECK (
				spoken_response_text IS NULL
				OR spoken_response_logging_mode IS NOT DISTINCT FROM 'plaintext'
			),
			CHECK (
				spoken_response_delivered_text IS NULL
				OR spoken_response_logging_mode IS NOT DISTINCT FROM 'plaintext'
			),
			UNIQUE (voice_call_id, turn_idx)
		)
		"""
	).format(
		sql.Identifier(tables.voice_call_turns),
		sql.Identifier(tables.voice_call_sessions),
		sql.Identifier(tables.chat_turn_observations),
	)


def _create_admin_dashboard_preferences_table_sql(
	tables: ObservabilityTableNames,
) -> sql.Composed:
	# Per-admin dashboard preferences. One row per admin user; the dashboard
	# reads it on GET and the "Apply" control persists it (CSRF POST) so view,
	# filter, and threshold choices survive refresh/browser/device, per
	# policies/admin_dashboard.md.
	#
	# Typing choices (design_docs/escalation_monitoring.md section 3):
	# - dashboard_view is a hard CHECK enum: it is a small, stable view-lens
	#   taxonomy (NOT an authz boundary) and mirrors the role/review_status
	#   enum precedent. The canonical persona registry lives in
	#   backend/admin_dashboard.py; adding/removing a persona is a deliberate
	#   small migration here (see _migrate_admin_dashboard_preferences_sql,
	#   policies/db.md Rule 6). Only two lenses exist: 'medical' (default) and
	#   'superadmin'.
	# - time_window_key is validated-non-empty text rather than a DB enum: the
	#   canonical window vocabulary lives in ADMIN_TIME_WINDOWS (Python) and is
	#   presentation-only; only Python-validated keys are ever written, so a DB
	#   enum would be a redundant second source of truth needing a migration on
	#   every cosmetic window tweak.
	# - escalation_priority_threshold shares the 0-100 domain of the escalation
	#   priority score. The default (40) hides routine low-priority noise so a
	#   fresh clinical reviewer is not flooded; admins can lower it to 0.
	# - escalation_type_filter is a typed queue filter over the canonical
	#   escalation categories, plus 'all' for no type-specific narrowing. The
	#   selected dashboard_view still governs the maximum visible type set.
	# - details jsonb is forward-compat spillover for future non-first-class
	#   knobs without a migration.
	type_filter_check_name = (
		f"{tables.admin_dashboard_preferences}_escalation_type_filter_check"
	)
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			user_id char(64) PRIMARY KEY REFERENCES {}(user_id) ON DELETE CASCADE,
			dashboard_view text NOT NULL DEFAULT 'medical' CHECK (
				dashboard_view IN ('medical', 'superadmin')
			),
			time_window_key text NOT NULL DEFAULT 'all' CHECK (
				length(btrim(time_window_key)) > 0
			),
			escalation_priority_threshold smallint NOT NULL DEFAULT 40 CHECK (
				escalation_priority_threshold BETWEEN 0 AND 100
			),
			escalation_type_filter text NOT NULL DEFAULT 'all',
			details jsonb NOT NULL DEFAULT '{{}}'::jsonb,
			created_at timestamptz NOT NULL DEFAULT now(),
			updated_at timestamptz NOT NULL DEFAULT now(),
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
			CONSTRAINT {} CHECK (
				escalation_type_filter IN (
					'all', 'mental', 'medical', 'social', 'security',
					'contact_request', 'other'
				)
			),
			CHECK (updated_at >= created_at)
		)
		"""
	).format(
		sql.Identifier(tables.admin_dashboard_preferences),
		sql.Identifier(tables.users),
		sql.Identifier(type_filter_check_name),
	)


def _migrate_admin_dashboard_preferences_sql(
	tables: ObservabilityTableNames,
) -> tuple[sql.Composed, ...]:
	# Keep legacy dashboard preference rows compatible with the current two-lens
	# taxonomy (medical/superadmin). Older social rows map to medical (closest
	# clinical lens); older technical rows map to superadmin (broad visibility).
	# Guarded/idempotent: re-runs and fresh databases are no-ops.
	view_check_name = f"{tables.admin_dashboard_preferences}_dashboard_view_check"
	type_filter_check_name = (
		f"{tables.admin_dashboard_preferences}_escalation_type_filter_check"
	)
	return (
		# Drop any existing dashboard_view CHECK so legacy rows can be remapped
		# before the current narrowed check is re-added. contype='c' avoids
		# touching other constraints.
		sql.SQL(
			"""
			DO $$
			DECLARE constraint_record record;
			BEGIN
				FOR constraint_record IN
					SELECT conname
					FROM pg_constraint
					WHERE conrelid = {}::regclass
					AND contype = 'c'
					AND pg_get_constraintdef(oid) LIKE '%dashboard_view%'
				LOOP
					EXECUTE format(
						'ALTER TABLE %I DROP CONSTRAINT %I',
						{},
						constraint_record.conname
					);
				END LOOP;
			END $$;
			"""
		).format(
			sql.Literal(tables.admin_dashboard_preferences),
			sql.Literal(tables.admin_dashboard_preferences),
		),
		sql.SQL(
			"UPDATE {} SET dashboard_view = 'medical' WHERE dashboard_view = 'social'"
		).format(sql.Identifier(tables.admin_dashboard_preferences)),
		sql.SQL(
			"UPDATE {} SET dashboard_view = 'superadmin' "
			"WHERE dashboard_view = 'technical'"
		).format(sql.Identifier(tables.admin_dashboard_preferences)),
		sql.SQL(
			"""
			ALTER TABLE {}
			ADD CONSTRAINT {} CHECK (dashboard_view IN ('medical', 'superadmin'))
			"""
		).format(
			sql.Identifier(tables.admin_dashboard_preferences),
			sql.Identifier(view_check_name),
		),
		# Move the column defaults to the new product defaults. (We only insert
		# explicit values, so these defaults are mostly cosmetic, but keeping
		# them coherent avoids surprising future direct inserts.)
		sql.SQL(
			"ALTER TABLE {} ALTER COLUMN dashboard_view SET DEFAULT 'medical'"
		).format(sql.Identifier(tables.admin_dashboard_preferences)),
		sql.SQL(
			"ALTER TABLE {} ALTER COLUMN escalation_priority_threshold SET DEFAULT 40"
		).format(sql.Identifier(tables.admin_dashboard_preferences)),
		sql.SQL(
			"""
			ALTER TABLE {}
			ADD COLUMN IF NOT EXISTS escalation_type_filter text NOT NULL
				DEFAULT 'all'
			"""
		).format(sql.Identifier(tables.admin_dashboard_preferences)),
		sql.SQL(
			"""
			DO $$
			DECLARE constraint_record record;
			BEGIN
				FOR constraint_record IN
					SELECT conname
					FROM pg_constraint
					WHERE conrelid = {}::regclass
					AND contype = 'c'
					AND pg_get_constraintdef(oid) LIKE '%escalation_type_filter%'
				LOOP
					EXECUTE format(
						'ALTER TABLE %I DROP CONSTRAINT %I',
						{},
						constraint_record.conname
					);
				END LOOP;
			END $$;
			"""
		).format(
			sql.Literal(tables.admin_dashboard_preferences),
			sql.Literal(tables.admin_dashboard_preferences),
		),
		sql.SQL(
			"""
			UPDATE {}
			SET escalation_type_filter = 'all'
			WHERE escalation_type_filter IS NULL
				OR escalation_type_filter NOT IN (
					'all', 'mental', 'medical', 'social', 'security',
					'contact_request', 'other'
				)
			"""
		).format(sql.Identifier(tables.admin_dashboard_preferences)),
		sql.SQL(
			"ALTER TABLE {} ALTER COLUMN escalation_type_filter SET NOT NULL"
		).format(sql.Identifier(tables.admin_dashboard_preferences)),
		sql.SQL(
			"""
			ALTER TABLE {}
			ADD CONSTRAINT {} CHECK (
				escalation_type_filter IN (
					'all', 'mental', 'medical', 'social', 'security',
					'contact_request', 'other'
				)
			)
			"""
		).format(
			sql.Identifier(tables.admin_dashboard_preferences),
			sql.Identifier(type_filter_check_name),
		),
		sql.SQL(
			"ALTER TABLE {} ALTER COLUMN escalation_type_filter SET DEFAULT 'all'"
		).format(sql.Identifier(tables.admin_dashboard_preferences)),
	)


def _create_documents_table_sql(tables: RagTableNames) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			doc_id char(64) PRIMARY KEY,
			emb_mod_slug text NOT NULL,
			extractor_slug text NOT NULL,
			name text NOT NULL,
			filename text NOT NULL,
			content_hash char(64) NOT NULL,
			extracted_text_hash char(64) NOT NULL,
			deleted_at timestamptz,
			deletion_reason text,
			CONSTRAINT {} CHECK (
				(deleted_at IS NULL AND deletion_reason IS NULL)
				OR (deleted_at IS NOT NULL AND deletion_reason IS NOT NULL)
			),
			CONSTRAINT {} CHECK (
				deletion_reason IS NULL OR length(btrim(deletion_reason)) > 0
			)
		)
		"""
	).format(
		sql.Identifier(tables.documents),
		sql.Identifier(f"{tables.documents}_soft_delete_state_check"),
		sql.Identifier(f"{tables.documents}_deletion_reason_nonempty_check"),
	)


def _migrate_documents_table_sql(tables: RagTableNames) -> tuple[sql.Composed, ...]:
	state_constraint_name = f"{tables.documents}_soft_delete_state_check"
	reason_constraint_name = f"{tables.documents}_deletion_reason_nonempty_check"
	return (
		sql.SQL(
			"ALTER TABLE {} ADD COLUMN IF NOT EXISTS deleted_at timestamptz"
		).format(sql.Identifier(tables.documents)),
		sql.SQL("ALTER TABLE {} ADD COLUMN IF NOT EXISTS deletion_reason text").format(
			sql.Identifier(tables.documents)
		),
		sql.SQL(
			"""
			DO $$
			BEGIN
				IF NOT EXISTS (
					SELECT 1
					FROM pg_constraint
					WHERE conrelid = {}::regclass
					AND conname = {}
				) THEN
					ALTER TABLE {} ADD CONSTRAINT {} CHECK (
						(deleted_at IS NULL AND deletion_reason IS NULL)
						OR (deleted_at IS NOT NULL AND deletion_reason IS NOT NULL)
					);
				END IF;
			END $$;
			"""
		).format(
			sql.Literal(tables.documents),
			sql.Literal(state_constraint_name),
			sql.Identifier(tables.documents),
			sql.Identifier(state_constraint_name),
		),
		sql.SQL(
			"""
			DO $$
			BEGIN
				IF NOT EXISTS (
					SELECT 1
					FROM pg_constraint
					WHERE conrelid = {}::regclass
					AND conname = {}
				) THEN
					ALTER TABLE {} ADD CONSTRAINT {} CHECK (
						deletion_reason IS NULL OR length(btrim(deletion_reason)) > 0
					);
				END IF;
			END $$;
			"""
		).format(
			sql.Literal(tables.documents),
			sql.Literal(reason_constraint_name),
			sql.Identifier(tables.documents),
			sql.Identifier(reason_constraint_name),
		),
	)


def _create_document_chunks_table_sql(tables: RagTableNames) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			dc_id char(64) PRIMARY KEY,
			source_doc_id char(64) NOT NULL REFERENCES {}(doc_id) ON DELETE CASCADE,
			chunk_idx integer NOT NULL CHECK (chunk_idx >= 0),
			content text NOT NULL,
			content_hash char(64) NOT NULL,
			page_start integer NOT NULL CHECK (page_start >= 1),
			page_end integer NOT NULL CHECK (page_end >= page_start),
			above_dc_id char(64) REFERENCES {}(dc_id) ON DELETE SET NULL,
			below_dc_id char(64) REFERENCES {}(dc_id) ON DELETE SET NULL,
			augmented_generation_completed boolean NOT NULL DEFAULT false,
			UNIQUE (source_doc_id, chunk_idx)
		)
		"""
	).format(
		sql.Identifier(tables.document_chunks),
		sql.Identifier(tables.documents),
		sql.Identifier(tables.document_chunks),
		sql.Identifier(tables.document_chunks),
	)


def _migrate_document_chunks_table_sql(tables: RagTableNames) -> tuple[sql.Composed, ...]:
	return (
		sql.SQL(
			"""
			ALTER TABLE {}
			ADD COLUMN IF NOT EXISTS augmented_generation_completed boolean
				NOT NULL DEFAULT false
			"""
		).format(sql.Identifier(tables.document_chunks)),
	)


def _create_document_chunk_embeddings_table_sql(tables: RagTableNames) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			dce_id char(64) PRIMARY KEY,
			source_dc_id char(64) NOT NULL REFERENCES {}(dc_id) ON DELETE CASCADE,
			embedded_text text NOT NULL,
			embedding vector({}) NOT NULL,
			typ text NOT NULL CHECK (typ IN ('direct', 'qa', 'completion'))
		)
		"""
	).format(
		sql.Identifier(tables.document_chunk_embeddings),
		sql.Identifier(tables.document_chunks),
		sql.Literal(N_EMBD),
	)


def _create_pdf_visual_assets_table_sql(tables: RagTableNames) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			asset_id text PRIMARY KEY CHECK (
				asset_id ~ '^(pdfpage_[0-9a-f]{{64}}|pdfimg_[0-9a-f]{{64}}_[0-9]+)$'
			),
			source_doc_id char(64) NOT NULL REFERENCES {}(doc_id)
				ON DELETE CASCADE,
			source_dc_id char(64) NOT NULL REFERENCES {}(dc_id)
				ON DELETE CASCADE,
			asset_kind text NOT NULL CHECK (
				asset_kind IN ('rendered_page', 'extracted_image')
			),
			image_index integer NOT NULL CHECK (image_index >= 0),
			page_number integer NOT NULL CHECK (page_number >= 1),
			page_start integer NOT NULL CHECK (page_start >= 1),
			page_end integer NOT NULL CHECK (page_end >= page_start),
			document_name text NOT NULL CHECK (length(btrim(document_name)) > 0),
			filename text NOT NULL CHECK (length(btrim(filename)) > 0),
			name text NOT NULL CHECK (length(btrim(name)) > 0),
			mime_type text NOT NULL CHECK (length(btrim(mime_type)) > 0),
			width integer CHECK (width IS NULL OR width >= 0),
			height integer CHECK (height IS NULL OR height >= 0),
			data bytea NOT NULL,
			data_hash char(64) NOT NULL,
			data_url text NOT NULL CHECK (length(btrim(data_url)) > 0),
			data_url_hash char(64) NOT NULL,
			generator_slug text NOT NULL CHECK (length(btrim(generator_slug)) > 0),
			details jsonb NOT NULL DEFAULT '{{}}'::jsonb,
			created_at timestamptz NOT NULL DEFAULT now(),
			updated_at timestamptz NOT NULL DEFAULT now(),
			caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0)
		)
		"""
	).format(
		sql.Identifier(tables.pdf_visual_assets),
		sql.Identifier(tables.documents),
		sql.Identifier(tables.document_chunks),
	)


def _create_rag_logs_table_sql(tables: RagTableNames) -> sql.Composed:
	return sql.SQL(
		"""
		CREATE TABLE IF NOT EXISTS {} (
			rl_id char(64) PRIMARY KEY,
			created_at timestamptz NOT NULL DEFAULT now(),
			level text NOT NULL CHECK (level IN ('DEBUG', 'INFO', 'WARNING', 'ERROR')),
			event text NOT NULL CHECK (length(btrim(event)) > 0),
			source text NOT NULL CHECK (length(btrim(source)) > 0),
			run_id char(64),
			details jsonb NOT NULL DEFAULT '{{}}'::jsonb
		)
		"""
	).format(sql.Identifier(tables.rag_logs))


def _create_rag_index_sql(tables: RagTableNames) -> tuple[sql.Composed, ...]:
	return (
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (name)").format(
			sql.Identifier(f"{tables.documents}_name_idx"),
			sql.Identifier(tables.documents),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (filename)").format(
			sql.Identifier(f"{tables.documents}_filename_idx"),
			sql.Identifier(tables.documents),
		),
		sql.SQL(
			"CREATE INDEX IF NOT EXISTS {} ON {} (name) WHERE deleted_at IS NULL"
		).format(
			sql.Identifier(f"{tables.documents}_active_name_idx"),
			sql.Identifier(tables.documents),
		),
		sql.SQL(
			"CREATE INDEX IF NOT EXISTS {} ON {} (filename) WHERE deleted_at IS NULL"
		).format(
			sql.Identifier(f"{tables.documents}_active_filename_idx"),
			sql.Identifier(tables.documents),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (deleted_at)").format(
			sql.Identifier(f"{tables.documents}_deleted_at_idx"),
			sql.Identifier(tables.documents),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (source_dc_id)").format(
			sql.Identifier(f"{tables.document_chunk_embeddings}_source_dc_id_idx"),
			sql.Identifier(tables.document_chunk_embeddings),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (source_dc_id)").format(
			sql.Identifier(f"{tables.pdf_visual_assets}_source_dc_id_idx"),
			sql.Identifier(tables.pdf_visual_assets),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (source_doc_id)").format(
			sql.Identifier(f"{tables.pdf_visual_assets}_source_doc_id_idx"),
			sql.Identifier(tables.pdf_visual_assets),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (asset_kind)").format(
			sql.Identifier(f"{tables.pdf_visual_assets}_asset_kind_idx"),
			sql.Identifier(tables.pdf_visual_assets),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (updated_at)").format(
			sql.Identifier(f"{tables.pdf_visual_assets}_updated_at_idx"),
			sql.Identifier(tables.pdf_visual_assets),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (created_at)").format(
			sql.Identifier(f"{tables.rag_logs}_created_at_idx"),
			sql.Identifier(tables.rag_logs),
		),
	)


def _create_observability_index_sql(
	tables: ObservabilityTableNames,
) -> tuple[sql.Composed, ...]:
	return (
		sql.SQL("CREATE UNIQUE INDEX IF NOT EXISTS {} ON {} (lower(username))").format(
			sql.Identifier(f"{tables.users}_username_lower_idx"),
			sql.Identifier(tables.users),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (role)").format(
			sql.Identifier(f"{tables.users}_role_idx"),
			sql.Identifier(tables.users),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (last_name, first_name)").format(
			sql.Identifier(f"{tables.user_profiles}_name_idx"),
			sql.Identifier(tables.user_profiles),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (agreement_version, agreed_at DESC)").format(
			sql.Identifier(f"{tables.user_data_consents}_version_agreed_at_idx"),
			sql.Identifier(tables.user_data_consents),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (user_id, verified_at DESC)").format(
			sql.Identifier(f"{tables.user_phone_numbers}_user_verified_at_idx"),
			sql.Identifier(tables.user_phone_numbers),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (phone_number_digest)").format(
			sql.Identifier(f"{tables.phone_number_link_attempts}_digest_idx"),
			sql.Identifier(tables.phone_number_link_attempts),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (user_id, created_at DESC)").format(
			sql.Identifier(f"{tables.phone_number_link_attempts}_user_created_at_idx"),
			sql.Identifier(tables.phone_number_link_attempts),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (expires_at)").format(
			sql.Identifier(f"{tables.phone_number_link_attempts}_expires_at_idx"),
			sql.Identifier(tables.phone_number_link_attempts),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (user_id, updated_at)").format(
			sql.Identifier(f"{tables.user_global_memories}_user_updated_at_idx"),
			sql.Identifier(tables.user_global_memories),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (user_id, updated_at)").format(
			sql.Identifier(f"{tables.user_personal_memories}_user_updated_at_idx"),
			sql.Identifier(tables.user_personal_memories),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (created_at)").format(
			sql.Identifier(f"{tables.fast_track_users}_created_at_idx"),
			sql.Identifier(tables.fast_track_users),
		),
		sql.SQL(
			"CREATE INDEX IF NOT EXISTS {} ON {} (user_id) WHERE password_set_at IS NULL"
		).format(
			sql.Identifier(f"{tables.fast_track_users}_pending_password_idx"),
			sql.Identifier(tables.fast_track_users),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (user_id, created_at DESC)").format(
			sql.Identifier(f"{tables.simple_chats}_user_created_at_idx"),
			sql.Identifier(tables.simple_chats),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (updated_at DESC)").format(
			sql.Identifier(f"{tables.simple_chats}_updated_at_idx"),
			sql.Identifier(tables.simple_chats),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (updated_at DESC)").format(
			sql.Identifier(f"{tables.simple_chat_summaries}_updated_at_idx"),
			sql.Identifier(tables.simple_chat_summaries),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (chat_id, message_idx)").format(
			sql.Identifier(f"{tables.simple_chat_visible_messages}_chat_idx"),
			sql.Identifier(tables.simple_chat_visible_messages),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (user_id)").format(
			sql.Identifier(f"{tables.chat_turn_observations}_user_id_idx"),
			sql.Identifier(tables.chat_turn_observations),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (user_id, started_at DESC)").format(
			sql.Identifier(f"{tables.chat_turn_observations}_user_started_at_idx"),
			sql.Identifier(tables.chat_turn_observations),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (started_at)").format(
			sql.Identifier(f"{tables.chat_turn_observations}_started_at_idx"),
			sql.Identifier(tables.chat_turn_observations),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (status)").format(
			sql.Identifier(f"{tables.chat_turn_observations}_status_idx"),
			sql.Identifier(tables.chat_turn_observations),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (status, started_at DESC)").format(
			sql.Identifier(f"{tables.chat_turn_observations}_status_started_at_idx"),
			sql.Identifier(tables.chat_turn_observations),
		),
		sql.SQL(
			"""
			CREATE INDEX IF NOT EXISTS {} ON {}
			(((NULLIF(details #>> '{{llm_usage,total,estimated_cost_usd}}', ''))::numeric))
			WHERE details ? 'llm_usage'
			"""
		).format(
			sql.Identifier(f"{tables.chat_turn_observations}_llm_cost_idx"),
			sql.Identifier(tables.chat_turn_observations),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (turn_id)").format(
			sql.Identifier(f"{tables.chat_tool_call_observations}_turn_id_idx"),
			sql.Identifier(tables.chat_tool_call_observations),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (tool_type)").format(
			sql.Identifier(f"{tables.chat_tool_call_observations}_tool_type_idx"),
			sql.Identifier(tables.chat_tool_call_observations),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (query_hash)").format(
			sql.Identifier(f"{tables.chat_rag_retrieval_observations}_query_hash_idx"),
			sql.Identifier(tables.chat_rag_retrieval_observations),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (retrieval_id)").format(
			sql.Identifier(f"{tables.chat_rag_retrieval_chunks}_retrieval_id_idx"),
			sql.Identifier(tables.chat_rag_retrieval_chunks),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (dc_id)").format(
			sql.Identifier(f"{tables.chat_rag_retrieval_chunks}_dc_id_idx"),
			sql.Identifier(tables.chat_rag_retrieval_chunks),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (document_name, filename)").format(
			sql.Identifier(f"{tables.chat_rag_retrieval_chunks}_document_idx"),
			sql.Identifier(tables.chat_rag_retrieval_chunks),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (score)").format(
			sql.Identifier(f"{tables.chat_rag_retrieval_chunks}_score_idx"),
			sql.Identifier(tables.chat_rag_retrieval_chunks),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (turn_id)").format(
			sql.Identifier(f"{tables.chat_turn_citations}_turn_id_idx"),
			sql.Identifier(tables.chat_turn_citations),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (dc_id)").format(
			sql.Identifier(f"{tables.chat_turn_citations}_dc_id_idx"),
			sql.Identifier(tables.chat_turn_citations),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (turn_id)").format(
			sql.Identifier(f"{tables.chat_response_claims}_turn_id_idx"),
			sql.Identifier(tables.chat_response_claims),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (claim_hash)").format(
			sql.Identifier(f"{tables.chat_response_claims}_claim_hash_idx"),
			sql.Identifier(tables.chat_response_claims),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (turn_id)").format(
			sql.Identifier(f"{tables.chat_turn_notes}_turn_id_idx"),
			sql.Identifier(tables.chat_turn_notes),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (note_type, content_hash)").format(
			sql.Identifier(f"{tables.chat_turn_notes}_type_hash_idx"),
			sql.Identifier(tables.chat_turn_notes),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (confidence_score)").format(
			sql.Identifier(f"{tables.chat_turn_evaluations}_confidence_score_idx"),
			sql.Identifier(tables.chat_turn_evaluations),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (source_agreement_score)").format(
			sql.Identifier(f"{tables.chat_turn_evaluations}_source_agreement_score_idx"),
			sql.Identifier(tables.chat_turn_evaluations),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (turn_id)").format(
			sql.Identifier(f"{tables.chat_turn_themes}_turn_id_idx"),
			sql.Identifier(tables.chat_turn_themes),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (theme_key)").format(
			sql.Identifier(f"{tables.chat_turn_themes}_theme_key_idx"),
			sql.Identifier(tables.chat_turn_themes),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (is_primary, theme_key)").format(
			sql.Identifier(f"{tables.chat_turn_themes}_primary_theme_idx"),
			sql.Identifier(tables.chat_turn_themes),
		),
		sql.SQL(
			"CREATE UNIQUE INDEX IF NOT EXISTS {} ON {} "
			"(turn_id, theme_key, COALESCE(subtheme_key, ''))"
		).format(
			sql.Identifier(f"{tables.chat_turn_themes}_turn_theme_subtheme_idx"),
			sql.Identifier(tables.chat_turn_themes),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (turn_id)").format(
			sql.Identifier(f"{tables.chat_turn_escalations}_turn_id_idx"),
			sql.Identifier(tables.chat_turn_escalations),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (escalation_type)").format(
			sql.Identifier(f"{tables.chat_turn_escalations}_type_idx"),
			sql.Identifier(tables.chat_turn_escalations),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (review_status)").format(
			sql.Identifier(f"{tables.chat_turn_escalations}_review_status_idx"),
			sql.Identifier(tables.chat_turn_escalations),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (review_status, created_at DESC)").format(
			sql.Identifier(f"{tables.chat_turn_escalations}_review_status_created_at_idx"),
			sql.Identifier(tables.chat_turn_escalations),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (created_at)").format(
			sql.Identifier(f"{tables.chat_turn_escalations}_created_at_idx"),
			sql.Identifier(tables.chat_turn_escalations),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (escalation_type, review_status, created_at DESC)").format(
			sql.Identifier(f"{tables.chat_turn_escalations}_type_status_created_at_idx"),
			sql.Identifier(tables.chat_turn_escalations),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (user_id, started_at DESC)").format(
			sql.Identifier(f"{tables.voice_call_sessions}_user_started_at_idx"),
			sql.Identifier(tables.voice_call_sessions),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (status, started_at DESC)").format(
			sql.Identifier(f"{tables.voice_call_sessions}_status_started_at_idx"),
			sql.Identifier(tables.voice_call_sessions),
		),
		sql.SQL("CREATE UNIQUE INDEX IF NOT EXISTS {} ON {} (acs_event_id) WHERE acs_event_id IS NOT NULL").format(
			sql.Identifier(f"{tables.voice_call_sessions}_acs_event_id_key"),
			sql.Identifier(tables.voice_call_sessions),
		),
		sql.SQL("CREATE UNIQUE INDEX IF NOT EXISTS {} ON {} (acs_incoming_call_context_hash) WHERE acs_incoming_call_context_hash IS NOT NULL").format(
			sql.Identifier(f"{tables.voice_call_sessions}_incoming_context_hash_key"),
			sql.Identifier(tables.voice_call_sessions),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (acs_call_connection_id)").format(
			sql.Identifier(f"{tables.voice_call_sessions}_acs_connection_idx"),
			sql.Identifier(tables.voice_call_sessions),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (acs_correlation_id)").format(
			sql.Identifier(f"{tables.voice_call_sessions}_acs_correlation_idx"),
			sql.Identifier(tables.voice_call_sessions),
		),
	)
