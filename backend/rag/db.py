"""Postgres schema and connection helpers for RAG.

The module exposes `connect_rag()` as a context manager that hands out
connections from a process-wide `psycopg_pool.ConnectionPool`. Reusing pooled
connections avoids paying TCP+TLS+auth handshakes on every query.
"""

from __future__ import annotations

import atexit
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import logging
import os
import re
import threading

from pgvector import Vector
from psycopg import Connection, IsolationLevel, sql
from psycopg_pool import ConnectionPool
from pgvector.psycopg import register_vector

from backend.rag.preparation import PreparedRagDocument, validate_prepared_rag_document
from constants import N_EMBD


_IDENTIFIER_RE = re.compile(r"^[a-z_][a-z0-9_]*$")
_POOL_LOCK = threading.Lock()
_POOL: ConnectionPool | None = None
_POOL_MIN_SIZE: int = 2
_POOL_MAX_SIZE: int = 8
logger = logging.getLogger(__name__)


class RagDbError(Exception):
	"""Base exception for RAG database failures."""


class InvalidTableNameError(RagDbError):
	"""Raised when a configured table name is not a safe SQL identifier."""


@dataclass(frozen=True)
class RagTableNames:
	documents: str = "documents"
	document_chunks: str = "document_chunks"
	document_chunk_embeddings: str = "document_chunk_embeddings"
	rag_logs: str = "rag_logs"

	def validate(self) -> None:
		for table_name in (
			self.documents,
			self.document_chunks,
			self.document_chunk_embeddings,
			self.rag_logs,
		):
			if not _IDENTIFIER_RE.fullmatch(table_name):
				raise InvalidTableNameError(f"Invalid RAG table name: {table_name}")


DEFAULT_RAG_TABLES = RagTableNames()


@dataclass(frozen=True)
class _SoftDeletedDocument:
	doc_id: str
	name: str
	filename: str
	reason: str


def get_postgres_url() -> str:
	import _env  # noqa: F401

	return os.environ["POSTGRES_URL"]


def configure_rag_connection(conn: Connection) -> None:
	conn.set_isolation_level(IsolationLevel.SERIALIZABLE)
	register_vector(conn)
	conn.commit()
	logger.debug("Configured RAG Postgres connection")


def create_rag_connection_pool() -> ConnectionPool:
	logger.info(
		"Creating RAG Postgres connection pool: min_size=%s max_size=%s",
		_POOL_MIN_SIZE,
		_POOL_MAX_SIZE,
	)
	return ConnectionPool(
		get_postgres_url(),
		kwargs={"autocommit": False},
		min_size=_POOL_MIN_SIZE,
		max_size=_POOL_MAX_SIZE,
		configure=configure_rag_connection,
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


def initialize_rag_schema(tables: RagTableNames = DEFAULT_RAG_TABLES) -> None:
	tables.validate()
	logger.info(
		"Initializing RAG schema: documents=%s chunks=%s embeddings=%s logs=%s",
		tables.documents,
		tables.document_chunks,
		tables.document_chunk_embeddings,
		tables.rag_logs,
	)
	with connect_rag() as conn:
		with conn.transaction():
			conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
			conn.execute(_create_documents_table_sql(tables))
			for migration_sql in _migrate_documents_table_sql(tables):
				conn.execute(migration_sql)
			conn.execute(_create_document_chunks_table_sql(tables))
			conn.execute(_create_document_chunk_embeddings_table_sql(tables))
			conn.execute(_create_rag_logs_table_sql(tables))
			for index_sql in _create_rag_index_sql(tables):
				conn.execute(index_sql)
	logger.info("Initialized RAG schema")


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
	soft_deleted_documents: list[_SoftDeletedDocument] = []
	with connect_rag() as conn:
		with conn.transaction():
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
					below_dc_id
				)
				VALUES (%s, %s, %s, %s, %s, %s, %s, NULL, NULL)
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
		"Dropping RAG schema if it exists: documents=%s chunks=%s embeddings=%s logs=%s",
		tables.documents,
		tables.document_chunks,
		tables.document_chunk_embeddings,
		tables.rag_logs,
	)
	with connect_rag() as conn:
		with conn.transaction():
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
					sql.Identifier(tables.document_chunks)
				)
			)
			conn.execute(
				sql.SQL("DROP TABLE IF EXISTS {}").format(
					sql.Identifier(tables.documents)
				)
			)


def rag_schema_exists(tables: RagTableNames = DEFAULT_RAG_TABLES) -> bool:
	tables.validate()
	with connect_rag() as conn:
		with conn.transaction():
			rows = conn.execute(
				"""
				SELECT to_regclass(%s), to_regclass(%s), to_regclass(%s), to_regclass(%s)
				""",
				(
					tables.documents,
					tables.document_chunks,
					tables.document_chunk_embeddings,
					tables.rag_logs,
				),
			).fetchone()
			if rows is None:
				return False
			return all(row is not None for row in rows)


def vector_extension_exists() -> bool:
	with connect_rag() as conn:
		with conn.transaction():
			row = conn.execute(
				"SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')"
			).fetchone()
			return bool(row[0]) if row is not None else False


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
		).format(
			sql.Identifier(tables.documents)
		)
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
		sql.SQL("ALTER TABLE {} ADD COLUMN IF NOT EXISTS deleted_at timestamptz").format(
			sql.Identifier(tables.documents)
		),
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
			UNIQUE (source_doc_id, chunk_idx)
		)
		"""
	).format(
		sql.Identifier(tables.document_chunks),
		sql.Identifier(tables.documents),
		sql.Identifier(tables.document_chunks),
		sql.Identifier(tables.document_chunks),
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
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (created_at)").format(
			sql.Identifier(f"{tables.rag_logs}_created_at_idx"),
			sql.Identifier(tables.rag_logs),
		),
	)
