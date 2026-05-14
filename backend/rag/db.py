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
	with connect_rag() as conn:
		with conn.transaction():
			for prepared_document in prepared_documents:
				conn.execute(
					sql.SQL("DELETE FROM {} WHERE name = %s OR filename = %s").format(
						sql.Identifier(tables.documents)
					),
					(
						prepared_document.document.name,
						prepared_document.document.filename,
					),
				)

			for prepared_document in prepared_documents:
				insert_prepared_rag_document(conn, prepared_document, tables)

			_prune_unconfigured_documents(conn, configured_pair_set, tables)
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
) -> None:
	rows = conn.execute(
		sql.SQL("SELECT doc_id, name, filename FROM {}").format(
			sql.Identifier(tables.documents)
		)
	).fetchall()
	for doc_id, name, filename in rows:
		if (name, filename) not in configured_pairs:
			logger.warning(
				"Pruning unconfigured RAG document: name=%s filename=%s",
				name,
				filename,
			)
			conn.execute(
				sql.SQL("DELETE FROM {} WHERE doc_id = %s").format(
					sql.Identifier(tables.documents)
				),
				(doc_id,),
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
			extracted_text_hash char(64) NOT NULL
		)
		"""
	).format(sql.Identifier(tables.documents))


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
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (source_dc_id)").format(
			sql.Identifier(f"{tables.document_chunk_embeddings}_source_dc_id_idx"),
			sql.Identifier(tables.document_chunk_embeddings),
		),
		sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (created_at)").format(
			sql.Identifier(f"{tables.rag_logs}_created_at_idx"),
			sql.Identifier(tables.rag_logs),
		),
	)
