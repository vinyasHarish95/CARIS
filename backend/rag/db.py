"""Postgres schema and connection helpers for RAG."""

from __future__ import annotations

from dataclasses import dataclass
import os
import re

import psycopg
from psycopg import Connection, IsolationLevel, sql
from psycopg_pool import ConnectionPool
from pgvector.psycopg import register_vector

from constants import N_EMBD


_IDENTIFIER_RE = re.compile(r"^[a-z_][a-z0-9_]*$")


class RagDbError(Exception):
	"""Base exception for RAG database failures."""


class InvalidTableNameError(RagDbError):
	"""Raised when a configured table name is not a safe SQL identifier."""


@dataclass(frozen=True)
class RagTableNames:
	documents: str = "documents"
	document_chunks: str = "document_chunks"
	document_chunk_embeddings: str = "document_chunk_embeddings"

	def validate(self) -> None:
		for table_name in (
			self.documents,
			self.document_chunks,
			self.document_chunk_embeddings,
		):
			if not _IDENTIFIER_RE.fullmatch(table_name):
				raise InvalidTableNameError(f"Invalid RAG table name: {table_name}")


DEFAULT_RAG_TABLES = RagTableNames()


def get_postgres_url() -> str:
	import _env  # noqa: F401

	return os.environ["POSTGRES_URL"]


def connect_rag() -> Connection:
	conn = psycopg.connect(get_postgres_url(), autocommit=False)
	conn.set_isolation_level(IsolationLevel.SERIALIZABLE)
	return conn


def configure_rag_connection(conn: Connection) -> None:
	conn.set_isolation_level(IsolationLevel.SERIALIZABLE)
	register_vector(conn)
	conn.commit()


def create_rag_connection_pool() -> ConnectionPool:
	return ConnectionPool(
		get_postgres_url(),
		kwargs={"autocommit": False},
		configure=configure_rag_connection,
		open=True,
	)


def initialize_rag_schema(tables: RagTableNames = DEFAULT_RAG_TABLES) -> None:
	tables.validate()
	with connect_rag() as conn:
		with conn.transaction():
			conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
			conn.execute(_create_documents_table_sql(tables))
			conn.execute(_create_document_chunks_table_sql(tables))
			conn.execute(_create_document_chunk_embeddings_table_sql(tables))


def drop_rag_schema(tables: RagTableNames = DEFAULT_RAG_TABLES) -> None:
	tables.validate()
	with connect_rag() as conn:
		with conn.transaction():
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
				SELECT to_regclass(%s), to_regclass(%s), to_regclass(%s)
				""",
				(
					tables.documents,
					tables.document_chunks,
					tables.document_chunk_embeddings,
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
