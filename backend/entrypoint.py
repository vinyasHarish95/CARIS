"""Single process entrypoint for the CARIS backend."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
import os
from pathlib import Path
import secrets
import sys


if __package__ in {None, ""}:
	sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flask import Flask, jsonify
from psycopg import sql
from waitress import serve

from backend.rag import (
	DEFAULT_RAG_DOCS_DIR,
	DEFAULT_RAG_TABLES,
	EXTRACTOR_SLUG,
	RagIngestionResult,
	RagTableNames,
	connect_rag,
	hash_bytes,
	ingest_rag_documents,
	load_manifest,
	try_write_rag_log,
)
from backend.simple_chat import SimpleChatService, register_simple_chat_routes
from config import EMBEDDING_MODEL_SLUG


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5000
DEFAULT_WAITRESS_THREADS = 8
DEFAULT_LOG_LEVEL = "INFO"

LOG_LEVELS: dict[str, int] = {
	"DEBUG": logging.DEBUG,
	"INFO": logging.INFO,
	"WARN": logging.WARNING,
	"WARNING": logging.WARNING,
	"ERROR": logging.ERROR,
}

logger = logging.getLogger(__name__)


class EntrypointConfigError(Exception):
	"""Raised when backend runtime configuration is invalid."""


class RagDatabaseSanityCheckError(Exception):
	"""Raised when final startup RAG database validation fails."""


@dataclass(frozen=True)
class ServerSettings:
	host: str
	port: int
	threads: int


@dataclass(frozen=True)
class RagDatabaseSanityCheckResult:
	expected_documents: int
	actual_documents: int
	total_chunks: int
	total_embeddings: int


@dataclass(frozen=True)
class _ExpectedRagDocument:
	name: str
	filename: str
	content_hash: str


@dataclass(frozen=True)
class _ActualRagDocument:
	name: str
	filename: str
	content_hash: str
	extractor_slug: str
	emb_mod_slug: str
	chunk_count: int
	embedding_count: int
	chunks_with_invalid_direct_count: int


def configure_logging(level_name: str | None = None) -> None:
	raw_level = (level_name or os.environ.get("CARIS_LOG_LEVEL", DEFAULT_LOG_LEVEL)).strip()
	normalized_level = raw_level.upper()
	if normalized_level not in LOG_LEVELS:
		valid_levels = ", ".join(LOG_LEVELS)
		raise EntrypointConfigError(
			f"CARIS_LOG_LEVEL must be one of {valid_levels}; got {raw_level!r}"
		)

	logging.basicConfig(
		level=LOG_LEVELS[normalized_level],
		format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
		force=True,
	)


def load_server_settings() -> ServerSettings:
	return ServerSettings(
		host=os.environ.get("CARIS_HOST", DEFAULT_HOST).strip() or DEFAULT_HOST,
		port=_read_int_env("CARIS_PORT", DEFAULT_PORT),
		threads=_read_int_env("CARIS_WAITRESS_THREADS", DEFAULT_WAITRESS_THREADS),
	)


def create_app(
	rag_ingestion_result: RagIngestionResult | None = None,
	simple_chat_service: SimpleChatService | None = None,
) -> Flask:
	app = Flask(
		__name__,
		template_folder=str(Path(__file__).resolve().parents[1] / "templates"),
	)
	app.secret_key = secrets.token_hex(32)
	app.config["RAG_INGESTION_RESULT"] = rag_ingestion_result
	app.config["SIMPLE_CHAT_SERVICE"] = simple_chat_service or SimpleChatService()

	@app.after_request
	def add_no_cache_headers(response):
		response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
		response.headers["Pragma"] = "no-cache"
		response.headers["Expires"] = "0"
		return response

	@app.get("/healthz")
	def healthz():
		return jsonify({"status": "ok"})

	@app.get("/rag/status")
	def rag_status():
		result = app.config["RAG_INGESTION_RESULT"]
		return jsonify(
			{
				"status": "ok" if result is not None else "not_initialized",
				"ingestion": asdict(result) if result is not None else None,
			}
		)

	register_simple_chat_routes(app, app.config["SIMPLE_CHAT_SERVICE"])

	return app


def run_rag_setup() -> RagIngestionResult:
	logger.info("Starting RAG setup")
	import _env  # noqa: F401

	result = ingest_rag_documents()
	logger.info(
		"Finished RAG setup: configured=%s reused=%s prepared=%s",
		result.configured_count,
		result.reused_count,
		result.prepared_count,
	)
	return result


def sanity_check_rag_database(
	rag_docs_dir: str | Path = DEFAULT_RAG_DOCS_DIR,
	tables: RagTableNames = DEFAULT_RAG_TABLES,
) -> RagDatabaseSanityCheckResult:
	logger.info("Starting final RAG database sanity check")
	tables.validate()
	expected_documents = _load_expected_rag_documents(rag_docs_dir)
	actual_documents = _load_actual_rag_documents(tables)
	try:
		_validate_rag_database_documents(expected_documents, actual_documents)
	except Exception as exc:
		try_write_rag_log(
			"ERROR",
			"sanity_check.failed",
			{
				"rag_docs_dir": str(rag_docs_dir),
				"expected_documents": len(expected_documents),
				"actual_documents": len(actual_documents),
				"exception_type": type(exc).__name__,
				"exception_message": str(exc),
			},
			tables=tables,
			source=__name__,
		)
		raise

	result = RagDatabaseSanityCheckResult(
		expected_documents=len(expected_documents),
		actual_documents=len(actual_documents),
		total_chunks=sum(document.chunk_count for document in actual_documents),
		total_embeddings=sum(document.embedding_count for document in actual_documents),
	)
	logger.info(
		"Finished final RAG database sanity check: documents=%s chunks=%s embeddings=%s",
		result.actual_documents,
		result.total_chunks,
		result.total_embeddings,
	)
	try_write_rag_log(
		"INFO",
		"sanity_check.finished",
		asdict(result),
		tables=tables,
		source=__name__,
	)
	return result


def main() -> int:
	configure_logging()
	logger.info("Starting CARIS backend")
	try:
		rag_ingestion_result = run_rag_setup()
		sanity_check_rag_database()
		settings = load_server_settings()
		app = create_app(rag_ingestion_result)
		logger.info(
			"Starting Waitress server: host=%s port=%s threads=%s",
			settings.host,
			settings.port,
			settings.threads,
		)
		serve(app, host=settings.host, port=settings.port, threads=settings.threads)
	except Exception:
		logger.exception("CARIS backend failed")
		raise
	return 0


def _read_int_env(env_var: str, default: int) -> int:
	raw_value = os.environ.get(env_var)
	if raw_value is None or not raw_value.strip():
		return default
	try:
		value = int(raw_value)
	except ValueError as exc:
		raise EntrypointConfigError(f"{env_var} must be an integer") from exc
	if value < 1:
		raise EntrypointConfigError(f"{env_var} must be at least 1")
	return value


def _load_expected_rag_documents(
	rag_docs_dir: str | Path,
) -> tuple[_ExpectedRagDocument, ...]:
	return tuple(
		_ExpectedRagDocument(
			name=entry.name,
			filename=entry.filename,
			content_hash=hash_bytes(entry.source_path.read_bytes()),
		)
		for entry in load_manifest(rag_docs_dir)
	)


def _load_actual_rag_documents(
	tables: RagTableNames,
) -> tuple[_ActualRagDocument, ...]:
	with connect_rag() as conn:
		with conn.transaction():
			rows = conn.execute(
				sql.SQL(
					"""
					WITH chunk_embedding_counts AS (
						SELECT
							dc.dc_id,
							dc.source_doc_id,
							count(dce.dce_id) AS embedding_count,
							count(dce.dce_id) FILTER (WHERE dce.typ = 'direct') AS direct_count
						FROM {} dc
						LEFT JOIN {} dce ON dce.source_dc_id = dc.dc_id
						GROUP BY dc.dc_id, dc.source_doc_id
					)
					SELECT
						d.name,
						d.filename,
						d.content_hash,
						d.extractor_slug,
						d.emb_mod_slug,
						count(cec.dc_id) AS chunk_count,
						coalesce(sum(cec.embedding_count), 0) AS embedding_count,
						count(cec.dc_id) FILTER (WHERE cec.direct_count <> 1)
							AS chunks_with_invalid_direct_count
					FROM {} d
					LEFT JOIN chunk_embedding_counts cec ON cec.source_doc_id = d.doc_id
					GROUP BY
						d.doc_id,
						d.name,
						d.filename,
						d.content_hash,
						d.extractor_slug,
						d.emb_mod_slug
					ORDER BY d.name, d.filename
					"""
				).format(
					sql.Identifier(tables.document_chunks),
					sql.Identifier(tables.document_chunk_embeddings),
					sql.Identifier(tables.documents),
				)
			).fetchall()

	return tuple(
		_ActualRagDocument(
			name=row[0],
			filename=row[1],
			content_hash=row[2],
			extractor_slug=row[3],
			emb_mod_slug=row[4],
			chunk_count=int(row[5]),
			embedding_count=int(row[6]),
			chunks_with_invalid_direct_count=int(row[7]),
		)
		for row in rows
	)


def _validate_rag_database_documents(
	expected_documents: tuple[_ExpectedRagDocument, ...],
	actual_documents: tuple[_ActualRagDocument, ...],
) -> None:
	expected_by_pair = {
		(document.name, document.filename): document
		for document in expected_documents
	}
	actual_by_pair = {
		(document.name, document.filename): document
		for document in actual_documents
	}
	errors: list[str] = []

	if len(actual_by_pair) != len(actual_documents):
		errors.append("Duplicate RAG document rows are present")

	missing_pairs = set(expected_by_pair) - set(actual_by_pair)
	unexpected_pairs = set(actual_by_pair) - set(expected_by_pair)
	if missing_pairs:
		errors.append(f"Missing RAG document rows: {_format_pairs(missing_pairs)}")
	if unexpected_pairs:
		errors.append(f"Unexpected RAG document rows: {_format_pairs(unexpected_pairs)}")

	for pair, expected_document in expected_by_pair.items():
		actual_document = actual_by_pair.get(pair)
		if actual_document is None:
			continue
		if actual_document.content_hash != expected_document.content_hash:
			errors.append(f"RAG document hash mismatch: {_format_pair(pair)}")
		if actual_document.extractor_slug != EXTRACTOR_SLUG:
			errors.append(f"RAG document extractor slug mismatch: {_format_pair(pair)}")
		if actual_document.emb_mod_slug != EMBEDDING_MODEL_SLUG:
			errors.append(f"RAG document embedding model mismatch: {_format_pair(pair)}")
		if actual_document.chunk_count < 1:
			errors.append(f"RAG document has no chunks: {_format_pair(pair)}")
		if actual_document.chunks_with_invalid_direct_count != 0:
			errors.append(
				"RAG document has chunks without exactly one direct embedding: "
				f"{_format_pair(pair)}"
			)

	if errors:
		for error in errors:
			logger.error("RAG database sanity check failed: %s", error)
		raise RagDatabaseSanityCheckError("; ".join(errors))


def _format_pairs(pairs: set[tuple[str, str]]) -> str:
	return ", ".join(_format_pair(pair) for pair in sorted(pairs))


def _format_pair(pair: tuple[str, str]) -> str:
	name, filename = pair
	return f"{name!r} ({filename!r})"


if __name__ == "__main__":
	raise SystemExit(main())
