"""Startup orchestration for RAG document ingestion."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import logging
from pathlib import Path
import traceback

from psycopg import sql

from backend.rag.chunking import DocumentChunkDraft, new_rag_id
from backend.rag.db import (
	DEFAULT_RAG_TABLES,
	RagTableNames,
	initialize_rag_schema,
	replace_rag_documents,
	run_rag_transaction,
)
from backend.rag.documents import EXTRACTOR_SLUG, hash_bytes
from backend.rag.ingestion_cache import (
	DEFAULT_RAG_PAGE_CACHE_PATH,
	PageIngestionCache,
	PageIngestionCacheEventObserver,
)
from backend.rag.ingestion_contract import (
	PAGE_INGESTION_IMAGE_DETAIL,
	PAGE_INGESTION_PROMPT_VERSION,
)
from backend.rag.logs import try_write_rag_log
from backend.rag.manifest import DEFAULT_RAG_DOCS_DIR, ManifestEntry, load_manifest
from backend.rag.page_ingestion import (
	PageIngestionRequest,
	PageIngestionResult,
	generate_page_ingestion,
)
from backend.rag.preparation import PreparedRagDocument, prepare_rag_document
from config import EMBEDDING_MODEL_SLUG


RagDocumentPreparer = Callable[[ManifestEntry], PreparedRagDocument]
logger = logging.getLogger(__name__)


class IngestionError(Exception):
	"""Raised when startup RAG ingestion cannot complete safely."""


@dataclass(frozen=True)
class RagIngestionResult:
	configured_count: int
	reused_count: int
	prepared_count: int
	reused_filenames: tuple[str, ...]
	prepared_filenames: tuple[str, ...]


@dataclass(frozen=True)
class _ConfiguredSource:
	entry: ManifestEntry
	content_hash: str


@dataclass(frozen=True)
class _ExistingDocument:
	name: str
	filename: str
	content_hash: str
	extractor_slug: str
	emb_mod_slug: str
	chunk_count: int
	direct_embeddings_complete: bool
	augmented_generation_complete: bool
	augmented_embeddings_complete: bool


def ingest_rag_documents(
	rag_docs_dir: str | Path = DEFAULT_RAG_DOCS_DIR,
	tables: RagTableNames = DEFAULT_RAG_TABLES,
	preparer: RagDocumentPreparer = prepare_rag_document,
	*,
	page_ingestion_cache_path: str | Path = DEFAULT_RAG_PAGE_CACHE_PATH,
) -> RagIngestionResult:
	"""
	Bring database RAG contents into sync with the configured manifest.

	All configured sources are validated and compared against current database rows
	before any expensive preparation work starts. New or changed documents are fully
	prepared before the final replace/prune transaction begins.
	"""
	tables.validate()
	run_id = new_rag_id()
	logger.info("Starting RAG ingestion: rag_docs_dir=%s", rag_docs_dir)
	try:
		entries = load_manifest(rag_docs_dir)
		configured_sources = tuple(_read_configured_source(entry) for entry in entries)
		configured_pairs = tuple(
			(source.entry.name, source.entry.filename)
			for source in configured_sources
		)

		initialize_rag_schema(tables)
		try_write_rag_log(
			"INFO",
			"ingestion.started",
			{
				"rag_docs_dir": str(rag_docs_dir),
				"configured_count": len(configured_sources),
				"filenames": [source.entry.filename for source in configured_sources],
			},
			tables=tables,
			source=__name__,
			run_id=run_id,
		)
		existing_documents = _load_existing_documents(tables)
		logger.info(
			"Loaded RAG ingestion state: configured=%s existing=%s",
			len(configured_sources),
			len(existing_documents),
		)

		sources_to_prepare: list[_ConfiguredSource] = []
		reused_filenames: list[str] = []
		for source in configured_sources:
			if _source_is_current(source, existing_documents):
				reused_filenames.append(source.entry.filename)
			else:
				sources_to_prepare.append(source)

		logger.info(
			"RAG ingestion plan: reuse=%s prepare=%s",
			len(reused_filenames),
			len(sources_to_prepare),
		)
		try_write_rag_log(
			"INFO",
			"ingestion.plan",
			{
				"existing_count": len(existing_documents),
				"reused_count": len(reused_filenames),
				"prepared_count": len(sources_to_prepare),
				"reused_filenames": reused_filenames,
				"prepared_filenames": [
					source.entry.filename for source in sources_to_prepare
				],
			},
			tables=tables,
			source=__name__,
			run_id=run_id,
		)
		page_ingestion_cache = None
		if sources_to_prepare and preparer is prepare_rag_document:
			page_ingestion_cache = PageIngestionCache(page_ingestion_cache_path)
			cache_stats = page_ingestion_cache.statistics()
			logger.info(
				"Opened RAG page cache: path=%s schema=%s legacy_entries=%s "
				"canonical_entries=%s bytes=%s",
				cache_stats["cache_path"],
				cache_stats["schema_version"],
				cache_stats["legacy_entry_count"],
				cache_stats["canonical_entry_count"],
				cache_stats["file_bytes"],
			)
			try_write_rag_log(
				"INFO",
				"ingestion.page_cache.opened",
				cache_stats,
				tables=tables,
				source=__name__,
				run_id=run_id,
			)
		prepared_documents = tuple(
			_prepare_changed_source(
				source,
				preparer,
				tables=tables,
				run_id=run_id,
				page_ingestion_cache=page_ingestion_cache,
			)
			for source in sources_to_prepare
		)

		replace_rag_documents(prepared_documents, configured_pairs, tables)

		result = RagIngestionResult(
			configured_count=len(configured_sources),
			reused_count=len(reused_filenames),
			prepared_count=len(prepared_documents),
			reused_filenames=tuple(reused_filenames),
			prepared_filenames=tuple(
				prepared_document.document.filename
				for prepared_document in prepared_documents
			),
		)
		logger.info(
			"Finished RAG ingestion: configured=%s reused=%s prepared=%s",
			result.configured_count,
			result.reused_count,
			result.prepared_count,
		)
		try_write_rag_log(
			"INFO",
			"ingestion.finished",
			{
				"configured_count": result.configured_count,
				"reused_count": result.reused_count,
				"prepared_count": result.prepared_count,
				"reused_filenames": result.reused_filenames,
				"prepared_filenames": result.prepared_filenames,
			},
			tables=tables,
			source=__name__,
			run_id=run_id,
		)
		return result
	except Exception as exc:
		try_write_rag_log(
			"ERROR",
			"ingestion.failed",
			{
				"rag_docs_dir": str(rag_docs_dir),
				"exception_type": type(exc).__name__,
				"exception_message": str(exc),
				"traceback": traceback.format_exc(),
			},
			tables=tables,
			source=__name__,
			run_id=run_id,
		)
		raise


def _read_configured_source(entry: ManifestEntry) -> _ConfiguredSource:
	logger.debug("Hashing configured RAG source: filename=%s", entry.filename)
	return _ConfiguredSource(
		entry=entry,
		content_hash=hash_bytes(entry.source_path.read_bytes()),
	)


def _load_existing_documents(tables: RagTableNames) -> tuple[_ExistingDocument, ...]:
	tables.validate()
	logger.debug("Loading existing RAG documents")
	def _load(conn):
		return conn.execute(
			sql.SQL(
				"""
				SELECT
					d.name,
					d.filename,
					d.content_hash,
					d.extractor_slug,
					d.emb_mod_slug,
					count(dc.dc_id) AS chunk_count,
					coalesce(
						bool_and(coalesce(embedding_counts.direct_count, 0) = 1)
							FILTER (WHERE dc.dc_id IS NOT NULL),
						false
					) AS direct_embeddings_complete,
					coalesce(
						bool_and(dc.augmented_generation_completed)
							FILTER (WHERE dc.dc_id IS NOT NULL),
						false
					) AS augmented_generation_complete,
					coalesce(
						bool_and(coalesce(embedding_counts.augmented_count, 0) >= 1)
							FILTER (WHERE dc.dc_id IS NOT NULL),
						false
					) AS augmented_embeddings_complete
				FROM {} d
				LEFT JOIN {} dc ON dc.source_doc_id = d.doc_id
				LEFT JOIN (
					SELECT
						source_dc_id,
						count(*) FILTER (WHERE typ = 'direct') AS direct_count,
						count(*) FILTER (
							WHERE typ IN ('qa', 'completion')
						) AS augmented_count
					FROM {}
					GROUP BY source_dc_id
				) embedding_counts ON embedding_counts.source_dc_id = dc.dc_id
				WHERE d.deleted_at IS NULL
				GROUP BY
					d.doc_id,
					d.name,
					d.filename,
					d.content_hash,
					d.extractor_slug,
					d.emb_mod_slug
				"""
			).format(
				sql.Identifier(tables.documents),
				sql.Identifier(tables.document_chunks),
				sql.Identifier(tables.document_chunk_embeddings),
			)
		).fetchall()

	rows = run_rag_transaction(_load)

	return tuple(_ExistingDocument(*row) for row in rows)


def _source_is_current(
	source: _ConfiguredSource,
	existing_documents: Sequence[_ExistingDocument],
) -> bool:
	relevant_documents = tuple(
		existing_document
		for existing_document in existing_documents
		if existing_document.name == source.entry.name
		or existing_document.filename == source.entry.filename
	)
	if len(relevant_documents) != 1:
		return False

	existing_document = relevant_documents[0]
	return (
		existing_document.name == source.entry.name
		and existing_document.filename == source.entry.filename
		and existing_document.content_hash == source.content_hash
		and existing_document.extractor_slug == EXTRACTOR_SLUG
		and existing_document.emb_mod_slug == EMBEDDING_MODEL_SLUG
		and existing_document.chunk_count > 0
		and existing_document.direct_embeddings_complete
		and existing_document.augmented_generation_complete
		and existing_document.augmented_embeddings_complete
	)


def _prepare_changed_source(
	source: _ConfiguredSource,
	preparer: RagDocumentPreparer,
	*,
	tables: RagTableNames,
	run_id: str,
	page_ingestion_cache: PageIngestionCache | None,
) -> PreparedRagDocument:
	logger.info(
		"Preparing changed RAG source: name=%s filename=%s",
		source.entry.name,
		source.entry.filename,
	)
	if preparer is prepare_rag_document:
		if page_ingestion_cache is None:
			raise IngestionError(
				"Default RAG preparation requires a page-ingestion cache"
			)
		prepared_document = prepare_rag_document(
			source.entry,
			source_pdf_sha3_256=source.content_hash,
			page_ingester=generate_page_ingestion,
			page_ingestion_retry_observer=_make_page_ingestion_retry_observer(
				source,
				tables,
				run_id,
			),
			page_ingestion_completion_observer=(
				_make_page_ingestion_completion_observer(
					source,
					tables,
					run_id,
				)
			),
			augmented_embedding_retry_observer=(
				_make_augmented_embedding_retry_observer(
					source,
					tables,
					run_id,
				)
			),
			page_ingestion_cache=page_ingestion_cache,
			page_ingestion_cache_event_observer=(
				_make_page_ingestion_cache_event_observer(
					source,
					tables,
					run_id,
				)
			),
		)
	else:
		prepared_document = preparer(source.entry)
	if prepared_document.document.name != source.entry.name:
		raise IngestionError("Prepared document name does not match manifest entry")
	if prepared_document.document.filename != source.entry.filename:
		raise IngestionError("Prepared document filename does not match manifest entry")
	if prepared_document.document.content_hash != source.content_hash:
		raise IngestionError(
			f"Configured PDF changed during ingestion: {source.entry.filename}"
		)
	if prepared_document.document.extractor_slug != EXTRACTOR_SLUG:
		raise IngestionError("Prepared document extractor slug is not current")
	if prepared_document.document.emb_mod_slug != EMBEDDING_MODEL_SLUG:
		raise IngestionError("Prepared document embedding model slug is not current")
	logger.info("Prepared changed RAG source: filename=%s", source.entry.filename)
	return prepared_document


def _make_page_ingestion_retry_observer(
	source: _ConfiguredSource,
	tables: RagTableNames,
	run_id: str,
) -> Callable[[PageIngestionRequest, int, int, Exception], None]:
	def observer(
		request: PageIngestionRequest,
		attempt: int,
		attempts: int,
		exc: Exception,
	) -> None:
		is_final_attempt = attempt >= attempts
		try_write_rag_log(
			"ERROR" if is_final_attempt else "WARNING",
			(
				"ingestion.multimodal_page.failed"
				if is_final_attempt
				else "ingestion.multimodal_page.retrying"
			),
			{
				"name": source.entry.name,
				"filename": source.entry.filename,
				"page_number": request.page.page_number,
				"text_chars": len(request.page.text),
				"text_hash": hashlib.sha3_256(
					request.page.text.encode("utf-8")
				).hexdigest(),
				"image_bytes": len(request.image.data),
				"image_hash": hashlib.sha3_256(request.image.data).hexdigest(),
				"image_width": request.image.width,
				"image_height": request.image.height,
				"render_scale": request.image.scale,
				"image_detail": PAGE_INGESTION_IMAGE_DETAIL,
				"prompt_version": PAGE_INGESTION_PROMPT_VERSION,
				"attempt": attempt,
				"max_attempts": attempts,
				"exception_type": type(exc).__name__,
				"exception_message": str(exc),
			},
			tables=tables,
			source=__name__,
			run_id=run_id,
		)

	return observer


def _make_page_ingestion_completion_observer(
	source: _ConfiguredSource,
	tables: RagTableNames,
	run_id: str,
) -> Callable[[PageIngestionRequest, PageIngestionResult], None]:
	def observer(
		request: PageIngestionRequest,
		result: PageIngestionResult,
	) -> None:
		questions = sum(
			len(snippet.augmentations.questions)
			for snippet in result.snippets
		)
		completions = sum(
			len(snippet.augmentations.completions)
			for snippet in result.snippets
		)
		details = {
			"name": source.entry.name,
			"filename": source.entry.filename,
			"page_number": request.page.page_number,
			"text_chars": len(request.page.text),
			"text_hash": hashlib.sha3_256(
				request.page.text.encode("utf-8")
			).hexdigest(),
			"has_extractable_text": bool(request.page.text),
			"image_count": 1,
			"image_bytes": len(request.image.data),
			"image_hash": hashlib.sha3_256(request.image.data).hexdigest(),
			"image_mime_type": request.image.mime_type,
			"image_width": request.image.width,
			"image_height": request.image.height,
			"render_scale": request.image.scale,
			"image_detail": PAGE_INGESTION_IMAGE_DETAIL,
			"prompt_version": PAGE_INGESTION_PROMPT_VERSION,
			"result_source": result.result_source,
			"cache_key": result.cache_key,
			"snippet_count": len(result.snippets),
			"snippet_chars": sum(
				len(snippet.content) for snippet in result.snippets
			),
			"question_count": questions,
			"completion_count": completions,
			"non_substantive": result.non_substantive,
			"uncertainties": result.uncertainties,
		}
		if result.usage is not None:
			details["llm_usage"] = result.usage.as_details()
		try_write_rag_log(
			"WARNING" if result.uncertainties else "INFO",
			"ingestion.multimodal_page.finished",
			details,
			tables=tables,
			source=__name__,
			run_id=run_id,
		)

	return observer


def _make_page_ingestion_cache_event_observer(
	source: _ConfiguredSource,
	tables: RagTableNames,
	run_id: str,
) -> PageIngestionCacheEventObserver:
	def observer(
		event: str,
		request: PageIngestionRequest,
		event_details: Mapping[str, object],
	) -> None:
		details = {
			"name": source.entry.name,
			"filename": source.entry.filename,
			"page_number": request.page.page_number,
			"text_hash": hashlib.sha3_256(
				request.page.text.encode("utf-8")
			).hexdigest(),
			"image_hash": hashlib.sha3_256(request.image.data).hexdigest(),
			"prompt_version": PAGE_INGESTION_PROMPT_VERSION,
			**dict(event_details),
		}
		if event == "error":
			level = "ERROR"
		elif event == "invalid_entry":
			level = "WARNING"
		else:
			level = "INFO"
		try_write_rag_log(
			level,
			f"ingestion.page_cache.{event}",
			details,
			tables=tables,
			source=__name__,
			run_id=run_id,
		)

	return observer


def _make_augmented_embedding_retry_observer(
	source: _ConfiguredSource,
	tables: RagTableNames,
	run_id: str,
) -> Callable[[DocumentChunkDraft, int, int, Exception], None]:
	def observer(
		chunk: DocumentChunkDraft,
		attempt: int,
		attempts: int,
		exc: Exception,
	) -> None:
		is_final_attempt = attempt >= attempts
		try_write_rag_log(
			"ERROR" if is_final_attempt else "WARNING",
			(
				"ingestion.augmented_embedding.failed"
				if is_final_attempt
				else "ingestion.augmented_embedding.retrying"
			),
			{
				"name": source.entry.name,
				"filename": source.entry.filename,
				"dc_id": chunk.dc_id,
				"chunk_idx": chunk.chunk_idx,
				"chunk_chars": len(chunk.content),
				"content_hash": chunk.content_hash,
				"attempt": attempt,
				"max_attempts": attempts,
				"exception_type": type(exc).__name__,
				"exception_message": str(exc),
			},
			tables=tables,
			source=__name__,
			run_id=run_id,
		)

	return observer
