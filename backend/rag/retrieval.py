"""RAG retrieval helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import logging
import time
from typing import Any, Literal

from pgvector import Vector
from psycopg import sql
from psycopg.errors import InvalidRegularExpression, QueryCanceled

from backend.rag.db import DEFAULT_RAG_TABLES, RagTableNames, run_rag_transaction
from backend.rag.embeddings import Embedder, EmbeddingType, embed_texts
from backend.rag.logs import try_write_rag_log, user_input_log_details
from constants import MAX_RAG_RESULTS, N_EMBD


logger = logging.getLogger(__name__)
# Model-generated regexes should remain compact and must not inherit the
# deployment-wide 15-minute statement bound. PostgreSQL explicitly recommends
# a statement timeout for hostile or pathological regular expressions; two
# seconds is ample for CARIS' small configured corpus while keeping a bad
# pattern from blocking a chat worker.
MAX_TEXT_SEARCH_PATTERN_CHARS: int = 1_000
REGEX_TEXT_SEARCH_TIMEOUT_MS: int = 2_000
TextSearchMode = Literal["literal", "regex"]


class RetrievalError(Exception):
	"""Base exception for RAG retrieval failures."""


class RetrievalInputError(RetrievalError):
	"""Raised when retrieval input is invalid."""


class NeighborDirectionError(RetrievalInputError):
	"""Raised when an invalid neighbor direction is requested."""


class NeighborCorruptionError(RetrievalError):
	"""Raised when stored neighbor metadata violates same-document invariants."""


@dataclass(frozen=True)
class RetrievedDocument:
	doc_id: str
	emb_mod_slug: str
	extractor_slug: str
	name: str
	filename: str
	content_hash: str
	extracted_text_hash: str


@dataclass(frozen=True)
class RetrievedDocumentChunk:
	dc_id: str
	source_doc_id: str
	chunk_idx: int
	content: str
	content_hash: str
	page_start: int
	page_end: int
	above_dc_id: str | None
	below_dc_id: str | None


@dataclass(frozen=True)
class RetrievedChunk:
	chunk: RetrievedDocumentChunk
	document: RetrievedDocument
	score: float
	matched_embedding_type: EmbeddingType
	matched_text: str


@dataclass(frozen=True)
class RagRetrievalResult:
	results: list[RetrievedChunk]
	candidate_embedding_count: int
	unique_chunk_count: int
	embedding_duration_ms: float
	db_duration_ms: float
	duration_ms: float


@dataclass(frozen=True)
class TextMatchedChunk:
	chunk: RetrievedDocumentChunk
	document: RetrievedDocument


@dataclass(frozen=True)
class RagTextSearchResult:
	results: list[TextMatchedChunk]
	matched_chunk_count: int
	db_duration_ms: float
	duration_ms: float


@dataclass(frozen=True)
class _RetrievalQueryResult:
	results: list[RetrievedChunk]
	candidate_embedding_count: int
	unique_chunk_count: int


@dataclass(frozen=True)
class _NeighborLookupResult:
	chunk: RetrievedDocumentChunk | None
	outcome: str
	neighbor_dc_id: str | None = None
	level: str = "INFO"
	corrupt: bool = False


def find_similar_chunks(
	text: str,
	n_res: int,
	tables: RagTableNames = DEFAULT_RAG_TABLES,
	embedder: Embedder = embed_texts,
	*,
	document_name: str | None = None,
	document_filename: str | None = None,
) -> list[RetrievedChunk]:
	return find_similar_chunks_with_metrics(
		text,
		n_res,
		tables=tables,
		embedder=embedder,
		document_name=document_name,
		document_filename=document_filename,
	).results


def find_similar_chunks_with_metrics(
	text: str,
	n_res: int,
	tables: RagTableNames = DEFAULT_RAG_TABLES,
	embedder: Embedder = embed_texts,
	*,
	document_name: str | None = None,
	document_filename: str | None = None,
) -> RagRetrievalResult:
	"""
	Embed text, scan stored embeddings, and return the top unique chunks.

	Each stored embedding is scored before deduplicating by source chunk. The best
	matching embedding per chunk determines the returned score and matched text.
	Optional document filters restrict the scored corpus before ranking. The
	returned object also exposes retrieval metrics for per-turn observability.
	"""
	if not isinstance(text, str) or not text.strip():
		raise RetrievalInputError("text must be a non-empty string")
	if not isinstance(n_res, int) or not 1 <= n_res <= MAX_RAG_RESULTS:
		raise RetrievalInputError(f"n_res must be between 1 and {MAX_RAG_RESULTS}")
	document_name = _normalize_document_filter(document_name, "document_name")
	document_filename = _normalize_document_filter(
		document_filename,
		"document_filename",
	)
	_validate_document_filters(
		tables,
		document_name=document_name,
		document_filename=document_filename,
	)
	started_at = time.perf_counter()
	logger.info(
		"Running RAG retrieval: query_chars=%s n_res=%s document_name=%s document_filename=%s",
		len(text),
		n_res,
		document_name,
		document_filename,
	)
	embed_started_at = time.perf_counter()
	query_embedding = _embed_query(text, n_res, embedder)
	embedding_duration_ms = _elapsed_ms(embed_started_at)
	db_started_at = time.perf_counter()
	query_result = _load_top_retrieved_chunks(
		query_embedding,
		n_res,
		tables,
		document_name=document_name,
		document_filename=document_filename,
	)
	db_duration_ms = _elapsed_ms(db_started_at)
	duration_ms = _elapsed_ms(started_at)
	results = query_result.results
	logger.info(
		"Finished RAG retrieval: candidates=%s unique_chunks=%s returned=%s top_score=%s duration_ms=%.1f db_ms=%.1f embed_ms=%.1f",
		query_result.candidate_embedding_count,
		query_result.unique_chunk_count,
		len(results),
		results[0].score if results else None,
		duration_ms,
		db_duration_ms,
		embedding_duration_ms,
	)
	try_write_rag_log(
		"INFO",
		"retrieval.find_similar_chunks",
		{
			"query": user_input_log_details(text),
			"n_res": n_res,
			"document_name": _optional_user_input_log_details(document_name),
			"document_filename": _optional_user_input_log_details(document_filename),
			"candidate_embedding_count": query_result.candidate_embedding_count,
			"unique_chunk_count": query_result.unique_chunk_count,
			"returned_count": len(results),
			"top_score": results[0].score if results else None,
			"duration_ms": duration_ms,
			"embedding_duration_ms": embedding_duration_ms,
			"db_duration_ms": db_duration_ms,
			"results": [
				{
					"dc_id": result.chunk.dc_id,
					"document_name": result.document.name,
					"filename": result.document.filename,
					"page_start": result.chunk.page_start,
					"page_end": result.chunk.page_end,
					"score": result.score,
					"matched_embedding_type": result.matched_embedding_type,
					"matched_text": result.matched_text,
				}
				for result in results
			],
		},
		tables=tables,
		source=__name__,
	)
	return RagRetrievalResult(
		results=results,
		candidate_embedding_count=query_result.candidate_embedding_count,
		unique_chunk_count=query_result.unique_chunk_count,
		embedding_duration_ms=embedding_duration_ms,
		db_duration_ms=db_duration_ms,
		duration_ms=duration_ms,
	)


def find_chunks_by_text(
	pattern: str,
	n_res: int,
	tables: RagTableNames = DEFAULT_RAG_TABLES,
	*,
	search_mode: TextSearchMode = "literal",
	case_sensitive: bool = False,
	document_name: str | None = None,
	document_filename: str | None = None,
) -> RagTextSearchResult:
	"""Search canonical active chunk text without generating an embedding.

	`literal` performs a substring search. `regex` uses PostgreSQL advanced
	regular-expression syntax and is bounded by a short local statement timeout.
	Matches are ordered by document and chunk position, not by semantic relevance.
	"""
	if not isinstance(pattern, str) or not pattern.strip():
		raise RetrievalInputError("pattern must be a non-empty string")
	if len(pattern) > MAX_TEXT_SEARCH_PATTERN_CHARS:
		raise RetrievalInputError(
			"pattern must be no longer than "
			f"{MAX_TEXT_SEARCH_PATTERN_CHARS} characters"
		)
	if "\x00" in pattern:
		raise RetrievalInputError("pattern must not contain NUL characters")
	if isinstance(n_res, bool) or not isinstance(n_res, int) or not (
		1 <= n_res <= MAX_RAG_RESULTS
	):
		raise RetrievalInputError(f"n_res must be between 1 and {MAX_RAG_RESULTS}")
	if not isinstance(search_mode, str) or search_mode not in {"literal", "regex"}:
		raise RetrievalInputError("search_mode must be 'literal' or 'regex'")
	if not isinstance(case_sensitive, bool):
		raise RetrievalInputError("case_sensitive must be a boolean")
	document_name = _normalize_document_filter(document_name, "document_name")
	document_filename = _normalize_document_filter(
		document_filename,
		"document_filename",
	)
	_validate_document_filters(
		tables,
		document_name=document_name,
		document_filename=document_filename,
	)

	started_at = time.perf_counter()
	logger.info(
		"Running direct RAG text search: pattern_chars=%s search_mode=%s "
		"case_sensitive=%s n_res=%s document_name=%s document_filename=%s",
		len(pattern),
		search_mode,
		case_sensitive,
		n_res,
		document_name,
		document_filename,
	)
	db_started_at = time.perf_counter()
	try:
		results, matched_chunk_count = _load_text_matched_chunks(
			pattern,
			n_res,
			tables,
			search_mode=search_mode,
			case_sensitive=case_sensitive,
			document_name=document_name,
			document_filename=document_filename,
		)
	except InvalidRegularExpression as exc:
		raise RetrievalInputError(
			"pattern is not a valid PostgreSQL regular expression"
		) from exc
	except QueryCanceled as exc:
		if search_mode != "regex":
			raise
		raise RetrievalInputError(
			"regular-expression search exceeded its time limit; use a narrower pattern"
		) from exc
	db_duration_ms = _elapsed_ms(db_started_at)
	duration_ms = _elapsed_ms(started_at)
	logger.info(
		"Finished direct RAG text search: matched_chunks=%s returned=%s "
		"duration_ms=%.1f db_ms=%.1f",
		matched_chunk_count,
		len(results),
		duration_ms,
		db_duration_ms,
	)
	try_write_rag_log(
		"INFO",
		"retrieval.find_chunks_by_text",
		{
			"pattern": user_input_log_details(pattern),
			"search_mode": search_mode,
			"case_sensitive": case_sensitive,
			"n_res": n_res,
			"document_name": _optional_user_input_log_details(document_name),
			"document_filename": _optional_user_input_log_details(document_filename),
			"matched_chunk_count": matched_chunk_count,
			"returned_count": len(results),
			"duration_ms": duration_ms,
			"db_duration_ms": db_duration_ms,
			"results": [
				{
					"dc_id": result.chunk.dc_id,
					"document_name": result.document.name,
					"filename": result.document.filename,
					"page_start": result.chunk.page_start,
					"page_end": result.chunk.page_end,
				}
				for result in results
			],
		},
		tables=tables,
		source=__name__,
	)
	return RagTextSearchResult(
		results=results,
		matched_chunk_count=matched_chunk_count,
		db_duration_ms=db_duration_ms,
		duration_ms=duration_ms,
	)


def get_neighbor_chunk(
	dc_id: str,
	direction: Literal["above", "below"],
	tables: RagTableNames = DEFAULT_RAG_TABLES,
) -> RetrievedDocumentChunk | None:
	"""Return the adjacent chunk in the requested direction, if one exists."""
	if direction not in {"above", "below"}:
		raise NeighborDirectionError("direction must be 'above' or 'below'")
	if not isinstance(dc_id, str) or not dc_id.strip():
		raise RetrievalInputError("dc_id must be a non-empty string")

	tables.validate()
	neighbor_col = "above_dc_id" if direction == "above" else "below_dc_id"
	logger.info("Loading RAG neighbor chunk: dc_id=%s direction=%s", dc_id, direction)

	def _load(conn) -> _NeighborLookupResult:
		row = conn.execute(
			sql.SQL(
				"""
				SELECT
					dc.dc_id,
					dc.source_doc_id,
					dc.chunk_idx,
					dc.content,
					dc.content_hash,
					dc.page_start,
					dc.page_end,
					dc.above_dc_id,
					dc.below_dc_id,
					dc.{}
				FROM {} dc
				JOIN {} d ON d.doc_id = dc.source_doc_id
				WHERE dc.dc_id = %s
				AND d.deleted_at IS NULL
				"""
			).format(
				sql.Identifier(neighbor_col),
				sql.Identifier(tables.document_chunks),
				sql.Identifier(tables.documents),
			),
			(dc_id,),
		).fetchone()
		if row is None:
			return _NeighborLookupResult(None, "source_missing")

		source_chunk = _row_to_chunk(row[:9])
		neighbor_dc_id = row[9]
		if neighbor_dc_id is None:
			return _NeighborLookupResult(None, "neighbor_missing")

		neighbor_row = conn.execute(
			sql.SQL(
				"""
				SELECT
					dc.dc_id,
					dc.source_doc_id,
					dc.chunk_idx,
					dc.content,
					dc.content_hash,
					dc.page_start,
					dc.page_end,
					dc.above_dc_id,
					dc.below_dc_id
				FROM {} dc
				JOIN {} d ON d.doc_id = dc.source_doc_id
				WHERE dc.dc_id = %s
				AND d.deleted_at IS NULL
				"""
			).format(
				sql.Identifier(tables.document_chunks),
				sql.Identifier(tables.documents),
			),
			(neighbor_dc_id,),
		).fetchone()
		if neighbor_row is None:
			return _NeighborLookupResult(None, "neighbor_unresolved", neighbor_dc_id)

		neighbor_chunk = _row_to_chunk(neighbor_row)
		if neighbor_chunk.source_doc_id != source_chunk.source_doc_id:
			return _NeighborLookupResult(
				None,
				"neighbor_corrupt",
				neighbor_dc_id,
				level="ERROR",
				corrupt=True,
			)
		return _NeighborLookupResult(neighbor_chunk, "found", neighbor_dc_id)

	lookup = run_rag_transaction(_load)
	if lookup.outcome == "source_missing":
		logger.info("RAG source chunk not found for neighbor lookup: dc_id=%s", dc_id)
	elif lookup.outcome == "neighbor_missing":
		logger.info("RAG chunk has no neighbor: dc_id=%s direction=%s", dc_id, direction)
	elif lookup.outcome == "neighbor_unresolved":
		logger.warning(
			"RAG neighbor ID does not resolve: dc_id=%s neighbor_dc_id=%s",
			dc_id,
			lookup.neighbor_dc_id,
		)
	elif lookup.outcome == "neighbor_corrupt":
		logger.error(
			"RAG neighbor corruption: dc_id=%s neighbor_dc_id=%s",
			dc_id,
			lookup.neighbor_dc_id,
		)
	else:
		logger.info(
			"Loaded RAG neighbor chunk: dc_id=%s neighbor_dc_id=%s direction=%s",
			dc_id,
			lookup.neighbor_dc_id,
			direction,
		)
	_log_neighbor_lookup(
		tables,
		dc_id,
		direction,
		lookup.outcome,
		lookup.neighbor_dc_id,
		level=lookup.level,
	)
	if lookup.corrupt:
		raise NeighborCorruptionError(
			"Stored neighbor points to a chunk from another document"
		)
	return lookup.chunk


def _normalize_document_filter(value: str | None, field_name: str) -> str | None:
	if value is None:
		return None
	if not isinstance(value, str) or not value.strip():
		raise RetrievalInputError(f"{field_name} must be a non-empty string or None")
	value = value.strip()
	if value.lower() == "null":
		raise RetrievalInputError(f"{field_name} must use JSON null, not string 'null'")
	return value


def _optional_user_input_log_details(value: str | None) -> dict[str, Any] | None:
	return user_input_log_details(value) if value is not None else None


def _validate_document_filters(
	tables: RagTableNames,
	*,
	document_name: str | None,
	document_filename: str | None,
) -> None:
	"""Fail before embedding when an exact active-document filter matches nothing."""
	if document_name is None and document_filename is None:
		return

	tables.validate()
	clauses: list[sql.Composable] = [sql.SQL("deleted_at IS NULL")]
	params: list[str] = []
	if document_name is not None:
		clauses.append(sql.SQL("name = %s"))
		params.append(document_name)
	if document_filename is not None:
		clauses.append(sql.SQL("filename = %s"))
		params.append(document_filename)

	def _load(conn) -> bool:
		return conn.execute(
			sql.SQL("SELECT EXISTS (SELECT 1 FROM {} WHERE {})").format(
				sql.Identifier(tables.documents),
				sql.SQL(" AND ").join(clauses),
			),
			params,
		).fetchone()[0]

	if run_rag_transaction(_load):
		return
	if document_name is not None and document_filename is not None:
		raise RetrievalInputError(
			"document_name and document_filename do not match the same active document"
		)
	field_name = "document_name" if document_name is not None else "document_filename"
	raise RetrievalInputError(f"{field_name} does not match any active document")


def _embed_query(text: str, n_res: int, embedder: Embedder) -> tuple[float, ...]:
	embeddings = embedder((text,))
	if len(embeddings) != 1:
		raise RetrievalError(f"Expected one query embedding, got {len(embeddings)}")
	return _coerce_embedding(embeddings[0])


def _load_top_retrieved_chunks(
	query_embedding: tuple[float, ...],
	n_res: int,
	tables: RagTableNames,
	*,
	document_name: str | None,
	document_filename: str | None,
) -> _RetrievalQueryResult:
	tables.validate()
	filter_clauses: list[sql.Composable] = [sql.SQL("d_filter.deleted_at IS NULL")]
	params: list[Any] = [Vector(query_embedding)]
	if document_name is not None:
		filter_clauses.append(sql.SQL("d_filter.name = %s"))
		params.append(document_name)
	if document_filename is not None:
		filter_clauses.append(sql.SQL("d_filter.filename = %s"))
		params.append(document_filename)
	where_clause = (
		sql.SQL("WHERE ") + sql.SQL(" AND ").join(filter_clauses)
		if filter_clauses
		else sql.SQL("")
	)
	params.append(n_res)
	def _load(conn):
		return conn.execute(
			sql.SQL(
				"""
				WITH scored_embeddings AS (
					SELECT
						dce.dce_id,
						dce.source_dc_id,
						dce.typ,
						dce.embedded_text,
						dce.embedding <=> %s AS distance
					FROM {} dce
					JOIN {} dc_filter ON dc_filter.dc_id = dce.source_dc_id
					JOIN {} d_filter ON d_filter.doc_id = dc_filter.source_doc_id
					{}
				),
				candidate_counts AS (
					SELECT count(*) AS candidate_embedding_count
					FROM scored_embeddings
				),
				best_embedding_per_chunk AS (
					SELECT DISTINCT ON (source_dc_id)
						source_dc_id,
						dce_id,
						typ,
						embedded_text,
						distance
					FROM scored_embeddings
					ORDER BY source_dc_id, distance ASC, dce_id ASC
				),
				best_chunks AS (
					SELECT
						*,
						count(*) OVER () AS unique_chunk_count
					FROM best_embedding_per_chunk
				)
				SELECT
					d.doc_id,
					d.emb_mod_slug,
					d.extractor_slug,
					d.name,
					d.filename,
					d.content_hash,
					d.extracted_text_hash,
					dc.dc_id,
					source_doc_id,
					chunk_idx,
					content,
					dc.content_hash AS chunk_content_hash,
					page_start,
					page_end,
					above_dc_id,
					below_dc_id,
					1 - distance AS score,
					typ,
					embedded_text,
					candidate_embedding_count,
					unique_chunk_count
				FROM best_chunks
				CROSS JOIN candidate_counts
				JOIN {} dc ON dc.dc_id = best_chunks.source_dc_id
				JOIN {} d ON d.doc_id = dc.source_doc_id
				ORDER BY distance ASC, d.doc_id ASC, dc.chunk_idx ASC
				LIMIT %s
				"""
			).format(
				sql.Identifier(tables.document_chunk_embeddings),
				sql.Identifier(tables.document_chunks),
				sql.Identifier(tables.documents),
				where_clause,
				sql.Identifier(tables.document_chunks),
				sql.Identifier(tables.documents),
			),
			params,
		).fetchall()

	rows = run_rag_transaction(_load)

	results = [_row_to_retrieved_chunk(row) for row in rows]
	candidate_embedding_count = int(rows[0][19]) if rows else 0
	unique_chunk_count = int(rows[0][20]) if rows else 0
	logger.debug(
		"Loaded RAG retrieval results: candidates=%s unique_chunks=%s returned=%s",
		candidate_embedding_count,
		unique_chunk_count,
		len(results),
	)
	return _RetrievalQueryResult(
		results=results,
		candidate_embedding_count=candidate_embedding_count,
		unique_chunk_count=unique_chunk_count,
	)


def _load_text_matched_chunks(
	pattern: str,
	n_res: int,
	tables: RagTableNames,
	*,
	search_mode: TextSearchMode,
	case_sensitive: bool,
	document_name: str | None,
	document_filename: str | None,
) -> tuple[list[TextMatchedChunk], int]:
	tables.validate()
	filter_clauses: list[sql.Composable] = [sql.SQL("d.deleted_at IS NULL")]
	params: list[Any] = []
	if search_mode == "literal":
		if case_sensitive:
			match_clause = sql.SQL("strpos(dc.content, %s) > 0")
		else:
			match_clause = sql.SQL("strpos(lower(dc.content), lower(%s)) > 0")
	else:
		match_clause = sql.SQL("dc.content {} %s").format(
			sql.SQL("~" if case_sensitive else "~*")
		)
	filter_clauses.append(match_clause)
	params.append(pattern)
	if document_name is not None:
		filter_clauses.append(sql.SQL("d.name = %s"))
		params.append(document_name)
	if document_filename is not None:
		filter_clauses.append(sql.SQL("d.filename = %s"))
		params.append(document_filename)
	params.append(n_res)

	def _load(conn):
		if search_mode == "regex":
			conn.execute(
				"SELECT set_config('statement_timeout', %s, true)",
				(f"{REGEX_TEXT_SEARCH_TIMEOUT_MS}ms",),
			)
		return conn.execute(
			sql.SQL(
				"""
				WITH matching_chunks AS (
					SELECT
						d.doc_id,
						d.emb_mod_slug,
						d.extractor_slug,
						d.name,
						d.filename,
						d.content_hash,
						d.extracted_text_hash,
						dc.dc_id,
						dc.source_doc_id,
						dc.chunk_idx,
						dc.content,
						dc.content_hash AS chunk_content_hash,
						dc.page_start,
						dc.page_end,
						dc.above_dc_id,
						dc.below_dc_id,
						count(*) OVER () AS matched_chunk_count
					FROM {} dc
					JOIN {} d ON d.doc_id = dc.source_doc_id
					WHERE {}
				)
				SELECT *
				FROM matching_chunks
				ORDER BY name ASC, filename ASC, chunk_idx ASC, dc_id ASC
				LIMIT %s
				"""
			).format(
				sql.Identifier(tables.document_chunks),
				sql.Identifier(tables.documents),
				sql.SQL(" AND ").join(filter_clauses),
			),
			params,
		).fetchall()

	rows = run_rag_transaction(_load)
	return (
		[_row_to_text_matched_chunk(row) for row in rows],
		int(rows[0][16]) if rows else 0,
	)


def _elapsed_ms(started_at: float) -> float:
	return (time.perf_counter() - started_at) * 1000


def _row_to_retrieved_chunk(row) -> RetrievedChunk:
	typ = row[17]
	if typ not in {"direct", "qa", "completion"}:
		raise RetrievalError(f"Unexpected embedding type: {typ}")

	document = RetrievedDocument(
		doc_id=row[0],
		emb_mod_slug=row[1],
		extractor_slug=row[2],
		name=row[3],
		filename=row[4],
		content_hash=row[5],
		extracted_text_hash=row[6],
	)
	chunk = RetrievedDocumentChunk(
		dc_id=row[7],
		source_doc_id=row[8],
		chunk_idx=row[9],
		content=row[10],
		content_hash=row[11],
		page_start=row[12],
		page_end=row[13],
		above_dc_id=row[14],
		below_dc_id=row[15],
	)
	return RetrievedChunk(
		chunk=chunk,
		document=document,
		score=float(row[16]),
		matched_embedding_type=typ,
		matched_text=row[18],
	)


def _row_to_text_matched_chunk(row) -> TextMatchedChunk:
	return TextMatchedChunk(
		document=RetrievedDocument(
			doc_id=row[0],
			emb_mod_slug=row[1],
			extractor_slug=row[2],
			name=row[3],
			filename=row[4],
			content_hash=row[5],
			extracted_text_hash=row[6],
		),
		chunk=_row_to_chunk(row[7:16]),
	)


def _row_to_chunk(row) -> RetrievedDocumentChunk:
	return RetrievedDocumentChunk(
		dc_id=row[0],
		source_doc_id=row[1],
		chunk_idx=row[2],
		content=row[3],
		content_hash=row[4],
		page_start=row[5],
		page_end=row[6],
		above_dc_id=row[7],
		below_dc_id=row[8],
	)


def _coerce_embedding(embedding: Sequence[float]) -> tuple[float, ...]:
	if hasattr(embedding, "to_list"):
		embedding = embedding.to_list() # type: ignore
	coerced = tuple(float(value) for value in embedding)
	if len(coerced) != N_EMBD:
		raise RetrievalError(f"Expected embedding dimension {N_EMBD}, got {len(coerced)}")
	return coerced


def _log_neighbor_lookup(
	tables: RagTableNames,
	dc_id: str,
	direction: str,
	outcome: str,
	neighbor_dc_id: str | None = None,
	level: str = "INFO",
) -> None:
	try_write_rag_log(
		level,  # type: ignore[arg-type]
		"retrieval.get_neighbor_chunk",
		{
			"dc_id": dc_id,
			"direction": direction,
			"outcome": outcome,
			"neighbor_dc_id": neighbor_dc_id,
		},
		tables=tables,
		source=__name__,
	)
