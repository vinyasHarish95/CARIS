"""Repository-portable, append-only cache for validated RAG page conversion."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import sqlite3
from typing import Any

from backend.llm import (
	RAG_INGESTION_REASONING_EFFORT,
	STORE_OUTPUTS_SERVER_SIDE,
	VERBOSITY,
)
from backend.rag.documents import EXTRACTOR_SLUG
from backend.rag.manifest import PROJECT_ROOT
from backend.rag.page_ingestion import (
	PageIngestionRequest,
	PageIngestionResult,
	PageIngestionValidationError,
	build_page_ingestion_call_spec,
	validate_page_ingestion_result,
)
from config import RAG_INGESTION_LLM_MODEL, RAG_INGESTION_SERVICE_TIER
from version import CARIS_VERSION


CACHE_KEY_VERSION: int = 1
CACHE_SCHEMA_VERSION: int = 1
CACHE_BUSY_TIMEOUT_MS: int = 30_000
DEFAULT_RAG_PAGE_CACHE_PATH: Path = PROJECT_ROOT / "cache" / "rag.sqlite3"
_METADATA_TABLE: str = "rag_cache_metadata"
_PAGE_RESULTS_TABLE: str = "page_ingestion_results"
_EXPECTED_METADATA_COLUMNS: tuple[str, ...] = ("key", "value")
_EXPECTED_PAGE_RESULT_COLUMNS: tuple[str, ...] = (
	"entry_id",
	"request_key",
	"result_hash",
	"request_descriptor_json",
	"result_json",
	"created_at",
	"caris_version",
)
logger = logging.getLogger(__name__)


LivePageIngester = Callable[[PageIngestionRequest], PageIngestionResult]
PageIngestionCacheEventObserver = Callable[
	[str, PageIngestionRequest, Mapping[str, object]],
	None,
]


class PageIngestionCacheError(Exception):
	"""Raised when the durable page cache cannot operate safely."""


class PageIngestionCacheSchemaError(PageIngestionCacheError):
	"""Raised when an existing cache has an incompatible schema."""


@dataclass(frozen=True)
class _CachedPageResult:
	entry_id: int
	result_hash: str
	result: PageIngestionResult


class PageIngestionCache:
	"""
	Store validated page results independently from any Postgres deployment.

	Result rows are append-only. Lookups revalidate the descriptor, response
	hash, JSON shape, and current page-result invariants before reuse. SQLite
	transactions are deliberately short and never span a live OpenAI call.
	"""

	def __init__(
		self,
		path: str | Path = DEFAULT_RAG_PAGE_CACHE_PATH,
	) -> None:
		self.path = Path(path)
		self._initialize()

	def get_or_generate(
		self,
		request: PageIngestionRequest,
		*,
		live_ingester: LivePageIngester,
		event_observer: PageIngestionCacheEventObserver | None = None,
	) -> PageIngestionResult:
		"""
		Return a validated cached result or generate and checkpoint one.

		A second process may populate the key while this process is making the
		live call. The post-call `BEGIN IMMEDIATE` transaction rechecks for a
		valid winner before inserting, so every later run converges on the first
		valid result without holding a file lock during network work.
		"""
		descriptor_json = build_page_ingestion_cache_descriptor_json(request)
		request_key = _sha3_text(descriptor_json)
		try:
			cached, invalid_count = self._lookup_valid_result(
				request,
				request_key=request_key,
				descriptor_json=descriptor_json,
			)
		except PageIngestionCacheError as exc:
			_notify_cache_error(
				event_observer,
				request,
				cache_path=self.path,
				cache_key=request_key,
				stage="lookup",
				exc=exc,
			)
			raise
		if invalid_count:
			_notify_event(
				event_observer,
				"invalid_entry",
				request,
				{
					"cache_path": str(self.path),
					"cache_key": request_key,
					"invalid_entry_count": invalid_count,
				},
			)
		if cached is not None:
			logger.info(
				"Reusing cached multimodal RAG page: filename=%s page=%s "
				"cache_key=%s",
				request.filename,
				request.page.page_number,
				request_key,
			)
			_notify_event(
				event_observer,
				"hit",
				request,
				{
					"cache_path": str(self.path),
					"cache_key": request_key,
					"entry_id": cached.entry_id,
					"result_hash": cached.result_hash,
				},
			)
			return cached.result

		logger.info(
			"RAG page cache miss: filename=%s page=%s cache_key=%s",
			request.filename,
			request.page.page_number,
			request_key,
		)
		_notify_event(
			event_observer,
			"miss",
			request,
			{
				"cache_path": str(self.path),
				"cache_key": request_key,
			},
		)
		live_result = _normalize_live_result(
			live_ingester(request),
			request=request,
			cache_key=request_key,
		)
		result_json = _serialize_page_result(live_result)
		result_hash = _sha3_text(result_json)
		try:
			selected, inserted = self._store_or_reuse_valid_result(
				request,
				request_key=request_key,
				descriptor_json=descriptor_json,
				live_result=live_result,
				result_json=result_json,
				result_hash=result_hash,
			)
		except PageIngestionCacheError as exc:
			_notify_cache_error(
				event_observer,
				request,
				cache_path=self.path,
				cache_key=request_key,
				stage="store",
				exc=exc,
			)
			raise
		if inserted:
			logger.info(
				"Stored multimodal RAG page in cache: filename=%s page=%s "
				"cache_key=%s result_hash=%s",
				request.filename,
				request.page.page_number,
				request_key,
				result_hash,
			)
			_notify_event(
				event_observer,
				"stored",
				request,
				{
					"cache_path": str(self.path),
					"cache_key": request_key,
					"entry_id": selected.entry_id,
					"result_hash": selected.result_hash,
				},
			)
			return selected.result

		# The live call still incurred usage even when another process won the
		# race. Carry that usage into this run's observability while using the
		# already-established canonical content.
		raced_result = replace(
			selected.result,
			usage=live_result.usage,
			result_source="cache_race",
			cache_key=request_key,
		)
		logger.info(
			"Reusing RAG page cached during live call: filename=%s page=%s "
			"cache_key=%s",
			request.filename,
			request.page.page_number,
			request_key,
		)
		_notify_event(
			event_observer,
			"race_reused",
			request,
			{
				"cache_path": str(self.path),
				"cache_key": request_key,
				"entry_id": selected.entry_id,
				"result_hash": selected.result_hash,
				"discarded_live_result_hash": result_hash,
			},
		)
		return raced_result

	def _initialize(self) -> None:
		try:
			self.path.parent.mkdir(parents=True, exist_ok=True)
			with closing(self._connect()) as conn:
				journal_mode_row = conn.execute("PRAGMA journal_mode = DELETE").fetchone()
				journal_mode = (
					str(journal_mode_row[0]).lower()
					if journal_mode_row is not None
					else ""
				)
				if journal_mode != "delete":
					raise PageIngestionCacheSchemaError(
						"RAG page cache must use SQLite DELETE journal mode"
					)
				conn.execute("BEGIN IMMEDIATE")
				try:
					conn.execute(
						f"""
						CREATE TABLE IF NOT EXISTS {_METADATA_TABLE} (
							key TEXT PRIMARY KEY,
							value TEXT NOT NULL
						) WITHOUT ROWID
						"""
					)
					conn.execute(
						f"""
						CREATE TABLE IF NOT EXISTS {_PAGE_RESULTS_TABLE} (
							entry_id INTEGER PRIMARY KEY,
							request_key TEXT NOT NULL CHECK (
								length(request_key) = 64
							),
							result_hash TEXT NOT NULL CHECK (
								length(result_hash) = 64
							),
							request_descriptor_json TEXT NOT NULL,
							result_json TEXT NOT NULL,
							created_at TEXT NOT NULL,
							caris_version TEXT NOT NULL CHECK (
								length(trim(caris_version)) > 0
							)
						)
						"""
					)
					conn.execute(
						f"""
						CREATE INDEX IF NOT EXISTS
							page_ingestion_results_request_key_idx
						ON {_PAGE_RESULTS_TABLE} (request_key, entry_id)
						"""
					)
					conn.execute(
						f"""
						INSERT OR IGNORE INTO {_METADATA_TABLE} (key, value)
						VALUES ('schema_version', ?)
						""",
						(str(CACHE_SCHEMA_VERSION),),
					)
					self._validate_schema(conn)
					conn.commit()
				except Exception:
					conn.rollback()
					raise
		except PageIngestionCacheError:
			raise
		except (OSError, sqlite3.Error) as exc:
			raise PageIngestionCacheError(
				f"Could not initialize RAG page cache at {self.path}: {exc}"
			) from exc

	def _validate_schema(self, conn: sqlite3.Connection) -> None:
		metadata_columns = tuple(
			str(row[1])
			for row in conn.execute(
				f"PRAGMA table_info({_METADATA_TABLE})"
			).fetchall()
		)
		page_result_columns = tuple(
			str(row[1])
			for row in conn.execute(
				f"PRAGMA table_info({_PAGE_RESULTS_TABLE})"
			).fetchall()
		)
		if metadata_columns != _EXPECTED_METADATA_COLUMNS:
			raise PageIngestionCacheSchemaError(
				"RAG page cache metadata table has an incompatible schema"
			)
		if page_result_columns != _EXPECTED_PAGE_RESULT_COLUMNS:
			raise PageIngestionCacheSchemaError(
				"RAG page cache result table has an incompatible schema"
			)
		version_row = conn.execute(
			f"""
			SELECT value
			FROM {_METADATA_TABLE}
			WHERE key = 'schema_version'
			"""
		).fetchone()
		if version_row is None or str(version_row[0]) != str(CACHE_SCHEMA_VERSION):
			raise PageIngestionCacheSchemaError(
				"RAG page cache schema version is not supported"
			)

	def _lookup_valid_result(
		self,
		request: PageIngestionRequest,
		*,
		request_key: str,
		descriptor_json: str,
	) -> tuple[_CachedPageResult | None, int]:
		try:
			with closing(self._connect()) as conn:
				conn.execute("BEGIN")
				try:
					result = _select_valid_result(
						conn,
						request,
						request_key=request_key,
						descriptor_json=descriptor_json,
					)
					conn.commit()
					return result
				except Exception:
					conn.rollback()
					raise
		except PageIngestionCacheError:
			raise
		except (OSError, sqlite3.Error) as exc:
			raise PageIngestionCacheError(
				f"Could not read RAG page cache at {self.path}: {exc}"
			) from exc

	def _store_or_reuse_valid_result(
		self,
		request: PageIngestionRequest,
		*,
		request_key: str,
		descriptor_json: str,
		live_result: PageIngestionResult,
		result_json: str,
		result_hash: str,
	) -> tuple[_CachedPageResult, bool]:
		try:
			with closing(self._connect()) as conn:
				conn.execute("BEGIN IMMEDIATE")
				try:
					existing, _invalid_count = _select_valid_result(
						conn,
						request,
						request_key=request_key,
						descriptor_json=descriptor_json,
					)
					if existing is not None:
						conn.commit()
						return existing, False
					cursor = conn.execute(
						f"""
						INSERT INTO {_PAGE_RESULTS_TABLE} (
							request_key,
							result_hash,
							request_descriptor_json,
							result_json,
							created_at,
							caris_version
						)
						VALUES (?, ?, ?, ?, ?, ?)
						""",
						(
							request_key,
							result_hash,
							descriptor_json,
							result_json,
							datetime.now(timezone.utc).isoformat(),
							CARIS_VERSION,
						),
					)
					entry_id = int(cursor.lastrowid)
					conn.commit()
					return (
						_CachedPageResult(
							entry_id=entry_id,
							result_hash=result_hash,
							result=live_result,
						),
						True,
					)
				except Exception:
					conn.rollback()
					raise
		except PageIngestionCacheError:
			raise
		except (OSError, sqlite3.Error) as exc:
			raise PageIngestionCacheError(
				f"Could not write RAG page cache at {self.path}: {exc}"
			) from exc

	def _connect(self) -> sqlite3.Connection:
		conn = sqlite3.connect(
			self.path,
			timeout=CACHE_BUSY_TIMEOUT_MS / 1000,
			isolation_level=None,
		)
		conn.execute(f"PRAGMA busy_timeout = {CACHE_BUSY_TIMEOUT_MS}")
		conn.execute("PRAGMA foreign_keys = ON")
		conn.execute("PRAGMA synchronous = FULL")
		return conn


def build_page_ingestion_cache_descriptor_json(
	request: PageIngestionRequest,
) -> str:
	"""Build the canonical descriptor whose SHA3-256 digest is the cache key."""
	call_spec = build_page_ingestion_call_spec(request)
	schema_json = _canonical_json(call_spec.schema)
	descriptor = {
		"cache_key_version": CACHE_KEY_VERSION,
		"extractor_slug": EXTRACTOR_SLUG,
		"page": {
			"document_name": request.document_name,
			"filename": request.filename,
			"physical_page_number": request.page.page_number,
			"pdf_text_layer_sha3_256": _sha3_text(request.page.text),
			"rendered_image": {
				"mime_type": request.image.mime_type,
				"sha3_256": _sha3_bytes(request.image.data),
				"width": request.image.width,
				"height": request.image.height,
				"scale": request.image.scale,
			},
		},
		"llm_call": {
			"api": "responses",
			"tier": "rag_ingestion",
			"model": RAG_INGESTION_LLM_MODEL,
			"stream": False,
			"reasoning_effort": RAG_INGESTION_REASONING_EFFORT,
			"reasoning_context": None,
			"include_encrypted_reasoning": False,
			"service_tier": RAG_INGESTION_SERVICE_TIER,
			"store": STORE_OUTPUTS_SERVER_SIDE,
			"text_verbosity": VERBOSITY,
			"text_format_type": "json_schema",
			"text_format_strict": True,
			"temperature": None,
			"top_p": None,
			"truncation": None,
			"schema_name": call_spec.schema_name,
			"schema_sha3_256": _sha3_text(schema_json),
			"instructions_sha3_256": _sha3_text(call_spec.instructions),
			"input_text_sha3_256": _sha3_text(call_spec.input_text),
			"max_output_tokens": call_spec.max_output_tokens,
			"image_detail": call_spec.image_detail,
		},
	}
	return _canonical_json(descriptor)


def build_page_ingestion_cache_key(request: PageIngestionRequest) -> str:
	"""Return the deterministic SHA3-256 key for one exact page request."""
	return _sha3_text(build_page_ingestion_cache_descriptor_json(request))


def _select_valid_result(
	conn: sqlite3.Connection,
	request: PageIngestionRequest,
	*,
	request_key: str,
	descriptor_json: str,
) -> tuple[_CachedPageResult | None, int]:
	rows = conn.execute(
		f"""
		SELECT
			entry_id,
			result_hash,
			request_descriptor_json,
			result_json
		FROM {_PAGE_RESULTS_TABLE}
		WHERE request_key = ?
		ORDER BY entry_id
		""",
		(request_key,),
	).fetchall()
	invalid_count = 0
	for entry_id, result_hash, stored_descriptor_json, result_json in rows:
		if stored_descriptor_json != descriptor_json:
			invalid_count += 1
			continue
		if not isinstance(result_json, str) or _sha3_text(result_json) != result_hash:
			invalid_count += 1
			continue
		try:
			raw_result = json.loads(result_json)
			result = validate_page_ingestion_result(
				raw_result,
				page_number=request.page.page_number,
			)
		except (json.JSONDecodeError, PageIngestionValidationError, TypeError):
			invalid_count += 1
			continue
		return (
			_CachedPageResult(
				entry_id=int(entry_id),
				result_hash=str(result_hash),
				result=replace(
					result,
					usage=None,
					result_source="cache",
					cache_key=request_key,
				),
			),
			invalid_count,
		)
	return None, invalid_count


def _normalize_live_result(
	result: PageIngestionResult,
	*,
	request: PageIngestionRequest,
	cache_key: str,
) -> PageIngestionResult:
	if not isinstance(result, PageIngestionResult):
		raise PageIngestionValidationError(
			"Live page ingester must return a PageIngestionResult"
		)
	if result.page_number != request.page.page_number:
		raise PageIngestionValidationError(
			"Live page-ingestion result does not match the requested page"
		)
	raw_result = _page_result_payload(result)
	validated = validate_page_ingestion_result(
		raw_result,
		page_number=request.page.page_number,
		usage=result.usage,
	)
	return replace(
		validated,
		result_source="live",
		cache_key=cache_key,
	)


def _serialize_page_result(result: PageIngestionResult) -> str:
	return _canonical_json(_page_result_payload(result))


def _page_result_payload(result: PageIngestionResult) -> dict[str, object]:
	return {
		"snippets": [
			{
				"content": snippet.content,
				"questions": list(snippet.augmentations.questions),
				"completions": list(snippet.augmentations.completions),
			}
			for snippet in result.snippets
		],
		"non_substantive": result.non_substantive,
		"uncertainties": list(result.uncertainties),
	}


def _canonical_json(value: Any) -> str:
	return json.dumps(
		value,
		ensure_ascii=False,
		sort_keys=True,
		separators=(",", ":"),
		allow_nan=False,
	)


def _sha3_text(value: str) -> str:
	return hashlib.sha3_256(value.encode("utf-8")).hexdigest()


def _sha3_bytes(value: bytes) -> str:
	return hashlib.sha3_256(value).hexdigest()


def _notify_event(
	observer: PageIngestionCacheEventObserver | None,
	event: str,
	request: PageIngestionRequest,
	details: Mapping[str, object],
) -> None:
	if observer is None:
		return
	try:
		observer(event, request, details)
	except Exception:
		logger.exception(
			"Failed RAG page-cache observer: filename=%s page=%s event=%s",
			request.filename,
			request.page.page_number,
			event,
		)


def _notify_cache_error(
	observer: PageIngestionCacheEventObserver | None,
	request: PageIngestionRequest,
	*,
	cache_path: Path,
	cache_key: str,
	stage: str,
	exc: PageIngestionCacheError,
) -> None:
	_notify_event(
		observer,
		"error",
		request,
		{
			"cache_path": str(cache_path),
			"cache_key": cache_key,
			"stage": stage,
			"exception_type": type(exc).__name__,
			"exception_message": str(exc),
		},
	)
