from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import sqlite3
import threading

import pytest

from backend.rag import (
	ChunkAugmentations,
	EXTRACTOR_SLUG,
	ManifestEntry,
	PAGE_INGESTION_INPUT_TEMPLATE_VERSION,
	PageIngestionCache,
	PageIngestionCacheError,
	PageIngestionCacheSchemaError,
	PageIngestionRequest,
	PageIngestionResult,
	PageIngestionSnippet,
	PdfPageText,
	PdfText,
	RenderedPdfPageImage,
	build_legacy_page_ingestion_cache_descriptor_json,
	build_page_ingestion_cache_descriptor_json,
	build_page_ingestion_cache_key,
	prepare_rag_document,
)
from constants import N_EMBD


def _image(
	page_number: int = 1,
	*,
	data: bytes | None = None,
) -> RenderedPdfPageImage:
	return RenderedPdfPageImage(
		page_number=page_number,
		mime_type="image/png",
		data=data if data is not None else f"page-{page_number}".encode(),
		width=1000,
		height=1400,
		scale=2.0,
	)


def _request(
	page_number: int = 1,
	*,
	text: str = "Extracted page text",
	image_data: bytes | None = None,
	source_pdf_hash: str = "a" * 64,
) -> PageIngestionRequest:
	return PageIngestionRequest(
		document_name="Synthetic Guide",
		filename="synthetic.pdf",
		source_pdf_sha3_256=source_pdf_hash,
		page=PdfPageText(page_number=page_number, text=text),
		image=_image(page_number, data=image_data),
	)


def _result(page_number: int = 1, *, label: str = "source") -> PageIngestionResult:
	return PageIngestionResult(
		page_number=page_number,
		snippets=(
			PageIngestionSnippet(
				content=f"{label} content",
				augmentations=ChunkAugmentations(
					questions=(f"What does {label} say?",),
					completions=(f"{label} says",),
					non_substantive=False,
				),
			),
		),
		non_substantive=False,
		uncertainties=(),
	)


def _entry_count(
	cache_path,
	table_name: str = "page_ingestion_results_v2",
) -> int:
	with sqlite3.connect(cache_path) as conn:
		row = conn.execute(
			f"SELECT count(*) FROM {table_name}"
		).fetchone()
	assert row is not None
	return int(row[0])


def _embedding_batch(texts):
	return tuple((float(idx),) * N_EMBD for idx, _text in enumerate(texts))


def _insert_legacy_result(cache_path, request, result) -> None:
	descriptor_json = build_legacy_page_ingestion_cache_descriptor_json(request)
	result_json = json.dumps(
		{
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
		},
		ensure_ascii=False,
		sort_keys=True,
		separators=(",", ":"),
	)
	with sqlite3.connect(cache_path) as conn:
		conn.execute(
			"""
			INSERT INTO page_ingestion_results (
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
				hashlib.sha3_256(descriptor_json.encode()).hexdigest(),
				hashlib.sha3_256(result_json.encode()).hexdigest(),
				descriptor_json,
				result_json,
				"2026-07-20T00:00:00+00:00",
				"test",
			),
		)


def test_page_cache_creates_file_and_reuses_valid_result_without_live_call(
	tmp_path,
) -> None:
	cache_path = tmp_path / "nested" / "rag.sqlite3"
	cache = PageIngestionCache(cache_path)
	request = _request()
	live_calls = 0
	events = []

	def live_ingester(_request):
		nonlocal live_calls
		live_calls += 1
		return _result()

	def observer(event, _request, details):
		events.append((event, dict(details)))

	first = cache.get_or_generate(
		request,
		live_ingester=live_ingester,
		event_observer=observer,
	)
	second = cache.get_or_generate(
		request,
		live_ingester=live_ingester,
		event_observer=observer,
	)

	assert cache_path.is_file()
	assert live_calls == 1
	assert first.result_source == "live"
	assert second.result_source == "cache"
	assert first.cache_key == second.cache_key == build_page_ingestion_cache_key(
		request
	)
	assert first.snippets == second.snippets
	assert _entry_count(cache_path) == 1
	assert [event for event, _details in events] == ["miss", "stored", "hit"]


def test_page_cache_key_uses_source_page_and_semantic_contract_only() -> None:
	base = _request()
	equivalent_requests = (
		replace(base, document_name="Other Guide"),
		replace(base, filename="other.pdf"),
		replace(base, page=replace(base.page, text="Different text")),
		replace(base, image=replace(base.image, data=b"different image")),
		replace(base, image=replace(base.image, width=999)),
		replace(base, image=replace(base.image, height=1399)),
	)
	assert {
		build_page_ingestion_cache_key(request)
		for request in (base,) + equivalent_requests
	} == {build_page_ingestion_cache_key(base)}
	assert build_page_ingestion_cache_key(
		replace(base, image=replace(base.image, scale=1.5))
	) != build_page_ingestion_cache_key(base)
	assert build_page_ingestion_cache_key(_request(page_number=2)) != (
		build_page_ingestion_cache_key(base)
	)
	assert build_page_ingestion_cache_key(
		replace(base, source_pdf_sha3_256="b" * 64)
	) != build_page_ingestion_cache_key(base)
	descriptor = json.loads(build_page_ingestion_cache_descriptor_json(base))
	assert descriptor["cache_key_version"] == 2
	assert descriptor["source_pdf_sha3_256"] == "a" * 64
	assert descriptor["physical_page_number"] == 1
	assert len(descriptor["semantic_contract_sha3_256"]) == 64
	assert set(descriptor) == {
		"cache_key_version",
		"source_pdf_sha3_256",
		"physical_page_number",
		"semantic_contract_sha3_256",
	}
	legacy_descriptor = json.loads(
		build_legacy_page_ingestion_cache_descriptor_json(base)
	)
	assert legacy_descriptor["cache_key_version"] == 1
	assert (
		f"input_template={PAGE_INGESTION_INPUT_TEMPLATE_VERSION}"
		in EXTRACTOR_SLUG
	)
	assert "input_template=" not in legacy_descriptor["extractor_slug"]
	assert legacy_descriptor["page"]["rendered_image"]["sha3_256"]


def test_page_cache_never_stores_failed_live_result(tmp_path) -> None:
	cache_path = tmp_path / "rag.sqlite3"
	cache = PageIngestionCache(cache_path)
	request = _request()

	def failing_ingester(_request):
		raise RuntimeError("live page failed")

	with pytest.raises(RuntimeError, match="live page failed"):
		cache.get_or_generate(request, live_ingester=failing_ingester)

	assert _entry_count(cache_path) == 0

	result = cache.get_or_generate(
		request,
		live_ingester=lambda _request: _result(),
	)
	assert result.result_source == "live"
	assert _entry_count(cache_path) == 1


def test_exact_legacy_result_promotes_to_portable_key_and_cross_render_reuses(
	tmp_path,
) -> None:
	cache_path = tmp_path / "rag.sqlite3"
	cache = PageIngestionCache(cache_path)
	request = _request()
	_insert_legacy_result(cache_path, request, _result())

	promoted = cache.promote_legacy_request(request)
	assert promoted is not None
	assert promoted.result.cache_key == build_page_ingestion_cache_key(request)

	platform_variant = replace(
		request,
		document_name="Renamed Guide",
		filename="renamed.pdf",
		page=replace(request.page, text="Platform-varied extracted text"),
		image=replace(
			request.image,
			data=b"platform-varied png",
			width=1001,
			height=1401,
		),
	)
	reused = cache.get_or_generate(
		platform_variant,
		live_ingester=lambda _request: pytest.fail("unexpected live call"),
	)

	assert reused.result_source == "cache"
	assert reused.snippets == _result().snippets
	changed_source = cache.get_or_generate(
		replace(
			request,
			source_pdf_sha3_256="b" * 64,
			image=replace(request.image, data=b"changed source image"),
		),
		live_ingester=lambda _request: _result(label="changed source"),
	)
	assert changed_source.result_source == "live"
	assert changed_source.snippets == _result(label="changed source").snippets
	assert _entry_count(cache_path, "page_ingestion_results") == 1
	assert _entry_count(cache_path) == 2


def test_concurrent_page_cache_misses_converge_on_one_valid_row(tmp_path) -> None:
	cache_path = tmp_path / "rag.sqlite3"
	caches = (PageIngestionCache(cache_path), PageIngestionCache(cache_path))
	request = _request()
	live_barrier = threading.Barrier(2)
	state_lock = threading.Lock()
	live_calls = 0
	events = []

	def live_ingester(_request):
		nonlocal live_calls
		with state_lock:
			live_calls += 1
			label = f"source {live_calls}"
		live_barrier.wait(timeout=5)
		return _result(label=label)

	def observer(event, _request, _details):
		with state_lock:
			events.append(event)

	with ThreadPoolExecutor(max_workers=2) as executor:
		futures = tuple(
			executor.submit(
				cache.get_or_generate,
				request,
				live_ingester=live_ingester,
				event_observer=observer,
			)
			for cache in caches
		)
		results = tuple(future.result(timeout=10) for future in futures)

	assert live_calls == 2
	assert _entry_count(cache_path) == 1
	assert sorted(result.result_source for result in results) == [
		"cache_race",
		"live",
	]
	assert results[0].snippets == results[1].snippets
	assert Counter(events) == Counter(
		{
			"miss": 2,
			"stored": 1,
			"race_reused": 1,
		}
	)


def test_page_cache_appends_recovery_after_invalid_entry_without_deleting_it(
	tmp_path,
) -> None:
	cache_path = tmp_path / "rag.sqlite3"
	cache = PageIngestionCache(cache_path)
	request = _request()
	cache.get_or_generate(request, live_ingester=lambda _request: _result())

	with sqlite3.connect(cache_path) as conn:
		conn.execute(
			"""
			UPDATE page_ingestion_results_v2
			SET result_json = '{}'
			WHERE entry_id = 1
			"""
		)

	live_calls = 0
	events = []

	def live_ingester(_request):
		nonlocal live_calls
		live_calls += 1
		return _result()

	recovered = cache.get_or_generate(
		request,
		live_ingester=live_ingester,
		event_observer=(
			lambda event, _request, _details: events.append(event)
		),
	)
	reused = cache.get_or_generate(
		request,
		live_ingester=live_ingester,
	)

	assert live_calls == 1
	assert recovered.result_source == "live"
	assert reused.result_source == "cache"
	assert _entry_count(cache_path) == 2
	assert events == ["invalid_entry", "miss", "stored"]


def test_page_cache_rejects_incompatible_schema_version(tmp_path) -> None:
	cache_path = tmp_path / "rag.sqlite3"
	PageIngestionCache(cache_path)
	with sqlite3.connect(cache_path) as conn:
		conn.execute(
			"""
			UPDATE rag_cache_metadata
			SET value = '999'
			WHERE key = 'schema_version'
			"""
		)

	with pytest.raises(
		PageIngestionCacheSchemaError,
		match="schema version is not supported",
	):
		PageIngestionCache(cache_path)


def test_cache_write_failure_after_live_call_is_not_retried(
	tmp_path,
	monkeypatch,
) -> None:
	cache = PageIngestionCache(tmp_path / "rag.sqlite3")
	source_path = tmp_path / "synthetic.pdf"
	source_path.write_bytes(b"synthetic pdf bytes")
	entry = ManifestEntry(
		name="Synthetic Guide",
		filename=source_path.name,
		source_path=source_path,
	)
	pdf_text = PdfText(
		filename=entry.filename,
		pages=(PdfPageText(page_number=1, text="page one"),),
		full_text="page one",
	)
	live_calls = 0
	retry_events = []
	cache_events = []

	def live_ingester(_request):
		nonlocal live_calls
		live_calls += 1
		return _result()

	def fail_store(*_args, **_kwargs):
		raise PageIngestionCacheError("cache write failed")

	monkeypatch.setattr(cache, "_store_or_reuse_valid_result", fail_store)

	with pytest.raises(PageIngestionCacheError, match="cache write failed"):
		prepare_rag_document(
			entry,
			direct_embedder=_embedding_batch,
			augmentation_embedder=_embedding_batch,
			pdf_text_extractor=lambda _path: pdf_text,
			pdf_page_counter=lambda _path: 1,
			page_renderer=lambda _path, page_number, _scale: _image(page_number),
			page_ingester=live_ingester,
			page_ingestion_cache=cache,
			page_ingestion_retry_observer=(
				lambda _request, attempt, attempts, exc: retry_events.append(
					(attempt, attempts, type(exc).__name__)
				)
			),
			page_ingestion_cache_event_observer=(
				lambda event, _request, _details: cache_events.append(event)
			),
		)

	assert live_calls == 1
	assert retry_events == [(1, 1, "PageIngestionCacheError")]
	assert cache_events == ["miss", "error"]
	assert _entry_count(cache.path) == 0


def test_successful_pages_survive_a_later_page_failure(tmp_path) -> None:
	cache = PageIngestionCache(tmp_path / "rag.sqlite3")
	source_path = tmp_path / "synthetic.pdf"
	source_path.write_bytes(b"synthetic pdf bytes")
	entry = ManifestEntry(
		name="Synthetic Guide",
		filename=source_path.name,
		source_path=source_path,
	)
	pdf_text = PdfText(
		filename=entry.filename,
		pages=(
			PdfPageText(page_number=1, text="page one"),
			PdfPageText(page_number=2, text="page two"),
		),
		full_text="page one\n\npage two",
	)
	live_calls = Counter()
	allow_page_two = False

	def live_ingester(request):
		nonlocal allow_page_two
		page_number = request.page.page_number
		live_calls[page_number] += 1
		if page_number == 2 and not allow_page_two:
			raise RuntimeError("page two failed")
		return _result(page_number, label=f"page {page_number}")

	options = {
		"direct_embedder": _embedding_batch,
		"augmentation_embedder": _embedding_batch,
		"pdf_text_extractor": lambda _path: pdf_text,
		"pdf_page_counter": lambda _path: 2,
		"page_renderer": lambda _path, page_number, _scale: _image(page_number),
		"page_ingester": live_ingester,
		"page_ingestion_cache": cache,
	}

	with pytest.raises(RuntimeError, match="page two failed"):
		prepare_rag_document(entry, **options)

	assert live_calls == Counter({2: 3, 1: 1})
	assert _entry_count(cache.path) == 1

	allow_page_two = True
	prepared = prepare_rag_document(entry, **options)

	assert prepared.document.chunks
	assert live_calls == Counter({2: 4, 1: 1})
	assert _entry_count(cache.path) == 2
