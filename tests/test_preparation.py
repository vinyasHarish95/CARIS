from dataclasses import replace
import threading
import time

import pytest

from backend.rag import (
	ChunkAugmentations,
	DocumentChunkEmbeddingDraft,
	EmptyChunksError,
	ManifestEntry,
	PageIngestionResult,
	PageIngestionSnippet,
	PdfPageText,
	PdfText,
	PreparationError,
	RenderedPdfPageImage,
	hash_bytes,
	prepare_rag_document,
	validate_prepared_rag_document,
)
from constants import N_EMBD


def _embedding(value: float = 0.0) -> tuple[float, ...]:
	return (value,) * N_EMBD


def _direct_embedder(texts):
	return tuple(_embedding(float(idx)) for idx, _text in enumerate(texts))


def _augmentation_embedder(texts):
	return tuple(_embedding(float(idx + 100)) for idx, _text in enumerate(texts))


def _entry(tmp_path) -> ManifestEntry:
	source_path = tmp_path / "synthetic.pdf"
	source_path.write_bytes(b"synthetic pdf bytes")
	return ManifestEntry(
		name="Synthetic Guide",
		filename=source_path.name,
		source_path=source_path,
	)


def _pdf_text() -> PdfText:
	return PdfText(
		filename="synthetic.pdf",
		pages=(
			PdfPageText(page_number=1, text="Extracted page one"),
			PdfPageText(page_number=2, text=""),
		),
		full_text="Extracted page one\n\n",
	)


def _image(page_number: int) -> RenderedPdfPageImage:
	return RenderedPdfPageImage(
		page_number=page_number,
		mime_type="image/png",
		data=f"page-{page_number}".encode(),
		width=1000,
		height=1400,
		scale=2.0,
	)


def _augmentations(label: str) -> ChunkAugmentations:
	return ChunkAugmentations(
		questions=(f"What does {label} say?",),
		completions=(f"{label} says",),
		non_substantive=False,
	)


def _page_result(page_number: int) -> PageIngestionResult:
	snippet_count = 2 if page_number == 1 else 1
	return PageIngestionResult(
		page_number=page_number,
		snippets=tuple(
			PageIngestionSnippet(
				content=f"Page {page_number} source snippet {idx}",
				augmentations=_augmentations(f"page {page_number} snippet {idx}"),
			)
			for idx in range(snippet_count)
		),
		non_substantive=False,
		uncertainties=(),
	)


def _prepare(entry, **overrides):
	options = {
		"direct_embedder": _direct_embedder,
		"augmentation_embedder": _augmentation_embedder,
		"pdf_text_extractor": lambda _path: _pdf_text(),
		"pdf_page_counter": lambda _path: 2,
		"page_renderer": lambda _path, page_number, _scale: _image(page_number),
		"page_ingester": lambda request: _page_result(request.page.page_number),
	}
	options.update(overrides)
	return prepare_rag_document(entry, **options)


def test_prepare_rag_document_processes_every_page_once_and_builds_embeddings(
	tmp_path,
) -> None:
	entry = _entry(tmp_path)
	render_calls = []
	ingestion_calls = []

	def renderer(path, page_number, scale):
		render_calls.append((path, page_number, scale))
		return _image(page_number)

	def ingester(request):
		ingestion_calls.append(
			(
				request.page.page_number,
				request.page.text,
				request.image.data,
				request.source_pdf_sha3_256,
			)
		)
		return _page_result(request.page.page_number)

	prepared = _prepare(
		entry,
		page_renderer=renderer,
		page_ingester=ingester,
	)
	expected_source_hash = hash_bytes(b"synthetic pdf bytes")

	assert render_calls == [
		(entry.source_path, 1, 2.0),
		(entry.source_path, 2, 2.0),
	]
	assert ingestion_calls == [
		(1, "Extracted page one", b"page-1", expected_source_hash),
		(2, "", b"page-2", expected_source_hash),
	]
	assert [chunk.page_start for chunk in prepared.document.chunks] == [1, 1, 2]
	assert len(prepared.direct_embeddings) == 3
	assert len(prepared.augmented_embeddings) == 6
	assert {embedding.typ for embedding in prepared.direct_embeddings} == {"direct"}
	assert {embedding.typ for embedding in prepared.augmented_embeddings} == {
		"qa",
		"completion",
	}


def test_prepare_rag_document_rejects_supplied_source_hash_mismatch(
	tmp_path,
) -> None:
	entry = _entry(tmp_path)

	with pytest.raises(PreparationError, match="changed before preparation"):
		_prepare(
			entry,
			source_pdf_sha3_256="0" * 64,
			pdf_page_counter=lambda _path: pytest.fail(
				"page work must not begin after a source-hash mismatch"
			),
		)


def test_prepare_rag_document_rejects_source_mutation_before_embeddings(
	tmp_path,
) -> None:
	entry = _entry(tmp_path)

	def mutating_ingester(request):
		entry.source_path.write_bytes(b"changed during preparation")
		return _page_result(request.page.page_number)

	with pytest.raises(PreparationError, match="changed during preparation"):
		_prepare(
			entry,
			page_ingester=mutating_ingester,
			direct_embedder=lambda _texts: pytest.fail(
				"embedding must not begin for mixed source revisions"
			),
		)


def test_prepare_rag_document_ingests_pdfium_pages_missing_from_text_layer(
	tmp_path,
) -> None:
	entry = _entry(tmp_path)
	rendered_pages = []
	ingested_text = []

	def one_page_text(_path):
		return PdfText(
			filename=entry.filename,
			pages=(PdfPageText(page_number=1, text="first text layer"),),
			full_text="first text layer",
		)

	def renderer(_path, page_number, _scale):
		rendered_pages.append(page_number)
		return _image(page_number)

	def ingester(request):
		ingested_text.append((request.page.page_number, request.page.text))
		return _page_result(request.page.page_number)

	prepared = _prepare(
		entry,
		pdf_text_extractor=one_page_text,
		pdf_page_counter=lambda _path: 3,
		page_renderer=renderer,
		page_ingester=ingester,
	)

	assert rendered_pages == [1, 2, 3]
	assert ingested_text == [
		(1, "first text layer"),
		(2, ""),
		(3, ""),
	]
	assert prepared.document.pdf_text.full_text == "first text layer\n\n\n\n"
	assert {chunk.page_start for chunk in prepared.document.chunks} == {1, 2, 3}


def test_prepare_rag_document_ingests_pages_when_pdfminer_returns_no_layouts(
	tmp_path,
) -> None:
	entry = _entry(tmp_path)
	rendered_pages = []
	ingested_text = []

	def empty_text(_path):
		return PdfText(filename=entry.filename, pages=(), full_text="")

	def renderer(_path, page_number, _scale):
		rendered_pages.append(page_number)
		return _image(page_number)

	def ingester(request):
		ingested_text.append((request.page.page_number, request.page.text))
		return _page_result(request.page.page_number)

	prepared = _prepare(
		entry,
		pdf_text_extractor=empty_text,
		pdf_page_counter=lambda _path: 2,
		page_renderer=renderer,
		page_ingester=ingester,
	)

	assert rendered_pages == [1, 2]
	assert ingested_text == [(1, ""), (2, "")]
	assert prepared.document.pdf_text.full_text == "\n\n"
	assert {chunk.page_start for chunk in prepared.document.chunks} == {1, 2}


def test_prepare_rag_document_rejects_text_page_outside_pdfium_page_set(
	tmp_path,
) -> None:
	entry = _entry(tmp_path)

	with pytest.raises(PreparationError, match="outside the physical PDF"):
		_prepare(
			entry,
			pdf_page_counter=lambda _path: 1,
		)


def test_prepare_rag_document_retries_page_llm_without_rerendering(tmp_path) -> None:
	entry = _entry(tmp_path)
	render_calls = 0
	ingestion_calls = 0
	retry_events = []
	completion_pages = []

	def renderer(_path, page_number, _scale):
		nonlocal render_calls
		render_calls += 1
		return _image(page_number)

	def ingester(request):
		nonlocal ingestion_calls
		ingestion_calls += 1
		if request.page.page_number == 1 and ingestion_calls < 3:
			raise RuntimeError("flaky page conversion")
		return _page_result(request.page.page_number)

	prepared = _prepare(
		entry,
		page_renderer=renderer,
		page_ingester=ingester,
		page_ingestion_retry_observer=(
			lambda request, attempt, attempts, exc: retry_events.append(
				(request.page.page_number, attempt, attempts, type(exc).__name__)
			)
		),
		page_ingestion_completion_observer=(
			lambda request, _result: completion_pages.append(
				request.page.page_number
			)
		),
	)

	assert prepared.document.chunks
	assert render_calls == 2
	assert ingestion_calls == 4
	assert retry_events == [
		(1, 1, 3, "RuntimeError"),
		(1, 2, 3, "RuntimeError"),
	]
	assert completion_pages == [1, 2]


def test_augmented_embedding_retry_does_not_repeat_page_llm(tmp_path) -> None:
	entry = _entry(tmp_path)
	page_calls = 0
	embedding_calls = 0
	retry_events = []

	def one_page_text(_path):
		return PdfText(
			filename=entry.filename,
			pages=(PdfPageText(page_number=1, text="text"),),
			full_text="text",
		)

	def ingester(request):
		nonlocal page_calls
		page_calls += 1
		return PageIngestionResult(
			page_number=1,
			snippets=(
				PageIngestionSnippet("source", _augmentations("source")),
			),
			non_substantive=False,
			uncertainties=(),
		)

	def flaky_embedder(texts):
		nonlocal embedding_calls
		embedding_calls += 1
		if embedding_calls < 3:
			raise RuntimeError("flaky augmented embed")
		return _augmentation_embedder(texts)

	prepared = _prepare(
		entry,
		pdf_text_extractor=one_page_text,
		pdf_page_counter=lambda _path: 1,
		page_ingester=ingester,
		augmentation_embedder=flaky_embedder,
		augmented_embedding_attempts=3,
		augmented_embedding_retry_observer=(
			lambda _chunk, attempt, attempts, exc: retry_events.append(
				(attempt, attempts, type(exc).__name__)
			)
		),
	)

	assert prepared.augmented_embeddings
	assert page_calls == 1
	assert embedding_calls == 3
	assert retry_events == [
		(1, 3, "RuntimeError"),
		(2, 3, "RuntimeError"),
	]


def test_augmented_embedding_batches_run_with_bounded_concurrency(tmp_path) -> None:
	entry = _entry(tmp_path)
	lock = threading.Lock()
	active_calls = 0
	max_active_calls = 0

	def one_page_text(_path):
		return PdfText(
			filename=entry.filename,
			pages=(PdfPageText(page_number=1, text="text"),),
			full_text="text",
		)

	def many_snippets(_request):
		return PageIngestionResult(
			page_number=1,
			snippets=tuple(
				PageIngestionSnippet(
					f"source {idx}",
					_augmentations(f"source {idx}"),
				)
				for idx in range(40)
			),
			non_substantive=False,
			uncertainties=(),
		)

	def concurrent_embedder(texts):
		nonlocal active_calls, max_active_calls
		with lock:
			active_calls += 1
			max_active_calls = max(max_active_calls, active_calls)
		try:
			time.sleep(0.05)
			return _augmentation_embedder(texts)
		finally:
			with lock:
				active_calls -= 1

	prepared = _prepare(
		entry,
		pdf_text_extractor=one_page_text,
		pdf_page_counter=lambda _path: 1,
		page_ingester=many_snippets,
		augmentation_embedder=concurrent_embedder,
	)

	assert len(prepared.document.chunks) == 40
	assert 1 < max_active_calls <= 32
	assert [
		embedding.embedded_text
		for embedding in prepared.augmented_embeddings
	] == [
		text
		for idx in range(40)
		for text in (
			f"What does source {idx} say?",
			f"source {idx} says",
		)
	]


def test_prepare_rag_document_aborts_after_page_retries(tmp_path) -> None:
	entry = _entry(tmp_path)
	page_calls = 0

	def failing_ingester(_request):
		nonlocal page_calls
		page_calls += 1
		raise RuntimeError("page conversion failed")

	with pytest.raises(RuntimeError, match="page conversion failed"):
		_prepare(entry, page_ingester=failing_ingester)

	assert page_calls == 3


@pytest.mark.parametrize(
	"field_name",
	("page_ingestion_attempts", "augmented_embedding_attempts"),
)
def test_prepare_rag_document_rejects_invalid_attempt_count(
	tmp_path,
	field_name: str,
) -> None:
	entry = _entry(tmp_path)

	with pytest.raises(ValueError, match="positive integer"):
		_prepare(entry, **{field_name: 0})


def test_prepare_rag_document_rejects_all_non_substantive_pages(tmp_path) -> None:
	entry = _entry(tmp_path)

	def non_substantive(request):
		return PageIngestionResult(
			page_number=request.page.page_number,
			snippets=(),
			non_substantive=True,
			uncertainties=(),
		)

	with pytest.raises(EmptyChunksError, match="no substantive multimodal snippets"):
		_prepare(entry, page_ingester=non_substantive)


def test_validate_prepared_rag_document_rejects_missing_direct_embedding(
	tmp_path,
) -> None:
	prepared = _prepare(_entry(tmp_path))
	broken = replace(
		prepared,
		direct_embeddings=prepared.direct_embeddings[:-1],
	)

	with pytest.raises(PreparationError):
		validate_prepared_rag_document(broken)


def test_validate_prepared_rag_document_rejects_unknown_chunk_reference(
	tmp_path,
) -> None:
	prepared = _prepare(_entry(tmp_path))
	bad_embedding = DocumentChunkEmbeddingDraft(
		dce_id="b" * 64,
		source_dc_id="c" * 64,
		embedded_text="bad",
		embedding=_embedding(),
		typ="direct",
	)
	broken = replace(
		prepared,
		direct_embeddings=prepared.direct_embeddings + (bad_embedding,),
	)

	with pytest.raises(PreparationError):
		validate_prepared_rag_document(broken)


def test_validate_prepared_rag_document_rejects_invalid_embedding_types(
	tmp_path,
) -> None:
	prepared = _prepare(_entry(tmp_path))
	first_chunk_id = prepared.document.chunks[0].dc_id
	bad_direct = replace(prepared.direct_embeddings[0], typ="qa")
	bad_augmented = replace(
		prepared.augmented_embeddings[0],
		source_dc_id=first_chunk_id,
		typ="direct",
	)

	with pytest.raises(PreparationError, match="non-direct"):
		validate_prepared_rag_document(
			replace(
				prepared,
				direct_embeddings=(bad_direct,) + prepared.direct_embeddings[1:],
			)
		)
	with pytest.raises(PreparationError, match="invalid embedding type"):
		validate_prepared_rag_document(
			replace(
				prepared,
				augmented_embeddings=(
					bad_augmented,
				) + prepared.augmented_embeddings[1:],
			)
		)


def test_validate_prepared_rag_document_requires_augmentation_for_every_chunk(
	tmp_path,
) -> None:
	prepared = _prepare(_entry(tmp_path))
	missing_chunk_id = prepared.document.chunks[-1].dc_id
	broken = replace(
		prepared,
		augmented_embeddings=tuple(
			embedding
			for embedding in prepared.augmented_embeddings
			if embedding.source_dc_id != missing_chunk_id
		),
	)

	with pytest.raises(PreparationError, match="at least one"):
		validate_prepared_rag_document(broken)


def test_validate_prepared_rag_document_requires_completed_augmentation(
	tmp_path,
) -> None:
	prepared = _prepare(_entry(tmp_path))
	chunk_ids = {chunk.dc_id for chunk in prepared.document.chunks}
	missing_chunk_id = prepared.document.chunks[-1].dc_id

	with pytest.raises(PreparationError, match="augmented generation"):
		validate_prepared_rag_document(
			prepared,
			chunk_ids - {missing_chunk_id},
		)
