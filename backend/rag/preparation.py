"""Full in-memory multimodal RAG document preparation."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import logging
from pathlib import Path

from backend.rag.augmentation import (
	ChunkAugmentations,
	build_augmented_embedding_drafts,
)
from backend.rag.chunking import (
	DocumentChunkDraft,
	build_page_local_chunks,
)
from backend.rag.documents import DocumentDraft, build_document_draft, hash_bytes
from backend.rag.embeddings import (
	DocumentChunkEmbeddingDraft,
	Embedder,
	build_direct_embedding_drafts,
	embed_texts,
)
from backend.rag.ingestion_contract import DEFAULT_PAGE_RENDER_SCALE
from backend.rag.ingestion_cache import (
	PageIngestionCache,
	PageIngestionCacheError,
	PageIngestionCacheEventObserver,
)
from backend.rag.manifest import ManifestEntry, load_manifest
from backend.rag.page_ingestion import (
	PageIngestionRequest,
	PageIngestionResult,
	RenderedPageImage,
	generate_page_ingestion,
)
from backend.rag.pdf_helper import PdfPageText, PdfText, extract_pdf_text
from constants import N_EMBD


PdfTextExtractor = Callable[[str | Path], PdfText]
PdfPageCounter = Callable[[str | Path], int]
PageRenderer = Callable[[str | Path, int, float], RenderedPageImage]
PageIngester = Callable[[PageIngestionRequest], PageIngestionResult]
PageIngestionRetryObserver = Callable[
	[PageIngestionRequest, int, int, Exception],
	None,
]
PageIngestionCompletionObserver = Callable[
	[PageIngestionRequest, PageIngestionResult],
	None,
]
AugmentedEmbeddingRetryObserver = Callable[
	[DocumentChunkDraft, int, int, Exception],
	None,
]
PAGE_INGESTION_ATTEMPTS: int = 3
AUGMENTED_EMBEDDING_ATTEMPTS: int = 1
AUGMENTED_EMBEDDING_MAX_WORKERS: int = 32
logger = logging.getLogger(__name__)


class PreparationError(Exception):
	"""Raised when a prepared RAG document violates ingest invariants."""


@dataclass(frozen=True)
class PreparedRagDocument:
	document: DocumentDraft
	direct_embeddings: tuple[DocumentChunkEmbeddingDraft, ...]
	augmented_embeddings: tuple[DocumentChunkEmbeddingDraft, ...]

	@property
	def all_embeddings(self) -> tuple[DocumentChunkEmbeddingDraft, ...]:
		return self.direct_embeddings + self.augmented_embeddings


def prepare_rag_document(
	entry: ManifestEntry,
	direct_embedder: Embedder = embed_texts,
	augmentation_embedder: Embedder = embed_texts,
	*,
	source_pdf_sha3_256: str | None = None,
	pdf_text_extractor: PdfTextExtractor = extract_pdf_text,
	pdf_page_counter: PdfPageCounter | None = None,
	page_renderer: PageRenderer | None = None,
	page_ingester: PageIngester = generate_page_ingestion,
	page_ingestion_attempts: int = PAGE_INGESTION_ATTEMPTS,
	augmented_embedding_attempts: int = AUGMENTED_EMBEDDING_ATTEMPTS,
	page_ingestion_retry_observer: PageIngestionRetryObserver | None = None,
	page_ingestion_completion_observer: PageIngestionCompletionObserver | None = None,
	augmented_embedding_retry_observer: AugmentedEmbeddingRetryObserver | None = None,
	page_ingestion_cache: PageIngestionCache | None = None,
	page_ingestion_cache_event_observer: (
		PageIngestionCacheEventObserver | None
	) = None,
) -> PreparedRagDocument:
	"""Render and convert every PDF page before building any stored embeddings."""
	_validate_attempt_count(page_ingestion_attempts, "page_ingestion_attempts")
	_validate_attempt_count(
		augmented_embedding_attempts,
		"augmented_embedding_attempts",
	)
	current_source_hash = hash_bytes(entry.source_path.read_bytes())
	if source_pdf_sha3_256 is None:
		source_pdf_sha3_256 = current_source_hash
	elif source_pdf_sha3_256 != current_source_hash:
		raise PreparationError(
			f"Configured PDF changed before preparation: {entry.filename}"
		)
	page_counter = pdf_page_counter or _count_pdf_pages
	renderer = page_renderer or _render_pdf_page_image
	effective_page_ingester = page_ingester
	if page_ingestion_cache is not None:

		def cached_page_ingester(request: PageIngestionRequest) -> PageIngestionResult:
			return page_ingestion_cache.get_or_generate(
				request,
				live_ingester=page_ingester,
				event_observer=page_ingestion_cache_event_observer,
			)

		effective_page_ingester = cached_page_ingester

	logger.info(
		"Preparing full multimodal RAG document: name=%s filename=%s",
		entry.name,
		entry.filename,
	)
	physical_page_count = page_counter(entry.source_path)
	pdf_text = _align_text_layer_to_physical_pages(
		pdf_text_extractor(entry.source_path),
		physical_page_count,
		expected_filename=entry.filename,
	)
	page_results: list[PageIngestionResult] = []
	for page in pdf_text.pages:
		image = renderer(
			entry.source_path,
			page.page_number,
			DEFAULT_PAGE_RENDER_SCALE,
		)
		request = PageIngestionRequest(
			document_name=entry.name,
			filename=entry.filename,
			source_pdf_sha3_256=source_pdf_sha3_256,
			page=page,
			image=image,
		)
		result = _generate_page_ingestion_with_retries(
			request,
			page_ingester=effective_page_ingester,
			attempts=page_ingestion_attempts,
			retry_observer=page_ingestion_retry_observer,
		)
		if result.page_number != page.page_number:
			raise PreparationError(
				"Page-ingestion result does not match its physical PDF page"
			)
		_notify_page_completion_observer(
			page_ingestion_completion_observer,
			request,
			result,
		)
		page_results.append(result)

	page_snippets: list[tuple[int, str]] = []
	chunk_augmentations: list[ChunkAugmentations] = []
	for page_result in page_results:
		for snippet in page_result.snippets:
			page_snippets.append((page_result.page_number, snippet.content))
			chunk_augmentations.append(snippet.augmentations)

	chunks = build_page_local_chunks(
		tuple(page_snippets),
		filename=entry.filename,
	)
	if len(chunks) != len(chunk_augmentations):
		raise PreparationError(
			"Multimodal snippet and augmentation counts do not align"
		)
	document = build_document_draft(entry, pdf_text, chunks)
	if document.content_hash != source_pdf_sha3_256:
		raise PreparationError(
			f"Configured PDF changed during preparation: {entry.filename}"
		)
	direct_embeddings = build_direct_embedding_drafts(
		document.chunks,
		embedder=direct_embedder,
	)

	augmented_embeddings_by_chunk = _build_augmented_embeddings_concurrently(
		document.chunks,
		tuple(chunk_augmentations),
		augmentation_embedder=augmentation_embedder,
		attempts=augmented_embedding_attempts,
		retry_observer=augmented_embedding_retry_observer,
	)
	augmented_embeddings = tuple(
		embedding
		for chunk_embeddings in augmented_embeddings_by_chunk
		for embedding in chunk_embeddings
	)
	augmented_chunk_ids = {chunk.dc_id for chunk in document.chunks}

	prepared_document = PreparedRagDocument(
		document=document,
		direct_embeddings=direct_embeddings,
		augmented_embeddings=augmented_embeddings,
	)
	validate_prepared_rag_document(prepared_document, augmented_chunk_ids)
	logger.info(
		"Prepared full multimodal RAG document: filename=%s physical_pages=%s "
		"chunks=%s direct_embeddings=%s augmented_embeddings=%s",
		document.filename,
		len(pdf_text.pages),
		len(document.chunks),
		len(direct_embeddings),
		len(augmented_embeddings),
	)
	return prepared_document


def _build_augmented_embeddings_concurrently(
	chunks: tuple[DocumentChunkDraft, ...],
	augmentations: tuple[ChunkAugmentations, ...],
	*,
	augmentation_embedder: Embedder,
	attempts: int,
	retry_observer: AugmentedEmbeddingRetryObserver | None,
) -> tuple[tuple[DocumentChunkEmbeddingDraft, ...], ...]:
	if len(chunks) != len(augmentations):
		raise PreparationError(
			"Chunk and augmentation counts do not align for embedding"
		)
	if not chunks:
		return ()

	max_workers = min(AUGMENTED_EMBEDDING_MAX_WORKERS, len(chunks))
	logger.info(
		"Building augmented RAG embeddings concurrently: chunks=%s workers=%s",
		len(chunks),
		max_workers,
	)
	ordered_results: list[
		tuple[DocumentChunkEmbeddingDraft, ...] | None
	] = [None] * len(chunks)
	with ThreadPoolExecutor(
		max_workers=max_workers,
		thread_name_prefix="rag-embedding",
	) as executor:
		future_to_idx: dict[
			Future[tuple[DocumentChunkEmbeddingDraft, ...]],
			int,
		] = {
			executor.submit(
				_build_augmented_embedding_drafts_with_retries,
				chunk,
				chunk_augmentation,
				augmentation_embedder=augmentation_embedder,
				attempts=attempts,
				retry_observer=retry_observer,
			): idx
			for idx, (chunk, chunk_augmentation) in enumerate(
				zip(chunks, augmentations, strict=True)
			)
		}
		try:
			for future in as_completed(future_to_idx):
				ordered_results[future_to_idx[future]] = future.result()
		except Exception:
			for future in future_to_idx:
				future.cancel()
			raise

	if any(result is None for result in ordered_results):
		raise PreparationError("Augmented embedding worker returned no result")
	logger.info(
		"Built augmented RAG embeddings concurrently: chunks=%s",
		len(chunks),
	)
	return tuple(
		result
		for result in ordered_results
		if result is not None
	)


def prepare_rag_documents() -> tuple[PreparedRagDocument, ...]:
	page_ingestion_cache = PageIngestionCache()
	return tuple(
		prepare_rag_document(
			entry,
			page_ingestion_cache=page_ingestion_cache,
		)
		for entry in load_manifest()
	)


def _generate_page_ingestion_with_retries(
	request: PageIngestionRequest,
	*,
	page_ingester: PageIngester,
	attempts: int,
	retry_observer: PageIngestionRetryObserver | None,
) -> PageIngestionResult:
	for attempt in range(1, attempts + 1):
		try:
			return page_ingester(request)
		except PageIngestionCacheError as exc:
			# An unavailable cache must not silently trigger repeated live calls.
			# Cache failures are non-retryable at this layer because a write
			# failure may occur only after the provider has already returned.
			_notify_page_retry_observer(
				retry_observer,
				request,
				attempt,
				attempt,
				exc,
			)
			logger.exception(
				"Aborting multimodal RAG page ingestion after cache failure: "
				"filename=%s page=%s",
				request.filename,
				request.page.page_number,
			)
			raise
		except Exception as exc:
			_notify_page_retry_observer(
				retry_observer,
				request,
				attempt,
				attempts,
				exc,
			)
			if attempt >= attempts:
				logger.exception(
					"Failed multimodal RAG page ingestion after retries: "
					"filename=%s page=%s attempts=%s",
					request.filename,
					request.page.page_number,
					attempts,
				)
				raise
			logger.warning(
				"Retrying multimodal RAG page ingestion after failure: "
				"filename=%s page=%s attempt=%s attempts=%s",
				request.filename,
				request.page.page_number,
				attempt,
				attempts,
				exc_info=True,
			)
	raise AssertionError("unreachable page-ingestion retry state")


def _build_augmented_embedding_drafts_with_retries(
	chunk: DocumentChunkDraft,
	augmentations: ChunkAugmentations,
	*,
	augmentation_embedder: Embedder,
	attempts: int,
	retry_observer: AugmentedEmbeddingRetryObserver | None,
) -> tuple[DocumentChunkEmbeddingDraft, ...]:
	for attempt in range(1, attempts + 1):
		try:
			return build_augmented_embedding_drafts(
				chunk,
				augmentations,
				embedder=augmentation_embedder,
			)
		except Exception as exc:
			_notify_augmented_embedding_retry_observer(
				retry_observer,
				chunk,
				attempt,
				attempts,
				exc,
			)
			if attempt >= attempts:
				logger.exception(
					"Failed augmented RAG embedding after retries: "
					"dc_id=%s chunk_idx=%s attempts=%s",
					chunk.dc_id,
					chunk.chunk_idx,
					attempts,
				)
				raise
			logger.warning(
				"Retrying augmented RAG embedding after failure: "
				"dc_id=%s chunk_idx=%s attempt=%s attempts=%s",
				chunk.dc_id,
				chunk.chunk_idx,
				attempt,
				attempts,
				exc_info=True,
			)
	raise AssertionError("unreachable augmented embedding retry state")


def _notify_page_retry_observer(
	observer: PageIngestionRetryObserver | None,
	request: PageIngestionRequest,
	attempt: int,
	attempts: int,
	exc: Exception,
) -> None:
	if observer is None:
		return
	try:
		observer(request, attempt, attempts, exc)
	except Exception:
		logger.exception(
			"Failed page-ingestion retry observer: filename=%s page=%s",
			request.filename,
			request.page.page_number,
		)


def _notify_page_completion_observer(
	observer: PageIngestionCompletionObserver | None,
	request: PageIngestionRequest,
	result: PageIngestionResult,
) -> None:
	if observer is None:
		return
	try:
		observer(request, result)
	except Exception:
		logger.exception(
			"Failed page-ingestion completion observer: filename=%s page=%s",
			request.filename,
			request.page.page_number,
		)


def _notify_augmented_embedding_retry_observer(
	observer: AugmentedEmbeddingRetryObserver | None,
	chunk: DocumentChunkDraft,
	attempt: int,
	attempts: int,
	exc: Exception,
) -> None:
	if observer is None:
		return
	try:
		observer(chunk, attempt, attempts, exc)
	except Exception:
		logger.exception(
			"Failed augmented embedding retry observer: dc_id=%s chunk_idx=%s",
			chunk.dc_id,
			chunk.chunk_idx,
		)


def _render_pdf_page_image(
	source_path: str | Path,
	page_number: int,
	scale: float,
) -> RenderedPageImage:
	# Import lazily so the DB-backed chat asset module can import preparation
	# during schema setup without creating a module-import cycle.
	from backend.rag.pdf_assets import render_pdf_page_image

	return render_pdf_page_image(source_path, page_number, scale)


def _count_pdf_pages(source_path: str | Path) -> int:
	# Keep the DB-backed visual-asset module lazy for the same import-cycle
	# reason as page rendering.
	from backend.rag.pdf_assets import count_pdf_pages

	return count_pdf_pages(source_path)


def _align_text_layer_to_physical_pages(
	pdf_text: PdfText,
	physical_page_count: int,
	*,
	expected_filename: str,
) -> PdfText:
	"""Align optional pdfminer text with PDFium's authoritative page set."""
	if (
		isinstance(physical_page_count, bool)
		or not isinstance(physical_page_count, int)
		or physical_page_count < 1
	):
		raise PreparationError("PDF physical page count must be a positive integer")
	if pdf_text.filename != expected_filename:
		raise PreparationError(
			"Extracted PDF text filename does not match the manifest source"
		)

	text_by_page: dict[int, str] = {}
	for page in pdf_text.pages:
		if (
			isinstance(page.page_number, bool)
			or not isinstance(page.page_number, int)
			or page.page_number < 1
			or page.page_number > physical_page_count
		):
			raise PreparationError(
				"Extracted PDF text contains a page outside the physical PDF"
			)
		if page.page_number in text_by_page:
			raise PreparationError(
				"Extracted PDF text contains duplicate physical page numbers"
			)
		if not isinstance(page.text, str):
			raise PreparationError("Extracted PDF page text must be a string")
		text_by_page[page.page_number] = page.text

	# PDFium is the renderer used for multimodal ingestion, so its physical page
	# set is authoritative. A missing pdfminer entry means only that no usable
	# auxiliary text layer was produced; the page image must still be ingested.
	pages = tuple(
		PdfPageText(page_number=page_number, text=text_by_page.get(page_number, ""))
		for page_number in range(1, physical_page_count + 1)
	)
	missing_text_layer_pages = physical_page_count - len(text_by_page)
	if missing_text_layer_pages:
		logger.warning(
			"PDF text extraction omitted physical pages; continuing with rendered "
			"images: filename=%s physical_pages=%s omitted_text_pages=%s",
			expected_filename,
			physical_page_count,
			missing_text_layer_pages,
		)
	return PdfText(
		filename=pdf_text.filename,
		pages=pages,
		full_text="\n\n".join(page.text for page in pages),
	)


def _validate_attempt_count(value: int, field_name: str) -> None:
	if isinstance(value, bool) or not isinstance(value, int) or value < 1:
		raise ValueError(f"{field_name} must be a positive integer")


def validate_prepared_rag_document(
	prepared_document: PreparedRagDocument,
	augmented_chunk_ids: set[str] | None = None,
) -> None:
	chunk_ids = {chunk.dc_id for chunk in prepared_document.document.chunks}
	if not chunk_ids:
		raise PreparationError("Prepared document must have at least one chunk")

	direct_by_chunk: dict[str, int] = {chunk_id: 0 for chunk_id in chunk_ids}
	for embedding in prepared_document.direct_embeddings:
		if embedding.typ != "direct":
			raise PreparationError(
				"Direct embedding collection contains a non-direct embedding"
			)
		if embedding.source_dc_id not in chunk_ids:
			raise PreparationError("Direct embedding references an unknown chunk")
		direct_by_chunk[embedding.source_dc_id] += 1
		_validate_embedding_dimension(embedding)

	if any(count != 1 for count in direct_by_chunk.values()):
		raise PreparationError("Every chunk must have exactly one direct embedding")

	augmented_by_chunk: dict[str, int] = {chunk_id: 0 for chunk_id in chunk_ids}
	for embedding in prepared_document.augmented_embeddings:
		if embedding.typ not in {"qa", "completion"}:
			raise PreparationError(
				"Augmented embedding collection contains an invalid embedding type"
			)
		if embedding.source_dc_id not in chunk_ids:
			raise PreparationError("Augmented embedding references an unknown chunk")
		augmented_by_chunk[embedding.source_dc_id] += 1
		_validate_embedding_dimension(embedding)

	if augmented_chunk_ids is not None and augmented_chunk_ids != chunk_ids:
		raise PreparationError("Every chunk must complete augmented generation")
	if any(count < 1 for count in augmented_by_chunk.values()):
		raise PreparationError(
			"Every chunk must have at least one QA or completion embedding"
		)


def _validate_embedding_dimension(embedding: DocumentChunkEmbeddingDraft) -> None:
	if len(embedding.embedding) != N_EMBD:
		raise PreparationError(
			f"Expected embedding dimension {N_EMBD}, got {len(embedding.embedding)}"
		)
