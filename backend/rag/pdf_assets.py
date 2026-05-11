"""PDF rendering and image extraction helpers for RAG-backed chat tools."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
import logging
import mimetypes
from pathlib import Path
import re
import threading
import time

from psycopg import sql

from backend.rag.db import DEFAULT_RAG_TABLES, RagTableNames, connect_rag
from backend.rag.logs import try_write_rag_log
from backend.rag.manifest import DEFAULT_RAG_DOCS_DIR


DEFAULT_PAGE_RENDER_SCALE: float = 2.0
_CHUNK_ID_RE = re.compile(r"^[0-9a-f]{64}$")
_IMAGE_ID_RE = re.compile(r"^(?:pdfpage_[0-9a-f]{64}|pdfimg_[0-9a-f]{64}_[0-9]+)$")
# pypdfium2 / PDFium is not safe to use concurrently on the same document, but
# different documents can be rendered in parallel. We keep one lock per source
# path so a chat turn touching two PDFs can saturate CPU instead of serializing
# on a single global lock. The dict itself is small (one entry per RAG PDF) and
# guarded by `_PDFIUM_LOCK_GUARD`; this is a synchronization primitive, not a
# data cache (see `policies/cache.md` and `policies/concurrency.md`).
_PDFIUM_LOCK_GUARD = threading.Lock()
_PDFIUM_LOCKS: dict[str, threading.Lock] = {}
logger = logging.getLogger(__name__)


def _pdfium_lock_for(path: Path) -> threading.Lock:
	key = str(Path(path).resolve())
	with _PDFIUM_LOCK_GUARD:
		lock = _PDFIUM_LOCKS.get(key)
		if lock is None:
			lock = threading.Lock()
			_PDFIUM_LOCKS[key] = lock
		return lock


class PdfAssetError(Exception):
	"""Base exception for PDF asset failures."""


class ChunkPageSourceMissingError(PdfAssetError):
	"""Raised when no stored chunk exists for a PDF asset request."""


class PdfPageRenderError(PdfAssetError):
	"""Raised when a PDF page cannot be rendered."""


class PdfImageExtractionError(PdfAssetError):
	"""Raised when PDF page images cannot be extracted."""


class UnknownPdfImageIdError(PdfAssetError):
	"""Raised when an image id cannot be resolved to a source PDF asset."""


@dataclass(frozen=True)
class PdfChunkPageSource:
	chunk_id: str
	document_id: str
	document_name: str
	filename: str
	page_start: int
	page_end: int
	page_number: int
	chunk_content: str
	source_path: Path


@dataclass(frozen=True)
class PdfImageAsset:
	image_id: str
	source: PdfChunkPageSource
	image_index: int
	name: str
	mime_type: str
	data: bytes
	width: int | None = None
	height: int | None = None


@dataclass(frozen=True)
class PdfRenderedPage:
	source: PdfChunkPageSource
	image: PdfImageAsset


def load_chunk_page_source(
	chunk_id: str,
	tables: RagTableNames = DEFAULT_RAG_TABLES,
	rag_docs_dir: str | Path = DEFAULT_RAG_DOCS_DIR,
) -> PdfChunkPageSource | None:
	"""Load source document/page metadata for a stored RAG chunk."""
	if not isinstance(chunk_id, str) or not chunk_id.strip():
		raise PdfAssetError("chunk_id must be a non-empty string")

	tables.validate()
	with connect_rag() as conn:
		with conn.transaction():
			row = conn.execute(
				sql.SQL(
					"""
					SELECT
						dc.dc_id,
						d.doc_id,
						d.name,
						d.filename,
						dc.page_start,
						dc.page_end,
						dc.content
					FROM {} dc
					JOIN {} d ON d.doc_id = dc.source_doc_id
					WHERE dc.dc_id = %s
					"""
				).format(
					sql.Identifier(tables.document_chunks),
					sql.Identifier(tables.documents),
				),
				(chunk_id,),
			).fetchone()

	if row is None:
		return None

	source_path = Path(rag_docs_dir) / row[3]
	return PdfChunkPageSource(
		chunk_id=row[0],
		document_id=row[1],
		document_name=row[2],
		filename=row[3],
		page_start=int(row[4]),
		page_end=int(row[5]),
		page_number=int(row[4]),
		chunk_content=row[6],
		source_path=source_path,
	)


def render_page_containing_chunk(
	chunk_id: str,
	tables: RagTableNames = DEFAULT_RAG_TABLES,
	rag_docs_dir: str | Path = DEFAULT_RAG_DOCS_DIR,
	scale: float = DEFAULT_PAGE_RENDER_SCALE,
) -> PdfRenderedPage:
	"""Render the PDF page containing a stored chunk to a PNG image asset."""
	started_at = time.perf_counter()
	source = _require_chunk_source(chunk_id, tables, rag_docs_dir)
	if not source.source_path.is_file():
		_log_pdf_asset_event(
			"WARNING",
			"pdf_assets.page_render.missing_source",
			source,
			started_at,
		)
		raise PdfPageRenderError(f"Source PDF is missing: {source.source_path}")

	logger.info(
		"Rendering PDF page for RAG chunk: chunk_id=%s filename=%s page=%s",
		chunk_id,
		source.filename,
		source.page_number,
	)
	try:
		png_bytes, width, height = _render_pdf_page_to_png(
			source.source_path,
			source.page_number,
			scale,
		)
	except Exception as exc:
		_log_pdf_asset_event(
			"ERROR",
			"pdf_assets.page_render.failed",
			source,
			started_at,
			{"exception_type": type(exc).__name__, "exception_message": str(exc)},
		)
		raise PdfPageRenderError(
			f"Failed to render PDF page {source.page_number} from {source.filename}"
		) from exc

	image = PdfImageAsset(
		image_id=_page_asset_id(source.chunk_id),
		source=source,
		image_index=0,
		name=f"{Path(source.filename).stem}-page-{source.page_number}.png",
		mime_type="image/png",
		data=png_bytes,
		width=width,
		height=height,
	)
	_log_pdf_asset_event(
		"INFO",
		"pdf_assets.page_render.finished",
		source,
		started_at,
		{"bytes": len(png_bytes), "width": width, "height": height, "scale": scale},
	)
	return PdfRenderedPage(source=source, image=image)


def extract_images_from_page_by_chunk(
	chunk_id: str,
	tables: RagTableNames = DEFAULT_RAG_TABLES,
	rag_docs_dir: str | Path = DEFAULT_RAG_DOCS_DIR,
) -> tuple[PdfImageAsset, ...]:
	"""Extract image assets from the PDF page containing a stored chunk."""
	started_at = time.perf_counter()
	source = _require_chunk_source(chunk_id, tables, rag_docs_dir)
	if not source.source_path.is_file():
		_log_pdf_asset_event(
			"WARNING",
			"pdf_assets.page_images.missing_source",
			source,
			started_at,
		)
		raise PdfImageExtractionError(f"Source PDF is missing: {source.source_path}")

	logger.info(
		"Extracting PDF page images for RAG chunk: chunk_id=%s filename=%s page=%s",
		chunk_id,
		source.filename,
		source.page_number,
	)
	try:
		images = _extract_images_with_pypdf(source)
		extractor = "pypdf"
		if not images:
			images = _extract_images_with_pdfium(source)
			extractor = "pypdfium2"
	except Exception as exc:
		_log_pdf_asset_event(
			"ERROR",
			"pdf_assets.page_images.failed",
			source,
			started_at,
			{"exception_type": type(exc).__name__, "exception_message": str(exc)},
		)
		raise

	logger.info("Extracted PDF page images: chunk_id=%s count=%s", chunk_id, len(images))
	_log_pdf_asset_event(
		"INFO",
		"pdf_assets.page_images.finished",
		source,
		started_at,
		{"count": len(images), "extractor": extractor},
	)
	return tuple(images)


def get_pdf_image_by_id(
	image_id: str,
	tables: RagTableNames = DEFAULT_RAG_TABLES,
	rag_docs_dir: str | Path = DEFAULT_RAG_DOCS_DIR,
) -> PdfImageAsset:
	"""Return an extracted or rendered image by its deterministic id."""
	if not isinstance(image_id, str) or not _IMAGE_ID_RE.fullmatch(image_id):
		raise UnknownPdfImageIdError("Invalid PDF image id")
	if image_id.startswith("pdfpage_"):
		chunk_id = image_id.removeprefix("pdfpage_")
		return render_page_containing_chunk(chunk_id, tables, rag_docs_dir).image

	chunk_id, image_index = _parse_extracted_image_id(image_id)
	images = extract_images_from_page_by_chunk(chunk_id, tables, rag_docs_dir)
	for image in images:
		if image.image_index == image_index and image.image_id == image_id:
			return image
	raise UnknownPdfImageIdError(f"Unknown PDF image id: {image_id}")


def _require_chunk_source(
	chunk_id: str,
	tables: RagTableNames,
	rag_docs_dir: str | Path,
) -> PdfChunkPageSource:
	source = load_chunk_page_source(chunk_id, tables, rag_docs_dir)
	if source is None:
		raise ChunkPageSourceMissingError(f"Unknown RAG chunk id: {chunk_id}")
	return source


def _extract_images_with_pypdf(source: PdfChunkPageSource) -> tuple[PdfImageAsset, ...]:
	try:
		from pypdf import PdfReader
	except ImportError:
		logger.warning("pypdf is not installed; skipping pypdf image extraction")
		return ()

	try:
		reader = PdfReader(str(source.source_path))
		page = reader.pages[source.page_number - 1]
		page_images = list(page.images)
	except Exception:
		logger.exception(
			"Failed to inspect PDF page images with pypdf: filename=%s page=%s",
			source.filename,
			source.page_number,
		)
		return ()

	images: list[PdfImageAsset] = []
	for idx, image_file in enumerate(page_images):
		try:
			data = bytes(image_file.data)
			if not data:
				continue
			name = image_file.name or f"image-{idx}"
			width: int | None = None
			height: int | None = None
			if image_file.image is not None:
				width, height = image_file.image.size
			images.append(
				PdfImageAsset(
					image_id=_extracted_image_asset_id(source.chunk_id, idx),
					source=source,
					image_index=idx,
					name=name,
					mime_type=_guess_image_mime_type(name),
					data=data,
					width=width,
					height=height,
				)
			)
		except Exception:
			logger.exception(
				"Failed to extract PDF page image with pypdf: filename=%s page=%s image=%s",
				source.filename,
				source.page_number,
				idx,
			)
	return tuple(images)


def _extract_images_with_pdfium(source: PdfChunkPageSource) -> tuple[PdfImageAsset, ...]:
	try:
		import pypdfium2 as pdfium
		import pypdfium2.raw as pdfium_c
	except ImportError:
		logger.warning("pypdfium2 is not installed; skipping PDFium image extraction")
		return ()

	images: list[PdfImageAsset] = []
	with _pdfium_lock_for(source.source_path):
		pdf = pdfium.PdfDocument(str(source.source_path))
		try:
			page = pdf[source.page_number - 1]
			try:
				image_objects = page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE])
				for idx, image_object in enumerate(image_objects):
					try:
						bitmap = image_object.get_bitmap(render=True)
						try:
							png_bytes, width, height = _bitmap_to_png(bitmap)
						finally:
							_close_if_possible(bitmap)
						name = f"image-{idx}.png"
						images.append(
							PdfImageAsset(
								image_id=_extracted_image_asset_id(source.chunk_id, idx),
								source=source,
								image_index=idx,
								name=name,
								mime_type="image/png",
								data=png_bytes,
								width=width,
								height=height,
							)
						)
					except Exception:
						logger.exception(
							"Failed to render PDF image object with PDFium: filename=%s page=%s image=%s",
							source.filename,
							source.page_number,
							idx,
						)
			finally:
				_close_if_possible(page)
		finally:
			_close_if_possible(pdf)
	return tuple(images)


def _render_pdf_page_to_png(
	source_path: Path,
	page_number: int,
	scale: float,
) -> tuple[bytes, int, int]:
	if scale <= 0:
		raise PdfPageRenderError("scale must be positive")
	try:
		import pypdfium2 as pdfium
	except ImportError as exc:
		raise PdfPageRenderError("pypdfium2 is required to render PDF pages") from exc

	with _pdfium_lock_for(source_path):
		pdf = pdfium.PdfDocument(str(source_path))
		try:
			page = pdf[page_number - 1]
			try:
				bitmap = page.render(
					scale=scale,
					rev_byteorder=True,
					maybe_alpha=True,
					fill_color=(255, 255, 255, 255),
				)
				try:
					return _bitmap_to_png(bitmap)
				finally:
					_close_if_possible(bitmap)
			finally:
				_close_if_possible(page)
		finally:
			_close_if_possible(pdf)


def _bitmap_to_png(bitmap) -> tuple[bytes, int, int]:
	pil_image = bitmap.to_pil()
	try:
		if pil_image.mode not in {"RGB", "RGBA", "L"}:
			pil_image = pil_image.convert("RGBA" if "A" in pil_image.mode else "RGB")
		output = BytesIO()
		pil_image.save(output, format="PNG")
		return output.getvalue(), int(pil_image.width), int(pil_image.height)
	finally:
		close = getattr(pil_image, "close", None)
		if callable(close):
			close()


def _page_asset_id(chunk_id: str) -> str:
	_validate_chunk_id(chunk_id)
	return f"pdfpage_{chunk_id}"


def _extracted_image_asset_id(chunk_id: str, image_index: int) -> str:
	_validate_chunk_id(chunk_id)
	if image_index < 0:
		raise PdfAssetError("image_index must be non-negative")
	return f"pdfimg_{chunk_id}_{image_index}"


def _parse_extracted_image_id(image_id: str) -> tuple[str, int]:
	parts = image_id.split("_")
	if len(parts) != 3 or parts[0] != "pdfimg":
		raise UnknownPdfImageIdError("Invalid extracted PDF image id")
	chunk_id = parts[1]
	_validate_chunk_id(chunk_id)
	return chunk_id, int(parts[2])


def _validate_chunk_id(chunk_id: str) -> None:
	if not _CHUNK_ID_RE.fullmatch(chunk_id):
		raise PdfAssetError("chunk_id must be a 64-character lowercase hex string")


def _guess_image_mime_type(name: str) -> str:
	mime_type, _ = mimetypes.guess_type(name)
	return mime_type or "application/octet-stream"


def _log_pdf_asset_event(
	level: str,
	event: str,
	source: PdfChunkPageSource,
	started_at: float,
	extra_details: Mapping[str, object] | None = None,
) -> None:
	duration_ms = (time.perf_counter() - started_at) * 1000
	details: dict[str, object] = {
		"chunk_id": source.chunk_id,
		"document_id": source.document_id,
		"filename": source.filename,
		"page_number": source.page_number,
		"duration_ms": duration_ms,
	}
	if extra_details:
		details.update(extra_details)
	try_write_rag_log(
		level,  # type: ignore[arg-type]
		event,
		details,
		source=__name__,
	)


def _close_if_possible(value) -> None:
	close = getattr(value, "close", None)
	if callable(close):
		close()
