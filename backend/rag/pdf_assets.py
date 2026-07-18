"""PDF rendering and image extraction helpers for RAG-backed chat tools."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
import base64
import hashlib
import logging
import math
import mimetypes
from pathlib import Path
import re
import threading
import time
from typing import Literal

from psycopg import sql
from psycopg.types.json import Jsonb

from backend.rag.db import DEFAULT_RAG_TABLES, RagTableNames, run_rag_transaction
from backend.rag.ingestion_contract import DEFAULT_PAGE_RENDER_SCALE
from backend.rag.logs import try_write_rag_log
from backend.rag.manifest import DEFAULT_RAG_DOCS_DIR
from version import CARIS_VERSION


PDF_VISUAL_ASSET_GENERATOR_SLUG: str = "caris/pdf-visual-asset-data-url-v1"
_CHUNK_ID_RE = re.compile(r"^[0-9a-f]{64}$")
_IMAGE_ID_RE = re.compile(r"^(?:pdfpage_[0-9a-f]{64}|pdfimg_[0-9a-f]{64}_[0-9]+)$")
# pypdfium2 / PDFium is not thread-safe across threads, even for different
# documents. pypdf does not document a thread-safety guarantee either, so keep
# the two PDF backends behind conservative process-wide mutexes.
_PDFIUM_LOCK = threading.Lock()
_PYPDF_LOCK = threading.Lock()
logger = logging.getLogger(__name__)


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
class PdfImageMetadata:
	"""Display metadata for an image without its potentially large byte payload."""

	image_id: str
	name: str
	mime_type: str
	width: int | None = None
	height: int | None = None


@dataclass(frozen=True)
class PdfRenderedPage:
	source: PdfChunkPageSource
	image: PdfImageAsset


@dataclass(frozen=True)
class RenderedPdfPageImage:
	"""A physical PDF page rendered independently of any stored RAG chunk."""

	page_number: int
	mime_type: str
	data: bytes
	width: int
	height: int
	scale: float


@dataclass(frozen=True)
class PdfVisualAsset:
	asset_id: str
	asset_kind: Literal["rendered_page", "extracted_image"]
	image: PdfImageAsset
	data_url: str
	data_hash: str
	data_url_hash: str
	generator_slug: str = PDF_VISUAL_ASSET_GENERATOR_SLUG


def load_chunk_page_source(
	chunk_id: str,
	tables: RagTableNames = DEFAULT_RAG_TABLES,
	rag_docs_dir: str | Path = DEFAULT_RAG_DOCS_DIR,
) -> PdfChunkPageSource | None:
	"""Load source document/page metadata for a stored RAG chunk."""
	if not isinstance(chunk_id, str) or not chunk_id.strip():
		raise PdfAssetError("chunk_id must be a non-empty string")

	tables.validate()
	def _load(conn):
		return conn.execute(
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
				AND d.deleted_at IS NULL
				"""
			).format(
				sql.Identifier(tables.document_chunks),
				sql.Identifier(tables.documents),
			),
			(chunk_id,),
		).fetchone()

	row = run_rag_transaction(_load)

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
			tables=tables,
		)
		raise PdfPageRenderError(f"Source PDF is missing: {source.source_path}")

	logger.info(
		"Rendering PDF page for RAG chunk: chunk_id=%s filename=%s page=%s",
		chunk_id,
		source.filename,
		source.page_number,
	)
	try:
		rendered_image = render_pdf_page_image(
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
			tables=tables,
		)
		raise PdfPageRenderError(
			f"Failed to render PDF page {source.page_number} from {source.filename}"
		) from exc

	image = PdfImageAsset(
		image_id=_page_asset_id(source.chunk_id),
		source=source,
		image_index=0,
		name=f"{Path(source.filename).stem}-page-{source.page_number}.png",
		mime_type=rendered_image.mime_type,
		data=rendered_image.data,
		width=rendered_image.width,
		height=rendered_image.height,
	)
	_log_pdf_asset_event(
		"INFO",
		"pdf_assets.page_render.finished",
		source,
		started_at,
		{
			"bytes": len(rendered_image.data),
			"width": rendered_image.width,
			"height": rendered_image.height,
			"scale": rendered_image.scale,
		},
		tables=tables,
	)
	return PdfRenderedPage(source=source, image=image)


def render_pdf_page_image(
	source_path: str | Path,
	page_number: int,
	scale: float = DEFAULT_PAGE_RENDER_SCALE,
) -> RenderedPdfPageImage:
	"""Render one 1-indexed physical PDF page as a PNG."""
	path = Path(source_path)
	if path.suffix.lower() != ".pdf":
		raise PdfPageRenderError(f"RAG source must be a PDF file: {path}")
	if not path.is_file():
		raise PdfPageRenderError(f"Source PDF is missing: {path}")
	if isinstance(page_number, bool) or not isinstance(page_number, int) or page_number < 1:
		raise PdfPageRenderError("page_number must be a positive integer")
	render_scale = _clean_render_scale(scale)
	try:
		png_bytes, width, height = _render_pdf_page_to_png(
			path,
			page_number,
			render_scale,
		)
	except Exception as exc:
		raise PdfPageRenderError(
			f"Failed to render PDF page {page_number} from {path.name}"
		) from exc
	return RenderedPdfPageImage(
		page_number=page_number,
		mime_type="image/png",
		data=png_bytes,
		width=width,
		height=height,
		scale=render_scale,
	)


def count_pdf_pages(source_path: str | Path) -> int:
	"""Return PDFium's authoritative physical-page count for a source PDF."""
	path = Path(source_path)
	if path.suffix.lower() != ".pdf":
		raise PdfPageRenderError(f"RAG source must be a PDF file: {path}")
	if not path.is_file():
		raise PdfPageRenderError(f"Source PDF is missing: {path}")
	try:
		page_count = _count_pdf_pages_with_pdfium(path)
	except Exception as exc:
		raise PdfPageRenderError(
			f"Failed to count physical PDF pages in {path.name}"
		) from exc
	if isinstance(page_count, bool) or not isinstance(page_count, int) or page_count < 1:
		raise PdfPageRenderError(f"PDF has no physical pages: {path}")
	return page_count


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
			tables=tables,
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
			tables=tables,
		)
		raise

	logger.info("Extracted PDF page images: chunk_id=%s count=%s", chunk_id, len(images))
	_log_pdf_asset_event(
		"INFO",
		"pdf_assets.page_images.finished",
		source,
		started_at,
		{"count": len(images), "extractor": extractor},
		tables=tables,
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


def build_pdf_visual_asset(image: PdfImageAsset) -> PdfVisualAsset:
	"""Build the display-compatible data URL form used for LLM image input."""
	display_image = _display_compatible_image(image)
	data_url = _image_data_url(display_image.mime_type, display_image.data)
	return PdfVisualAsset(
		asset_id=display_image.image_id,
		asset_kind=_asset_kind_for_image_id(display_image.image_id),
		image=display_image,
		data_url=data_url,
		data_hash=_sha3_bytes(display_image.data),
		data_url_hash=_sha3_text(data_url),
	)


def get_or_create_pdf_visual_asset(
	image_id: str,
	tables: RagTableNames = DEFAULT_RAG_TABLES,
	rag_docs_dir: str | Path = DEFAULT_RAG_DOCS_DIR,
	image_loader=None,
) -> PdfVisualAsset:
	"""Load a persisted visual asset or regenerate and persist it deterministically."""
	try:
		existing = load_pdf_visual_asset(image_id, tables, rag_docs_dir)
	except Exception as exc:
		logger.debug("Unable to load persisted PDF visual asset; regenerating", exc_info=True)
		_log_pdf_visual_asset_event(
			"WARNING",
			"pdf_visual_asset.load_failed",
			image_id,
			tables,
			exc,
		)
		existing = None
	if existing is not None:
		return existing

	loader = image_loader or (
		lambda requested_id: get_pdf_image_by_id(
			requested_id,
			tables=tables,
			rag_docs_dir=rag_docs_dir,
		)
	)
	try:
		image = loader(image_id)
	except Exception as exc:
		_log_pdf_visual_asset_event(
			"WARNING",
			"pdf_visual_asset.regenerate_failed",
			image_id,
			tables,
			exc,
		)
		raise
	asset = build_pdf_visual_asset(image)
	if asset.asset_id != image_id:
		raise UnknownPdfImageIdError("PDF visual asset loader returned a different image")
	try:
		store_pdf_visual_asset(asset, tables)
	except Exception as exc:
		logger.debug("Unable to store regenerated PDF visual asset", exc_info=True)
		_log_pdf_visual_asset_event(
			"WARNING",
			"pdf_visual_asset.store_failed",
			image_id,
			tables,
			exc,
		)
	return asset


def persist_pdf_visual_asset(
	image: PdfImageAsset,
	tables: RagTableNames = DEFAULT_RAG_TABLES,
) -> PdfVisualAsset:
	"""Build and opportunistically persist a visual asset without blocking chat."""
	asset = build_pdf_visual_asset(image)
	try:
		store_pdf_visual_asset(asset, tables)
	except Exception as exc:
		logger.debug("Unable to persist PDF visual asset", exc_info=True)
		_log_pdf_visual_asset_event(
			"WARNING",
			"pdf_visual_asset.store_failed",
			asset.asset_id,
			tables,
			exc,
		)
	return asset


def load_pdf_visual_asset(
	asset_id: str,
	tables: RagTableNames = DEFAULT_RAG_TABLES,
	rag_docs_dir: str | Path = DEFAULT_RAG_DOCS_DIR,
) -> PdfVisualAsset | None:
	if not isinstance(asset_id, str) or not _IMAGE_ID_RE.fullmatch(asset_id):
		raise UnknownPdfImageIdError("Invalid PDF visual asset id")

	tables.validate()
	def _load(conn):
		return conn.execute(
			sql.SQL(
				"""
				SELECT
					asset_id,
					source_doc_id,
					source_dc_id,
					asset_kind,
					image_index,
					page_number,
					page_start,
					page_end,
					document_name,
					filename,
					name,
					mime_type,
					width,
					height,
					data,
					data_hash,
					data_url,
					data_url_hash,
					generator_slug
				FROM {}
				WHERE asset_id = %s
				"""
			).format(sql.Identifier(tables.pdf_visual_assets)),
			(asset_id,),
		).fetchone()

	row = run_rag_transaction(_load)
	if row is None:
		return None

	data = bytes(row[14])
	data_hash = row[15]
	data_url = row[16]
	data_url_hash = row[17]
	actual_data_hash = _sha3_bytes(data)
	actual_data_url_hash = _sha3_text(data_url)
	if actual_data_hash != data_hash or actual_data_url_hash != data_url_hash:
		_log_pdf_visual_asset_event(
			"ERROR",
			"pdf_visual_asset.hash_mismatch",
			asset_id,
			tables,
			details={
				"stored_data_hash": data_hash,
				"actual_data_hash": actual_data_hash,
				"stored_data_url_hash": data_url_hash,
				"actual_data_url_hash": actual_data_url_hash,
			},
		)
		return None

	source = PdfChunkPageSource(
		chunk_id=row[2],
		document_id=row[1],
		document_name=row[8],
		filename=row[9],
		page_start=int(row[6]),
		page_end=int(row[7]),
		page_number=int(row[5]),
		chunk_content="",
		source_path=Path(rag_docs_dir) / row[9],
	)
	image = PdfImageAsset(
		image_id=row[0],
		source=source,
		image_index=int(row[4]),
		name=row[10],
		mime_type=row[11],
		data=data,
		width=int(row[12]) if row[12] is not None else None,
		height=int(row[13]) if row[13] is not None else None,
	)
	return PdfVisualAsset(
		asset_id=row[0],
		asset_kind=row[3],
		image=image,
		data_hash=data_hash,
		data_url=data_url,
		data_url_hash=data_url_hash,
		generator_slug=row[18],
	)


def load_pdf_visual_asset_metadata(
	asset_id: str,
	tables: RagTableNames = DEFAULT_RAG_TABLES,
) -> PdfImageMetadata | None:
	"""Load only fields needed to render an existing image reference in chat."""
	if not isinstance(asset_id, str) or not _IMAGE_ID_RE.fullmatch(asset_id):
		raise UnknownPdfImageIdError("Invalid PDF visual asset id")

	tables.validate()

	def _load(conn):
		return conn.execute(
			sql.SQL(
				"""
				SELECT asset_id, name, mime_type, width, height
				FROM {}
				WHERE asset_id = %s
				"""
			).format(sql.Identifier(tables.pdf_visual_assets)),
			(asset_id,),
		).fetchone()

	row = run_rag_transaction(_load)
	if row is None:
		return None
	return PdfImageMetadata(
		image_id=row[0],
		name=row[1],
		mime_type=row[2],
		width=int(row[3]) if row[3] is not None else None,
		height=int(row[4]) if row[4] is not None else None,
	)


def store_pdf_visual_asset(
	asset: PdfVisualAsset,
	tables: RagTableNames = DEFAULT_RAG_TABLES,
) -> None:
	"""Persist a derived visual asset so persisted chats can be replayed fully."""
	tables.validate()
	image = asset.image
	source = image.source
	def _store(conn) -> None:
		conn.execute(
			sql.SQL(
				"""
				INSERT INTO {} (
					asset_id,
					source_doc_id,
					source_dc_id,
					asset_kind,
					image_index,
					page_number,
					page_start,
					page_end,
					document_name,
					filename,
					name,
					mime_type,
					width,
					height,
					data,
					data_hash,
					data_url,
					data_url_hash,
					generator_slug,
					details,
					caris_version
				)
				VALUES (
					%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
					%s, %s, %s, %s, %s, %s, %s
				)
				ON CONFLICT (asset_id) DO UPDATE
				SET source_doc_id = EXCLUDED.source_doc_id,
					source_dc_id = EXCLUDED.source_dc_id,
					asset_kind = EXCLUDED.asset_kind,
					image_index = EXCLUDED.image_index,
					page_number = EXCLUDED.page_number,
					page_start = EXCLUDED.page_start,
					page_end = EXCLUDED.page_end,
					document_name = EXCLUDED.document_name,
					filename = EXCLUDED.filename,
					name = EXCLUDED.name,
					mime_type = EXCLUDED.mime_type,
					width = EXCLUDED.width,
					height = EXCLUDED.height,
					data = EXCLUDED.data,
					data_hash = EXCLUDED.data_hash,
					data_url = EXCLUDED.data_url,
					data_url_hash = EXCLUDED.data_url_hash,
					generator_slug = EXCLUDED.generator_slug,
					details = EXCLUDED.details,
					updated_at = now(),
					caris_version = EXCLUDED.caris_version
				"""
			).format(sql.Identifier(tables.pdf_visual_assets)),
			(
				asset.asset_id,
				source.document_id,
				source.chunk_id,
				asset.asset_kind,
				image.image_index,
				source.page_number,
				source.page_start,
				source.page_end,
				source.document_name,
				source.filename,
				image.name,
				image.mime_type,
				image.width,
				image.height,
				image.data,
				asset.data_hash,
				asset.data_url,
				asset.data_url_hash,
				asset.generator_slug,
				Jsonb(
					{
						"source_path_name": source.source_path.name,
						"caris_version": CARIS_VERSION,
					}
				),
				CARIS_VERSION,
			),
		)

	run_rag_transaction(_store)


def _require_chunk_source(
	chunk_id: str,
	tables: RagTableNames,
	rag_docs_dir: str | Path,
) -> PdfChunkPageSource:
	source = load_chunk_page_source(chunk_id, tables, rag_docs_dir)
	if source is None:
		raise ChunkPageSourceMissingError(f"Unknown RAG chunk id: {chunk_id}")
	return source


def _display_compatible_image(image: PdfImageAsset) -> PdfImageAsset:
	if image.mime_type in {"image/png", "image/jpeg", "image/webp", "image/gif"}:
		return image
	from PIL import Image

	with Image.open(BytesIO(image.data)) as pil_image:
		output = BytesIO()
		pil_image.save(output, format="PNG")
		return PdfImageAsset(
			image_id=image.image_id,
			source=image.source,
			image_index=image.image_index,
			name=f"{Path(image.name).stem}.png" if image.name else "image.png",
			mime_type="image/png",
			data=output.getvalue(),
			width=image.width,
			height=image.height,
		)


def _image_data_url(mime_type: str, data: bytes) -> str:
	return f"data:{mime_type};base64,{base64.b64encode(data).decode('ascii')}"


def _asset_kind_for_image_id(
	image_id: str,
) -> Literal["rendered_page", "extracted_image"]:
	if image_id.startswith("pdfpage_"):
		return "rendered_page"
	return "extracted_image"


def _log_pdf_visual_asset_event(
	level: Literal["DEBUG", "INFO", "WARNING", "ERROR"],
	event: str,
	image_id: str,
	tables: RagTableNames,
	exc: Exception | None = None,
	details: Mapping[str, object] | None = None,
) -> None:
	payload: dict[str, object] = {"image_id": image_id}
	if exc is not None:
		payload["error_type"] = type(exc).__name__
		payload["error_message"] = str(exc)
	if details:
		payload.update(details)
	try_write_rag_log(level, event, payload, tables=tables, source=__name__)


def _sha3_bytes(data: bytes) -> str:
	return hashlib.sha3_256(data).hexdigest()


def _sha3_text(text: str) -> str:
	return hashlib.sha3_256(text.encode("utf-8")).hexdigest()


def _extract_images_with_pypdf(source: PdfChunkPageSource) -> tuple[PdfImageAsset, ...]:
	try:
		from pypdf import PdfReader
	except ImportError:
		logger.warning("pypdf is not installed; skipping pypdf image extraction")
		return ()

	try:
		with _PYPDF_LOCK:
			reader = PdfReader(str(source.source_path))
			try:
				page = reader.pages[source.page_number - 1]
				page_images = list(page.images)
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
			finally:
				_close_if_possible(reader)
	except Exception:
		logger.exception(
			"Failed to inspect PDF page images with pypdf: filename=%s page=%s",
			source.filename,
			source.page_number,
		)
		return ()


def _extract_images_with_pdfium(source: PdfChunkPageSource) -> tuple[PdfImageAsset, ...]:
	import pypdfium2 as pdfium
	import pypdfium2.raw as pdfium_c

	images: list[PdfImageAsset] = []
	with _PDFIUM_LOCK:
		pdf = pdfium.PdfDocument(str(source.source_path))
		try:
			page = pdf[source.page_number - 1]
			try:
				image_objects = page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE])
				for idx, image_object in enumerate(image_objects):
					try:
						assert isinstance(image_object, pdfium.PdfImage)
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
	render_scale = _clean_render_scale(scale)
	import pypdfium2 as pdfium

	with _PDFIUM_LOCK:
		pdf = pdfium.PdfDocument(str(source_path))
		try:
			page = pdf[page_number - 1]
			try:
				bitmap = page.render(
					scale=render_scale,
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


def _count_pdf_pages_with_pdfium(source_path: Path) -> int:
	import pypdfium2 as pdfium

	with _PDFIUM_LOCK:
		pdf = pdfium.PdfDocument(str(source_path))
		try:
			return len(pdf)
		finally:
			_close_if_possible(pdf)


def _clean_render_scale(scale: float) -> float:
	if isinstance(scale, bool):
		raise PdfPageRenderError("scale must be a positive number")
	try:
		value = float(scale)
	except (TypeError, ValueError) as exc:
		raise PdfPageRenderError("scale must be a positive number") from exc
	if value <= 0 or not math.isfinite(value):
		raise PdfPageRenderError("scale must be a positive number")
	return value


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
	tables: RagTableNames = DEFAULT_RAG_TABLES,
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
		tables=tables,
		source=__name__,
	)


def _close_if_possible(value) -> None:
	close = getattr(value, "close", None)
	if callable(close):
		close()
