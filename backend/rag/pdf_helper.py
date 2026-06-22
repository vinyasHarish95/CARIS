"""PDF text extraction helpers for RAG ingestion."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import re
import threading

from pdfminer.high_level import extract_pages
from pdfminer.layout import LAParams, LTTextContainer


logger = logging.getLogger(__name__)
# pdfminer.six does not guarantee thread safety, so serialize page extraction
# behind a process-wide mutex, the same conservative posture as the PDFium/pypdf
# locks in pdf_assets.py.
_PDFMINER_LOCK = threading.Lock()


class PdfExtractionError(Exception):
	"""Base exception for PDF text extraction failures."""


class UnsupportedPdfSourceError(PdfExtractionError):
	"""Raised when a RAG source is not a PDF file."""


class EmptyPdfTextError(PdfExtractionError):
	"""Raised when a PDF has no usable extracted text."""


@dataclass(frozen=True)
class PdfPageText:
	page_number: int
	text: str


@dataclass(frozen=True)
class PdfText:
	filename: str
	pages: tuple[PdfPageText, ...]
	full_text: str


def normalize_extracted_text(raw_text: str) -> str:
	nul_count = raw_text.count("\x00")
	if nul_count:
		logger.warning("Removing NUL bytes from extracted RAG PDF text: count=%s", nul_count)
	text = raw_text.replace("\x00", " ")
	text = text.replace("\r\n", "\n").replace("\r", "\n")
	text = "\n".join(" ".join(line.split()) for line in text.split("\n"))
	return re.sub(r"\n{3,}", "\n\n", text).strip()


def _iter_text_containers(layout_object):
	if isinstance(layout_object, LTTextContainer):
		yield layout_object
		return

	if not hasattr(layout_object, "__iter__"):
		return

	try:
		children = iter(layout_object)
	except TypeError:
		return

	for child in children:
		yield from _iter_text_containers(child)


def extract_pdf_text(source_path: str | Path) -> PdfText:
	path = Path(source_path)
	if path.suffix.lower() != ".pdf":
		raise UnsupportedPdfSourceError(f"RAG source must be a PDF file: {path}")
	if not path.is_file():
		raise FileNotFoundError(path)

	logger.info("Extracting RAG PDF text: %s", path)
	pages: list[PdfPageText] = []
	with _PDFMINER_LOCK:
		for page_idx, page_layout in enumerate(
			extract_pages(str(path), laparams=LAParams(all_texts=True))
		):
			text_parts = [
				element.get_text()
				for element in _iter_text_containers(page_layout)
			]
			raw_text = "\n".join(part.strip() for part in text_parts if part.strip())
			text = normalize_extracted_text(raw_text)
			if text:
				pages.append(PdfPageText(page_number=page_idx + 1, text=text))

	if not pages:
		logger.warning("RAG PDF has no usable extracted text: %s", path)
		raise EmptyPdfTextError(f"PDF has no usable extracted text: {path}")

	full_text = "\n\n".join(page.text for page in pages)
	logger.info(
		"Extracted RAG PDF text: filename=%s retained_pages=%s chars=%s",
		path.name,
		len(pages),
		len(full_text),
	)
	return PdfText(
		filename=path.name,
		pages=tuple(pages),
		full_text=full_text,
	)
