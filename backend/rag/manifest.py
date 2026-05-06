"""Manifest loading for top-level RAG documents."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAG_DOCS_DIR = PROJECT_ROOT / "rag_docs"
logger = logging.getLogger(__name__)


class ManifestError(Exception):
	"""Base exception for RAG manifest failures."""


class ManifestFormatError(ManifestError):
	"""Raised when the RAG manifest has invalid structure or values."""


@dataclass(frozen=True)
class ManifestEntry:
	name: str
	filename: str
	source_path: Path


def load_manifest(rag_docs_dir: str | Path = DEFAULT_RAG_DOCS_DIR) -> tuple[ManifestEntry, ...]:
	rag_docs_path = Path(rag_docs_dir)
	manifest_path = rag_docs_path / "manifest.json"
	logger.info("Loading RAG manifest: %s", manifest_path)
	with manifest_path.open(encoding="utf-8") as f:
		raw_manifest = json.load(f)

	if not isinstance(raw_manifest, list):
		raise ManifestFormatError("RAG manifest must be a list")

	entries: list[ManifestEntry] = []
	seen_names: set[str] = set()
	seen_filenames: set[str] = set()
	for idx, raw_entry in enumerate(raw_manifest):
		entry = _parse_manifest_entry(raw_entry, idx, rag_docs_path)
		if entry.name in seen_names:
			raise ManifestFormatError(f"Duplicate RAG manifest name: {entry.name}")
		if entry.filename in seen_filenames:
			raise ManifestFormatError(f"Duplicate RAG manifest filename: {entry.filename}")
		seen_names.add(entry.name)
		seen_filenames.add(entry.filename)
		entries.append(entry)

	logger.info("Loaded %s RAG manifest entries", len(entries))
	return tuple(entries)


def _parse_manifest_entry(
	raw_entry: Any,
	idx: int,
	rag_docs_path: Path,
) -> ManifestEntry:
	if not isinstance(raw_entry, dict):
		raise ManifestFormatError(f"RAG manifest entry {idx} must be an object")

	expected_keys = {"name", "filename"}
	if set(raw_entry) != expected_keys:
		raise ManifestFormatError(
			f"RAG manifest entry {idx} must contain exactly name and filename"
		)

	name = raw_entry["name"]
	filename = raw_entry["filename"]
	if not isinstance(name, str) or not name.strip():
		raise ManifestFormatError(f"RAG manifest entry {idx} has invalid name")
	if not isinstance(filename, str) or not filename.strip():
		raise ManifestFormatError(f"RAG manifest entry {idx} has invalid filename")

	name = name.strip()
	filename = filename.strip()
	_validate_pdf_filename(filename, idx)

	source_path = rag_docs_path / filename
	if not source_path.is_file():
		raise ManifestFormatError(
			f"RAG manifest entry {idx} references a missing PDF: {filename}"
		)

	return ManifestEntry(name=name, filename=filename, source_path=source_path)


def _validate_pdf_filename(filename: str, idx: int) -> None:
	path = Path(filename)
	if path.name != filename or path.is_absolute() or ".." in path.parts:
		raise ManifestFormatError(
			f"RAG manifest entry {idx} filename must be a simple file name"
		)
	if path.suffix.lower() != ".pdf":
		raise ManifestFormatError(f"RAG manifest entry {idx} filename must end in .pdf")
