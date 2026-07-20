from contextlib import closing
import hashlib
import json
import sqlite3

import pytest

import backend.rag.cache_migration as migration_module
from backend.rag import (
	ChunkAugmentations,
	ManifestEntry,
	PageIngestionCache,
	PageIngestionRequest,
	PageIngestionResult,
	PageIngestionSnippet,
	PdfPageText,
	PdfText,
	RenderedPdfPageImage,
	build_legacy_page_ingestion_cache_descriptor_json,
	hash_bytes,
)
from version import CARIS_VERSION


def _entry(tmp_path) -> ManifestEntry:
	source_path = tmp_path / "synthetic.pdf"
	source_path.write_bytes(b"synthetic PDF source")
	return ManifestEntry(
		name="Synthetic Guide",
		filename=source_path.name,
		source_path=source_path,
	)


def _image() -> RenderedPdfPageImage:
	return RenderedPdfPageImage(
		page_number=1,
		mime_type="image/png",
		data=b"stable rendered page",
		width=1000,
		height=1400,
		scale=2.0,
	)


def _pdf_text(entry: ManifestEntry) -> PdfText:
	return PdfText(
		filename=entry.filename,
		pages=(PdfPageText(page_number=1, text="Extracted page text"),),
		full_text="Extracted page text",
	)


def _result() -> PageIngestionResult:
	return PageIngestionResult(
		page_number=1,
		snippets=(
			PageIngestionSnippet(
				content="Canonical source content",
				augmentations=ChunkAugmentations(
					questions=("What is the canonical source content?",),
					completions=("The canonical source content is",),
					non_substantive=False,
				),
			),
		),
		non_substantive=False,
		uncertainties=(),
	)


def _request(entry: ManifestEntry) -> PageIngestionRequest:
	return PageIngestionRequest(
		document_name=entry.name,
		filename=entry.filename,
		source_pdf_sha3_256=hash_bytes(entry.source_path.read_bytes()),
		page=_pdf_text(entry).pages[0],
		image=_image(),
	)


def _result_json(result: PageIngestionResult) -> str:
	return json.dumps(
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


def _seed_legacy_cache(cache_path, entry: ManifestEntry) -> None:
	PageIngestionCache(cache_path)
	request = _request(entry)
	descriptor_json = build_legacy_page_ingestion_cache_descriptor_json(request)
	result_json = _result_json(_result())
	with closing(sqlite3.connect(cache_path)) as conn:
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
				"0.17.25",
			),
		)
		conn.commit()


def _patch_single_page_pipeline(monkeypatch, entry: ManifestEntry, *, renderer=None):
	monkeypatch.setattr(
		migration_module,
		"load_manifest",
		lambda _rag_docs_dir: (entry,),
	)
	monkeypatch.setattr(
		migration_module,
		"count_pdf_pages",
		lambda _source_path: 1,
	)
	monkeypatch.setattr(
		migration_module,
		"extract_pdf_text",
		lambda _source_path: _pdf_text(entry),
	)
	monkeypatch.setattr(
		migration_module,
		"render_pdf_page_image",
		renderer
		or (
			lambda _source_path, _page_number, _scale: _image()
		),
	)


def _migration_temp_path(cache_path):
	return cache_path.with_name(f"{cache_path.name}.v2-migration.tmp")


def test_migration_promotes_complete_legacy_cache_atomically(
	tmp_path,
	monkeypatch,
) -> None:
	entry = _entry(tmp_path)
	cache_path = tmp_path / "rag.sqlite3"
	_seed_legacy_cache(cache_path, entry)
	original_bytes = cache_path.read_bytes()
	_patch_single_page_pipeline(monkeypatch, entry)

	assert migration_module.migrate_repository_cache(cache_path, tmp_path) == 1

	assert cache_path.read_bytes() != original_bytes
	assert not _migration_temp_path(cache_path).exists()
	with closing(sqlite3.connect(cache_path)) as conn:
		assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
		assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
		row = conn.execute(
			"""
			SELECT caris_version, migrated_from_v1_entry_id
			FROM page_ingestion_results_v2
			"""
		).fetchone()
	assert row == (CARIS_VERSION, 1)


def test_migration_missing_legacy_page_leaves_original_unchanged(
	tmp_path,
	monkeypatch,
) -> None:
	entry = _entry(tmp_path)
	cache_path = tmp_path / "rag.sqlite3"
	PageIngestionCache(cache_path)
	original_bytes = cache_path.read_bytes()
	_patch_single_page_pipeline(monkeypatch, entry)

	with pytest.raises(
		migration_module.RagCacheMigrationError,
		match="exact valid legacy cache result",
	):
		migration_module.migrate_repository_cache(cache_path, tmp_path)

	assert cache_path.read_bytes() == original_bytes
	assert not _migration_temp_path(cache_path).exists()


def test_migration_source_mutation_leaves_original_unchanged(
	tmp_path,
	monkeypatch,
) -> None:
	entry = _entry(tmp_path)
	cache_path = tmp_path / "rag.sqlite3"
	_seed_legacy_cache(cache_path, entry)
	original_bytes = cache_path.read_bytes()

	def mutating_renderer(_source_path, _page_number, _scale):
		entry.source_path.write_bytes(b"changed during migration")
		return _image()

	_patch_single_page_pipeline(monkeypatch, entry, renderer=mutating_renderer)

	with pytest.raises(
		migration_module.RagCacheMigrationError,
		match="changed during migration",
	):
		migration_module.migrate_repository_cache(cache_path, tmp_path)

	assert cache_path.read_bytes() == original_bytes
	assert not _migration_temp_path(cache_path).exists()


def test_migration_verification_failure_leaves_original_unchanged(
	tmp_path,
	monkeypatch,
) -> None:
	entry = _entry(tmp_path)
	cache_path = tmp_path / "rag.sqlite3"
	_seed_legacy_cache(cache_path, entry)
	original_bytes = cache_path.read_bytes()
	_patch_single_page_pipeline(monkeypatch, entry)

	def fail_verification(_cache_path, _expected_keys):
		raise migration_module.RagCacheMigrationError("verification failed")

	monkeypatch.setattr(
		migration_module,
		"_verify_promoted_cache",
		fail_verification,
	)

	with pytest.raises(
		migration_module.RagCacheMigrationError,
		match="verification failed",
	):
		migration_module.migrate_repository_cache(cache_path, tmp_path)

	assert cache_path.read_bytes() == original_bytes
	assert not _migration_temp_path(cache_path).exists()
