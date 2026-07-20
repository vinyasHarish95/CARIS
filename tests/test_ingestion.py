import json
from dataclasses import replace
from pathlib import Path
import shutil

from psycopg import sql
import pytest

import backend.rag.ingestion as ingestion_module
from backend.entrypoint import (
	RagDatabaseSanityCheckError,
	sanity_check_rag_database,
)
from backend.rag import (
	DocumentChunkDraft,
	DocumentChunkEmbeddingDraft,
	DocumentDraft,
	EXTRACTOR_SLUG,
	IngestionError,
	PdfText,
	PreparedRagDocument,
	RagTableNames,
	connect_rag,
	drop_rag_schema,
	hash_bytes,
	hash_text,
	ingest_rag_documents,
)
from config import EMBEDDING_MODEL_SLUG
from constants import N_EMBD


TEST_TABLES = RagTableNames(
	documents="test_ingestion_documents",
	document_chunks="test_ingestion_document_chunks",
	document_chunk_embeddings="test_ingestion_document_chunk_embeddings",
	pdf_visual_assets="test_ingestion_pdf_visual_assets",
	rag_logs="test_ingestion_logs",
)


@pytest.fixture()
def live_test_schema():
	drop_rag_schema(TEST_TABLES)
	try:
		yield
	finally:
		drop_rag_schema(TEST_TABLES)


@pytest.fixture()
def rag_docs_tmp_dir(request):
	tmp_root = Path(".test_tmp") / "test_ingestion"
	test_dir = tmp_root / request.node.name
	if test_dir.exists():
		shutil.rmtree(test_dir)
	test_dir.mkdir(parents=True)
	try:
		yield test_dir
	finally:
		shutil.rmtree(test_dir, ignore_errors=True)
		for path in (tmp_root, Path(".test_tmp")):
			try:
				path.rmdir()
			except OSError:
				pass


class FakePreparer:
	def __init__(self) -> None:
		self.calls: list[str] = []
		self._next_id = 1

	def __call__(self, entry) -> PreparedRagDocument:
		self.calls.append(entry.filename)
		prepared_document = _prepared_document(entry, self._next_id)
		self._next_id += 1
		return prepared_document


def _hex_id(value: int) -> str:
	return f"{value:064x}"


def _embedding(value: float) -> tuple[float, ...]:
	return (value,) * N_EMBD


def _prepared_document(entry, id_seed: int) -> PreparedRagDocument:
	chunk = DocumentChunkDraft(
		dc_id=_hex_id(id_seed * 10),
		chunk_idx=0,
		content=f"{entry.name} chunk",
		content_hash=hash_text(f"{entry.name} chunk"),
		page_start=1,
		page_end=1,
		above_dc_id=None,
		below_dc_id=None,
	)
	document = DocumentDraft(
		doc_id=_hex_id(id_seed),
		emb_mod_slug=EMBEDDING_MODEL_SLUG,
		extractor_slug=EXTRACTOR_SLUG,
		name=entry.name,
		filename=entry.filename,
		content_hash=hash_bytes(entry.source_path.read_bytes()),
		extracted_text_hash=hash_text(f"{entry.name} full text"),
		pdf_text=PdfText(
			filename=entry.filename,
			pages=(),
			full_text=f"{entry.name} full text",
		),
		chunks=(chunk,),
	)
	direct_embeddings = (
		DocumentChunkEmbeddingDraft(
			dce_id=_hex_id(id_seed * 100),
			source_dc_id=chunk.dc_id,
			embedded_text=chunk.content,
			embedding=_embedding(1.0),
			typ="direct",
		),
	)
	augmented_embeddings = (
		DocumentChunkEmbeddingDraft(
			dce_id=_hex_id(id_seed * 100 + 1),
			source_dc_id=chunk.dc_id,
			embedded_text=f"What does {entry.name} say?",
			embedding=_embedding(2.0),
			typ="qa",
		),
		DocumentChunkEmbeddingDraft(
			dce_id=_hex_id(id_seed * 100 + 2),
			source_dc_id=chunk.dc_id,
			embedded_text=f"{entry.name} says",
			embedding=_embedding(3.0),
			typ="completion",
		),
	)
	return PreparedRagDocument(
		document=document,
		direct_embeddings=direct_embeddings,
		augmented_embeddings=augmented_embeddings,
	)


def _write_rag_docs(
	rag_docs_dir: Path,
	entries: tuple[tuple[str, str, bytes], ...],
) -> None:
	rag_docs_dir.mkdir(exist_ok=True)
	manifest_entries = []
	for name, filename, content in entries:
		(rag_docs_dir / filename).write_bytes(content)
		manifest_entries.append({"name": name, "filename": filename})
	(rag_docs_dir / "manifest.json").write_text(
		json.dumps(manifest_entries),
		encoding="utf-8",
	)


def test_default_preparer_receives_precomputed_source_hash(
	tmp_path,
	monkeypatch,
) -> None:
	source_path = tmp_path / "guide.pdf"
	source_path.write_bytes(b"source bytes")
	entry = ingestion_module.ManifestEntry(
		name="Guide",
		filename=source_path.name,
		source_path=source_path,
	)
	source_hash = hash_bytes(source_path.read_bytes())
	source = ingestion_module._ConfiguredSource(
		entry=entry,
		content_hash=source_hash,
	)
	prepared = _prepared_document(entry, 1)
	page_cache = object()
	captured = {}

	def fake_default_preparer(received_entry, **kwargs):
		captured["entry"] = received_entry
		captured["source_hash"] = kwargs["source_pdf_sha3_256"]
		captured["page_cache"] = kwargs["page_ingestion_cache"]
		return prepared

	monkeypatch.setattr(
		ingestion_module,
		"prepare_rag_document",
		fake_default_preparer,
	)

	result = ingestion_module._prepare_changed_source(
		source,
		fake_default_preparer,
		tables=TEST_TABLES,
		run_id="a" * 64,
		page_ingestion_cache=page_cache,
	)

	assert result is prepared
	assert captured == {
		"entry": entry,
		"source_hash": source_hash,
		"page_cache": page_cache,
	}


def _document_rows() -> list[tuple[str, str, str]]:
	with connect_rag() as conn:
		with conn.transaction():
			return conn.execute(
				sql.SQL(
					"""
					SELECT name, filename, content_hash
					FROM {}
					WHERE deleted_at IS NULL
					ORDER BY name
					"""
				).format(sql.Identifier(TEST_TABLES.documents))
			).fetchall()


def _document_soft_delete_rows() -> list[tuple[str, str, bool, str | None]]:
	with connect_rag() as conn:
		with conn.transaction():
			return conn.execute(
				sql.SQL(
					"""
					SELECT name, filename, deleted_at IS NOT NULL, deletion_reason
					FROM {}
					ORDER BY name, filename, deleted_at IS NULL
					"""
				).format(sql.Identifier(TEST_TABLES.documents))
			).fetchall()


def test_ingest_rag_documents_skips_unchanged_current_documents(
	rag_docs_tmp_dir: Path,
	live_test_schema,
) -> None:
	rag_docs_dir = rag_docs_tmp_dir / "rag_docs"
	_write_rag_docs(
		rag_docs_dir,
		(("Guide", "guide.pdf", b"original pdf bytes"),),
	)
	preparer = FakePreparer()

	first_result = ingest_rag_documents(rag_docs_dir, TEST_TABLES, preparer)
	second_result = ingest_rag_documents(rag_docs_dir, TEST_TABLES, preparer)

	assert first_result.configured_count == 1
	assert first_result.prepared_count == 1
	assert second_result.reused_count == 1
	assert second_result.prepared_count == 0
	assert second_result.reused_filenames == ("guide.pdf",)
	assert preparer.calls == ["guide.pdf"]
	assert _document_rows() == [
		("Guide", "guide.pdf", hash_bytes(b"original pdf bytes")),
	]


def test_ingest_rag_documents_rebuilds_incomplete_augmented_generation(
	rag_docs_tmp_dir: Path,
	live_test_schema,
) -> None:
	rag_docs_dir = rag_docs_tmp_dir / "rag_docs"
	_write_rag_docs(
		rag_docs_dir,
		(("Guide", "guide.pdf", b"original pdf bytes"),),
	)
	preparer = FakePreparer()
	ingest_rag_documents(rag_docs_dir, TEST_TABLES, preparer)
	with connect_rag() as conn:
		with conn.transaction():
			conn.execute(
				sql.SQL(
					"""
					UPDATE {}
					SET augmented_generation_completed = false
					"""
				).format(sql.Identifier(TEST_TABLES.document_chunks))
			)

	result = ingest_rag_documents(rag_docs_dir, TEST_TABLES, preparer)

	assert result.reused_count == 0
	assert result.prepared_count == 1
	assert preparer.calls == ["guide.pdf", "guide.pdf"]


def test_ingest_rag_documents_rebuilds_missing_augmented_embeddings(
	rag_docs_tmp_dir: Path,
	live_test_schema,
) -> None:
	rag_docs_dir = rag_docs_tmp_dir / "rag_docs"
	_write_rag_docs(
		rag_docs_dir,
		(("Guide", "guide.pdf", b"original pdf bytes"),),
	)
	preparer = FakePreparer()
	ingest_rag_documents(rag_docs_dir, TEST_TABLES, preparer)
	with connect_rag() as conn:
		with conn.transaction():
			conn.execute(
				sql.SQL(
					"""
					DELETE FROM {}
					WHERE typ IN ('qa', 'completion')
					"""
				).format(sql.Identifier(TEST_TABLES.document_chunk_embeddings))
			)

	result = ingest_rag_documents(rag_docs_dir, TEST_TABLES, preparer)

	assert result.reused_count == 0
	assert result.prepared_count == 1
	assert preparer.calls == ["guide.pdf", "guide.pdf"]


def test_ingest_rag_documents_rebuilds_pre_multimodal_extractor_rows(
	rag_docs_tmp_dir: Path,
	live_test_schema,
) -> None:
	rag_docs_dir = rag_docs_tmp_dir / "rag_docs"
	_write_rag_docs(
		rag_docs_dir,
		(("Guide", "guide.pdf", b"original pdf bytes"),),
	)
	preparer = FakePreparer()
	ingest_rag_documents(rag_docs_dir, TEST_TABLES, preparer)
	with connect_rag() as conn:
		with conn.transaction():
			conn.execute(
				sql.SQL(
					"""
					UPDATE {}
					SET extractor_slug = 'pdfminer.six==20260107'
					"""
				).format(sql.Identifier(TEST_TABLES.documents))
			)

	result = ingest_rag_documents(rag_docs_dir, TEST_TABLES, preparer)

	assert result.reused_count == 0
	assert result.prepared_count == 1
	assert preparer.calls == ["guide.pdf", "guide.pdf"]


def test_ingest_rag_documents_replaces_changed_documents(
	rag_docs_tmp_dir: Path,
	live_test_schema,
) -> None:
	rag_docs_dir = rag_docs_tmp_dir / "rag_docs"
	_write_rag_docs(
		rag_docs_dir,
		(("Guide", "guide.pdf", b"original pdf bytes"),),
	)
	preparer = FakePreparer()
	ingest_rag_documents(rag_docs_dir, TEST_TABLES, preparer)

	_write_rag_docs(
		rag_docs_dir,
		(("Guide", "guide.pdf", b"changed pdf bytes"),),
	)
	result = ingest_rag_documents(rag_docs_dir, TEST_TABLES, preparer)

	assert result.reused_count == 0
	assert result.prepared_count == 1
	assert result.prepared_filenames == ("guide.pdf",)
	assert preparer.calls == ["guide.pdf", "guide.pdf"]
	assert _document_rows() == [
		("Guide", "guide.pdf", hash_bytes(b"changed pdf bytes")),
	]
	assert _document_soft_delete_rows() == [
		("Guide", "guide.pdf", True, "replaced_by_manifest_document"),
		("Guide", "guide.pdf", False, None),
	]


def test_ingest_rag_documents_replaces_ambiguous_existing_document_rows(
	rag_docs_tmp_dir: Path,
	live_test_schema,
) -> None:
	rag_docs_dir = rag_docs_tmp_dir / "rag_docs"
	_write_rag_docs(
		rag_docs_dir,
		(("Guide", "guide.pdf", b"original pdf bytes"),),
	)
	preparer = FakePreparer()
	ingest_rag_documents(rag_docs_dir, TEST_TABLES, preparer)

	with connect_rag() as conn:
		with conn.transaction():
			conn.execute(
				sql.SQL(
					"""
					INSERT INTO {} (
						doc_id,
						emb_mod_slug,
						extractor_slug,
						name,
						filename,
						content_hash,
						extracted_text_hash
					)
					VALUES (%s, %s, %s, %s, %s, %s, %s)
					"""
				).format(sql.Identifier(TEST_TABLES.documents)),
				(
					_hex_id(999),
					EMBEDDING_MODEL_SLUG,
					EXTRACTOR_SLUG,
					"Guide",
					"guide.pdf",
					hash_bytes(b"stale duplicate bytes"),
					hash_text("stale duplicate text"),
				),
			)

	result = ingest_rag_documents(rag_docs_dir, TEST_TABLES, preparer)

	assert result.reused_count == 0
	assert result.prepared_count == 1
	assert preparer.calls == ["guide.pdf", "guide.pdf"]
	assert _document_rows() == [
		("Guide", "guide.pdf", hash_bytes(b"original pdf bytes")),
	]


def test_ingest_rag_documents_prunes_removed_manifest_entries(
	rag_docs_tmp_dir: Path,
	live_test_schema,
) -> None:
	rag_docs_dir = rag_docs_tmp_dir / "rag_docs"
	_write_rag_docs(
		rag_docs_dir,
		(
			("First Guide", "first.pdf", b"first pdf bytes"),
			("Second Guide", "second.pdf", b"second pdf bytes"),
		),
	)
	preparer = FakePreparer()
	ingest_rag_documents(rag_docs_dir, TEST_TABLES, preparer)

	_write_rag_docs(
		rag_docs_dir,
		(("First Guide", "first.pdf", b"first pdf bytes"),),
	)
	result = ingest_rag_documents(rag_docs_dir, TEST_TABLES, preparer)

	assert result.configured_count == 1
	assert result.reused_count == 1
	assert result.prepared_count == 0
	assert preparer.calls == ["first.pdf", "second.pdf"]
	assert _document_rows() == [
		("First Guide", "first.pdf", hash_bytes(b"first pdf bytes")),
	]
	assert _document_soft_delete_rows() == [
		("First Guide", "first.pdf", False, None),
		("Second Guide", "second.pdf", True, "removed_from_manifest"),
	]


def test_ingest_rag_documents_preserves_existing_rows_when_preparation_fails(
	rag_docs_tmp_dir: Path,
	live_test_schema,
) -> None:
	rag_docs_dir = rag_docs_tmp_dir / "rag_docs"
	_write_rag_docs(
		rag_docs_dir,
		(("Guide", "guide.pdf", b"original pdf bytes"),),
	)
	preparer = FakePreparer()
	ingest_rag_documents(rag_docs_dir, TEST_TABLES, preparer)

	_write_rag_docs(
		rag_docs_dir,
		(("Guide", "guide.pdf", b"changed pdf bytes"),),
	)

	def failing_preparer(_entry):
		raise RuntimeError("prep failed")

	with pytest.raises(RuntimeError, match="prep failed"):
		ingest_rag_documents(rag_docs_dir, TEST_TABLES, failing_preparer)

	assert _document_rows() == [
		("Guide", "guide.pdf", hash_bytes(b"original pdf bytes")),
	]


def test_ingest_rag_documents_rejects_prepared_source_mismatch(
	rag_docs_tmp_dir: Path,
	live_test_schema,
) -> None:
	rag_docs_dir = rag_docs_tmp_dir / "rag_docs"
	_write_rag_docs(
		rag_docs_dir,
		(("Guide", "guide.pdf", b"original pdf bytes"),),
	)

	def mismatched_preparer(entry):
		prepared = _prepared_document(entry, 1)
		return PreparedRagDocument(
			document=replace(
				prepared.document,
				content_hash=hash_bytes(b"wrong pdf bytes"),
			),
			direct_embeddings=prepared.direct_embeddings,
			augmented_embeddings=prepared.augmented_embeddings,
		)

	with pytest.raises(IngestionError):
		ingest_rag_documents(rag_docs_dir, TEST_TABLES, mismatched_preparer)

	assert _document_rows() == []


def test_sanity_check_rag_database_accepts_expected_ingested_rows(
	rag_docs_tmp_dir: Path,
	live_test_schema,
) -> None:
	rag_docs_dir = rag_docs_tmp_dir / "rag_docs"
	_write_rag_docs(
		rag_docs_dir,
		(("Guide", "guide.pdf", b"original pdf bytes"),),
	)
	preparer = FakePreparer()
	ingest_rag_documents(rag_docs_dir, TEST_TABLES, preparer)

	result = sanity_check_rag_database(rag_docs_dir, TEST_TABLES)

	assert result.expected_documents == 1
	assert result.actual_documents == 1
	assert result.total_chunks == 1
	assert result.total_embeddings == 3


def test_sanity_check_rag_database_rejects_incomplete_augmented_generation(
	rag_docs_tmp_dir: Path,
	live_test_schema,
) -> None:
	rag_docs_dir = rag_docs_tmp_dir / "rag_docs"
	_write_rag_docs(
		rag_docs_dir,
		(("Guide", "guide.pdf", b"original pdf bytes"),),
	)
	preparer = FakePreparer()
	ingest_rag_documents(rag_docs_dir, TEST_TABLES, preparer)
	with connect_rag() as conn:
		with conn.transaction():
			conn.execute(
				sql.SQL(
					"""
					UPDATE {}
					SET augmented_generation_completed = false
					"""
				).format(sql.Identifier(TEST_TABLES.document_chunks))
			)

	with pytest.raises(
		RagDatabaseSanityCheckError,
		match="completed augmented generation",
	):
		sanity_check_rag_database(rag_docs_dir, TEST_TABLES)


def test_sanity_check_rag_database_rejects_missing_augmented_embeddings(
	rag_docs_tmp_dir: Path,
	live_test_schema,
) -> None:
	rag_docs_dir = rag_docs_tmp_dir / "rag_docs"
	_write_rag_docs(
		rag_docs_dir,
		(("Guide", "guide.pdf", b"original pdf bytes"),),
	)
	preparer = FakePreparer()
	ingest_rag_documents(rag_docs_dir, TEST_TABLES, preparer)
	with connect_rag() as conn:
		with conn.transaction():
			conn.execute(
				sql.SQL(
					"""
					DELETE FROM {}
					WHERE typ IN ('qa', 'completion')
					"""
				).format(sql.Identifier(TEST_TABLES.document_chunk_embeddings))
			)

	with pytest.raises(
		RagDatabaseSanityCheckError,
		match="without a QA or completion embedding",
	):
		sanity_check_rag_database(rag_docs_dir, TEST_TABLES)


def test_sanity_check_rag_database_rejects_unexpected_document_rows(
	rag_docs_tmp_dir: Path,
	live_test_schema,
) -> None:
	rag_docs_dir = rag_docs_tmp_dir / "rag_docs"
	_write_rag_docs(
		rag_docs_dir,
		(("Guide", "guide.pdf", b"original pdf bytes"),),
	)
	preparer = FakePreparer()
	ingest_rag_documents(rag_docs_dir, TEST_TABLES, preparer)

	with connect_rag() as conn:
		with conn.transaction():
			conn.execute(
				sql.SQL(
					"""
					INSERT INTO {} (
						doc_id,
						emb_mod_slug,
						extractor_slug,
						name,
						filename,
						content_hash,
						extracted_text_hash
					)
					VALUES (%s, %s, %s, %s, %s, %s, %s)
					"""
				).format(sql.Identifier(TEST_TABLES.documents)),
				(
					_hex_id(999),
					EMBEDDING_MODEL_SLUG,
					EXTRACTOR_SLUG,
					"Unexpected",
					"unexpected.pdf",
					hash_bytes(b"unexpected pdf bytes"),
					hash_text("unexpected text"),
				),
			)

	with pytest.raises(RagDatabaseSanityCheckError, match="Unexpected RAG document rows"):
		sanity_check_rag_database(rag_docs_dir, TEST_TABLES)


def test_sanity_check_rag_database_ignores_soft_deleted_unexpected_rows(
	rag_docs_tmp_dir: Path,
	live_test_schema,
) -> None:
	rag_docs_dir = rag_docs_tmp_dir / "rag_docs"
	_write_rag_docs(
		rag_docs_dir,
		(("Guide", "guide.pdf", b"original pdf bytes"),),
	)
	preparer = FakePreparer()
	ingest_rag_documents(rag_docs_dir, TEST_TABLES, preparer)

	with connect_rag() as conn:
		with conn.transaction():
			conn.execute(
				sql.SQL(
					"""
					INSERT INTO {} (
						doc_id,
						emb_mod_slug,
						extractor_slug,
						name,
						filename,
						content_hash,
						extracted_text_hash,
						deleted_at,
						deletion_reason
					)
					VALUES (%s, %s, %s, %s, %s, %s, %s, now(), %s)
					"""
				).format(sql.Identifier(TEST_TABLES.documents)),
				(
					_hex_id(999),
					EMBEDDING_MODEL_SLUG,
					EXTRACTOR_SLUG,
					"Unexpected",
					"unexpected.pdf",
					hash_bytes(b"unexpected pdf bytes"),
					hash_text("unexpected text"),
					"test_inactive_row",
				),
			)

	result = sanity_check_rag_database(rag_docs_dir, TEST_TABLES)

	assert result.actual_documents == 1


def test_sanity_check_rag_database_rejects_source_hash_mismatch(
	rag_docs_tmp_dir: Path,
	live_test_schema,
) -> None:
	rag_docs_dir = rag_docs_tmp_dir / "rag_docs"
	_write_rag_docs(
		rag_docs_dir,
		(("Guide", "guide.pdf", b"original pdf bytes"),),
	)
	preparer = FakePreparer()
	ingest_rag_documents(rag_docs_dir, TEST_TABLES, preparer)
	_write_rag_docs(
		rag_docs_dir,
		(("Guide", "guide.pdf", b"changed pdf bytes"),),
	)

	with pytest.raises(RagDatabaseSanityCheckError, match="hash mismatch"):
		sanity_check_rag_database(rag_docs_dir, TEST_TABLES)
