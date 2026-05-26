from dataclasses import replace

from psycopg import sql
import pytest

from backend.rag import (
	DocumentChunkDraft,
	DocumentChunkEmbeddingDraft,
	DocumentDraft,
	PdfText,
	PreparedRagDocument,
	RagTableNames,
	connect_rag,
	drop_rag_schema,
	hash_text,
	initialize_rag_schema,
	replace_rag_documents,
	rag_schema_exists,
)
from constants import N_EMBD


TEST_TABLES = RagTableNames(
	documents="test_rag_documents",
	document_chunks="test_rag_document_chunks",
	document_chunk_embeddings="test_rag_document_chunk_embeddings",
	pdf_visual_assets="test_rag_pdf_visual_assets",
	rag_logs="test_rag_logs",
)


@pytest.fixture()
def live_test_schema():
	drop_rag_schema(TEST_TABLES)
	initialize_rag_schema(TEST_TABLES)
	try:
		yield
	finally:
		drop_rag_schema(TEST_TABLES)


def _hex_id(char: str) -> str:
	return char * 64


def _embedding(value: float) -> tuple[float, ...]:
	return (value,) * N_EMBD


def _chunk(dc_id: str, chunk_idx: int, content: str) -> DocumentChunkDraft:
	return DocumentChunkDraft(
		dc_id=dc_id,
		chunk_idx=chunk_idx,
		content=content,
		content_hash=hash_text(content),
		page_start=chunk_idx + 1,
		page_end=chunk_idx + 1,
		above_dc_id=None,
		below_dc_id=None,
	)


def _prepared_document(
	doc_id: str = _hex_id("d"),
	name: str = "Document",
	filename: str = "document.pdf",
	chunk_prefix: str = "a",
	embedding_prefix: str = "e",
) -> PreparedRagDocument:
	first_chunk = _chunk(_hex_id(chunk_prefix), 0, f"{name} first chunk")
	second_chunk = _chunk(_hex_id(chr(ord(chunk_prefix) + 1)), 1, f"{name} second chunk")
	first_chunk = replace(first_chunk, below_dc_id=second_chunk.dc_id)
	second_chunk = replace(second_chunk, above_dc_id=first_chunk.dc_id)
	chunks = (first_chunk, second_chunk)

	document = DocumentDraft(
		doc_id=doc_id,
		emb_mod_slug="openai/text-embedding-3-large",
		extractor_slug="pdfminer.six==20260107",
		name=name,
		filename=filename,
		content_hash=hash_text(f"{name}:{filename}:content"),
		extracted_text_hash=hash_text(f"{name}:{filename}:text"),
		pdf_text=PdfText(
			filename=filename,
			pages=(),
			full_text=f"{name} full text",
		),
		chunks=chunks,
	)

	direct_embeddings = tuple(
		DocumentChunkEmbeddingDraft(
			dce_id=_hex_id(chr(ord(embedding_prefix) + idx)),
			source_dc_id=chunk.dc_id,
			embedded_text=chunk.content,
			embedding=_embedding(float(idx)),
			typ="direct",
		)
		for idx, chunk in enumerate(chunks)
	)
	augmented_embeddings = (
		DocumentChunkEmbeddingDraft(
			dce_id=_hex_id(chr(ord(embedding_prefix) + 2)),
			source_dc_id=first_chunk.dc_id,
			embedded_text="What is first?",
			embedding=_embedding(10.0),
			typ="qa",
		),
		DocumentChunkEmbeddingDraft(
			dce_id=_hex_id(chr(ord(embedding_prefix) + 3)),
			source_dc_id=second_chunk.dc_id,
			embedded_text="The second chunk says",
			embedding=_embedding(11.0),
			typ="completion",
		),
	)
	return PreparedRagDocument(
		document=document,
		direct_embeddings=direct_embeddings,
		augmented_embeddings=augmented_embeddings,
	)


def _table_count(table_name: str) -> int:
	with connect_rag() as conn:
		with conn.transaction():
			row = conn.execute(
				sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(table_name))
			).fetchone()
			assert row is not None
			return int(row[0])


def _document_soft_delete_rows() -> list[tuple[str, str, bool, str | None]]:
	with connect_rag() as conn:
		with conn.transaction():
			return conn.execute(
				sql.SQL(
					"""
					SELECT name, filename, deleted_at IS NOT NULL, deletion_reason
					FROM {}
					ORDER BY name, filename
					"""
				).format(sql.Identifier(TEST_TABLES.documents))
			).fetchall()


def _active_document_rows() -> list[tuple[str, str]]:
	with connect_rag() as conn:
		with conn.transaction():
			return conn.execute(
				sql.SQL(
					"""
					SELECT name, filename
					FROM {}
					WHERE deleted_at IS NULL
					ORDER BY name, filename
					"""
				).format(sql.Identifier(TEST_TABLES.documents))
			).fetchall()


def test_replace_rag_documents_inserts_document_chunks_and_embeddings(live_test_schema) -> None:
	prepared = _prepared_document()

	replace_rag_documents(
		(prepared,),
		((prepared.document.name, prepared.document.filename),),
		TEST_TABLES,
	)

	assert _table_count(TEST_TABLES.documents) == 1
	assert _table_count(TEST_TABLES.document_chunks) == 2
	assert _table_count(TEST_TABLES.document_chunk_embeddings) == 4

	with connect_rag() as conn:
		with conn.transaction():
			rows = conn.execute(
				sql.SQL(
					"""
					SELECT chunk_idx, above_dc_id, below_dc_id
					FROM {}
					ORDER BY chunk_idx
					"""
				).format(sql.Identifier(TEST_TABLES.document_chunks))
			).fetchall()

	assert rows == [
		(0, None, prepared.document.chunks[1].dc_id),
		(1, prepared.document.chunks[0].dc_id, None),
	]


def test_delete_document_cascades_to_chunks_and_embeddings(live_test_schema) -> None:
	prepared = _prepared_document()
	replace_rag_documents(
		(prepared,),
		((prepared.document.name, prepared.document.filename),),
		TEST_TABLES,
	)

	with connect_rag() as conn:
		with conn.transaction():
			conn.execute(
				sql.SQL("DELETE FROM {} WHERE doc_id = %s").format(
					sql.Identifier(TEST_TABLES.documents)
				),
				(prepared.document.doc_id,),
			)

	assert _table_count(TEST_TABLES.documents) == 0
	assert _table_count(TEST_TABLES.document_chunks) == 0
	assert _table_count(TEST_TABLES.document_chunk_embeddings) == 0


def test_replace_rag_documents_replaces_by_same_filename(live_test_schema) -> None:
	original = _prepared_document(
		doc_id=_hex_id("d"),
		name="Original",
		filename="shared.pdf",
		chunk_prefix="a",
		embedding_prefix="e",
	)
	replacement = _prepared_document(
		doc_id=_hex_id("f"),
		name="Replacement",
		filename="shared.pdf",
		chunk_prefix="c",
		embedding_prefix="i",
	)
	replace_rag_documents(
		(original,),
		((original.document.name, original.document.filename),),
		TEST_TABLES,
	)

	replace_rag_documents(
		(replacement,),
		((replacement.document.name, replacement.document.filename),),
		TEST_TABLES,
	)

	assert _active_document_rows() == [("Replacement", "shared.pdf")]
	assert _document_soft_delete_rows() == [
		("Original", "shared.pdf", True, "replaced_by_manifest_document"),
		("Replacement", "shared.pdf", False, None),
	]
	assert _table_count(TEST_TABLES.documents) == 2
	assert _table_count(TEST_TABLES.document_chunks) == 4
	assert _table_count(TEST_TABLES.document_chunk_embeddings) == 8


def test_replace_rag_documents_prunes_unconfigured_pairs(live_test_schema) -> None:
	kept = _prepared_document(
		doc_id=_hex_id("d"),
		name="Kept",
		filename="kept.pdf",
		chunk_prefix="a",
		embedding_prefix="e",
	)
	pruned = _prepared_document(
		doc_id=_hex_id("f"),
		name="Pruned",
		filename="pruned.pdf",
		chunk_prefix="c",
		embedding_prefix="i",
	)
	replace_rag_documents(
		(kept, pruned),
		(
			(kept.document.name, kept.document.filename),
			(pruned.document.name, pruned.document.filename),
		),
		TEST_TABLES,
	)

	replace_rag_documents(
		(),
		((kept.document.name, kept.document.filename),),
		TEST_TABLES,
	)

	assert _active_document_rows() == [("Kept", "kept.pdf")]
	assert _document_soft_delete_rows() == [
		("Kept", "kept.pdf", False, None),
		("Pruned", "pruned.pdf", True, "removed_from_manifest"),
	]
	assert _table_count(TEST_TABLES.documents) == 2
	assert _table_count(TEST_TABLES.document_chunks) == 4
	assert _table_count(TEST_TABLES.document_chunk_embeddings) == 8


def test_replace_rag_documents_rolls_back_failed_transaction(live_test_schema) -> None:
	first = _prepared_document(
		doc_id=_hex_id("d"),
		name="First",
		filename="first.pdf",
		chunk_prefix="a",
		embedding_prefix="e",
	)
	duplicate_doc_id = _prepared_document(
		doc_id=_hex_id("d"),
		name="Duplicate",
		filename="duplicate.pdf",
		chunk_prefix="c",
		embedding_prefix="g",
	)

	with pytest.raises(Exception):
		replace_rag_documents(
			(first, duplicate_doc_id),
			(
				(first.document.name, first.document.filename),
				(duplicate_doc_id.document.name, duplicate_doc_id.document.filename),
			),
			TEST_TABLES,
		)

	assert rag_schema_exists(TEST_TABLES)
	assert _table_count(TEST_TABLES.documents) == 0
	assert _table_count(TEST_TABLES.document_chunks) == 0
	assert _table_count(TEST_TABLES.document_chunk_embeddings) == 0
