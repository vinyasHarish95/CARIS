from dataclasses import replace

from psycopg import sql
import pytest

from backend.rag import (
	DocumentChunkDraft,
	DocumentChunkEmbeddingDraft,
	DocumentDraft,
	NeighborCorruptionError,
	NeighborDirectionError,
	PdfText,
	PreparedRagDocument,
	RagTableNames,
	RetrievalError,
	RetrievalInputError,
	connect_rag,
	drop_rag_schema,
	find_chunks_by_text,
	find_similar_chunks,
	get_neighbor_chunk,
	hash_text,
	initialize_rag_schema,
	load_chunk_page_source,
	replace_rag_documents,
)
from constants import MAX_RAG_RESULTS, N_EMBD


TEST_TABLES = RagTableNames(
	documents="test_retrieval_documents",
	document_chunks="test_retrieval_document_chunks",
	document_chunk_embeddings="test_retrieval_document_chunk_embeddings",
	pdf_visual_assets="test_retrieval_pdf_visual_assets",
	rag_logs="test_retrieval_logs",
)


@pytest.fixture()
def live_test_schema():
	drop_rag_schema(TEST_TABLES)
	initialize_rag_schema(TEST_TABLES)
	try:
		yield
	finally:
		drop_rag_schema(TEST_TABLES)


def _hex_id(value: int) -> str:
	return f"{value:064x}"


def _basis(index: int) -> tuple[float, ...]:
	values = [0.0] * N_EMBD
	values[index] = 1.0
	return tuple(values)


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


def _embedding(
	dce_id: str,
	source_dc_id: str,
	embedded_text: str,
	basis_index: int,
	typ: str,
) -> DocumentChunkEmbeddingDraft:
	return DocumentChunkEmbeddingDraft(
		dce_id=dce_id,
		source_dc_id=source_dc_id,
		embedded_text=embedded_text,
		embedding=_basis(basis_index),
		typ=typ,
	)


def _prepared_document(
	doc_id_int: int,
	name: str,
	filename: str,
	chunk_id_start: int,
	embedding_id_start: int,
	basis_start: int,
) -> PreparedRagDocument:
	first_chunk = _chunk(_hex_id(chunk_id_start), 0, f"{name} first chunk")
	second_chunk = _chunk(_hex_id(chunk_id_start + 1), 1, f"{name} second chunk")
	first_chunk = replace(first_chunk, below_dc_id=second_chunk.dc_id)
	second_chunk = replace(second_chunk, above_dc_id=first_chunk.dc_id)
	chunks = (first_chunk, second_chunk)

	document = DocumentDraft(
		doc_id=_hex_id(doc_id_int),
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

	direct_embeddings = (
		_embedding(
			_hex_id(embedding_id_start),
			first_chunk.dc_id,
			first_chunk.content,
			basis_start,
			"direct",
		),
		_embedding(
			_hex_id(embedding_id_start + 1),
			second_chunk.dc_id,
			second_chunk.content,
			basis_start + 2,
			"direct",
		),
	)
	augmented_embeddings = (
		_embedding(
			_hex_id(embedding_id_start + 2),
			first_chunk.dc_id,
			f"What does {name} first chunk say?",
			basis_start + 1,
			"qa",
		),
		_embedding(
			_hex_id(embedding_id_start + 3),
			second_chunk.dc_id,
			f"{name} second chunk says",
			basis_start + 3,
			"completion",
		),
	)
	return PreparedRagDocument(
		document=document,
		direct_embeddings=direct_embeddings,
		augmented_embeddings=augmented_embeddings,
	)


def _embedder_for_basis(index: int):
	def embedder(texts):
		assert tuple(texts) == ("query text",)
		return (_basis(index),)

	return embedder


def test_find_similar_chunks_returns_empty_list_for_empty_corpus(live_test_schema) -> None:
	assert (
		find_similar_chunks(
			"query text",
			1,
			tables=TEST_TABLES,
			embedder=_embedder_for_basis(0),
		)
		== []
	)


def test_find_similar_chunks_validates_inputs_before_db_lookup() -> None:
	def fail_embedder(_texts):
		raise AssertionError("embedder should not be called")

	with pytest.raises(RetrievalInputError):
		find_similar_chunks("", 1, tables=TEST_TABLES, embedder=fail_embedder)
	with pytest.raises(RetrievalInputError):
		find_similar_chunks(None, 1, tables=TEST_TABLES, embedder=fail_embedder)
	with pytest.raises(RetrievalInputError):
		find_similar_chunks("query text", 0, tables=TEST_TABLES, embedder=fail_embedder)
	with pytest.raises(RetrievalInputError):
		find_similar_chunks("query text", "1", tables=TEST_TABLES, embedder=fail_embedder)
	with pytest.raises(RetrievalInputError):
		find_similar_chunks(
			"query text",
			MAX_RAG_RESULTS + 1,
			tables=TEST_TABLES,
			embedder=fail_embedder,
		)
	with pytest.raises(RetrievalInputError):
		find_similar_chunks(
			"query text",
			1,
			tables=TEST_TABLES,
			embedder=fail_embedder,
			document_filename="",
		)


@pytest.mark.parametrize(
	"embedder, expected_message",
	[
		(lambda _texts: (), "Expected one query embedding, got 0"),
		(lambda _texts: ((0.0,),), f"Expected embedding dimension {N_EMBD}, got 1"),
	],
)
def test_find_similar_chunks_rejects_invalid_query_embedding_shape(
	embedder,
	expected_message,
) -> None:
	with pytest.raises(RetrievalError, match=expected_message):
		find_similar_chunks(
			"query text",
			1,
			tables=TEST_TABLES,
			embedder=embedder,
		)


def test_find_chunks_by_text_validates_inputs_before_db_lookup() -> None:
	for pattern, n_res, kwargs in (
		("", 1, {}),
		(None, 1, {}),
		("needle", 0, {}),
		("needle", True, {}),
		("needle", "1", {}),
		("needle", MAX_RAG_RESULTS + 1, {}),
		("x" * 1_001, 1, {}),
		("needle\x00suffix", 1, {}),
		("needle", 1, {"search_mode": "glob"}),
		("needle", 1, {"search_mode": []}),
		("needle", 1, {"case_sensitive": "false"}),
		("needle", 1, {"document_filename": ""}),
	):
		with pytest.raises(RetrievalInputError):
			find_chunks_by_text(
				pattern,
				n_res,
				tables=TEST_TABLES,
				**kwargs,
			)


def test_find_chunks_by_text_supports_literal_regex_filters_and_counts(
	live_test_schema,
) -> None:
	first_document = _prepared_document(
		doc_id_int=1,
		name="First Guide",
		filename="first-guide.pdf",
		chunk_id_start=10,
		embedding_id_start=100,
		basis_start=0,
	)
	second_document = _prepared_document(
		doc_id_int=2,
		name="Second Guide",
		filename="second-guide.pdf",
		chunk_id_start=20,
		embedding_id_start=200,
		basis_start=10,
	)
	replace_rag_documents(
		(first_document, second_document),
		(
			(first_document.document.name, first_document.document.filename),
			(second_document.document.name, second_document.document.filename),
		),
		TEST_TABLES,
	)

	literal = find_chunks_by_text(
		" guide first chunk",
		1,
		tables=TEST_TABLES,
		case_sensitive=False,
	)
	assert literal.matched_chunk_count == 2
	assert len(literal.results) == 1
	assert literal.results[0].document.name == "First Guide"
	assert literal.results[0].chunk.content == "First Guide first chunk"
	assert literal.db_duration_ms >= 0
	assert literal.duration_ms >= literal.db_duration_ms

	case_sensitive = find_chunks_by_text(
		" guide first chunk",
		2,
		tables=TEST_TABLES,
		case_sensitive=True,
	)
	assert case_sensitive.results == []
	assert case_sensitive.matched_chunk_count == 0

	regex = find_chunks_by_text(
		r"^Second Guide (first|second) chunk$",
		2,
		tables=TEST_TABLES,
		search_mode="regex",
		case_sensitive=True,
		document_filename="second-guide.pdf",
	)
	assert [result.chunk.chunk_idx for result in regex.results] == [0, 1]
	assert regex.matched_chunk_count == 2

	# Generated augmentation text is retrieval scaffolding, not canonical source
	# content, so lexical search must not match it.
	augmentation_only = find_chunks_by_text(
		"What does First Guide first chunk say?",
		2,
		tables=TEST_TABLES,
	)
	assert augmentation_only.results == []


def test_find_chunks_by_text_rejects_invalid_regex(live_test_schema) -> None:
	with pytest.raises(RetrievalInputError, match="valid PostgreSQL"):
		find_chunks_by_text(
			"[",
			1,
			tables=TEST_TABLES,
			search_mode="regex",
		)


def test_find_chunks_by_text_ignores_soft_deleted_documents(
	live_test_schema,
) -> None:
	original = _prepared_document(
		doc_id_int=1,
		name="Original Guide",
		filename="shared-guide.pdf",
		chunk_id_start=10,
		embedding_id_start=100,
		basis_start=0,
	)
	replacement = _prepared_document(
		doc_id_int=2,
		name="Replacement Guide",
		filename="shared-guide.pdf",
		chunk_id_start=20,
		embedding_id_start=200,
		basis_start=10,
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

	results = find_chunks_by_text("Guide", 4, tables=TEST_TABLES)
	assert results.results
	assert {result.document.name for result in results.results} == {
		"Replacement Guide"
	}


def test_find_similar_chunks_deduplicates_by_best_chunk_embedding(live_test_schema) -> None:
	prepared = _prepared_document(
		doc_id_int=1,
		name="Clinical Guide",
		filename="clinical-guide.pdf",
		chunk_id_start=10,
		embedding_id_start=100,
		basis_start=0,
	)
	replace_rag_documents(
		(prepared,),
		((prepared.document.name, prepared.document.filename),),
		TEST_TABLES,
	)

	qa_results = find_similar_chunks(
		"query text",
		2,
		tables=TEST_TABLES,
		embedder=_embedder_for_basis(1),
	)
	completion_results = find_similar_chunks(
		"query text",
		1,
		tables=TEST_TABLES,
		embedder=_embedder_for_basis(3),
	)

	assert [result.chunk.dc_id for result in qa_results] == [
		prepared.document.chunks[0].dc_id,
		prepared.document.chunks[1].dc_id,
	]
	assert qa_results[0].document.name == prepared.document.name
	assert qa_results[0].matched_embedding_type == "qa"
	assert qa_results[0].matched_text == "What does Clinical Guide first chunk say?"
	assert qa_results[0].score == pytest.approx(1.0)
	assert completion_results[0].chunk.dc_id == prepared.document.chunks[1].dc_id
	assert completion_results[0].matched_embedding_type == "completion"
	assert completion_results[0].matched_text == "Clinical Guide second chunk says"


def test_find_similar_chunks_filters_by_document_name_and_filename(
	live_test_schema,
) -> None:
	first_document = _prepared_document(
		doc_id_int=1,
		name="First Guide",
		filename="first-guide.pdf",
		chunk_id_start=10,
		embedding_id_start=100,
		basis_start=0,
	)
	second_document = _prepared_document(
		doc_id_int=2,
		name="Second Guide",
		filename="second-guide.pdf",
		chunk_id_start=20,
		embedding_id_start=200,
		basis_start=10,
	)
	replace_rag_documents(
		(first_document, second_document),
		(
			(first_document.document.name, first_document.document.filename),
			(second_document.document.name, second_document.document.filename),
		),
		TEST_TABLES,
	)

	filename_results = find_similar_chunks(
		"query text",
		2,
		tables=TEST_TABLES,
		embedder=_embedder_for_basis(11),
		document_filename="second-guide.pdf",
	)
	name_results = find_similar_chunks(
		"query text",
		2,
		tables=TEST_TABLES,
		embedder=_embedder_for_basis(11),
		document_name="Second Guide",
	)
	assert [result.document.filename for result in filename_results] == [
		"second-guide.pdf",
		"second-guide.pdf",
	]
	assert [result.document.name for result in name_results] == [
		"Second Guide",
		"Second Guide",
	]
	with pytest.raises(RetrievalInputError, match="do not match the same active"):
		find_similar_chunks(
			"query text",
			2,
			tables=TEST_TABLES,
			embedder=_embedder_for_basis(11),
			document_name="Second Guide",
			document_filename="first-guide.pdf",
		)
	with pytest.raises(RetrievalInputError, match="document_name does not match"):
		find_similar_chunks(
			"query text",
			1,
			tables=TEST_TABLES,
			embedder=lambda texts: pytest.fail("invalid filters must fail before embedding"),
			document_name="Unknown Guide",
		)
	with pytest.raises(RetrievalInputError, match="document_filename does not match"):
		find_similar_chunks(
			"query text",
			1,
			tables=TEST_TABLES,
			embedder=lambda texts: pytest.fail("invalid filters must fail before embedding"),
			document_filename="unknown.pdf",
		)
	with pytest.raises(RetrievalInputError, match="JSON null"):
		find_similar_chunks(
			"query text",
			1,
			tables=TEST_TABLES,
			embedder=_embedder_for_basis(11),
			document_name="null",
		)


def test_find_similar_chunks_ignores_soft_deleted_documents(live_test_schema) -> None:
	original = _prepared_document(
		doc_id_int=1,
		name="Original Guide",
		filename="shared-guide.pdf",
		chunk_id_start=10,
		embedding_id_start=100,
		basis_start=0,
	)
	replacement = _prepared_document(
		doc_id_int=2,
		name="Replacement Guide",
		filename="shared-guide.pdf",
		chunk_id_start=20,
		embedding_id_start=200,
		basis_start=10,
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

	results = find_similar_chunks(
		"query text",
		2,
		tables=TEST_TABLES,
		embedder=_embedder_for_basis(1),
	)

	assert results
	assert {result.document.name for result in results} == {"Replacement Guide"}
	assert original.document.chunks[0].dc_id not in {
		result.chunk.dc_id for result in results
	}


def test_get_neighbor_chunk_returns_adjacent_chunks(live_test_schema) -> None:
	prepared = _prepared_document(
		doc_id_int=1,
		name="Clinical Guide",
		filename="clinical-guide.pdf",
		chunk_id_start=10,
		embedding_id_start=100,
		basis_start=0,
	)
	replace_rag_documents(
		(prepared,),
		((prepared.document.name, prepared.document.filename),),
		TEST_TABLES,
	)

	first_chunk = prepared.document.chunks[0]
	second_chunk = prepared.document.chunks[1]

	assert get_neighbor_chunk(first_chunk.dc_id, "above", TEST_TABLES) is None
	below = get_neighbor_chunk(first_chunk.dc_id, "below", TEST_TABLES)
	above = get_neighbor_chunk(second_chunk.dc_id, "above", TEST_TABLES)

	assert below is not None
	assert below.dc_id == second_chunk.dc_id
	assert above is not None
	assert above.dc_id == first_chunk.dc_id

	with pytest.raises(NeighborDirectionError):
		get_neighbor_chunk(first_chunk.dc_id, "sideways", TEST_TABLES)


def test_inactive_chunk_tools_return_no_runtime_source(live_test_schema) -> None:
	original = _prepared_document(
		doc_id_int=1,
		name="Original Guide",
		filename="shared-guide.pdf",
		chunk_id_start=10,
		embedding_id_start=100,
		basis_start=0,
	)
	replacement = _prepared_document(
		doc_id_int=2,
		name="Replacement Guide",
		filename="shared-guide.pdf",
		chunk_id_start=20,
		embedding_id_start=200,
		basis_start=10,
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

	old_chunk = original.document.chunks[0]
	new_chunk = replacement.document.chunks[0]

	assert get_neighbor_chunk(old_chunk.dc_id, "below", TEST_TABLES) is None
	assert load_chunk_page_source(old_chunk.dc_id, TEST_TABLES) is None
	assert load_chunk_page_source(new_chunk.dc_id, TEST_TABLES) is not None


def test_get_neighbor_chunk_rejects_cross_document_neighbor(live_test_schema) -> None:
	first_document = _prepared_document(
		doc_id_int=1,
		name="First Guide",
		filename="first-guide.pdf",
		chunk_id_start=10,
		embedding_id_start=100,
		basis_start=0,
	)
	second_document = _prepared_document(
		doc_id_int=2,
		name="Second Guide",
		filename="second-guide.pdf",
		chunk_id_start=20,
		embedding_id_start=200,
		basis_start=10,
	)
	replace_rag_documents(
		(first_document, second_document),
		(
			(first_document.document.name, first_document.document.filename),
			(second_document.document.name, second_document.document.filename),
		),
		TEST_TABLES,
	)

	with connect_rag() as conn:
		with conn.transaction():
			conn.execute(
				sql.SQL("UPDATE {} SET below_dc_id = %s WHERE dc_id = %s").format(
					sql.Identifier(TEST_TABLES.document_chunks)
				),
				(
					second_document.document.chunks[0].dc_id,
					first_document.document.chunks[0].dc_id,
				),
			)

	with pytest.raises(NeighborCorruptionError):
		get_neighbor_chunk(first_document.document.chunks[0].dc_id, "below", TEST_TABLES)
