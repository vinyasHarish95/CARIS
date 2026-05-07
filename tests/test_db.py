import pytest

from backend.rag import (
	InvalidTableNameError,
	RagTableNames,
	create_rag_connection_pool,
	drop_rag_schema,
	initialize_rag_schema,
	rag_schema_exists,
	vector_extension_exists,
)


TEST_TABLES = RagTableNames(
	documents="test_rag_documents",
	document_chunks="test_rag_document_chunks",
	document_chunk_embeddings="test_rag_document_chunk_embeddings",
	rag_logs="test_rag_logs",
)


def test_rag_table_names_reject_invalid_identifier() -> None:
	with pytest.raises(InvalidTableNameError):
		RagTableNames(documents="bad-name").validate()


def test_initialize_rag_schema_live_test_tables() -> None:
	drop_rag_schema(TEST_TABLES)
	try:
		assert not rag_schema_exists(TEST_TABLES)

		initialize_rag_schema(TEST_TABLES)

		assert rag_schema_exists(TEST_TABLES)
		assert vector_extension_exists()
	finally:
		drop_rag_schema(TEST_TABLES)


def test_create_rag_connection_pool_live_serializable_connection() -> None:
	initialize_rag_schema(TEST_TABLES)
	pool = create_rag_connection_pool()
	try:
		with pool.connection() as conn:
			with conn.transaction():
				row = conn.execute("SHOW transaction_isolation").fetchone()
				assert row is not None
				assert row[0] == "serializable"
	finally:
		pool.close()
		drop_rag_schema(TEST_TABLES)
