import pytest

from backend.rag import (
	InvalidTableNameError,
	RagTableNames,
	connect_rag,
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


def test_initialize_rag_schema_creates_supporting_indexes() -> None:
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_rag_schema(TEST_TABLES)
		expected_indexes = {
			f"{TEST_TABLES.documents}_name_idx",
			f"{TEST_TABLES.documents}_filename_idx",
			f"{TEST_TABLES.documents}_active_name_idx",
			f"{TEST_TABLES.documents}_active_filename_idx",
			f"{TEST_TABLES.documents}_deleted_at_idx",
			f"{TEST_TABLES.document_chunk_embeddings}_source_dc_id_idx",
			f"{TEST_TABLES.rag_logs}_created_at_idx",
		}

		with connect_rag() as conn:
			with conn.transaction():
				rows = conn.execute(
					"""
					SELECT indexname
					FROM pg_indexes
					WHERE schemaname = current_schema()
					AND indexname = ANY(%s)
					""",
					(list(expected_indexes),),
				).fetchall()

		assert {row[0] for row in rows} == expected_indexes
	finally:
		drop_rag_schema(TEST_TABLES)


def test_initialize_rag_schema_creates_soft_delete_columns() -> None:
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_rag_schema(TEST_TABLES)

		with connect_rag() as conn:
			with conn.transaction():
				rows = conn.execute(
					"""
					SELECT column_name
					FROM information_schema.columns
					WHERE table_schema = current_schema()
					AND table_name = %s
					AND column_name = ANY(%s)
					""",
					(
						TEST_TABLES.documents,
						["deleted_at", "deletion_reason"],
					),
				).fetchall()

		assert {row[0] for row in rows} == {"deleted_at", "deletion_reason"}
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
