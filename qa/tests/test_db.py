from __future__ import annotations

import os
import secrets
import urllib.parse

import pytest

from backend.rag.db import run_rag_transaction
from backend.rag.logs import write_rag_log
from qa.db import (
	QA_CORPUS_SCHEMA,
	QA_RAG_TABLES,
	_with_search_path,
	activate_run,
	bootstrap,
	list_runs,
	normalize_run_id,
	reset_run,
)


def test_list_runs_filters_malformed_schema_lookalikes(monkeypatch) -> None:
	from qa import db

	monkeypatch.setattr(db, "use_search_path", lambda schemas: tuple(schemas))
	monkeypatch.setattr(
		db.ragdb,
		"run_rag_transaction",
		lambda operation: [
			("qa_run_good_1",),
			("qa_run_Bad-Hyphen",),
			("qa_run_",),
			("qa_run_" + "x" * 41,),
		],
	)
	assert list_runs() == ["good_1"]


def test_public_corpus_check_treats_validation_failure_as_stale(monkeypatch) -> None:
	from qa import db

	monkeypatch.setattr(db, "use_search_path", lambda schemas: tuple(schemas))

	def fail_validation(_directory):
		raise db.RagDatabaseSanityCheckError("stale corpus")

	monkeypatch.setattr(db, "_load_expected_rag_documents", fail_validation)
	assert db._public_corpus_is_current() is False


def test_public_corpus_check_propagates_unexpected_failures(monkeypatch) -> None:
	from qa import db

	monkeypatch.setattr(db, "use_search_path", lambda schemas: tuple(schemas))

	def fail_unexpectedly(_directory):
		raise RuntimeError("filesystem unavailable")

	monkeypatch.setattr(db, "_load_expected_rag_documents", fail_unexpectedly)
	with pytest.raises(RuntimeError, match="filesystem unavailable"):
		db._public_corpus_is_current()


def test_unexpected_public_check_failure_never_authorizes_ingestion(
	monkeypatch,
) -> None:
	from qa import db

	ingestion_calls: list[bool] = []

	def fail_check():
		raise RuntimeError("database unavailable")

	monkeypatch.setattr(db, "_public_corpus_is_current", fail_check)
	monkeypatch.setattr(
		db,
		"ingest_rag_documents",
		lambda: ingestion_calls.append(True),
	)
	with pytest.raises(RuntimeError, match="database unavailable"):
		db.ensure_public_corpus()
	assert ingestion_calls == []


def test_corpus_sync_never_copies_public_visual_assets(monkeypatch) -> None:
	from qa import db

	inserted_relations: list[tuple[str, str]] = []

	class _Connection:
		def execute(self, *args, **kwargs):
			return None

	monkeypatch.setattr(
		db,
		"_insert_missing_rows",
		lambda conn, target, source, columns: inserted_relations.append(
			(target, source)
		),
	)
	monkeypatch.setattr(db, "_table_count", lambda conn, table_name: 0)
	monkeypatch.setattr(
		db.ragdb,
		"run_rag_transaction",
		lambda operation: operation(_Connection()),
	)

	db._sync_corpus_from_public()

	assert inserted_relations == [
		(db.QA_RAG_TABLES.documents, db.DEFAULT_RAG_TABLES.documents),
		(
			db.QA_RAG_TABLES.document_chunks,
			db.DEFAULT_RAG_TABLES.document_chunks,
		),
	]


def test_with_search_path_uses_percent_encoding_not_plus() -> None:
	url = _with_search_path(
		"postgresql://user:pass@example.test/db?sslmode=require",
		("qa_run_test", "qa_corpus", "public"),
	)
	assert "+search_path" not in url
	assert "%20search_path" in url
	query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
	assert query["sslmode"] == "require"
	assert query["options"] == "-c search_path=qa_run_test,qa_corpus,public"


@pytest.mark.parametrize(
	("raw", "expected"),
	[("Smoke_1", "smoke_1"), ("x", "x"), ("abc123", "abc123")],
)
def test_normalize_run_id(raw: str, expected: str) -> None:
	assert normalize_run_id(raw) == expected


@pytest.mark.parametrize("raw", ["", "-bad", "has space", "a" * 41])
def test_normalize_run_id_rejects_unsafe_values(raw: str) -> None:
	with pytest.raises(Exception):
		normalize_run_id(raw)


def test_activate_run_enables_plaintext_for_synthetic_inputs_without_mutating_tier(
	monkeypatch,
) -> None:
	from qa import db

	monkeypatch.setattr(db, "schema_exists", lambda _schema: True)
	monkeypatch.setattr(db, "use_search_path", lambda schemas: tuple(schemas))
	monkeypatch.setenv("CARIS_OPENAI_SERVICE_TIER", "legacy-value")

	search_path = activate_run("smoke")

	assert search_path == ("qa_run_smoke", QA_CORPUS_SCHEMA, "public")
	assert os.environ["CARIS_RAG_LOG_USER_INPUTS_PLAINTEXT"] == "true"
	assert os.environ["CARIS_OPENAI_SERVICE_TIER"] == "legacy-value"


@pytest.mark.skipif(
	os.environ.get("CARIS_QA_LIVE_DB_TESTS") != "1",
	reason="set CARIS_QA_LIVE_DB_TESTS=1 for isolated Postgres integration",
)
def test_embeddings_are_read_through_view_without_vector_copy() -> None:
	run_id = f"pytest_{secrets.token_hex(6)}"
	try:
		bootstrap(run_id)

		def inspect(conn):
			relation_kind = conn.execute(
				"""
				SELECT c.relkind
				FROM pg_class c
				JOIN pg_namespace n ON n.oid = c.relnamespace
				WHERE n.nspname = %s AND c.relname = %s
				""",
				(QA_CORPUS_SCHEMA, QA_RAG_TABLES.document_chunk_embeddings),
			).fetchone()[0]
			qa_count = conn.execute(
				f"SELECT count(*) FROM {QA_CORPUS_SCHEMA}."
				f"{QA_RAG_TABLES.document_chunk_embeddings}"
			).fetchone()[0]
			public_count = conn.execute(
				"SELECT count(*) FROM public.document_chunk_embeddings"
			).fetchone()[0]
			is_updatable = conn.execute(
				"""
				SELECT is_updatable
				FROM information_schema.views
				WHERE table_schema = %s AND table_name = %s
				""",
				(QA_CORPUS_SCHEMA, QA_RAG_TABLES.document_chunk_embeddings),
			).fetchone()[0]
			return relation_kind, is_updatable, int(qa_count), int(public_count)

		relation_kind, is_updatable, qa_count, public_count = run_rag_transaction(
			inspect
		)
		assert relation_kind == "v"
		assert is_updatable == "NO"
		assert qa_count == public_count > 0
	finally:
		reset_run(run_id)


@pytest.mark.skipif(
	os.environ.get("CARIS_QA_LIVE_DB_TESTS") != "1",
	reason="set CARIS_QA_LIVE_DB_TESTS=1 for isolated Postgres integration",
)
def test_default_backend_log_is_shadowed_into_qa_schema() -> None:
	run_id = f"pytest_{secrets.token_hex(6)}"
	event = f"qa.pytest.isolation.{secrets.token_hex(8)}"
	try:
		bootstrap(run_id)
		activate_run(run_id)

		def counts(conn):
			public_count = conn.execute(
				"SELECT count(*) FROM public.rag_logs WHERE event = %s",
				(event,),
			).fetchone()[0]
			qa_count = conn.execute(
				f"SELECT count(*) FROM {QA_CORPUS_SCHEMA}.rag_logs WHERE event = %s",
				(event,),
			).fetchone()[0]
			return int(public_count), int(qa_count)

		assert run_rag_transaction(counts) == (0, 0)
		write_rag_log("INFO", event, {"synthetic": True}, source="qa.tests")
		assert run_rag_transaction(counts) == (0, 1)
	finally:
		reset_run(run_id)
