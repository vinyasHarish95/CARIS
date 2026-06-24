from psycopg import sql
import pytest
import time

from backend.rag import (
	RAG_LOG_USER_INPUTS_PLAINTEXT_ENV,
	RagLogError,
	RagTableNames,
	connect_rag,
	drop_rag_schema,
	initialize_rag_schema,
	try_write_rag_log,
	user_input_log_details,
	write_rag_log,
)
from backend.rag.chunking import hash_text
from version import CARIS_VERSION


TEST_TABLES = RagTableNames(
	documents="test_logs_documents",
	document_chunks="test_logs_document_chunks",
	document_chunk_embeddings="test_logs_document_chunk_embeddings",
	pdf_visual_assets="test_logs_pdf_visual_assets",
	rag_logs="test_logs_rag_logs",
)


@pytest.fixture()
def live_test_schema():
	drop_rag_schema(TEST_TABLES)
	initialize_rag_schema(TEST_TABLES)
	try:
		yield
	finally:
		drop_rag_schema(TEST_TABLES)


def test_write_rag_log_persists_jsonb_details(live_test_schema) -> None:
	rl_id = write_rag_log(
		"INFO",
		"test.event",
		{"count": 2, "filenames": ("guide.pdf",)},
		tables=TEST_TABLES,
		source="tests",
	)

	with connect_rag() as conn:
		with conn.transaction():
			row = conn.execute(
				sql.SQL(
					"""
					SELECT level, event, source, run_id, details
					FROM {}
					WHERE rl_id = %s
					"""
				).format(sql.Identifier(TEST_TABLES.rag_logs)),
				(rl_id,),
			).fetchone()

	assert row == (
		"INFO",
		"test.event",
		"tests",
		None,
		{
			"caris_version": CARIS_VERSION,
			"count": 2,
			"filenames": ["guide.pdf"],
		},
	)


def test_write_rag_log_overrides_caller_supplied_caris_version(live_test_schema) -> None:
	rl_id = write_rag_log(
		"INFO",
		"test.event",
		{"caris_version": "caller-supplied"},
		tables=TEST_TABLES,
		source="tests",
	)

	details = _log_details(rl_id)

	assert details["caris_version"] == CARIS_VERSION


def test_write_rag_log_sanitizes_nul_chars_in_jsonb_details(live_test_schema) -> None:
	rl_id = write_rag_log(
		"INFO",
		"test.nul_event",
		{
			"message": "hello\x00world",
			"nested": {"bad\x00key": ["a\x00b"]},
		},
		tables=TEST_TABLES,
		source="tests",
	)

	details = _log_details(rl_id)

	assert details["message"] == "hello world"
	assert details["nested"] == {"bad key": ["a b"]}


def test_try_write_rag_log_persists_caris_version(live_test_schema) -> None:
	rl_id = try_write_rag_log(
		"INFO",
		"test.async_event",
		{"count": 1},
		tables=TEST_TABLES,
		source="tests",
	)
	assert rl_id is not None

	details = _wait_for_log_details(rl_id)

	assert details["caris_version"] == CARIS_VERSION
	assert details["count"] == 1


def test_write_rag_log_rejects_invalid_level(live_test_schema) -> None:
	with pytest.raises(RagLogError):
		write_rag_log(
			"TRACE",  # type: ignore[arg-type]
			"test.event",
			tables=TEST_TABLES,
			source="tests",
		)


@pytest.mark.parametrize(
	"kwargs, expected_message",
	[
		({"event": ""}, "event"),
		({"source": ""}, "source"),
		({"run_id": "not-hex"}, "run_id"),
		({"details": "not a mapping"}, "details"),
	],
)
def test_write_rag_log_rejects_invalid_metadata(
	live_test_schema,
	kwargs,
	expected_message,
) -> None:
	arguments = {
		"level": "INFO",
		"event": "test.event",
		"details": {},
		"tables": TEST_TABLES,
		"source": "tests",
	}
	arguments.update(kwargs)

	with pytest.raises(RagLogError, match=expected_message):
		write_rag_log(**arguments)


def test_user_input_log_details_hashes_text_by_default(monkeypatch) -> None:
	monkeypatch.delenv(RAG_LOG_USER_INPUTS_PLAINTEXT_ENV, raising=False)

	details = user_input_log_details("patient-specific question")

	assert details["mode"] == "sha3_256"
	assert details["chars"] == len("patient-specific question")
	assert len(details["sha3_256"]) == 64
	assert "text" not in details


def test_user_input_log_details_can_include_plaintext(monkeypatch) -> None:
	monkeypatch.setenv(RAG_LOG_USER_INPUTS_PLAINTEXT_ENV, "true")

	details = user_input_log_details("patient-specific question")

	assert details["mode"] == "plaintext"
	assert details["text"] == "patient-specific question"
	assert len(details["sha3_256"]) == 64


def test_user_input_log_details_sanitizes_nul_chars(monkeypatch) -> None:
	monkeypatch.setenv(RAG_LOG_USER_INPUTS_PLAINTEXT_ENV, "true")

	details = user_input_log_details("hello\x00world")

	assert details["mode"] == "plaintext"
	assert details["text"] == "hello world"
	assert details["chars"] == len("hello world")
	assert details["sha3_256"] == hash_text("hello world")


def test_user_input_log_details_explicit_plaintext_override(monkeypatch) -> None:
	monkeypatch.setenv(RAG_LOG_USER_INPUTS_PLAINTEXT_ENV, "false")

	details = user_input_log_details("patient-specific question", plaintext=True)

	assert details["mode"] == "plaintext"
	assert details["text"] == "patient-specific question"


def test_user_input_log_details_requires_string() -> None:
	with pytest.raises(TypeError, match="string"):
		user_input_log_details(123)  # type: ignore[arg-type]


def _log_details(rl_id: str) -> dict:
	with connect_rag() as conn:
		with conn.transaction():
			row = conn.execute(
				sql.SQL("SELECT details FROM {} WHERE rl_id = %s").format(
					sql.Identifier(TEST_TABLES.rag_logs)
				),
				(rl_id,),
			).fetchone()
	assert row is not None
	return row[0]


def _wait_for_log_details(rl_id: str) -> dict:
	deadline = time.monotonic() + 5.0
	while time.monotonic() < deadline:
		with connect_rag() as conn:
			with conn.transaction():
				row = conn.execute(
					sql.SQL("SELECT details FROM {} WHERE rl_id = %s").format(
						sql.Identifier(TEST_TABLES.rag_logs)
					),
					(rl_id,),
				).fetchone()
		if row is not None:
			return row[0]
		time.sleep(0.05)
	raise AssertionError(f"Timed out waiting for RAG log row {rl_id}")
