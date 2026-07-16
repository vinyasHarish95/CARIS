from contextlib import contextmanager
import re

import pytest
from psycopg import OperationalError, sql
from psycopg.errors import (
	CheckViolation,
	LockNotAvailable,
	QueryCanceled,
	SerializationFailure,
)
from psycopg_pool import PoolTimeout

import backend.rag.db as rag_db
from backend.rag import (
	InvalidTableNameError,
	ObservabilityTableNames,
	RagTableNames,
	connect_rag,
	create_rag_connection_pool,
	drop_observability_schema,
	drop_rag_schema,
	initialize_observability_schema,
	initialize_rag_schema,
	observability_schema_exists,
	rag_schema_exists,
	run_rag_transaction,
	vector_extension_exists,
)
from version import CARIS_VERSION


TEST_TABLES = RagTableNames(
	documents="test_rag_documents",
	document_chunks="test_rag_document_chunks",
	document_chunk_embeddings="test_rag_document_chunk_embeddings",
	pdf_visual_assets="test_rag_pdf_visual_assets",
	rag_logs="test_rag_logs",
)
TEST_OBSERVABILITY_TABLES = ObservabilityTableNames(
	users="test_users",
	user_profiles="test_user_profiles",
	user_emails="test_user_emails",
	user_onboarding="test_user_onboarding",
	fast_track_users="test_fast_track_users",
	user_data_consents="test_user_data_consents",
	user_phone_numbers="test_user_phone_numbers",
	phone_number_link_attempts="test_phone_number_link_attempts",
	user_global_memories="test_user_global_memories",
	user_personal_memories="test_user_personal_memories",
	simple_chats="test_simple_chats",
	simple_chat_titles="test_simple_chat_titles",
	simple_chat_summaries="test_simple_chat_summaries",
	simple_chat_visible_messages="test_simple_chat_visible_messages",
	chat_turn_observations="test_chat_turn_observations",
	chat_tool_call_observations="test_chat_tool_call_observations",
	chat_rag_retrieval_observations="test_chat_rag_retrieval_observations",
	chat_rag_retrieval_chunks="test_chat_rag_retrieval_chunks",
	chat_turn_citations="test_chat_turn_citations",
	chat_response_claims="test_chat_response_claims",
	chat_response_claim_citations="test_chat_response_claim_citations",
	chat_turn_notes="test_chat_turn_notes",
	chat_turn_evaluations="test_chat_turn_evaluations",
	chat_turn_themes="test_chat_turn_themes",
	chat_turn_escalations="test_chat_turn_escalations",
	voice_call_sessions="test_voice_call_sessions",
	voice_call_turns="test_voice_call_turns",
	admin_dashboard_preferences="test_admin_dashboard_preferences",
)


def test_rag_table_names_reject_invalid_identifier() -> None:
	with pytest.raises(InvalidTableNameError):
		RagTableNames(documents="bad-name").validate()


def test_observability_table_names_reject_invalid_identifier() -> None:
	with pytest.raises(InvalidTableNameError):
		ObservabilityTableNames(users="bad-name").validate()


def test_run_rag_transaction_retries_serialization_failure(monkeypatch) -> None:
	@contextmanager
	def fake_transaction():
		yield

	class FakeConnection:
		def transaction(self):
			return fake_transaction()

	attempted = 0

	@contextmanager
	def fake_connect_rag():
		yield FakeConnection()

	def work(_conn):
		nonlocal attempted
		attempted += 1
		if attempted == 1:
			raise SerializationFailure("retry")
		return "ok"

	monkeypatch.setattr(rag_db, "connect_rag", fake_connect_rag)
	monkeypatch.setattr(rag_db.time, "sleep", lambda _seconds: None)

	assert run_rag_transaction(work, attempts=2) == "ok"
	assert attempted == 2


def test_run_rag_transaction_retries_connection_failure_on_transaction_enter(
	monkeypatch,
) -> None:
	transaction_enters = 0
	work_calls = 0
	pool_refreshes = 0

	@contextmanager
	def fake_transaction():
		nonlocal transaction_enters
		transaction_enters += 1
		if transaction_enters == 1:
			raise OperationalError(
				"consuming input failed: SSL connection has been closed unexpectedly"
			)
		yield

	class FakeConnection:
		def transaction(self):
			return fake_transaction()

	@contextmanager
	def fake_connect_rag():
		yield FakeConnection()

	def refresh_pool():
		nonlocal pool_refreshes
		pool_refreshes += 1

	def work(_conn):
		nonlocal work_calls
		work_calls += 1
		return "ok"

	monkeypatch.setattr(rag_db, "connect_rag", fake_connect_rag)
	monkeypatch.setattr(
		rag_db,
		"_refresh_rag_pool_after_connection_failure",
		refresh_pool,
	)
	monkeypatch.setattr(rag_db.time, "sleep", lambda _seconds: None)

	assert run_rag_transaction(work, attempts=2) == "ok"
	assert transaction_enters == 2
	assert work_calls == 1
	assert pool_refreshes == 1


def test_run_rag_transaction_raises_after_connection_retries_exhausted(
	monkeypatch,
) -> None:
	transaction_enters = 0
	work_calls = 0
	pool_refreshes = 0
	sleep_delays = []

	@contextmanager
	def fake_transaction():
		nonlocal transaction_enters
		transaction_enters += 1
		raise OperationalError("database unavailable")
		yield

	class FakeConnection:
		def transaction(self):
			return fake_transaction()

	@contextmanager
	def fake_connect_rag():
		yield FakeConnection()

	def refresh_pool():
		nonlocal pool_refreshes
		pool_refreshes += 1

	def work(_conn):
		nonlocal work_calls
		work_calls += 1

	monkeypatch.setattr(rag_db, "connect_rag", fake_connect_rag)
	monkeypatch.setattr(
		rag_db,
		"_refresh_rag_pool_after_connection_failure",
		refresh_pool,
	)
	monkeypatch.setattr(rag_db.time, "sleep", sleep_delays.append)

	with pytest.raises(OperationalError, match="database unavailable"):
		run_rag_transaction(work, attempts=2)
	assert transaction_enters == 2
	assert work_calls == 0
	assert pool_refreshes == 2
	assert sleep_delays == [rag_db._serializable_retry_delay_seconds(1)]


def test_run_rag_transaction_does_not_retry_ambiguous_commit_failure(
	monkeypatch,
) -> None:
	work_calls = 0
	pool_refreshes = 0

	@contextmanager
	def fake_transaction():
		yield
		raise OperationalError("SSL connection closed while committing")

	class FakeConnection:
		def transaction(self):
			return fake_transaction()

	@contextmanager
	def fake_connect_rag():
		yield FakeConnection()

	def refresh_pool():
		nonlocal pool_refreshes
		pool_refreshes += 1

	def work(_conn):
		nonlocal work_calls
		work_calls += 1
		return "maybe committed"

	monkeypatch.setattr(rag_db, "connect_rag", fake_connect_rag)
	monkeypatch.setattr(
		rag_db,
		"_refresh_rag_pool_after_connection_failure",
		refresh_pool,
	)
	monkeypatch.setattr(rag_db.time, "sleep", lambda _seconds: None)

	with pytest.raises(OperationalError, match="committing"):
		run_rag_transaction(work, attempts=2)
	assert work_calls == 1
	assert pool_refreshes == 1


@pytest.mark.parametrize(
	"error_type",
	[QueryCanceled, LockNotAvailable, PoolTimeout],
)
def test_run_rag_transaction_does_not_retry_operational_timeouts(
	monkeypatch,
	error_type,
) -> None:
	work_calls = 0
	pool_refreshes = 0

	@contextmanager
	def fake_transaction():
		yield

	class FakeConnection:
		def transaction(self):
			return fake_transaction()

	@contextmanager
	def fake_connect_rag():
		yield FakeConnection()

	def refresh_pool():
		nonlocal pool_refreshes
		pool_refreshes += 1

	def work(_conn):
		nonlocal work_calls
		work_calls += 1
		raise error_type("configured database timeout")

	monkeypatch.setattr(rag_db, "connect_rag", fake_connect_rag)
	monkeypatch.setattr(
		rag_db,
		"_refresh_rag_pool_after_connection_failure",
		refresh_pool,
	)

	with pytest.raises(error_type, match="configured database timeout"):
		run_rag_transaction(work, attempts=5)
	assert work_calls == 1
	assert pool_refreshes == 0


def test_create_rag_connection_pool_checks_connection_quality(monkeypatch) -> None:
	created_kwargs = {}
	for env_var in (
		"CARIS_POSTGRES_CONNECT_TIMEOUT_SECONDS",
		"CARIS_POSTGRES_POOL_TIMEOUT_SECONDS",
		"CARIS_POSTGRES_STATEMENT_TIMEOUT_SECONDS",
		"CARIS_POSTGRES_LOCK_TIMEOUT_SECONDS",
		"CARIS_POSTGRES_IDLE_TRANSACTION_TIMEOUT_SECONDS",
	):
		monkeypatch.delenv(env_var, raising=False)

	class FakeConnectionPool:
		check_connection = staticmethod(lambda _conn: None)

		def __init__(self, conninfo, **kwargs):
			created_kwargs["conninfo"] = conninfo
			created_kwargs.update(kwargs)

	monkeypatch.setattr(rag_db, "ConnectionPool", FakeConnectionPool)
	monkeypatch.setattr(rag_db, "get_postgres_url", lambda: "postgresql://example")

	pool = create_rag_connection_pool()

	assert isinstance(pool, FakeConnectionPool)
	assert created_kwargs["conninfo"] == "postgresql://example"
	assert created_kwargs["configure"] is rag_db.configure_rag_connection
	assert created_kwargs["check"] is FakeConnectionPool.check_connection
	assert created_kwargs["kwargs"] == {
		"autocommit": False,
		"connect_timeout": 30,
	}
	assert created_kwargs["timeout"] == 60


def test_create_rag_connection_pool_uses_configured_network_bounds(
	monkeypatch,
) -> None:
	created_kwargs = {}
	for env_var in (
		"CARIS_POSTGRES_STATEMENT_TIMEOUT_SECONDS",
		"CARIS_POSTGRES_LOCK_TIMEOUT_SECONDS",
		"CARIS_POSTGRES_IDLE_TRANSACTION_TIMEOUT_SECONDS",
	):
		monkeypatch.delenv(env_var, raising=False)

	class FakeConnectionPool:
		check_connection = staticmethod(lambda _conn: None)

		def __init__(self, _conninfo, **kwargs):
			created_kwargs.update(kwargs)

	monkeypatch.setattr(rag_db, "ConnectionPool", FakeConnectionPool)
	monkeypatch.setattr(rag_db, "get_postgres_url", lambda: "postgresql://example")
	monkeypatch.setenv("CARIS_POSTGRES_CONNECT_TIMEOUT_SECONDS", "17")
	monkeypatch.setenv("CARIS_POSTGRES_POOL_TIMEOUT_SECONDS", "42")

	create_rag_connection_pool()

	assert created_kwargs["kwargs"]["connect_timeout"] == 17
	assert created_kwargs["timeout"] == 42


def test_create_rag_connection_pool_rejects_invalid_session_timeout_early(
	monkeypatch,
) -> None:
	pool_created = False
	for env_var in (
		"CARIS_POSTGRES_CONNECT_TIMEOUT_SECONDS",
		"CARIS_POSTGRES_POOL_TIMEOUT_SECONDS",
		"CARIS_POSTGRES_LOCK_TIMEOUT_SECONDS",
		"CARIS_POSTGRES_IDLE_TRANSACTION_TIMEOUT_SECONDS",
	):
		monkeypatch.delenv(env_var, raising=False)

	class FakeConnectionPool:
		check_connection = staticmethod(lambda _conn: None)

		def __init__(self, *_args, **_kwargs):
			nonlocal pool_created
			pool_created = True

	monkeypatch.setattr(rag_db, "ConnectionPool", FakeConnectionPool)
	monkeypatch.setattr(rag_db, "get_postgres_url", lambda: "postgresql://example")
	monkeypatch.setenv("CARIS_POSTGRES_STATEMENT_TIMEOUT_SECONDS", "0")

	with pytest.raises(rag_db.RagDbError, match="must be at least 1"):
		create_rag_connection_pool()

	assert pool_created is False


def test_configure_rag_connection_defers_pgvector_until_schema_ready(
	monkeypatch,
) -> None:
	registered_connections = []
	for env_var in (
		"CARIS_POSTGRES_STATEMENT_TIMEOUT_SECONDS",
		"CARIS_POSTGRES_LOCK_TIMEOUT_SECONDS",
		"CARIS_POSTGRES_IDLE_TRANSACTION_TIMEOUT_SECONDS",
	):
		monkeypatch.delenv(env_var, raising=False)

	class FakeConnection:
		def __init__(self) -> None:
			self.isolation_level = None
			self.commits = 0
			self.executions = []

		def set_isolation_level(self, level):
			self.isolation_level = level

		def execute(self, statement, params):
			self.executions.append((statement, params))

		def commit(self):
			self.commits += 1

	monkeypatch.setattr(rag_db, "_PGVECTOR_ADAPTER_REGISTRATION_ENABLED", False)
	monkeypatch.setattr(
		rag_db,
		"register_vector",
		lambda conn: registered_connections.append(conn),
	)
	conn = FakeConnection()

	rag_db.configure_rag_connection(conn)

	assert conn.isolation_level == rag_db.IsolationLevel.SERIALIZABLE
	assert conn.commits == 1
	assert registered_connections == []
	assert conn.executions == [
		(
			"SELECT set_config(%s, %s, false)",
			("statement_timeout", "900s"),
		),
		(
			"SELECT set_config(%s, %s, false)",
			("lock_timeout", "120s"),
		),
		(
			"SELECT set_config(%s, %s, false)",
			("idle_in_transaction_session_timeout", "300s"),
		),
	]


def test_configure_rag_connection_registers_pgvector_after_schema_ready(
	monkeypatch,
) -> None:
	registered_connections = []
	for env_var in (
		"CARIS_POSTGRES_STATEMENT_TIMEOUT_SECONDS",
		"CARIS_POSTGRES_LOCK_TIMEOUT_SECONDS",
		"CARIS_POSTGRES_IDLE_TRANSACTION_TIMEOUT_SECONDS",
	):
		monkeypatch.delenv(env_var, raising=False)

	class FakeConnection:
		def set_isolation_level(self, _level):
			pass

		def execute(self, _statement, _params):
			pass

		def commit(self):
			pass

	monkeypatch.setattr(rag_db, "_PGVECTOR_ADAPTER_REGISTRATION_ENABLED", True)
	monkeypatch.setattr(
		rag_db,
		"register_vector",
		lambda conn: registered_connections.append(conn),
	)
	conn = FakeConnection()

	rag_db.configure_rag_connection(conn)

	assert registered_connections == [conn]


def test_ensure_pgvector_extension_creates_extension_before_register(
	monkeypatch,
) -> None:
	events = []

	class FakeConnection:
		def execute(self, statement):
			events.append(("execute", statement))

	conn = FakeConnection()
	monkeypatch.setattr(
		rag_db,
		"register_vector",
		lambda registered_conn: events.append(("register", registered_conn)),
	)

	rag_db._ensure_pgvector_extension(conn)

	assert events == [
		("execute", "CREATE EXTENSION IF NOT EXISTS vector"),
		("register", conn),
	]


def test_enable_pgvector_adapter_registration_refreshes_pool_once(monkeypatch) -> None:
	closes = 0

	def close_pool():
		nonlocal closes
		closes += 1

	monkeypatch.setattr(rag_db, "_PGVECTOR_ADAPTER_REGISTRATION_ENABLED", False)
	monkeypatch.setattr(rag_db, "_close_rag_pool", close_pool)

	rag_db._enable_pgvector_adapter_registration()
	rag_db._enable_pgvector_adapter_registration()

	assert rag_db._PGVECTOR_ADAPTER_REGISTRATION_ENABLED is True
	assert closes == 1


def test_postgres_identifier_shortens_long_constraint_names() -> None:
	short_name = "simple_chats_reference_aliases_object_check"
	long_name = "x" * 80 + "_reference_aliases_object_check"

	shortened = rag_db._postgres_identifier(long_name)

	assert rag_db._postgres_identifier(short_name) == short_name
	assert len(shortened) <= 63
	assert shortened != long_name
	assert shortened == rag_db._postgres_identifier(long_name)


def test_initialize_rag_schema_live_test_tables() -> None:
	drop_rag_schema(TEST_TABLES)
	try:
		assert not rag_schema_exists(TEST_TABLES)

		initialize_rag_schema(TEST_TABLES)

		assert rag_schema_exists(TEST_TABLES)
		assert vector_extension_exists()
	finally:
		drop_rag_schema(TEST_TABLES)


def test_initialize_observability_schema_live_test_tables() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		assert not observability_schema_exists(TEST_OBSERVABILITY_TABLES)

		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)

		assert rag_schema_exists(TEST_TABLES)
		assert observability_schema_exists(TEST_OBSERVABILITY_TABLES)
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_initialize_observability_schema_creates_supporting_indexes() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		expected_indexes = {
			f"{TEST_OBSERVABILITY_TABLES.users}_username_lower_idx",
			f"{TEST_OBSERVABILITY_TABLES.users}_role_idx",
			f"{TEST_OBSERVABILITY_TABLES.user_profiles}_name_idx",
			f"{TEST_OBSERVABILITY_TABLES.user_data_consents}_version_agreed_at_idx",
			f"{TEST_OBSERVABILITY_TABLES.user_phone_numbers}_user_verified_at_idx",
			f"{TEST_OBSERVABILITY_TABLES.phone_number_link_attempts}_digest_idx",
			f"{TEST_OBSERVABILITY_TABLES.phone_number_link_attempts}_user_created_at_idx",
			f"{TEST_OBSERVABILITY_TABLES.phone_number_link_attempts}_expires_at_idx",
			f"{TEST_OBSERVABILITY_TABLES.user_global_memories}_user_updated_at_idx",
			f"{TEST_OBSERVABILITY_TABLES.user_personal_memories}_user_updated_at_idx",
			f"{TEST_OBSERVABILITY_TABLES.fast_track_users}_created_at_idx",
			f"{TEST_OBSERVABILITY_TABLES.fast_track_users}_pending_password_idx",
			f"{TEST_OBSERVABILITY_TABLES.simple_chats}_user_created_at_idx",
			f"{TEST_OBSERVABILITY_TABLES.simple_chats}_updated_at_idx",
			f"{TEST_OBSERVABILITY_TABLES.simple_chat_summaries}_updated_at_idx",
			f"{TEST_OBSERVABILITY_TABLES.simple_chat_visible_messages}_chat_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_turn_observations}_user_id_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_turn_observations}_user_started_at_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_turn_observations}_started_at_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_turn_observations}_status_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_turn_observations}_status_started_at_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_turn_observations}_llm_cost_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_tool_call_observations}_turn_id_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_tool_call_observations}_tool_type_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_rag_retrieval_observations}_query_hash_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_rag_retrieval_chunks}_retrieval_id_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_rag_retrieval_chunks}_dc_id_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_rag_retrieval_chunks}_document_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_rag_retrieval_chunks}_score_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_turn_citations}_turn_id_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_turn_citations}_dc_id_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_response_claims}_turn_id_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_response_claims}_claim_hash_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_turn_notes}_turn_id_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_turn_notes}_type_hash_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_turn_evaluations}_confidence_score_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_turn_evaluations}_source_agreement_score_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_turn_themes}_turn_id_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_turn_themes}_theme_key_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_turn_themes}_primary_theme_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_turn_themes}_turn_theme_subtheme_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_turn_escalations}_turn_id_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_turn_escalations}_type_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_turn_escalations}_review_status_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_turn_escalations}_review_status_created_at_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_turn_escalations}_type_status_created_at_idx",
			f"{TEST_OBSERVABILITY_TABLES.chat_turn_escalations}_created_at_idx",
			f"{TEST_OBSERVABILITY_TABLES.voice_call_sessions}_user_started_at_idx",
			f"{TEST_OBSERVABILITY_TABLES.voice_call_sessions}_status_started_at_idx",
			f"{TEST_OBSERVABILITY_TABLES.voice_call_sessions}_incoming_context_hash_key",
			f"{TEST_OBSERVABILITY_TABLES.voice_call_sessions}_acs_connection_idx",
			f"{TEST_OBSERVABILITY_TABLES.voice_call_sessions}_acs_correlation_idx",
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
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_voice_call_session_migration_drops_direct_context_index() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		old_index_name = f"{TEST_OBSERVABILITY_TABLES.voice_call_sessions}_incoming_context_key"
		new_index_name = f"{TEST_OBSERVABILITY_TABLES.voice_call_sessions}_incoming_context_hash_key"
		redundant_turn_index_name = (
			f"{TEST_OBSERVABILITY_TABLES.voice_call_turns}_call_turn_idx"
		)
		with connect_rag() as conn, conn.transaction():
			conn.execute(
				sql.SQL(
					"""
					CREATE UNIQUE INDEX {} ON {} (acs_incoming_call_context)
					WHERE acs_incoming_call_context IS NOT NULL
					"""
				).format(
					sql.Identifier(old_index_name),
					sql.Identifier(TEST_OBSERVABILITY_TABLES.voice_call_sessions),
				)
			)
			conn.execute(
				sql.SQL(
					"CREATE INDEX {} ON {} (voice_call_id, turn_idx)"
				).format(
					sql.Identifier(redundant_turn_index_name),
					sql.Identifier(TEST_OBSERVABILITY_TABLES.voice_call_turns),
				)
			)

		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)

		with connect_rag() as conn, conn.transaction():
			rows = conn.execute(
				"""
				SELECT indexname
				FROM pg_indexes
				WHERE schemaname = current_schema()
				AND indexname = ANY(%s)
				""",
				([old_index_name, new_index_name, redundant_turn_index_name],),
			).fetchall()

		assert {row[0] for row in rows} == {new_index_name}
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_voice_call_sessions_consent_status_migration_removes_not_required() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		constraint_name = (
			f"{TEST_OBSERVABILITY_TABLES.voice_call_sessions}_consent_status_check"
		)
		with connect_rag() as conn, conn.transaction():
			conn.execute(
				sql.SQL("ALTER TABLE {} DROP CONSTRAINT {}").format(
					sql.Identifier(TEST_OBSERVABILITY_TABLES.voice_call_sessions),
					sql.Identifier(constraint_name),
				)
			)
			conn.execute(
				sql.SQL(
					"""
					ALTER TABLE {} ADD CONSTRAINT {} CHECK (
						consent_status IN (
							'account', 'spoken', 'declined', 'pending', 'not_required'
						)
					)
					"""
				).format(
					sql.Identifier(TEST_OBSERVABILITY_TABLES.voice_call_sessions),
					sql.Identifier(constraint_name),
				)
			)

		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)

		with pytest.raises(CheckViolation):
			with connect_rag() as conn, conn.transaction():
				conn.execute(
					sql.SQL(
						"""
						INSERT INTO {} (
							voice_call_id, status, link_status, consent_status,
							details, caris_version
						)
						VALUES (%s, 'incoming', 'unlinked', 'not_required',
							'{{}}'::jsonb, %s)
						"""
					).format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.voice_call_sessions)
					),
					("f" * 64, CARIS_VERSION),
				)
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_chat_turn_themes_enforces_fixed_taxonomy_constraints() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		turn_id = "t" * 64
		other_turn_id = "o" * 64

		def _insert_turn(conn, target_turn_id: str, chat_hash: str) -> None:
			conn.execute(
				sql.SQL(
					"""
					INSERT INTO {} (
						turn_id,
						chat_id_hash,
						turn_idx,
						status,
						user_message_hash,
						user_message_chars,
						user_message_logging_mode,
						caris_version
					)
					VALUES (%s, %s, 0, 'finished', %s, 12, 'sha3_256', %s)
					"""
				).format(
					sql.Identifier(TEST_OBSERVABILITY_TABLES.chat_turn_observations)
				),
				(target_turn_id, chat_hash, "u" * 64, CARIS_VERSION),
			)

		def _insert_theme(
			conn,
			target_turn_id: str,
			theme_id: str,
			theme_idx: int,
			theme_key: str,
			subtheme_key: str | None,
		) -> None:
			conn.execute(
				sql.SQL(
					"""
					INSERT INTO {} (
						theme_id,
						turn_id,
						theme_idx,
						theme_key,
						subtheme_key,
						confidence,
						is_primary,
						caris_version
					)
					VALUES (%s, %s, %s, %s, %s, 80, %s, %s)
					"""
				).format(sql.Identifier(TEST_OBSERVABILITY_TABLES.chat_turn_themes)),
				(
					theme_id,
					target_turn_id,
					theme_idx,
					theme_key,
					subtheme_key,
					theme_idx == 0,
					CARIS_VERSION,
				),
			)

		run_rag_transaction(lambda conn: _insert_turn(conn, turn_id, "c" * 64))
		run_rag_transaction(lambda conn: _insert_turn(conn, other_turn_id, "d" * 64))
		run_rag_transaction(
			lambda conn: _insert_theme(
				conn,
				turn_id,
				"a" * 64,
				0,
				"wound_incision",
				"redness_warmth",
			)
		)
		run_rag_transaction(
			lambda conn: _insert_theme(
				conn,
				other_turn_id,
				"b" * 64,
				0,
				"other",
				None,
			)
		)

		with pytest.raises(CheckViolation):
			run_rag_transaction(
				lambda conn: _insert_theme(
					conn,
					turn_id,
					"c" * 64,
					1,
					"wound_incision",
					"blood_thinners",
				)
			)
		with pytest.raises(CheckViolation):
			run_rag_transaction(
				lambda conn: _insert_theme(
					conn,
					other_turn_id,
					"d" * 64,
					1,
					"other",
					"redness_warmth",
				)
			)
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_chat_turn_escalations_migration_upgrades_legacy_shape() -> None:
	# Exercise the compatibility upgrade on a legacy escalations table: the score
	# column is upgraded to `priority`, the escalation_type CHECK is widened, and
	# UNIQUE (turn_id, escalation_type) is preserved. The standalone table needs
	# no FKs because this migration only rewrites that column and those CHECKs.
	migrate_tables = ObservabilityTableNames(
		chat_turn_escalations="test_migrate_escalations"
	)
	legacy_id = "e" * 64

	def _create_legacy(conn) -> None:
		conn.execute("DROP TABLE IF EXISTS test_migrate_escalations")
		conn.execute(
			"""
			CREATE TABLE test_migrate_escalations (
				escalation_id char(64) PRIMARY KEY,
				turn_id char(64) NOT NULL,
				escalation_type text NOT NULL CHECK (
					escalation_type IN ('mental', 'medical', 'other')
				),
				confidence smallint NOT NULL CHECK (confidence BETWEEN 0 AND 100),
				reason_hash char(64) NOT NULL,
				reason_logging_mode text NOT NULL CHECK (
					reason_logging_mode IN ('sha3_256', 'plaintext')
				),
				reason_text text,
				review_status text NOT NULL DEFAULT 'new' CHECK (
					review_status IN ('acknowledged', 'resolved', 'dismissed', 'new', 'read')
				),
				reviewed_at timestamptz,
				reviewer_user_id char(64),
				review_notes text,
				created_at timestamptz NOT NULL DEFAULT now(),
				caris_version text NOT NULL,
				UNIQUE (turn_id, escalation_type)
			)
			"""
		)
		conn.execute(
			"""
			INSERT INTO test_migrate_escalations (
				escalation_id, turn_id, escalation_type, confidence,
				reason_hash, reason_logging_mode, reason_text, review_status,
				caris_version
			)
			VALUES (%s, %s, 'medical', 80, %s, 'plaintext', 'legacy reason',
				'acknowledged', %s)
			""",
			(legacy_id, "t" * 64, "h" * 64, CARIS_VERSION),
		)

	def _migrate(conn) -> None:
		for statement in rag_db._migrate_chat_turn_escalations_sql(migrate_tables):
			conn.execute(statement)

	def _verify(conn) -> None:
		columns = {
			row[0]
			for row in conn.execute(
				"""
				SELECT column_name FROM information_schema.columns
				WHERE table_name = 'test_migrate_escalations'
				"""
			).fetchall()
		}
		assert "priority" in columns
		assert "confidence" not in columns

		row = conn.execute(
			"SELECT priority, review_status FROM test_migrate_escalations "
			"WHERE escalation_id = %s",
			(legacy_id,),
		).fetchone()
		assert row[0] == 80  # score value preserved
		assert row[1] == "read"  # legacy 'acknowledged' folded into 'read'

		# The widened CHECK now accepts a new type...
		conn.execute(
			"""
			INSERT INTO test_migrate_escalations (
				escalation_id, turn_id, escalation_type, priority,
				reason_hash, reason_logging_mode, reason_text, review_status,
				caris_version
			)
			VALUES (%s, %s, 'social', 50, %s, 'plaintext', 'social reason',
				'new', %s)
			""",
			("f" * 64, "u" * 64, "g" * 64, CARIS_VERSION),
		)
		# ...the UNIQUE (turn_id, escalation_type) constraint survived the
		# type-CHECK migration (it is contype='u', not a CHECK).
		constraint_types = {
			row[0]
			for row in conn.execute(
				"SELECT contype FROM pg_constraint "
				"WHERE conrelid = 'test_migrate_escalations'::regclass"
			).fetchall()
		}
		assert "u" in constraint_types

	try:
		run_rag_transaction(_create_legacy)
		run_rag_transaction(_migrate)
		run_rag_transaction(_verify)
		# Re-running the migration is a safe no-op (idempotent).
		run_rag_transaction(_migrate)
	finally:
		run_rag_transaction(
			lambda conn: conn.execute("DROP TABLE IF EXISTS test_migrate_escalations")
		)


def test_admin_dashboard_preferences_migration_narrows_legacy_views() -> None:
	migrate_tables = ObservabilityTableNames(
		users="test_migrate_admin_pref_users",
		admin_dashboard_preferences="test_migrate_admin_prefs",
	)
	social_admin = "a" * 64
	technical_admin = "b" * 64

	def _create_legacy(conn) -> None:
		conn.execute("DROP TABLE IF EXISTS test_migrate_admin_prefs")
		conn.execute("DROP TABLE IF EXISTS test_migrate_admin_pref_users")
		conn.execute(
			"""
			CREATE TABLE test_migrate_admin_pref_users (
				user_id char(64) PRIMARY KEY,
				username text NOT NULL,
				password_hash text NOT NULL,
				role text NOT NULL
			)
			"""
		)
		conn.execute(
			"""
			INSERT INTO test_migrate_admin_pref_users (
				user_id, username, password_hash, role
			)
			VALUES (%s, 'social_admin', '$argon2id$fake', 'admin'),
				(%s, 'technical_admin', '$argon2id$fake', 'admin')
			""",
			(social_admin, technical_admin),
		)
		conn.execute(
			"""
			CREATE TABLE test_migrate_admin_prefs (
				user_id char(64) PRIMARY KEY
					REFERENCES test_migrate_admin_pref_users(user_id)
					ON DELETE CASCADE,
				dashboard_view text NOT NULL DEFAULT 'superadmin' CHECK (
					dashboard_view IN ('medical', 'social', 'technical', 'superadmin')
				),
				time_window_key text NOT NULL DEFAULT 'all' CHECK (
					length(btrim(time_window_key)) > 0
				),
				escalation_priority_threshold smallint NOT NULL DEFAULT 0 CHECK (
					escalation_priority_threshold BETWEEN 0 AND 100
				),
				details jsonb NOT NULL DEFAULT '{}'::jsonb,
				created_at timestamptz NOT NULL DEFAULT now(),
				updated_at timestamptz NOT NULL DEFAULT now(),
				caris_version text NOT NULL,
				CHECK (updated_at >= created_at)
			)
			"""
		)
		conn.execute(
			"""
			INSERT INTO test_migrate_admin_prefs (
				user_id, dashboard_view, time_window_key,
				escalation_priority_threshold, caris_version
			)
			VALUES (%s, 'social', '7d', 25, %s),
				(%s, 'technical', '24h', 15, %s)
			""",
			(social_admin, CARIS_VERSION, technical_admin, CARIS_VERSION),
		)

	def _migrate(conn) -> None:
		for statement in rag_db._migrate_admin_dashboard_preferences_sql(
			migrate_tables
		):
			conn.execute(statement)

	def _verify(conn) -> None:
		rows = conn.execute(
			"""
			SELECT
				user_id,
				dashboard_view,
				escalation_priority_threshold,
				escalation_type_filter
			FROM test_migrate_admin_prefs
			ORDER BY user_id
			"""
		).fetchall()
		assert rows == [
			(social_admin, "medical", 25, "all"),
			(technical_admin, "superadmin", 15, "all"),
		]
		check_def = conn.execute(
			"""
			SELECT pg_get_constraintdef(oid)
			FROM pg_constraint
			WHERE conrelid = 'test_migrate_admin_prefs'::regclass
			AND contype = 'c'
			AND conname = 'test_migrate_admin_prefs_dashboard_view_check'
			"""
		).fetchone()[0]
		assert "medical" in check_def
		assert "superadmin" in check_def
		assert "social" not in check_def
		type_filter_check_def = conn.execute(
			"""
			SELECT pg_get_constraintdef(oid)
			FROM pg_constraint
			WHERE conrelid = 'test_migrate_admin_prefs'::regclass
			AND contype = 'c'
			AND conname = 'test_migrate_admin_prefs_escalation_type_filter_check'
			"""
		).fetchone()[0]
		assert "all" in type_filter_check_def
		assert "contact_request" in type_filter_check_def
		columns = {
			column_name: {"default": column_default, "nullable": is_nullable}
			for column_name, column_default, is_nullable in conn.execute(
				"""
				SELECT column_name, column_default, is_nullable
				FROM information_schema.columns
				WHERE table_name = 'test_migrate_admin_prefs'
				AND column_name = ANY(%s)
				""",
				(
					[
						"dashboard_view",
						"escalation_priority_threshold",
						"escalation_type_filter",
					],
				),
			).fetchall()
		}
		assert columns["dashboard_view"]["default"] == "'medical'::text"
		assert columns["escalation_priority_threshold"]["default"] == "40"
		assert columns["escalation_type_filter"]["default"] == "'all'::text"
		assert columns["escalation_type_filter"]["nullable"] == "NO"

	try:
		run_rag_transaction(_create_legacy)
		run_rag_transaction(_migrate)
		run_rag_transaction(_verify)
		run_rag_transaction(_migrate)
	finally:
		run_rag_transaction(
			lambda conn: (
				conn.execute("DROP TABLE IF EXISTS test_migrate_admin_prefs"),
				conn.execute("DROP TABLE IF EXISTS test_migrate_admin_pref_users"),
			)
		)


def test_users_migration_adds_session_generation() -> None:
	migrate_tables = ObservabilityTableNames(users="test_migrate_session_users")
	user_id = "e" * 64

	def _create_legacy(conn) -> None:
		conn.execute("DROP TABLE IF EXISTS test_migrate_session_users")
		conn.execute(
			"""
			CREATE TABLE test_migrate_session_users (
				user_id char(64) PRIMARY KEY,
				username text NOT NULL,
				password_hash text NOT NULL,
				role text NOT NULL
			)
			"""
		)
		conn.execute(
			"""
			INSERT INTO test_migrate_session_users (
				user_id, username, password_hash, role
			)
			VALUES (%s, 'patient', '$argon2id$fake', 'user')
			""",
			(user_id,),
		)

	def _migrate(conn) -> None:
		for statement in rag_db._migrate_users_table_sql(migrate_tables):
			conn.execute(statement)

	def _verify(conn) -> None:
		column = conn.execute(
			"""
			SELECT is_nullable
			FROM information_schema.columns
			WHERE table_name = 'test_migrate_session_users'
			AND column_name = 'session_generation'
			"""
		).fetchone()
		assert column == ("NO",)
		row = conn.execute(
			"""
			SELECT session_generation
			FROM test_migrate_session_users
			WHERE user_id = %s
			""",
			(user_id,),
		).fetchone()
		assert row is not None
		assert re.fullmatch(r"[0-9a-f]{64}", row[0])
		check_def = conn.execute(
			"""
			SELECT pg_get_constraintdef(oid)
			FROM pg_constraint
			WHERE conrelid = 'test_migrate_session_users'::regclass
			AND contype = 'c'
			AND conname = 'test_migrate_session_users_session_generation_check'
			"""
		).fetchone()[0]
		assert "session_generation" in check_def

	try:
		run_rag_transaction(_create_legacy)
		run_rag_transaction(_migrate)
		run_rag_transaction(_verify)
		run_rag_transaction(_migrate)
	finally:
		run_rag_transaction(
			lambda conn: conn.execute("DROP TABLE IF EXISTS test_migrate_session_users")
		)


def test_admin_dashboard_preferences_migration_tightens_existing_type_filter_column() -> None:
	migrate_tables = ObservabilityTableNames(
		users="test_migrate_partial_admin_pref_users",
		admin_dashboard_preferences="test_migrate_partial_admin_prefs",
	)
	first_admin = "c" * 64
	second_admin = "d" * 64

	def _create_partial(conn) -> None:
		conn.execute("DROP TABLE IF EXISTS test_migrate_partial_admin_prefs")
		conn.execute("DROP TABLE IF EXISTS test_migrate_partial_admin_pref_users")
		conn.execute(
			"""
			CREATE TABLE test_migrate_partial_admin_pref_users (
				user_id char(64) PRIMARY KEY,
				username text NOT NULL,
				password_hash text NOT NULL,
				role text NOT NULL
			)
			"""
		)
		conn.execute(
			"""
			INSERT INTO test_migrate_partial_admin_pref_users (
				user_id, username, password_hash, role
			)
			VALUES (%s, 'first_admin', '$argon2id$fake', 'admin'),
				(%s, 'second_admin', '$argon2id$fake', 'admin')
			""",
			(first_admin, second_admin),
		)
		conn.execute(
			"""
			CREATE TABLE test_migrate_partial_admin_prefs (
				user_id char(64) PRIMARY KEY
					REFERENCES test_migrate_partial_admin_pref_users(user_id)
					ON DELETE CASCADE,
				dashboard_view text NOT NULL DEFAULT 'medical' CHECK (
					dashboard_view IN ('medical', 'superadmin')
				),
				time_window_key text NOT NULL DEFAULT 'all' CHECK (
					length(btrim(time_window_key)) > 0
				),
				escalation_priority_threshold smallint NOT NULL DEFAULT 40 CHECK (
					escalation_priority_threshold BETWEEN 0 AND 100
				),
				escalation_type_filter text,
				details jsonb NOT NULL DEFAULT '{}'::jsonb,
				created_at timestamptz NOT NULL DEFAULT now(),
				updated_at timestamptz NOT NULL DEFAULT now(),
				caris_version text NOT NULL,
				CHECK (updated_at >= created_at)
			)
			"""
		)
		conn.execute(
			"""
			INSERT INTO test_migrate_partial_admin_prefs (
				user_id, dashboard_view, time_window_key,
				escalation_priority_threshold, escalation_type_filter, caris_version
			)
			VALUES (%s, 'medical', 'all', 40, NULL, %s),
				(%s, 'superadmin', 'all', 40, 'bogus', %s)
			""",
			(first_admin, CARIS_VERSION, second_admin, CARIS_VERSION),
		)

	def _migrate(conn) -> None:
		for statement in rag_db._migrate_admin_dashboard_preferences_sql(
			migrate_tables
		):
			conn.execute(statement)

	def _verify(conn) -> None:
		rows = conn.execute(
			"""
			SELECT user_id, escalation_type_filter
			FROM test_migrate_partial_admin_prefs
			ORDER BY user_id
			"""
		).fetchall()
		assert rows == [(first_admin, "all"), (second_admin, "all")]
		column = conn.execute(
			"""
			SELECT column_default, is_nullable
			FROM information_schema.columns
			WHERE table_name = 'test_migrate_partial_admin_prefs'
			AND column_name = 'escalation_type_filter'
			"""
		).fetchone()
		assert column == ("'all'::text", "NO")

	try:
		run_rag_transaction(_create_partial)
		run_rag_transaction(_migrate)
		run_rag_transaction(_verify)
		run_rag_transaction(_migrate)
	finally:
		run_rag_transaction(
			lambda conn: (
				conn.execute("DROP TABLE IF EXISTS test_migrate_partial_admin_prefs"),
				conn.execute("DROP TABLE IF EXISTS test_migrate_partial_admin_pref_users"),
			)
		)


def test_observability_schema_preserves_turn_when_user_deleted() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		user_id = "a" * 64
		turn_id = "b" * 64

		with connect_rag() as conn:
			with conn.transaction():
				conn.execute(
					sql.SQL(
						"""
						INSERT INTO {} (
							user_id,
							username,
							password_hash,
							role,
							session_generation
						)
						VALUES (%s, %s, %s, %s, %s)
						"""
					).format(sql.Identifier(TEST_OBSERVABILITY_TABLES.users)),
					(user_id, "patient", "$argon2id$fake", "user", "c" * 64),
				)
				conn.execute(
					sql.SQL(
						"""
						INSERT INTO {} (user_id, first_name, last_name)
						VALUES (%s, %s, %s)
						"""
					).format(sql.Identifier(TEST_OBSERVABILITY_TABLES.user_profiles)),
					(user_id, "Pat", "Ient"),
				)
				conn.execute(
					sql.SQL("INSERT INTO {} (user_id) VALUES (%s)").format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.fast_track_users)
					),
					(user_id,),
				)
				conn.execute(
					sql.SQL(
						"""
						INSERT INTO {} (
							user_id,
							agreement_version,
							agreement_text,
							caris_version
						)
						VALUES (%s, %s, %s, %s)
						"""
					).format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.user_data_consents)
					),
					(
						user_id,
						"2026-05-25",
						"User agreed to plaintext input storage.",
						CARIS_VERSION,
					),
				)
				conn.execute(
					sql.SQL(
						"""
						INSERT INTO {} (user_id, email, caris_version)
						VALUES (%s, %s, %s)
						"""
					).format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.user_emails)
					),
					(user_id, "patient@example.com", CARIS_VERSION),
				)
				conn.execute(
					sql.SQL(
						"""
						INSERT INTO {} (
							turn_id,
							user_id,
							chat_id_hash,
							turn_idx,
							status,
							user_message_hash,
							user_message_chars,
							user_message_logging_mode,
							caris_version
						)
						VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
						"""
					).format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.chat_turn_observations)
					),
					(
						turn_id,
						user_id,
						"c" * 64,
						0,
						"started",
						"d" * 64,
						12,
						"sha3_256",
						CARIS_VERSION,
					),
				)
				conn.execute(
					sql.SQL("DELETE FROM {} WHERE user_id = %s").format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.users)
					),
					(user_id,),
				)

		with connect_rag() as conn:
			with conn.transaction():
				row = conn.execute(
					sql.SQL("SELECT user_id FROM {} WHERE turn_id = %s").format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.chat_turn_observations)
					),
					(turn_id,),
				).fetchone()
				profile_count = conn.execute(
					sql.SQL("SELECT count(*) FROM {}").format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.user_profiles)
					)
				).fetchone()
				fast_track_count = conn.execute(
					sql.SQL("SELECT count(*) FROM {}").format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.fast_track_users)
					)
				).fetchone()
				consent_count = conn.execute(
					sql.SQL("SELECT count(*) FROM {}").format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.user_data_consents)
					)
				).fetchone()
				email_count = conn.execute(
					sql.SQL("SELECT count(*) FROM {}").format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.user_emails)
					)
				).fetchone()

		assert row == (None,)
		assert profile_count == (0,)
		assert fast_track_count == (0,)
		assert consent_count == (0,)
		assert email_count == (0,)
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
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
			f"{TEST_TABLES.pdf_visual_assets}_source_dc_id_idx",
			f"{TEST_TABLES.pdf_visual_assets}_source_doc_id_idx",
			f"{TEST_TABLES.pdf_visual_assets}_asset_kind_idx",
			f"{TEST_TABLES.pdf_visual_assets}_updated_at_idx",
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
