import json

from psycopg import sql

from backend.auth import authenticate_user, create_user, load_user
from backend.entrypoint import create_app
from backend.observability import write_chat_turn_observation
from backend.rag import (
	ObservabilityTableNames,
	RagTableNames,
	connect_rag,
	drop_observability_schema,
	drop_rag_schema,
	initialize_observability_schema,
)
from backend.simple_chat import SimpleChatService


TEST_TABLES = RagTableNames(
	documents="test_auth_rag_documents",
	document_chunks="test_auth_rag_document_chunks",
	document_chunk_embeddings="test_auth_rag_document_chunk_embeddings",
	rag_logs="test_auth_rag_logs",
)
TEST_OBSERVABILITY_TABLES = ObservabilityTableNames(
	users="test_auth_users",
	chat_turn_observations="test_auth_chat_turn_observations",
	chat_tool_call_observations="test_auth_chat_tool_call_observations",
	chat_rag_retrieval_observations="test_auth_chat_rag_retrieval_observations",
	chat_rag_retrieval_chunks="test_auth_chat_rag_retrieval_chunks",
	chat_turn_citations="test_auth_chat_turn_citations",
	chat_response_claims="test_auth_chat_response_claims",
	chat_response_claim_citations="test_auth_chat_response_claim_citations",
	chat_turn_notes="test_auth_chat_turn_notes",
	chat_turn_evaluations="test_auth_chat_turn_evaluations",
	chat_turn_escalations="test_auth_chat_turn_escalations",
)


def test_create_and_authenticate_user_live_tables() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)

		user = create_user(
			"patient",
			"correct horse battery staple",
			"user",
			TEST_OBSERVABILITY_TABLES,
		)

		assert user.username == "patient"
		assert user.role == "user"
		assert authenticate_user(
			"PATIENT",
			"correct horse battery staple",
			TEST_OBSERVABILITY_TABLES,
		) == user
		assert authenticate_user("patient", "wrong", TEST_OBSERVABILITY_TABLES) is None
		assert load_user(user.user_id, TEST_OBSERVABILITY_TABLES) == user

		with connect_rag() as conn:
			with conn.transaction():
				row = conn.execute(
					sql.SQL("SELECT password_hash FROM {} WHERE user_id = %s").format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.users)
					),
					(user.user_id,),
				).fetchone()

		assert row is not None
		assert row[0].startswith("$argon2")
		assert row[0] != "correct horse battery staple"
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_simple_chat_routes_require_login_and_pass_user_id() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		user = create_user(
			"admin",
			"secret",
			"admin",
			TEST_OBSERVABILITY_TABLES,
		)
		seen_user_ids = []

		class CapturingService(SimpleChatService):
			def handle_user_message(self, chat_id, message, user_id=None):
				seen_user_ids.append(user_id)
				return super().handle_user_message(chat_id, message, user_id=user_id)

		service = CapturingService(
			llm_responder=lambda messages: json.dumps(
				{"type": "response_to_user", "content": "Hello from CARIS."}
			),
			observation_writer=lambda observation: write_chat_turn_observation(
				observation,
				tables=TEST_OBSERVABILITY_TABLES,
				rag_tables=TEST_TABLES,
			),
		)
		app = create_app(
			simple_chat_service=service,
			auth_enabled=True,
			observability_tables=TEST_OBSERVABILITY_TABLES,
			rag_tables=TEST_TABLES,
		)

		with app.test_client() as client:
			unauthenticated = client.get("/simple_chat/test-chat")
			login_response = client.post(
				"/login",
				json={"username": "admin", "password": "secret"},
			)
			chat_response = client.post(
				"/simple_chat/test-chat",
				json={"message": "Hi"},
			)
			admin_response = client.get("/admin")
			with connect_rag() as conn:
				with conn.transaction():
					turn_id = conn.execute(
						sql.SQL("SELECT turn_id FROM {}").format(
							sql.Identifier(
								TEST_OBSERVABILITY_TABLES.chat_turn_observations
							)
						)
					).fetchone()[0]
			turn_detail_response = client.get(f"/admin/turns/{turn_id}")

		assert unauthenticated.status_code == 303
		assert unauthenticated.headers["Location"].startswith("/login?next=")
		assert login_response.status_code == 200
		assert login_response.get_json()["user_id"] == user.user_id
		assert chat_response.status_code == 200
		assert admin_response.status_code == 200
		assert b"CARIS Simple Admin" in admin_response.data
		assert b"New SimpleChat" in admin_response.data
		assert b"cdn.jsdelivr.net/npm/chart.js" in admin_response.data
		assert b"Retrieval Issues" in admin_response.data
		assert b"Repeated Queries" in admin_response.data
		assert b"Recent Claims, Assumptions, Open Questions" in admin_response.data
		assert b"Recent Evaluations" in admin_response.data
		assert b"/admin/turns/" in admin_response.data
		assert turn_detail_response.status_code == 200
		assert b"CARIS Turn Detail" in turn_detail_response.data
		assert b"Turn Row" in turn_detail_response.data
		assert b"Tool Calls" in turn_detail_response.data
		assert b"Recurring Claims, Assumptions, Open Questions" in admin_response.data
		assert seen_user_ids == [user.user_id]
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_login_and_signup_pages_render_native_form_controls() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		app = create_app(
			auth_enabled=True,
			observability_tables=TEST_OBSERVABILITY_TABLES,
			rag_tables=TEST_TABLES,
		)

		with app.test_client() as client:
			login_response = client.get("/login")
			signup_response = client.get("/signup")

		assert login_response.status_code == 200
		assert b'<input id="username" name="username"' in login_response.data
		assert b'<input id="password" name="password" type="password"' in login_response.data
		assert b"<button type=\"submit\">Sign in</button>" in login_response.data
		assert b"md-outlined-text-field" not in login_response.data
		assert signup_response.status_code == 200
		assert b'<input id="confirm_password" name="confirm_password"' in signup_response.data
		assert b"<button type=\"submit\">Create account</button>" in signup_response.data

	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_signup_creates_user_role_and_logs_in() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		app = create_app(
			auth_enabled=True,
			observability_tables=TEST_OBSERVABILITY_TABLES,
			rag_tables=TEST_TABLES,
		)

		with app.test_client() as client:
			signup_response = client.post(
				"/signup",
				data={
					"username": "new-patient",
					"password": "secret",
					"confirm_password": "secret",
				},
			)
			home_response = client.get("/")

		user = authenticate_user("new-patient", "secret", TEST_OBSERVABILITY_TABLES)
		assert signup_response.status_code == 303
		assert signup_response.headers["Location"] == "/"
		assert user is not None
		assert user.role == "user"
		assert home_response.status_code == 200
		assert b"new-patient" in home_response.data
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)
