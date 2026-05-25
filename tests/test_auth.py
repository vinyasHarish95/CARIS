import json
import re
import time

from psycopg import sql

from backend.auth import (
	authenticate_user,
	change_user_password,
	create_fast_track_user,
	create_user,
	fast_track_password_needs_set,
	get_user_profile,
	load_user,
	set_fast_track_user_password,
)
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
	user_profiles="test_auth_user_profiles",
	fast_track_users="test_auth_fast_track_users",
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


def _wait_for_job(client, poll_url: str):
	for _ in range(100):
		response = client.get(poll_url)
		if response.status_code == 200:
			return response
		assert response.status_code == 202
		time.sleep(0.01)
	raise AssertionError(f"job did not finish: {poll_url}")


def _extract_csrf_token(html: bytes) -> str:
	match = re.search(rb'name="csrf_token" value="([^"]+)"', html)
	assert match is not None
	return match.group(1).decode("utf-8")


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
			"patient",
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


def test_fast_track_user_profile_and_set_password_live_tables() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)

		user = create_fast_track_user(
			"  Ada  ",
			" Lovelace ",
			TEST_OBSERVABILITY_TABLES,
		)
		profile = get_user_profile(user.user_id, TEST_OBSERVABILITY_TABLES)

		assert len(user.username) == 12
		assert user.username == user.username.lower()
		assert profile is not None
		assert profile.first_name == "Ada"
		assert profile.last_name == "Lovelace"
		assert fast_track_password_needs_set(user.user_id, TEST_OBSERVABILITY_TABLES)

		set_fast_track_user_password(
			user.user_id,
			"correct horse battery staple",
			TEST_OBSERVABILITY_TABLES,
		)

		assert not fast_track_password_needs_set(
			user.user_id,
			TEST_OBSERVABILITY_TABLES,
		)
		assert authenticate_user(
			user.username,
			"correct horse battery staple",
			TEST_OBSERVABILITY_TABLES,
		) == user

		change_user_password(
			user.user_id,
			"correct horse battery staple",
			"another correct battery staple",
			TEST_OBSERVABILITY_TABLES,
		)

		assert authenticate_user(
			user.username,
			"another correct battery staple",
			TEST_OBSERVABILITY_TABLES,
		) == user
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
			"correct horse battery staple",
			"admin",
			TEST_OBSERVABILITY_TABLES,
		)
		seen_user_ids = []

		class CapturingService(SimpleChatService):
			def handle_user_message(
				self,
				chat_id,
				message,
				user_id=None,
				progress_callback=None,
			):
				seen_user_ids.append(user_id)
				return super().handle_user_message(
					chat_id,
					message,
					user_id=user_id,
					progress_callback=progress_callback,
				)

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
				json={
					"username": "admin",
					"password": "correct horse battery staple",
				},
			)
			chat_response = client.post(
				"/simple_chat/test-chat",
				json={"message": "Hi"},
			)
			chat_job_response = _wait_for_job(
				client,
				chat_response.get_json()["poll_url"],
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
		assert chat_response.status_code == 202
		assert chat_job_response.get_json()["messages"] == [
			{"role": "user", "content": "Hi"},
			{"role": "assistant", "content": "Hello from CARIS."},
		]
		assert admin_response.status_code == 200
		assert b"CARIS Admin" in admin_response.data
		assert b"New chat" in admin_response.data
		assert b"cdn.jsdelivr.net/npm/chart.js" in admin_response.data
		assert b"Retrieval Quality Signals" in admin_response.data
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


def test_login_and_signup_pages_render_material_web_form_controls() -> None:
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
		assert b"md-outlined-text-field" in login_response.data
		assert b"md-filled-button" in login_response.data
		assert b"<button type=\"submit\">Sign in</button>" not in login_response.data
		assert signup_response.status_code == 200
		assert b"md-outlined-text-field" in signup_response.data
		assert b"supporting-text" not in signup_response.data
		assert b"usernamePattern" in signup_response.data
		assert b"<button type=\"submit\">Create account</button>" not in signup_response.data

	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_fast_track_page_creates_user_and_account_set_password() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		app = create_app(
			auth_enabled=True,
			fast_track_enabled=True,
			observability_tables=TEST_OBSERVABILITY_TABLES,
			rag_tables=TEST_TABLES,
		)

		with app.test_client() as client:
			fast_track_page = client.get("/fast-track")
			csrf_token = _extract_csrf_token(fast_track_page.data)
			fast_track_response = client.post(
				"/fast-track",
				data={
					"first_name": "Ada",
					"last_name": "Lovelace",
					"csrf_token": csrf_token,
				},
			)
			account_page = client.get("/account")
			account_csrf_token = _extract_csrf_token(account_page.data)
			set_password_response = client.post(
				"/account",
				data={
					"new_password": "correct horse battery staple",
					"confirm_password": "correct horse battery staple",
					"csrf_token": account_csrf_token,
				},
			)
			changed_account_page = client.get("/account")

		with connect_rag() as conn:
			with conn.transaction():
				row = conn.execute(
					sql.SQL(
						"""
						SELECT
							u.user_id,
							u.username,
							p.first_name,
							p.last_name,
							f.password_set_at IS NOT NULL
						FROM {} u
						JOIN {} p ON p.user_id = u.user_id
						JOIN {} f ON f.user_id = u.user_id
						"""
					).format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.users),
						sql.Identifier(TEST_OBSERVABILITY_TABLES.user_profiles),
						sql.Identifier(TEST_OBSERVABILITY_TABLES.fast_track_users),
					)
				).fetchone()

		assert fast_track_page.status_code == 200
		assert b"Fast track" in fast_track_page.data
		assert fast_track_response.status_code == 303
		assert fast_track_response.headers["Location"] == "/home"
		assert account_page.status_code == 200
		assert b"Set password" in account_page.data
		assert b"Current password" not in account_page.data
		assert set_password_response.status_code == 200
		assert b"Password set." in set_password_response.data
		assert changed_account_page.status_code == 200
		assert b"Change password" in changed_account_page.data
		assert b"Current password" in changed_account_page.data
		assert row is not None
		assert row[2:] == ("Ada", "Lovelace", True)
		assert authenticate_user(
			row[1],
			"correct horse battery staple",
			TEST_OBSERVABILITY_TABLES,
		) == load_user(row[0], TEST_OBSERVABILITY_TABLES)
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_fast_track_route_can_be_disabled() -> None:
	app = create_app(auth_enabled=True, fast_track_enabled=False)

	with app.test_client() as client:
		response = client.get("/fast-track")
		index_response = client.get("/")

	assert response.status_code == 404
	assert b"Fast track" not in index_response.data


def test_account_change_password_requires_current_password() -> None:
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
		app = create_app(
			auth_enabled=True,
			observability_tables=TEST_OBSERVABILITY_TABLES,
			rag_tables=TEST_TABLES,
		)

		with app.test_client() as client:
			login_response = client.post(
				"/login",
				json={
					"username": "patient",
					"password": "correct horse battery staple",
				},
			)
			account_page = client.get("/account")
			csrf_token = _extract_csrf_token(account_page.data)
			bad_response = client.post(
				"/account",
				data={
					"current_password": "wrong password value",
					"new_password": "another correct battery staple",
					"confirm_password": "another correct battery staple",
					"csrf_token": csrf_token,
				},
			)
			good_response = client.post(
				"/account",
				data={
					"current_password": "correct horse battery staple",
					"new_password": "another correct battery staple",
					"confirm_password": "another correct battery staple",
					"csrf_token": csrf_token,
				},
			)

		assert login_response.status_code == 200
		assert account_page.status_code == 200
		assert b"Change password" in account_page.data
		assert b"Current password" in account_page.data
		assert bad_response.status_code == 200
		assert b"Current password is incorrect." in bad_response.data
		assert good_response.status_code == 200
		assert b"Password changed." in good_response.data
		assert authenticate_user(
			user.username,
			"another correct battery staple",
			TEST_OBSERVABILITY_TABLES,
		) == user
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
			signup_page = client.get("/signup")
			csrf_token = _extract_csrf_token(signup_page.data)
			signup_response = client.post(
				"/signup",
				data={
					"username": "new_patient",
					"password": "correct horse battery staple",
					"confirm_password": "correct horse battery staple",
					"csrf_token": csrf_token,
				},
			)
			index_response = client.get("/")
			home_response = client.get("/home")

		user = authenticate_user(
			"new_patient",
			"correct horse battery staple",
			TEST_OBSERVABILITY_TABLES,
		)
		assert signup_response.status_code == 303
		assert signup_response.headers["Location"] == "/home"
		assert user is not None
		assert user.role == "user"
		assert index_response.status_code == 303
		assert index_response.headers["Location"] == "/home"
		assert home_response.status_code == 200
		assert b"New chat" in home_response.data
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)
