import json
from pathlib import Path
import re
import time

import pytest
from flask import abort, session
from psycopg import sql

import backend.auth as auth_module
from backend.auth import (
	AuthInputError,
	_safe_next_path,
	authenticate_user,
	change_user_password,
	create_fast_track_user,
	create_user,
	delete_user_account,
	fast_track_password_needs_set,
	get_user_email,
	get_user_profile,
	has_user_data_consent,
	load_current_user,
	load_user,
	record_user_data_consent,
	set_fast_track_user_password,
	set_user_email,
)
from backend.entrypoint import create_app
from backend.llm import (
	USER_FACING_REASONING_EFFORT,
	LLMStructuredResponse,
	LLMUsage,
)
from backend.memory import (
	ANCHORED_MEMORY_TOMBSTONE,
	GlobalMemoryUpdate,
	PostgresGlobalMemoryStore,
	PostgresPersonalMemoryStore,
)
from backend.observability import write_chat_turn_observation
from backend.rag import (
	ObservabilityTableNames,
	RagTableNames,
	connect_rag,
	drop_observability_schema,
	drop_rag_schema,
	initialize_observability_schema,
	run_rag_transaction,
)
from backend.simple_chat import SimpleChatService
from config import (
	USER_DATA_CONSENT_TEXT,
	USER_DATA_CONSENT_VERSION,
	USER_FACING_LLM_MODEL,
)
from version import CARIS_VERSION


TEST_TABLES = RagTableNames(
	documents="test_auth_rag_documents",
	document_chunks="test_auth_rag_document_chunks",
	document_chunk_embeddings="test_auth_rag_document_chunk_embeddings",
	pdf_visual_assets="test_auth_pdf_visual_assets",
	rag_logs="test_auth_rag_logs",
)
TEST_OBSERVABILITY_TABLES = ObservabilityTableNames(
	users="test_auth_users",
	user_profiles="test_auth_user_profiles",
	user_emails="test_auth_user_emails",
	user_onboarding="test_auth_user_onboarding",
	fast_track_users="test_auth_fast_track_users",
	user_data_consents="test_auth_user_data_consents",
	user_phone_numbers="test_auth_user_phone_numbers",
	phone_number_link_attempts="test_auth_phone_number_link_attempts",
	user_global_memories="test_auth_user_global_memories",
	user_personal_memories="test_auth_user_personal_memories",
	simple_chats="test_auth_simple_chats",
	simple_chat_titles="test_auth_simple_chat_titles",
	simple_chat_summaries="test_auth_simple_chat_summaries",
	simple_chat_visible_messages="test_auth_simple_chat_visible_messages",
	chat_turn_observations="test_auth_chat_turn_observations",
	chat_tool_call_observations="test_auth_chat_tool_call_observations",
	chat_rag_retrieval_observations="test_auth_chat_rag_retrieval_observations",
	chat_rag_retrieval_chunks="test_auth_chat_rag_retrieval_chunks",
	chat_turn_citations="test_auth_chat_turn_citations",
	chat_response_claims="test_auth_chat_response_claims",
	chat_response_claim_citations="test_auth_chat_response_claim_citations",
	chat_turn_notes="test_auth_chat_turn_notes",
	chat_turn_evaluations="test_auth_chat_turn_evaluations",
	chat_turn_themes="test_auth_chat_turn_themes",
	chat_turn_escalations="test_auth_chat_turn_escalations",
	voice_call_sessions="test_auth_voice_call_sessions",
	voice_call_turns="test_auth_voice_call_turns",
	admin_dashboard_preferences="test_auth_admin_dashboard_preferences",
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


def _clear_onboarding_gate(user_id: str) -> None:
	"""Record a submitted onboarding survey without seeding its memory.

	Tests below that only need an account past the onboarding gate use this
	rather than `save_onboarding_answers`, which also seeds the fixed hospital
	GlobalMemory item and would change what the memory-facing assertions see.
	Tests that exercise the gate itself go through the real `/onboarding` POST.
	"""

	def _mark(conn) -> None:
		conn.execute(
			sql.SQL(
				"""
				INSERT INTO {} (
					user_id, progress, optional_dismissed, submitted_at,
					created_at, updated_at, caris_version
				)
				VALUES (%s, '{{}}'::jsonb, false, now(), now(), now(), %s)
				ON CONFLICT (user_id) DO UPDATE SET submitted_at = now()
				"""
			).format(sql.Identifier(TEST_OBSERVABILITY_TABLES.user_onboarding)),
			(user_id, CARIS_VERSION),
		)

	run_rag_transaction(_mark)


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
		# Login folds case (usernames are stored canonical lowercase) so a
		# mobile-autocapitalized "Patient" still signs in.
		assert authenticate_user(
			"Patient",
			"correct horse battery staple",
			TEST_OBSERVABILITY_TABLES,
		) == user
		assert authenticate_user("patient", "wrong", TEST_OBSERVABILITY_TABLES) is None
		assert load_user(user.user_id, TEST_OBSERVABILITY_TABLES) == user
		assert not has_user_data_consent(user.user_id, TEST_OBSERVABILITY_TABLES)

		record_user_data_consent(user.user_id, TEST_OBSERVABILITY_TABLES)

		assert has_user_data_consent(user.user_id, TEST_OBSERVABILITY_TABLES)

		with connect_rag() as conn:
			with conn.transaction():
				row = conn.execute(
					sql.SQL("SELECT password_hash FROM {} WHERE user_id = %s").format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.users)
					),
					(user.user_id,),
				).fetchone()
				consent_row = conn.execute(
					sql.SQL(
						"""
						SELECT agreement_version, agreement_text, caris_version
						FROM {}
						WHERE user_id = %s
						"""
					).format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.user_data_consents)
					),
					(user.user_id,),
				).fetchone()

		assert row is not None
		assert row[0].startswith("$argon2")
		assert row[0] != "correct horse battery staple"
		assert consent_row == (
			USER_DATA_CONSENT_VERSION,
			USER_DATA_CONSENT_TEXT,
			CARIS_VERSION,
		)
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_authenticate_rehash_does_not_overwrite_concurrent_password_change(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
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
		with connect_rag() as conn:
			with conn.transaction():
				original_hash = conn.execute(
					sql.SQL("SELECT password_hash FROM {} WHERE user_id = %s").format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.users)
					),
					(user.user_id,),
				).fetchone()[0]

		concurrent_hash = "$argon2id$concurrent-change"
		rehash_of_old_password = "$argon2id$rehash-of-old-password"

		def fake_verify(password_hash: str, password: str) -> tuple[bool, bool]:
			assert password_hash == original_hash
			assert password == "correct horse battery staple"
			return True, True

		def fake_hash(password: str) -> str:
			assert password == "correct horse battery staple"
			with connect_rag() as conn:
				with conn.transaction():
					conn.execute(
						sql.SQL(
							"""
							UPDATE {}
							SET password_hash = %s
							WHERE user_id = %s
							"""
						).format(sql.Identifier(TEST_OBSERVABILITY_TABLES.users)),
						(concurrent_hash, user.user_id),
					)
			return rehash_of_old_password

		monkeypatch.setattr(auth_module, "_verify_password", fake_verify)
		monkeypatch.setattr(auth_module, "_hash_password", fake_hash)

		assert authenticate_user(
			user.username,
			"correct horse battery staple",
			TEST_OBSERVABILITY_TABLES,
		) == user

		with connect_rag() as conn:
			with conn.transaction():
				stored_hash = conn.execute(
					sql.SQL("SELECT password_hash FROM {} WHERE user_id = %s").format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.users)
					),
					(user.user_id,),
				).fetchone()[0]

		assert stored_hash == concurrent_hash
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_user_email_set_get_update_and_validation_live_tables() -> None:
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

		# No email until one is supplied; this is what the account-page nudge keys on.
		assert get_user_email(user.user_id, TEST_OBSERVABILITY_TABLES) is None

		stored = set_user_email(
			user.user_id, "  Patient@Example.com  ", TEST_OBSERVABILITY_TABLES
		)
		assert stored == "Patient@Example.com"  # trimmed, case preserved
		assert (
			get_user_email(user.user_id, TEST_OBSERVABILITY_TABLES)
			== "Patient@Example.com"
		)

		# Re-saving upserts in place rather than erroring on the PK.
		set_user_email(user.user_id, "new@example.org", TEST_OBSERVABILITY_TABLES)
		assert (
			get_user_email(user.user_id, TEST_OBSERVABILITY_TABLES)
			== "new@example.org"
		)

		for bad in ["", "   ", "no-at-sign", "a@b", "spaces in@x.co", "x" * 318 + "@a.co"]:
			with pytest.raises(AuthInputError):
				set_user_email(user.user_id, bad, TEST_OBSERVABILITY_TABLES)
		# A rejected update leaves the previously stored value intact.
		assert (
			get_user_email(user.user_id, TEST_OBSERVABILITY_TABLES)
			== "new@example.org"
		)

		# Unknown / malformed user IDs do not resolve to or mutate any row.
		assert get_user_email("z" * 64, TEST_OBSERVABILITY_TABLES) is None
		with pytest.raises(AuthInputError):
			set_user_email("z" * 64, "a@b.co", TEST_OBSERVABILITY_TABLES)
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_delete_user_account_removes_account_live_tables() -> None:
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
		set_user_email(user.user_id, "patient@example.com", TEST_OBSERVABILITY_TABLES)
		record_user_data_consent(user.user_id, TEST_OBSERVABILITY_TABLES)

		delete_user_account(user.user_id, TEST_OBSERVABILITY_TABLES)

		assert load_user(user.user_id, TEST_OBSERVABILITY_TABLES) is None
		assert get_user_email(user.user_id, TEST_OBSERVABILITY_TABLES) is None
		assert not has_user_data_consent(user.user_id, TEST_OBSERVABILITY_TABLES)

		# Deleting an account that no longer exists surfaces a clear error.
		with pytest.raises(AuthInputError):
			delete_user_account(user.user_id, TEST_OBSERVABILITY_TABLES)
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_fast_track_user_and_set_password_live_tables() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)

		user = create_fast_track_user(TEST_OBSERVABILITY_TABLES)
		profile = get_user_profile(user.user_id, TEST_OBSERVABILITY_TABLES)

		assert len(user.username) == 12
		assert user.username == user.username.lower()
		assert profile is None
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


@pytest.mark.parametrize(
	"username, password, role, expected_message",
	[
		("Patient", "correct horse battery staple", "user", "Username"),
		("_patient", "correct horse battery staple", "user", "Username"),
		("pa", "correct horse battery staple", "user", "Username"),
		("patient", "short", "user", "Password"),
		("patient", "patient correct horse battery staple", "user", "username"),
		("patient", "correct horse battery staple", "doctor", "Role"),
	],
)
def test_create_user_rejects_invalid_inputs_before_db_write(
	username,
	password,
	role,
	expected_message,
) -> None:
	with pytest.raises(AuthInputError, match=expected_message):
		create_user(username, password, role, TEST_OBSERVABILITY_TABLES)


def test_authenticate_user_rejects_invalid_inputs_without_db_lookup() -> None:
	assert authenticate_user("Bad Username", "password", TEST_OBSERVABILITY_TABLES) is None
	assert authenticate_user("patient", "", TEST_OBSERVABILITY_TABLES) is None


def test_authenticate_user_returns_none_for_missing_account_live_tables() -> None:
	# A well-formed username with no matching row must fail closed. This also
	# exercises the dummy-verification branch that equalizes timing against the
	# wrong-password path to avoid username enumeration.
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		assert (
			authenticate_user(
				"ghost_account",
				"correct horse battery staple",
				TEST_OBSERVABILITY_TABLES,
			)
			is None
		)
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


@pytest.mark.parametrize(
	"raw_next, expected",
	[
		("/home", "/home"),
		("/home?job=abc", "/home?job=abc"),
		("/simple_chat/abc", "/simple_chat/abc"),
		("", None),
		(None, None),
		("relative/path", None),
		("https://evil.example", None),
		("//evil.example", None),
		# Backslash protocol-relative bypass: browsers normalize "\" to "/",
		# turning "/\evil.example" into "//evil.example" (a cross-origin target).
		("/\\evil.example", None),
		("/\\/evil.example", None),
		("\\\\evil.example", None),
		("/path\\with\\backslash", None),
	],
)
def test_safe_next_path_rejects_external_redirect_targets(raw_next, expected) -> None:
	assert _safe_next_path(raw_next) == expected


def test_unsafe_requests_require_valid_csrf_token() -> None:
	secret_key_path = Path(".test_tmp") / f"auth-csrf-secret-{time.time_ns()}"
	secret_key_path.parent.mkdir(exist_ok=True)
	try:
		app = create_app(auth_enabled=True, secret_key_path=secret_key_path)

		with app.test_client() as client:
			response = client.post(
				"/login",
				json={
					"username": "patient",
					"password": "correct horse battery staple",
				},
			)
	finally:
		secret_key_path.unlink(missing_ok=True)
		try:
			secret_key_path.parent.rmdir()
		except OSError:
			pass

	assert response.status_code == 400
	assert response.get_json() == {
		"code": "csrf_token_mismatch",
		"error": "Your session was refreshed. Please reload the page and try again.",
	}


def test_stale_browser_csrf_redirects_to_fresh_form_with_notice() -> None:
	app = create_app(auth_enabled=True)

	with app.test_client() as client:
		login_page = client.get("/login?next=/account")
		stale_token = _extract_csrf_token(login_page.data)
		with client.session_transaction() as browser_session:
			browser_session["csrf_token"] = "fresh-token"
		response = client.post(
			"/login",
			data={
				"username": "patient",
				"password": "correct horse battery staple",
				"csrf_token": stale_token,
				"next": "/account",
			},
			headers={"Accept": "text/html"},
			follow_redirects=True,
		)

	assert response.status_code == 200
	assert b"Your session was refreshed" in response.data
	assert b'value="fresh-token"' in response.data
	assert b'name="next" value="/account"' in response.data


def test_existing_anonymous_csrf_session_is_promoted_to_permanent() -> None:
	app = create_app(auth_enabled=True)

	with app.test_client() as client:
		with client.session_transaction() as browser_session:
			browser_session["csrf_token"] = "existing-token"
			assert browser_session.permanent is False
		response = client.get("/login")
		with client.session_transaction() as browser_session:
			assert browser_session["csrf_token"] == "existing-token"
			assert browser_session.permanent is True

	assert response.status_code == 200
	assert b'value="existing-token"' in response.data


def test_load_current_user_reads_the_session_without_the_g_cache() -> None:
	"""`current_user()` alone only sees `g.current_user`, which is populated by
	this app's own before_request hook or `login_required`/`admin_required` --
	never by a request a *different* Flask app handled, even one sharing the
	same signing key and session cookie (`redteam/`). `load_current_user()` is
	what lets such a request still recognise the session.
	"""
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES)
		create_user("session_probe", "correct horse battery staple", "admin", TEST_OBSERVABILITY_TABLES)
		stored = auth_module._authenticate_stored_user(
			"session_probe", "correct horse battery staple", TEST_OBSERVABILITY_TABLES
		)
		app = create_app(observability_tables=TEST_OBSERVABILITY_TABLES)

		with app.test_request_context():
			assert auth_module.current_user() is None  # nothing has populated `g` yet
			session["user_id"] = stored.user_id
			session["session_generation"] = stored.session_generation
			loaded = load_current_user()

		assert loaded is not None
		assert loaded.user_id == stored.user_id
		assert loaded.role == "admin"
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)


def test_unmatched_unsafe_route_remains_a_friendly_404() -> None:
	app = create_app(auth_enabled=True)

	with app.test_client() as client:
		response = client.post(
			"/this-route-does-not-exist",
			headers={"Accept": "text/html"},
		)

	assert response.status_code == 404
	assert b"Page not found" in response.data


def test_friendly_error_handlers_cover_browser_and_json_responses() -> None:
	app = create_app(auth_enabled=False)

	@app.get("/test/request-too-large")
	def request_too_large():
		abort(413)

	@app.get("/test/bad-request")
	def bad_request():
		abort(400)

	@app.get("/test/internal-error")
	def internal_error():
		raise RuntimeError("test-only failure")

	with app.test_client() as client:
		method_response = client.post(
			"/healthz",
			headers={"Accept": "text/html"},
		)
		json_method_response = client.post(
			"/healthz",
			headers={"Accept": "application/json"},
		)
		large_response = client.get(
			"/test/request-too-large",
			headers={"Accept": "text/html"},
		)
		bad_response = client.get(
			"/test/bad-request",
			headers={"Accept": "text/html"},
		)
		internal_response = client.get(
			"/test/internal-error",
			headers={"Accept": "text/html"},
		)

	assert method_response.status_code == 405
	assert b"That action is not available" in method_response.data
	assert json_method_response.status_code == 405
	assert json_method_response.get_json() == {"error": "Method not allowed."}
	assert large_response.status_code == 413
	assert b"That upload was too large" in large_response.data
	assert bad_response.status_code == 400
	assert b"That request could not be completed" in bad_response.data
	assert internal_response.status_code == 500
	assert b"Something went wrong" in internal_response.data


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
			llm_responder=lambda messages: LLMStructuredResponse(
				output_text=json.dumps(
					{
						"type": "response_to_user",
						"content": "Hello from CARIS.",
						"title": "Greeting Response",
						"chat_summary": "User received a greeting response.",
						"themes": [
							{"theme": "other", "subtheme": None, "confidence": 50}
						],
						"key_claims": [],
						"assumptions": [],
						"open_questions": [],
						"source_agreement": {
							"applicable": False,
							"score": None,
							"reason": "No sources were needed for this greeting.",
						},
						"confidence": {
							"score": 80,
							"reason": "Simple greeting response.",
							"uncertainty_reasons": [],
						},
						"escalations": [
							{
								"type": "medical",
								"priority": 95,
								"reason": "Needs review.",
							}
						],
						"global_memory_updates": {},
						"personal_memory_updates": {},
					}
				),
				usage=LLMUsage(
					model=USER_FACING_LLM_MODEL,
					reasoning_effort=USER_FACING_REASONING_EFFORT,
					input_tokens=154737,
					output_tokens=6069,
					total_tokens=160806,
				),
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
			login_page = client.get("/login")
			csrf_token = _extract_csrf_token(login_page.data)
			login_response = client.post(
				"/login",
				json={
					"username": "admin",
					"password": "correct horse battery staple",
				},
				headers={"X-CSRF-Token": csrf_token},
			)
			home_redirect_response = client.get("/home")
			agree_page_response = client.get("/agree")
			home_response = client.get("/home")
			chat_response = client.post(
				"/simple_chat/test-chat",
				json={"message": "Hi"},
				headers={"X-CSRF-Token": csrf_token},
			)
			chat_job_response = _wait_for_job(
				client,
				chat_response.get_json()["poll_url"],
			)
			# This test verifies the full operational dashboard renders; the
			# default Medical lens intentionally shows only the queue + sources,
			# so switch to the Everything lens (threshold 0, all-time) first.
			client.post(
				"/admin/preferences",
				data={
					"dashboard_view": "superadmin",
					"time_window_key": "all",
					"escalation_priority_threshold": "0",
				},
				headers={"X-CSRF-Token": csrf_token},
			)
			admin_response = client.get("/admin")
			rag_status_response = client.get("/rag/status")
			with connect_rag() as conn:
				with conn.transaction():
					turn_id = conn.execute(
						sql.SQL("SELECT turn_id FROM {}").format(
							sql.Identifier(
								TEST_OBSERVABILITY_TABLES.chat_turn_observations
							)
						)
					).fetchone()[0]
					escalation_id = conn.execute(
						sql.SQL("SELECT escalation_id FROM {}").format(
							sql.Identifier(
								TEST_OBSERVABILITY_TABLES.chat_turn_escalations
							)
						)
					).fetchone()[0]
			turn_detail_response = client.get(f"/admin/turns/{turn_id}")
			chat_page_response = client.get("/simple_chat/test-chat")
			mark_read_response = client.post(
				f"/admin/escalations/{escalation_id}",
				data={
					"csrf_token": _extract_csrf_token(admin_response.data),
					"review_status": "read",
				},
			)
			read_admin_response = client.get("/admin")
			mark_unread_json_response = client.post(
				f"/admin/escalations/{escalation_id}",
				json={"review_status": "new"},
				headers={"X-CSRF-Token": _extract_csrf_token(read_admin_response.data)},
			)
			unread_admin_response = client.get("/admin")
			with connect_rag() as conn:
				with conn.transaction():
					review_status_after_json = conn.execute(
						sql.SQL(
							"SELECT review_status FROM {} WHERE escalation_id = %s"
						).format(
							sql.Identifier(TEST_OBSERVABILITY_TABLES.chat_turn_escalations)
						),
						(escalation_id,),
					).fetchone()[0]
		assert unauthenticated.status_code == 303
		assert unauthenticated.headers["Location"].startswith("/login?next=")
		assert login_response.status_code == 200
		assert login_response.get_json()["user_id"] == user.user_id
		assert login_response.get_json()["agreement_required"] is False
		assert "agree_url" not in login_response.get_json()
		assert home_redirect_response.status_code == 303
		assert home_redirect_response.headers["Location"] == "/admin"
		assert agree_page_response.status_code == 303
		assert agree_page_response.headers["Location"] == "/admin"
		assert not has_user_data_consent(user.user_id, TEST_OBSERVABILITY_TABLES)
		assert home_response.status_code == 303
		assert home_response.headers["Location"] == "/admin"
		assert chat_response.status_code == 202
		assert chat_job_response.get_json()["messages"] == [
			{"role": "user", "content": "Hi"},
			{"role": "assistant", "content": "Hello from CARIS."},
		]
		assert admin_response.status_code == 200
		assert rag_status_response.status_code == 200
		assert b"CARIS Admin" in admin_response.data
		assert b"Dashboard view" in admin_response.data
		assert b'md-outlined-select name="time_window_key"' in admin_response.data
		assert b'md-outlined-select name="dashboard_view"' in admin_response.data
		assert b"Last 1h" in admin_response.data
		assert b"Last 24h" in admin_response.data
		assert b"Last 3d" in admin_response.data
		assert b"Last 7d" in admin_response.data
		assert b"Last 14d" in admin_response.data
		assert b"Last 30d" in admin_response.data
		assert b"All time" in admin_response.data
		assert b"Apply" in admin_response.data
		assert b"160.8K" in admin_response.data
		assert b"154.7K in, 6.1K out" in admin_response.data
		assert b"calls captured" in admin_response.data
		assert b"see details below" in admin_response.data
		assert b"Turn Quality &amp; Latency" in admin_response.data
		assert b"Avg Confidence (0-100)" in admin_response.data
		assert b"Avg Agreement (0-100)" in admin_response.data
		assert b"Avg Latency (s)" in admin_response.data
		assert b"Images in Responses" in admin_response.data
		assert (
			f"{USER_FACING_LLM_MODEL} ({USER_FACING_REASONING_EFFORT})".encode()
			in admin_response.data
		)
		assert b'const scoreLabels = ["0-19", "20-39"' in admin_response.data
		assert b'"N/A", "<.50", ".50-.69", ".70-.84", ".85-1.00"' in admin_response.data
		assert b"bucketPercents" in admin_response.data
		assert b"Mark chat read" in admin_response.data
		assert b"?window=" not in admin_response.data
		assert b"Everything &middot; All time" not in admin_response.data
		assert b"Review note" not in admin_response.data
		assert b">Save<" not in admin_response.data
		assert b"captured from Responses usage" not in admin_response.data
		assert b"assumptions + open questions below" not in admin_response.data
		assert b"Quality And Latency" not in admin_response.data
		assert b"Images In Responses" not in admin_response.data
		assert b"embedded with $image" not in admin_response.data
		assert not re.search(
			rb'class="metric metric-alert">\s*<div class="metric-label">Turn Issues',
			admin_response.data,
		)
		assert b"cdn.jsdelivr.net/npm/chart.js" in admin_response.data
		assert b"Retrieval Quality Signals" in admin_response.data
		assert b"Repeated Queries" not in admin_response.data
		assert b"Recent Claims, Assumptions, Open Questions" in admin_response.data
		assert b"Recent Evaluations" in admin_response.data
		assert b"Conf Reason" in admin_response.data
		assert b"Agree Reason" in admin_response.data
		assert b"details-link" in admin_response.data
		assert b"... see details" in admin_response.data
		assert b"data-confidence-dialog-target" in admin_response.data
		assert b"Confidence details" in admin_response.data
		assert b"Simple greeting response." in admin_response.data
		assert b"No substantive uncertainty reasons recorded." in admin_response.data
		assert b"<th>Uncertainty</th>" not in admin_response.data
		assert b"Source Agreement Reason" not in admin_response.data
		assert b"top 30 by most recent turns" in admin_response.data
		assert b"/admin/turns/" in admin_response.data
		assert turn_detail_response.status_code == 200
		assert b"CARIS Turn Detail" in turn_detail_response.data
		assert b"Back to dashboard" in turn_detail_response.data
		assert b"Selected turn" in turn_detail_response.data
		assert b"Turn Row" in turn_detail_response.data
		assert b"Tool Calls" in turn_detail_response.data
		assert b"Themes (" not in turn_detail_response.data
		assert b"theme-chip-row-detail" not in turn_detail_response.data
		assert b'class="review-form"' not in turn_detail_response.data
		assert b'name="review_status"' not in turn_detail_response.data
		assert b"Review note" not in turn_detail_response.data
		assert b">Save<" not in turn_detail_response.data
		assert b"Recurring Claims, Assumptions, Open Questions" not in admin_response.data
		assert chat_page_response.status_code == 200
		assert b"Admin dashboard" in chat_page_response.data
		assert mark_read_response.status_code == 303
		assert mark_read_response.headers["Location"] == "/admin"
		assert b"Reviewed chats (1)" in read_admin_response.data
		assert b"Mark chat unread" in read_admin_response.data
		assert mark_unread_json_response.status_code == 200
		assert mark_unread_json_response.get_json() == {"status": "ok"}
		assert review_status_after_json == "new"
		assert b"Mark chat read" in unread_admin_response.data
		assert seen_user_ids == [user.user_id]
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_admin_preferences_persist_and_escalation_queue_partial_renders() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		create_user(
			"admin",
			"correct horse battery staple",
			"admin",
			TEST_OBSERVABILITY_TABLES,
		)
		app = create_app(
			auth_enabled=True,
			observability_tables=TEST_OBSERVABILITY_TABLES,
			rag_tables=TEST_TABLES,
		)
		with app.test_client() as client:
			csrf_token = _extract_csrf_token(client.get("/login").data)
			client.post(
				"/login",
				json={
					"username": "admin",
					"password": "correct horse battery staple",
				},
				headers={"X-CSRF-Token": csrf_token},
			)

			# Fresh admin defaults to the focused Medical lens.
			default_admin = client.get("/admin")
			assert default_admin.status_code == 200
			assert b'value="medical"' in default_admin.data
			assert b"Medical" in default_admin.data
			# Medical hides operational metrics/charts but keeps queue + sources.
			assert b"Score Distributions" not in default_admin.data
			assert b"Open Escalations" not in default_admin.data
			assert b"data-escalation-queue" in default_admin.data
			assert b"Top Retrieved Sources" in default_admin.data

			# The Apply control persists the knobs server-side per admin.
			save_response = client.post(
				"/admin/preferences",
				data={
					"dashboard_view": "superadmin",
					"time_window_key": "7d",
					"escalation_priority_threshold": "42",
					"escalation_type_filter": "medical",
				},
				headers={"X-CSRF-Token": csrf_token},
			)
			assert save_response.status_code == 303

			persisted = client.get("/admin")
			assert b"Everything" in persisted.data
			assert b'value="superadmin"' in persisted.data
			assert b'value="42"' in persisted.data
			assert b'name="escalation_type_filter"' in persisted.data
			assert b'label="Type" value="medical"' in persisted.data
			# Everything restores the operational dashboard sections.
			assert b"Score Distributions" in persisted.data
			assert b"Open Escalations" in persisted.data
			assert b"Open Escalations (filtered)" not in persisted.data
			assert b"below threshold (60)" in persisted.data
			assert b"low score (&lt;.50)" in persisted.data
			assert b"data-escalation-queue" in persisted.data

			# Missing or blank threshold input preserves the existing threshold.
			missing_threshold_response = client.post(
				"/admin/preferences",
				data={
					"dashboard_view": "medical",
					"time_window_key": "all",
				},
				headers={"X-CSRF-Token": csrf_token},
			)
			assert missing_threshold_response.status_code == 303
			missing_threshold = client.get("/admin")
			assert b'value="medical"' in missing_threshold.data
			assert b'value="42"' in missing_threshold.data
			assert b'label="Type" value="medical"' in missing_threshold.data

			blank_threshold_response = client.post(
				"/admin/preferences",
				data={
					"dashboard_view": "superadmin",
					"time_window_key": "7d",
					"escalation_priority_threshold": "",
					"escalation_type_filter": "",
				},
				headers={"X-CSRF-Token": csrf_token},
			)
			assert blank_threshold_response.status_code == 303
			blank_threshold = client.get("/admin")
			assert b'value="superadmin"' in blank_threshold.data
			assert b'value="42"' in blank_threshold.data
			assert b'label="Type" value="medical"' in blank_threshold.data

			# The live-polling partial renders standalone using saved preferences.
			queue_partial = client.get("/admin/escalations-queue")
			assert queue_partial.status_code == 200
			assert b"data-escalation-queue" in queue_partial.data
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
					"csrf_token": csrf_token,
				},
			)
			agree_page = client.get(fast_track_response.headers["Location"])
			agree_csrf_token = _extract_csrf_token(agree_page.data)
			agree_submit_response = client.post(
				"/agree",
				data={
					"agree": "yes",
					"csrf_token": agree_csrf_token,
					"next": "/home",
				},
			)
			# A fast-track account meets the same onboarding gate as any other
			# patient account before the account page becomes reachable.
			gated_account_response = client.get("/account")
			onboarding_page = client.get("/onboarding")
			client.post(
				"/onboarding",
				data={"csrf_token": _extract_csrf_token(onboarding_page.data)},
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
							f.password_set_at IS NOT NULL
						FROM {} u
						JOIN {} f ON f.user_id = u.user_id
						"""
					).format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.users),
						sql.Identifier(TEST_OBSERVABILITY_TABLES.fast_track_users),
					)
				).fetchone()
				profile_count = conn.execute(
					sql.SQL("SELECT count(*) FROM {}").format(
						sql.Identifier(TEST_OBSERVABILITY_TABLES.user_profiles)
					)
				).fetchone()

		assert fast_track_page.status_code == 200
		assert b"Fast track" in fast_track_page.data
		assert b'name="first_name"' not in fast_track_page.data
		assert b'name="last_name"' not in fast_track_page.data
		assert b"Continue" in fast_track_page.data
		assert fast_track_response.status_code == 303
		assert fast_track_response.headers["Location"].startswith("/agree?next=")
		assert agree_page.status_code == 200
		# The consent TL;DR renders as a real bulleted list, with links to the
		# full Terms of Service and Privacy Policy beneath it.
		assert b"In short" in agree_page.data
		assert b"<li>" in agree_page.data
		assert b"delete your account" in agree_page.data
		assert b"Terms of Service" in agree_page.data
		assert b"Privacy Policy" in agree_page.data
		assert b"md-checkbox" in agree_page.data
		# The consent gate would bounce /account straight back here, so the
		# navigation bar does not offer it.
		assert b"/account" not in agree_page.data
		assert agree_submit_response.status_code == 303
		assert agree_submit_response.headers["Location"] == "/home"
		assert gated_account_response.status_code == 303
		assert gated_account_response.headers["Location"] == "/onboarding"
		assert account_page.status_code == 200
		assert b"Set password" in account_page.data
		assert b"Current password" not in account_page.data
		assert set_password_response.status_code == 200
		assert b"Password set." in set_password_response.data
		assert changed_account_page.status_code == 200
		assert b"Change password" in changed_account_page.data
		assert b"Current password" in changed_account_page.data
		assert row is not None
		assert row[2:] == (True,)
		assert profile_count == (0,)
		assert authenticate_user(
			row[1],
			"correct horse battery staple",
			TEST_OBSERVABILITY_TABLES,
		) == load_user(row[0], TEST_OBSERVABILITY_TABLES)
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_account_memory_page_allows_edit_and_delete_live_tables() -> None:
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
		record_user_data_consent(user.user_id, TEST_OBSERVABILITY_TABLES)
		_clear_onboarding_gate(user.user_id)
		global_store = PostgresGlobalMemoryStore(tables=TEST_OBSERVABILITY_TABLES)
		personal_store = PostgresPersonalMemoryStore(tables=TEST_OBSERVABILITY_TABLES)
		global_store.apply_updates(
			user.user_id,
			(
				GlobalMemoryUpdate(
					memory_id="11111111",
					operation="new",
					content="The patient is preparing for a left knee replacement.",
				),
				GlobalMemoryUpdate(
					memory_id="22222222",
					operation="new",
					content="Anchored account-memory test detail.",
					deletable=False,
				),
			),
		)
		personal_store.apply_updates(
			user.user_id,
			(
				GlobalMemoryUpdate(
					memory_id="33333333",
					operation="new",
					content="The user likes morning check-ins.",
				),
			),
		)
		app = create_app(
			auth_enabled=True,
			observability_tables=TEST_OBSERVABILITY_TABLES,
			rag_tables=TEST_TABLES,
		)

		with app.test_client() as client:
			login_page = client.get("/login")
			login_csrf_token = _extract_csrf_token(login_page.data)
			login_response = client.post(
				"/login",
				json={
					"username": "patient",
					"password": "correct horse battery staple",
				},
				headers={"X-CSRF-Token": login_csrf_token},
			)
			account_page = client.get("/account")
			memory_page = client.get("/account/memory")
			memory_csrf_token = _extract_csrf_token(memory_page.data)
			edit_response = client.post(
				"/account/memory",
				data={
					"csrf_token": memory_csrf_token,
					"action": "edit",
					"memory_surface": "global",
					"memory_id": "11111111",
					"content": "The patient is preparing for a right hip replacement.",
				},
			)
			edited_page = client.get(edit_response.headers["Location"])
			delete_personal_response = client.post(
				"/account/memory",
				data={
					"csrf_token": _extract_csrf_token(edited_page.data),
					"action": "delete",
					"memory_surface": "personal",
					"memory_id": "33333333",
				},
			)
			after_personal_delete = client.get(
				delete_personal_response.headers["Location"]
			)
			delete_anchored_response = client.post(
				"/account/memory",
				data={
					"csrf_token": _extract_csrf_token(after_personal_delete.data),
					"action": "delete",
					"memory_surface": "global",
					"memory_id": "22222222",
				},
			)
			after_anchored_delete = client.get(
				delete_anchored_response.headers["Location"]
			)
			blank_edit_response = client.post(
				"/account/memory",
				data={
					"csrf_token": _extract_csrf_token(after_anchored_delete.data),
					"action": "edit",
					"memory_surface": "global",
					"memory_id": "11111111",
					"content": "   ",
				},
			)

		global_items = global_store.load(user.user_id)
		personal_items = personal_store.load(user.user_id)
		assert login_response.status_code == 200
		assert account_page.status_code == 200
		assert b"Saved CARIS memory" in account_page.data
		assert b"/account/memory" in account_page.data
		assert memory_page.status_code == 200
		assert b"Care and recovery memory" in memory_page.data
		assert b"Personal context memory" in memory_page.data
		assert b"left knee replacement" in memory_page.data
		assert b"morning check-ins" in memory_page.data
		assert edit_response.status_code == 303
		assert edit_response.headers["Location"] == "/account/memory?updated=1"
		assert b"Memory saved." in edited_page.data
		assert b"right hip replacement" in edited_page.data
		assert delete_personal_response.status_code == 303
		assert (
			delete_personal_response.headers["Location"]
			== "/account/memory?deleted=1"
		)
		assert b"Memory deleted." in after_personal_delete.data
		assert b"morning check-ins" not in after_personal_delete.data
		assert delete_anchored_response.status_code == 303
		assert b"Anchored account-memory test detail." not in after_anchored_delete.data
		assert b"This detail was removed" not in after_anchored_delete.data
		assert blank_edit_response.status_code == 200
		assert b"Memory text is required." in blank_edit_response.data
		global_items_by_id = {item.memory_id: item for item in global_items}
		assert set(global_items_by_id) == {"11111111", "22222222"}
		assert global_items_by_id["11111111"].content == (
			"The patient is preparing for a right hip replacement."
		)
		assert global_items_by_id["11111111"].deletable is True
		assert global_items_by_id["22222222"].content == ANCHORED_MEMORY_TOMBSTONE
		assert global_items_by_id["22222222"].deletable is False
		assert personal_items == []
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


def test_fast_track_page_only_requires_continue() -> None:
	app = create_app(auth_enabled=True, fast_track_enabled=True)

	with app.test_client() as client:
		response = client.get("/fast-track")

	assert response.status_code == 200
	assert b"Fast track" in response.data
	assert b'name="first_name"' not in response.data
	assert b'name="last_name"' not in response.data
	assert b"Continue" in response.data


def test_fast_track_link_is_not_shown_in_navbar_when_enabled() -> None:
	app = create_app(auth_enabled=True, fast_track_enabled=True)

	with app.test_client() as client:
		index_response = client.get("/")

	assert index_response.status_code == 200
	assert b"Fast track" not in index_response.data


def test_authenticated_signup_and_fast_track_posts_do_not_switch_accounts() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		user = create_user(
			"existingpatient",
			"correct horse battery staple",
			"user",
			TEST_OBSERVABILITY_TABLES,
		)
		record_user_data_consent(user.user_id, TEST_OBSERVABILITY_TABLES)
		_clear_onboarding_gate(user.user_id)
		app = create_app(
			auth_enabled=True,
			fast_track_enabled=True,
			observability_tables=TEST_OBSERVABILITY_TABLES,
			rag_tables=TEST_TABLES,
		)

		with app.test_client() as client:
			login_page = client.get("/login")
			csrf = _extract_csrf_token(login_page.data)
			client.post(
				"/login",
				data={
					"username": "existingpatient",
					"password": "correct horse battery staple",
					"csrf_token": csrf,
				},
			)
			signup_response = client.post(
				"/signup",
				data={
					"username": "unexpectednewuser",
					"password": "another correct horse battery staple",
					"confirm_password": "another correct horse battery staple",
					"csrf_token": csrf,
				},
			)
			fast_track_response = client.post(
				"/fast-track",
				data={"csrf_token": csrf},
			)
			account_response = client.get("/account")

		assert signup_response.status_code == 303
		assert signup_response.headers["Location"] == "/home"
		assert fast_track_response.status_code == 303
		assert fast_track_response.headers["Location"] == "/home"
		assert b"existingpatient" in account_response.data
		with connect_rag() as conn, conn.transaction():
			user_count = conn.execute(
				sql.SQL("SELECT count(*) FROM {}").format(
					sql.Identifier(TEST_OBSERVABILITY_TABLES.users)
				)
			).fetchone()[0]
		assert user_count == 1
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_account_hides_and_rejects_phone_linking_when_voice_disabled(monkeypatch) -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		user = create_user(
			"voiceoff",
			"correct horse battery staple",
			"user",
			TEST_OBSERVABILITY_TABLES,
		)
		record_user_data_consent(user.user_id, TEST_OBSERVABILITY_TABLES)
		_clear_onboarding_gate(user.user_id)
		monkeypatch.setenv("CARIS_VOICE_ENABLED", "false")
		app = create_app(
			observability_tables=TEST_OBSERVABILITY_TABLES,
			rag_tables=TEST_TABLES,
		)

		with app.test_client() as client:
			login_page = client.get("/login")
			login_csrf = _extract_csrf_token(login_page.data)
			client.post(
				"/login",
				data={
					"username": "voiceoff",
					"password": "correct horse battery staple",
					"csrf_token": login_csrf,
				},
			)
			account_page = client.get("/account")
			account_csrf = _extract_csrf_token(account_page.data)
			disabled_post = client.post(
				"/account",
				data={
					"action": "phone_link_start",
					"phone_number": "416-555-1234",
					"csrf_token": account_csrf,
				},
			)

		assert b'aria-label="Phone calling"' not in account_page.data
		assert b'aria-label="Care details"' in account_page.data
		assert b'aria-label="Saved CARIS memory"' in account_page.data
		assert b'<div class="detail-label">Phone</div>' not in account_page.data
		assert b"Phone calling is not enabled." in disabled_post.data
		with connect_rag() as conn, conn.transaction():
			attempt_count = conn.execute(
				sql.SQL("SELECT count(*) FROM {}").format(
					sql.Identifier(TEST_OBSERVABILITY_TABLES.phone_number_link_attempts)
				)
			).fetchone()[0]
		assert attempt_count == 0
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_account_json_phone_link_returns_code_and_rejects_unknown_action(
	monkeypatch,
) -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		user = create_user(
			"voicejson",
			"correct horse battery staple",
			"user",
			TEST_OBSERVABILITY_TABLES,
		)
		record_user_data_consent(user.user_id, TEST_OBSERVABILITY_TABLES)
		_clear_onboarding_gate(user.user_id)
		monkeypatch.setenv("CARIS_VOICE_ENABLED", "true")
		monkeypatch.setenv("CARIS_ACS_PHONE_NUMBER", "+14165550100")
		app = create_app(
			observability_tables=TEST_OBSERVABILITY_TABLES,
			rag_tables=TEST_TABLES,
		)

		with app.test_client() as client:
			login_page = client.get("/login")
			csrf = _extract_csrf_token(login_page.data)
			client.post(
				"/login",
				data={
					"username": "voicejson",
					"password": "correct horse battery staple",
					"csrf_token": csrf,
				},
			)
			phone_response = client.post(
				"/account",
				json={
					"action": "phone_link_start",
					"phone_number": "+14165550123",
				},
				headers={"X-CSRF-Token": csrf},
			)
			unknown_response = client.post(
				"/account",
				json={"action": "not-a-real-action"},
				headers={"X-CSRF-Token": csrf},
			)

		phone_payload = phone_response.get_json()
		assert phone_response.status_code == 200
		assert phone_payload["status"] == "ok"
		assert len(phone_payload["phone_verification_code"]) == 6
		assert phone_payload["caris_phone_number"] == "+14165550100"
		assert unknown_response.status_code == 400
		assert unknown_response.get_json() == {"error": "Unknown account action."}
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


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
		record_user_data_consent(user.user_id, TEST_OBSERVABILITY_TABLES)
		_clear_onboarding_gate(user.user_id)
		app = create_app(
			auth_enabled=True,
			observability_tables=TEST_OBSERVABILITY_TABLES,
			rag_tables=TEST_TABLES,
		)

		with app.test_client() as client:
			login_page = client.get("/login")
			login_csrf_token = _extract_csrf_token(login_page.data)
			login_response = client.post(
				"/login",
				json={
					"username": "patient",
					"password": "correct horse battery staple",
				},
				headers={"X-CSRF-Token": login_csrf_token},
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


def test_account_change_password_invalidates_other_sessions() -> None:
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
		record_user_data_consent(user.user_id, TEST_OBSERVABILITY_TABLES)
		_clear_onboarding_gate(user.user_id)
		app = create_app(
			auth_enabled=True,
			observability_tables=TEST_OBSERVABILITY_TABLES,
			rag_tables=TEST_TABLES,
		)

		primary = app.test_client()
		secondary = app.test_client()
		primary_login_page = primary.get("/login")
		primary_login_csrf = _extract_csrf_token(primary_login_page.data)
		primary_login_response = primary.post(
			"/login",
			json={
				"username": "patient",
				"password": "correct horse battery staple",
			},
			headers={"X-CSRF-Token": primary_login_csrf},
		)
		secondary_login_page = secondary.get("/login")
		secondary_login_csrf = _extract_csrf_token(secondary_login_page.data)
		secondary_login_response = secondary.post(
			"/login",
			json={
				"username": "patient",
				"password": "correct horse battery staple",
			},
			headers={"X-CSRF-Token": secondary_login_csrf},
		)

		account_page = primary.get("/account")
		account_csrf = _extract_csrf_token(account_page.data)
		change_response = primary.post(
			"/account",
			data={
				"current_password": "correct horse battery staple",
				"new_password": "another correct battery staple",
				"confirm_password": "another correct battery staple",
				"csrf_token": account_csrf,
			},
		)
		current_session_response = primary.get("/account")
		stale_session_response = secondary.get("/account")
		relogin_page = secondary.get("/login")
		relogin_csrf = _extract_csrf_token(relogin_page.data)
		old_password_response = secondary.post(
			"/login",
			json={
				"username": "patient",
				"password": "correct horse battery staple",
			},
			headers={"X-CSRF-Token": relogin_csrf},
		)
		new_password_response = secondary.post(
			"/login",
			json={
				"username": "patient",
				"password": "another correct battery staple",
			},
			headers={"X-CSRF-Token": relogin_csrf},
		)

		assert primary_login_response.status_code == 200
		assert secondary_login_response.status_code == 200
		assert change_response.status_code == 200
		assert b"Password changed." in change_response.data
		assert current_session_response.status_code == 200
		assert b"Change password" in current_session_response.data
		assert stale_session_response.status_code == 303
		assert stale_session_response.headers["Location"].startswith("/login?next=")
		assert old_password_response.status_code == 401
		assert new_password_response.status_code == 200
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
			blocked_home_response = client.get("/home")
			agree_page = client.get("/agree")
			agree_csrf_token = _extract_csrf_token(agree_page.data)
			bad_agree_response = client.post(
				"/agree",
				json={"agree": False},
				headers={"X-CSRF-Token": agree_csrf_token},
			)
			agree_response = client.post(
				"/agree",
				json={"agree": True},
				headers={"X-CSRF-Token": agree_csrf_token},
			)
			gated_home_response = client.get("/home")
			gated_index_response = client.get("/")
			gated_chat_response = client.get("/simple_chat/" + "a" * 64)
			gated_json_response = client.get(
				"/home", headers={"Accept": "application/json"}, json={}
			)
			onboarding_page = client.get("/onboarding")
			onboarding_csrf_token = _extract_csrf_token(onboarding_page.data)
			# The survey is submitted with nothing filled in, which is the whole
			# point of the gate: it requires the form to be seen, not answered.
			onboarding_response = client.post(
				"/onboarding",
				data={"csrf_token": onboarding_csrf_token},
			)
			index_response = client.get("/")
			home_response = client.get("/home")

		user = authenticate_user(
			"new_patient",
			"correct horse battery staple",
			TEST_OBSERVABILITY_TABLES,
		)
		assert signup_response.status_code == 303
		assert signup_response.headers["Location"].startswith("/agree?next=")
		assert user is not None
		assert user.role == "user"
		assert blocked_home_response.status_code == 303
		assert blocked_home_response.headers["Location"].startswith("/agree?next=")
		assert bad_agree_response.status_code == 400
		assert agree_response.status_code == 200
		# Consent alone does not open the product: every patient-facing surface
		# routes to the survey, not just /home.
		assert gated_home_response.status_code == 303
		assert gated_home_response.headers["Location"] == "/onboarding"
		assert gated_index_response.status_code == 303
		assert gated_index_response.headers["Location"] == "/onboarding"
		assert gated_chat_response.status_code == 303
		assert gated_chat_response.headers["Location"] == "/onboarding"
		assert gated_json_response.status_code == 403
		assert gated_json_response.get_json()["onboarding_required"] is True
		assert gated_json_response.get_json()["onboarding_url"] == "/onboarding"
		assert onboarding_page.status_code == 200
		# While the gate holds, the page offers no way past it except Save.
		assert b"Skip for now" not in onboarding_page.data
		assert b"/account" not in onboarding_page.data
		# A first pass has no earlier answers, so the re-save note is held back.
		assert b"onboarding-note" not in onboarding_page.data
		assert onboarding_response.status_code == 303
		assert onboarding_response.headers["Location"] == "/home?onboarding_saved=1"
		assert index_response.status_code == 303
		assert index_response.headers["Location"] == "/home"
		assert home_response.status_code == 200
		assert b"New chat" in home_response.data
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)
