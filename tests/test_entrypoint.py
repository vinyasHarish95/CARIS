import logging
import re
import secrets
import string
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest
from werkzeug.middleware.dispatcher import DispatcherMiddleware
from werkzeug.test import Client

import backend.entrypoint as entrypoint
from backend.auth import create_user
from config import (
	MAX_REQUEST_BODY_BYTES,
	MAX_REQUEST_HEADER_BYTES,
	SESSION_COOKIE_SECURE_ENV,
	SESSION_REFRESH_DAYS,
	WAITRESS_THREADS_DEFAULT,
	WAITRESS_THREADS_ENV,
)
from backend.entrypoint import (
	EntrypointConfigError,
	RagIngestionResult,
	ServerSettings,
	assertions_enabled,
	configure_logging,
	create_app,
	ensure_assertions_enabled,
	load_or_create_secret_key,
	load_server_settings,
	main,
)
from backend.rag import (
	ObservabilityTableNames,
	RagTableNames,
	drop_observability_schema,
	drop_rag_schema,
	initialize_observability_schema,
	run_rag_transaction,
)
from backend.simple_chat import SimpleChatService
from redteam import db as redteam_db
from redteam.config import (
	ENABLED_ENV as REDTEAM_ENABLED_ENV,
	MOUNT_PREFIX as REDTEAM_MOUNT_PREFIX,
)


TEST_TABLES = RagTableNames(
	documents="test_entrypoint_rag_documents",
	document_chunks="test_entrypoint_rag_document_chunks",
	document_chunk_embeddings="test_entrypoint_rag_document_chunk_embeddings",
	pdf_visual_assets="test_entrypoint_pdf_visual_assets",
	rag_logs="test_entrypoint_rag_logs",
)
TEST_OBSERVABILITY_TABLES = ObservabilityTableNames(
	users="test_entrypoint_users",
	user_profiles="test_entrypoint_user_profiles",
	user_emails="test_entrypoint_user_emails",
	user_onboarding="test_entrypoint_user_onboarding",
	fast_track_users="test_entrypoint_fast_track_users",
	user_data_consents="test_entrypoint_user_data_consents",
	user_phone_numbers="test_entrypoint_user_phone_numbers",
	phone_number_link_attempts="test_entrypoint_phone_number_link_attempts",
	user_global_memories="test_entrypoint_user_global_memories",
	user_personal_memories="test_entrypoint_user_personal_memories",
	simple_chats="test_entrypoint_simple_chats",
	simple_chat_titles="test_entrypoint_simple_chat_titles",
	simple_chat_summaries="test_entrypoint_simple_chat_summaries",
	simple_chat_visible_messages="test_entrypoint_simple_chat_visible_messages",
	chat_turn_observations="test_entrypoint_chat_turn_observations",
	chat_tool_call_observations="test_entrypoint_chat_tool_call_observations",
	chat_rag_retrieval_observations="test_entrypoint_chat_rag_retrieval_observations",
	chat_rag_retrieval_chunks="test_entrypoint_chat_rag_retrieval_chunks",
	chat_turn_citations="test_entrypoint_chat_turn_citations",
	chat_response_claims="test_entrypoint_chat_response_claims",
	chat_response_claim_citations="test_entrypoint_chat_response_claim_citations",
	chat_turn_notes="test_entrypoint_chat_turn_notes",
	chat_turn_evaluations="test_entrypoint_chat_turn_evaluations",
	chat_turn_themes="test_entrypoint_chat_turn_themes",
	chat_turn_escalations="test_entrypoint_chat_turn_escalations",
	voice_call_sessions="test_entrypoint_voice_call_sessions",
	voice_call_turns="test_entrypoint_voice_call_turns",
	admin_dashboard_preferences="test_entrypoint_admin_dashboard_preferences",
)


def test_create_app_exposes_health_and_rag_status() -> None:
	ingestion_result = RagIngestionResult(
		configured_count=2,
		reused_count=1,
		prepared_count=1,
		reused_filenames=("existing.pdf",),
		prepared_filenames=("changed.pdf",),
	)
	# /rag/status is admin-gated; auth_enabled=False exercises the admin bypass so
	# the JSON payload shape can be asserted without a full admin login flow.
	app = create_app(ingestion_result, auth_enabled=False)

	with app.test_client() as client:
		health_response = client.get("/healthz")
		rag_response = client.get("/rag/status")

	assert health_response.status_code == 200
	assert health_response.get_json() == {"status": "ok"}
	assert rag_response.status_code == 200
	assert rag_response.get_json() == {
		"status": "ok",
		"ingestion": {
			"configured_count": 2,
			"reused_count": 1,
			"prepared_count": 1,
			"reused_filenames": ["existing.pdf"],
			"prepared_filenames": ["changed.pdf"],
		},
	}


def test_terms_and_privacy_pages_render_and_substitute_contact_email() -> None:
	from config import CONTACT_EMAIL, CONTACT_EMAIL_TOKEN

	# Legal pages read terms/*.md and render client-side; they touch no database,
	# so auth_enabled=False keeps the test focused on the routes themselves.
	app = create_app(auth_enabled=False)

	with app.test_client() as client:
		terms_response = client.get("/terms")
		privacy_response = client.get("/privacy")

	assert terms_response.status_code == 200
	assert privacy_response.status_code == 200
	terms_body = terms_response.get_data(as_text=True)
	privacy_body = privacy_response.get_data(as_text=True)
	# The Markdown is embedded for client-side rendering, so its headings appear
	# verbatim in the response body.
	assert "CARIS Terms of Service" in terms_body
	assert "CARIS Privacy Policy" in privacy_body
	assert "We last updated this Policy on June 29, 2026." in privacy_body
	# The {{CONTACT_EMAIL}} token is substituted with the configured address.
	assert CONTACT_EMAIL in terms_body
	assert CONTACT_EMAIL in privacy_body
	assert CONTACT_EMAIL_TOKEN not in terms_body
	assert CONTACT_EMAIL_TOKEN not in privacy_body


def test_onboarding_page_renders_without_database() -> None:
	# The onboarding GET renders a clean-state form and touches no database, so it
	# exercises the route/template wiring in isolation.
	app = create_app(auth_enabled=False)

	with app.test_client() as client:
		response = client.get("/onboarding")

	assert response.status_code == 200
	body = response.get_data(as_text=True)
	assert 'name="role"' in body
	assert 'name="patient_name"' in body
	assert 'name="surgery_side"' in body
	assert 'name="surgery_count"' not in body
	assert 'name="education_level"' in body
	assert 'name="housing_situation"' in body
	assert 'name="living_with"' in body
	assert 'name="confide_support"' in body
	assert 'name="help_support"' in body
	assert '<input id="surgery-date" class="onboarding-native-field" name="surgery_date" type="date"' in body
	assert '<md-outlined-select label="Hospital" value="womens_college_hospital">' in body
	assert body.count("<md-select-option") == 1
	# The server always seeds the fixed hospital, so the control submits nothing.
	assert 'name="hospital"' not in body
	assert '<md-select-option value="womens_college_hospital" selected>' in body
	assert "Women's College Hospital" in body
	assert 'id="language-add"' not in body
	assert 'languageSearch.addEventListener("change"' in body
	assert "Skip for now" in body
	# Without the gate the page is an ordinary edit surface, so the note about
	# blank fields preserving earlier answers applies and is shown.
	assert "onboarding-note" in body
	assert 'role="radiogroup" aria-labelledby="role-question"' in body
	assert '<md-radio id="role-patient" name="role" value="patient" aria-label="Patient"></md-radio>' in body
	assert '<label for="role-patient">Patient</label>' in body
	assert '<md-radio id="role-caregiver" name="role" value="caregiver" aria-label="Caregiver"></md-radio>' in body
	assert '<md-radio id="role-prefer-not" name="role" value="prefer_not" aria-label="Prefer not to answer"></md-radio>' in body
	assert '<md-checkbox name="living_with" value="parents_guardians" aria-label="Parent(s) or guardian(s)"></md-checkbox>' in body


def test_healthz_is_public_when_auth_enabled() -> None:
	app = create_app(auth_enabled=True)

	with app.test_client() as client:
		response = client.get("/healthz")

	assert response.status_code == 200
	assert response.get_json() == {"status": "ok"}


def test_rag_status_requires_authentication() -> None:
	app = create_app(auth_enabled=True)

	with app.test_client() as client:
		response = client.get("/rag/status")

	# Anonymous callers must not see RAG inventory metadata; the admin gate
	# redirects browser requests to login rather than serving the page.
	assert response.status_code == 303
	assert response.headers["Location"].startswith("/login?next=")


def test_create_app_sets_no_cache_headers() -> None:
	app = create_app()

	with app.test_client() as client:
		response = client.get("/healthz")

	assert response.headers["Cache-Control"] == "no-store, no-cache, must-revalidate"
	assert response.headers["Pragma"] == "no-cache"
	assert response.headers["Expires"] == "0"
	assert response.headers["X-Frame-Options"] == "DENY"
	assert response.headers["Content-Security-Policy"] == "frame-ancestors 'none'"
	assert response.headers["X-Content-Type-Options"] == "nosniff"
	assert response.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
	assert response.headers["Permissions-Policy"] == (
		"camera=(), microphone=(), geolocation=()"
	)
	assert app.config["MAX_CONTENT_LENGTH"] == MAX_REQUEST_BODY_BYTES
	assert app.config["PERMANENT_SESSION_LIFETIME"] == timedelta(
		days=SESSION_REFRESH_DAYS
	)
	assert app.config["SESSION_COOKIE_HTTPONLY"] is True
	assert app.config["SESSION_COOKIE_SAMESITE"] == "Lax"


def test_simple_chat_page_allows_microphone_for_voice_input() -> None:
	# The SimpleChat document needs same-origin microphone access so speech-to-text
	# getUserMedia is not blocked by Permissions-Policy; other pages stay locked.
	app = create_app(simple_chat_service=SimpleChatService(), auth_enabled=False)

	with app.test_client() as client:
		chat_response = client.get("/simple_chat/voice-headers-chat")
		other_response = client.get("/healthz")

	assert chat_response.status_code == 200
	assert chat_response.headers["Permissions-Policy"] == (
		"camera=(), microphone=(self), geolocation=()"
	)
	assert other_response.headers["Permissions-Policy"] == (
		"camera=(), microphone=(), geolocation=()"
	)


def test_create_app_reports_uninitialized_rag_status() -> None:
	app = create_app(auth_enabled=False)

	with app.test_client() as client:
		response = client.get("/rag/status")

	assert response.status_code == 200
	assert response.get_json() == {"status": "not_initialized", "ingestion": None}


def test_create_app_renders_browser_home_when_auth_disabled() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		app = create_app(
			auth_enabled=False,
			observability_tables=TEST_OBSERVABILITY_TABLES,
			rag_tables=TEST_TABLES,
		)

		with app.test_client() as client:
			response = client.get("/")
			home_response = client.get("/home")
			admin_preferences_response = client.post(
				"/admin/preferences",
				data={
					"dashboard_view": "medical",
					"time_window_key": "all",
					"escalation_priority_threshold": "40",
				},
			)
			dismiss_response = client.post("/home/intro-dismiss")
			dismissed_home_response = client.get("/home")

		assert response.status_code == 303
		assert response.headers["Location"] == "/home"
		assert home_response.status_code == 200
		assert b"New chat" in home_response.data
		assert b"Hello!" in home_response.data
		assert b"&#x1F44B;" in home_response.data
		assert b"I'm CARIS" in home_response.data
		assert b"Women's College Hospital" in home_response.data
		assert b"Don't show again" in home_response.data
		assert b"home-intro-mark" in home_response.data
		assert b"home-intro-start" in home_response.data
		assert b"add_comment" in home_response.data
		assert dismiss_response.status_code == 303
		assert dismiss_response.headers["Location"] == "/home"
		assert dismissed_home_response.status_code == 200
		assert b"I'm CARIS" not in dismissed_home_response.data
		assert b"Don't show again" not in dismissed_home_response.data
		assert b"RAG Status" not in home_response.data
		assert b"caris-logout-confirm-dialog" in home_response.data
		assert b"Log out of CARIS?" in home_response.data
		assert b"data-caris-logout-confirm" in home_response.data
		assert b"sweetalert" not in home_response.data.lower()
		assert admin_preferences_response.status_code == 400
		assert b"Authenticated admin required" in admin_preferences_response.data
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_rag_status_renders_html_for_browser_accept_header() -> None:
	app = create_app(auth_enabled=False)

	with app.test_client() as client:
		response = client.get("/rag/status", headers={"Accept": "text/html"})

	assert response.status_code == 200
	assert b"RAG Status" in response.data
	assert b"not_initialized" in response.data
	assert b"caris-logout-confirm-dialog" in response.data


def test_create_app_reuses_secret_key_file() -> None:
	secret_key_path = _secret_key_test_path("reuse")
	first_app = create_app(secret_key_path=secret_key_path)
	second_app = create_app(secret_key_path=secret_key_path)

	assert isinstance(first_app.secret_key, str)
	assert len(first_app.secret_key) == 64
	assert set(first_app.secret_key) <= set(string.hexdigits)
	assert first_app.secret_key == second_app.secret_key
	assert secret_key_path.read_text(encoding="utf-8").strip() == first_app.secret_key


def test_load_or_create_secret_key_uses_existing_value() -> None:
	secret_key_path = _secret_key_test_path("existing")
	secret_key_path.write_text("existing-secret\n", encoding="utf-8")

	assert load_or_create_secret_key(secret_key_path) == "existing-secret"


def test_load_or_create_secret_key_first_boot_race_returns_single_winner(
	monkeypatch,
) -> None:
	secret_key_path = _secret_key_test_path("race_winner")

	def racing_token_hex(nbytes):
		# Model the sibling supervised process winning creation between this
		# process's initial missing-file read and its exclusive create.
		secret_key_path.write_text("f" * 64 + "\n", encoding="utf-8")
		return "0" * 64

	monkeypatch.setattr(entrypoint.secrets, "token_hex", racing_token_hex)

	assert load_or_create_secret_key(secret_key_path) == "f" * 64
	assert secret_key_path.read_text(encoding="utf-8").strip() == "f" * 64


def test_load_or_create_secret_key_rejects_existing_empty_file() -> None:
	secret_key_path = _secret_key_test_path("empty_existing")
	secret_key_path.write_text("", encoding="utf-8")

	with pytest.raises(EntrypointConfigError, match="delete it to regenerate"):
		load_or_create_secret_key(secret_key_path)


def test_create_app_reads_fast_track_enabled_env(monkeypatch) -> None:
	monkeypatch.setenv("CARIS_FAST_TRACK_ENABLED", "false")

	app = create_app(secret_key_path=_secret_key_test_path("fast_track_env"))

	assert app.config["CARIS_FAST_TRACK_ENABLED"] is False


def test_create_app_reads_secure_cookie_env(monkeypatch) -> None:
	monkeypatch.setenv(SESSION_COOKIE_SECURE_ENV, "true")

	app = create_app(secret_key_path=_secret_key_test_path("secure_cookie_env"))

	assert app.config["SESSION_COOKIE_SECURE"] is True


def test_create_app_defaults_secure_cookies_when_env_unset(monkeypatch) -> None:
	# Fail closed: with the env var unset, secure cookies must default to enabled.
	monkeypatch.delenv(SESSION_COOKIE_SECURE_ENV, raising=False)

	app = create_app(secret_key_path=_secret_key_test_path("secure_cookie_default"))

	assert app.config["SESSION_COOKIE_SECURE"] is True


def test_create_app_reads_insecure_cookie_env(monkeypatch) -> None:
	monkeypatch.setenv(SESSION_COOKIE_SECURE_ENV, "false")

	app = create_app(secret_key_path=_secret_key_test_path("insecure_cookie_env"))

	assert app.config["SESSION_COOKIE_SECURE"] is False


def test_load_server_settings_reads_host_port_and_threads_env(monkeypatch) -> None:
	monkeypatch.setenv("CARIS_HOST", "0.0.0.0")
	monkeypatch.setenv("CARIS_PORT", "8080")
	monkeypatch.setenv(WAITRESS_THREADS_ENV, "96")

	settings = load_server_settings()

	assert settings.host == "0.0.0.0"
	assert settings.port == 8080
	assert settings.threads == 96


def test_load_server_settings_defaults_to_configured_waitress_threads(monkeypatch) -> None:
	monkeypatch.delenv("CARIS_HOST", raising=False)
	monkeypatch.delenv("CARIS_PORT", raising=False)
	monkeypatch.delenv(WAITRESS_THREADS_ENV, raising=False)

	settings = load_server_settings()

	assert settings.threads == WAITRESS_THREADS_DEFAULT


def test_load_server_settings_rejects_invalid_port(monkeypatch) -> None:
	monkeypatch.setenv("CARIS_PORT", "not-a-port")

	with pytest.raises(EntrypointConfigError):
		load_server_settings()


@pytest.mark.parametrize(
	"env_var",
	["CARIS_PORT", WAITRESS_THREADS_ENV],
)
def test_load_server_settings_rejects_nonpositive_integer_env(
	monkeypatch,
	env_var: str,
) -> None:
	monkeypatch.setenv(env_var, "0")

	with pytest.raises(EntrypointConfigError, match="at least 1"):
		load_server_settings()


def test_create_app_rejects_invalid_bool_env(monkeypatch) -> None:
	monkeypatch.setenv("CARIS_FAST_TRACK_ENABLED", "sometimes")

	with pytest.raises(EntrypointConfigError, match="true or false"):
		create_app(secret_key_path=_secret_key_test_path("invalid_bool_env"))


def test_configure_logging_accepts_warn_alias() -> None:
	configure_logging("WARN")

	assert logging.getLogger().level == logging.WARNING


def test_configure_logging_rejects_unknown_level() -> None:
	with pytest.raises(EntrypointConfigError, match="CARIS_LOG_LEVEL"):
		configure_logging("VERBOSE")


def test_color_formatter_preserves_long_console_lines() -> None:
	formatter = entrypoint._ColorFormatter("%(message)s")
	record = logging.LogRecord(
		name="test",
		level=logging.INFO,
		pathname=__file__,
		lineno=1,
		msg="abcdefghijklmnopqrstuvwxyz",
		args=(),
		exc_info=None,
	)

	assert formatter.format(record) == "abcdefghijklmnopqrstuvwxyz"


class _CapturingLogHandler(logging.Handler):
	def __init__(self) -> None:
		super().__init__()
		self.records: list[logging.LogRecord] = []

	def emit(self, record: logging.LogRecord) -> None:
		self.records.append(record)


def test_configure_logging_suppresses_only_low_waitress_queue_depth_warnings() -> None:
	configure_logging("INFO")
	root_logger = logging.getLogger()
	capture_handler = _CapturingLogHandler()
	original_handlers = root_logger.handlers[:]
	root_logger.handlers = [capture_handler]

	try:
		queue_logger = logging.getLogger("waitress.queue")
		queue_logger.warning("Task queue depth is %d", 1)
		queue_logger.warning("Task queue depth is %d", 10)
		queue_logger.warning("Task queue depth is %d", 11)
		queue_logger.warning("Different warning %d", 1)
	finally:
		root_logger.handlers = original_handlers

	assert [record.getMessage() for record in capture_handler.records] == [
		"Task queue depth is 11",
		"Different warning 1",
	]


def test_run_rag_setup_backfills_onboarding_after_schema(monkeypatch) -> None:
	events = []
	ingestion_result = RagIngestionResult(
		configured_count=1,
		reused_count=1,
		prepared_count=0,
		reused_filenames=("existing.pdf",),
		prepared_filenames=(),
	)

	monkeypatch.setattr(
		entrypoint,
		"ingest_rag_documents",
		lambda: events.append("ingest") or ingestion_result,
	)
	monkeypatch.setattr(
		entrypoint,
		"initialize_observability_schema",
		lambda: events.append("schema"),
	)
	monkeypatch.setattr(
		entrypoint,
		"backfill_fixed_hospital_onboarding_memory",
		lambda: events.append("backfill") or 2,
	)

	assert entrypoint.run_rag_setup() is ingestion_result
	assert events == ["ingest", "schema", "backfill"]


def test_main_runs_rag_sanity_check_before_waitress(monkeypatch) -> None:
	events = []
	ingestion_result = RagIngestionResult(
		configured_count=1,
		reused_count=1,
		prepared_count=0,
		reused_filenames=("existing.pdf",),
		prepared_filenames=(),
	)

	monkeypatch.setattr(entrypoint, "configure_logging", lambda: events.append("logging"))
	monkeypatch.setattr(
		entrypoint,
		"run_rag_setup",
		lambda: events.append("rag_setup") or ingestion_result,
	)
	monkeypatch.setattr(
		entrypoint,
		"sanity_check_rag_database",
		lambda: events.append("sanity_check"),
	)
	monkeypatch.setattr(
		entrypoint,
		"load_server_settings",
		lambda: events.append("settings") or ServerSettings("127.0.0.1", 5000, 8),
	)
	monkeypatch.setattr(
		entrypoint,
		"create_app",
		lambda result: events.append(("create_app", result)) or object(),
	)
	monkeypatch.setattr(
		entrypoint,
		"serve",
		lambda app, host, port, threads, **kwargs: events.append(
			("serve", host, port, threads, kwargs)
		),
	)

	assert main() == 0
	assert events == [
		"logging",
		"rag_setup",
		"sanity_check",
		"settings",
		("create_app", ingestion_result),
		(
			"serve",
			"127.0.0.1",
			5000,
			8,
			{
				"max_request_body_size": MAX_REQUEST_BODY_BYTES,
				"max_request_header_size": MAX_REQUEST_HEADER_BYTES,
			},
		),
	]


def test_assertions_enabled_true_under_normal_interpreter() -> None:
	assert assertions_enabled() is True


def test_ensure_assertions_enabled_is_noop_under_normal_interpreter() -> None:
	# Normal pytest runs with assertions enabled, so the guard must not raise.
	ensure_assertions_enabled()


def test_main_fails_fast_when_assertions_disabled(monkeypatch) -> None:
	events: list[str] = []
	monkeypatch.setattr(entrypoint, "assertions_enabled", lambda: False)
	monkeypatch.setattr(entrypoint, "configure_logging", lambda: events.append("logging"))
	monkeypatch.setattr(entrypoint, "run_rag_setup", lambda: events.append("rag_setup"))

	with pytest.raises(EntrypointConfigError):
		main()

	# The guard must fire before any startup work runs.
	assert events == []


def test_optimized_interpreter_strips_asserts_and_guard_rejects() -> None:
	# Under `python -O`, `assert` statements are stripped from the bytecode, so
	# the empirical probe must report disabled assertions and the guard must
	# refuse to start. pytest itself always runs with assertions enabled, so the
	# only way to exercise this path is a separate optimized subprocess.
	script = (
		"import backend.entrypoint as e\n"
		"enabled = e.assertions_enabled()\n"
		"try:\n"
		"    e.ensure_assertions_enabled()\n"
		"    rejected = False\n"
		"except e.EntrypointConfigError:\n"
		"    rejected = True\n"
		"print(f'enabled={enabled} rejected={rejected}')\n"
	)
	result = subprocess.run(
		[sys.executable, "-O", "-c", script],
		capture_output=True,
		text=True,
		cwd=Path(__file__).resolve().parents[1],
	)
	assert result.returncode == 0, result.stderr
	assert "enabled=False rejected=True" in result.stdout


def test_mount_redteam_serves_the_component_on_the_product_port(monkeypatch) -> None:
	monkeypatch.delenv(REDTEAM_ENABLED_ENV, raising=False)
	app = create_app(secret_key_path=_secret_key_test_path("redteam_mount"))

	mounted = entrypoint._mount_redteam(app)

	# Default-on: no .env edit is needed to enable the component in production.
	assert isinstance(mounted, DispatcherMiddleware)
	client = Client(mounted)
	assert client.get(f"{REDTEAM_MOUNT_PREFIX}/login").status_code == 200
	assert client.get("/healthz").status_code == 200


def test_mount_redteam_respects_the_disable_flag(monkeypatch) -> None:
	monkeypatch.setenv(REDTEAM_ENABLED_ENV, "false")
	app = create_app(secret_key_path=_secret_key_test_path("redteam_disabled"))

	assert entrypoint._mount_redteam(app) is app


def test_mount_redteam_failure_still_serves_the_product(monkeypatch) -> None:
	monkeypatch.delenv(REDTEAM_ENABLED_ENV, raising=False)
	app = create_app(secret_key_path=_secret_key_test_path("redteam_broken"))

	def _explode(**kwargs):
		raise RuntimeError("study file is corrupt")

	monkeypatch.setattr("redteam.app.create_redteam_app", _explode)

	# The component is optional; a failure there must never take down CARIS.
	assert entrypoint._mount_redteam(app) is app


def test_mount_redteam_recognises_a_logged_in_product_admin(monkeypatch) -> None:
	monkeypatch.delenv(REDTEAM_ENABLED_ENV, raising=False)
	schema = f"redteam_pytest_{secrets.token_hex(4)}"
	monkeypatch.setattr(redteam_db, "SCHEMA", schema)
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		redteam_db.initialize_redteam_schema()
		create_user(
			"redteam_admin_probe",
			"correct horse battery staple",
			"admin",
			tables=TEST_OBSERVABILITY_TABLES,
		)
		app = create_app(
			secret_key_path=_secret_key_test_path("redteam_admin_recognition"),
			observability_tables=TEST_OBSERVABILITY_TABLES,
			rag_tables=TEST_TABLES,
		)
		mounted = entrypoint._mount_redteam(app)
		client = Client(mounted)

		login_page = client.get("/login")
		token = _extract_csrf_token(login_page.data)
		login_response = client.post(
			"/login",
			data={
				"username": "redteam_admin_probe",
				"password": "correct horse battery staple",
				"csrf_token": token,
			},
		)
		assert login_response.status_code == 303  # the product recognised the login

		# No second login: the same session cookie must be enough for the
		# separately mounted redteam app to recognise the same admin.
		response = client.get(f"{REDTEAM_MOUNT_PREFIX}/admin")
		assert response.status_code == 200
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)
		run_rag_transaction(
			lambda conn: conn.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
		)


def _extract_csrf_token(html: bytes) -> str:
	match = re.search(rb'name="csrf_token" value="([^"]+)"', html)
	assert match is not None
	return match.group(1).decode("utf-8")


def _secret_key_test_path(name: str) -> Path:
	base = Path(".test_tmp") / "entrypoint" / name
	base.mkdir(parents=True, exist_ok=True)
	path = base / ".secret_key"
	if path.exists():
		path.unlink()
	return path
