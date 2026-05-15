import logging
import string

import pytest

import backend.entrypoint as entrypoint
from backend.entrypoint import (
	EntrypointConfigError,
	RagIngestionResult,
	ServerSettings,
	configure_logging,
	create_app,
	load_server_settings,
	main,
)


def test_create_app_exposes_health_and_rag_status() -> None:
	ingestion_result = RagIngestionResult(
		configured_count=2,
		reused_count=1,
		prepared_count=1,
		reused_filenames=("existing.pdf",),
		prepared_filenames=("changed.pdf",),
	)
	app = create_app(ingestion_result)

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


def test_create_app_sets_no_cache_headers() -> None:
	app = create_app()

	with app.test_client() as client:
		response = client.get("/healthz")

	assert response.headers["Cache-Control"] == "no-store, no-cache, must-revalidate"
	assert response.headers["Pragma"] == "no-cache"
	assert response.headers["Expires"] == "0"


def test_create_app_reports_uninitialized_rag_status() -> None:
	app = create_app()

	with app.test_client() as client:
		response = client.get("/rag/status")

	assert response.status_code == 200
	assert response.get_json() == {"status": "not_initialized", "ingestion": None}


def test_create_app_renders_browser_home_when_auth_disabled() -> None:
	app = create_app(auth_enabled=False)

	with app.test_client() as client:
		response = client.get("/")

	assert response.status_code == 200
	assert b"CARIS Simple" in response.data
	assert b"New SimpleChat" in response.data
	assert b"RAG Status" in response.data


def test_rag_status_renders_html_for_browser_accept_header() -> None:
	app = create_app(auth_enabled=False)

	with app.test_client() as client:
		response = client.get("/rag/status", headers={"Accept": "text/html"})

	assert response.status_code == 200
	assert b"RAG Status" in response.data
	assert b"not_initialized" in response.data


def test_create_app_sets_random_hex_secret_key() -> None:
	first_app = create_app()
	second_app = create_app()

	assert isinstance(first_app.secret_key, str)
	assert len(first_app.secret_key) == 64
	assert set(first_app.secret_key) <= set(string.hexdigits)
	assert first_app.secret_key != second_app.secret_key


def test_load_server_settings_reads_optional_env(monkeypatch) -> None:
	monkeypatch.setenv("CARIS_HOST", "0.0.0.0")
	monkeypatch.setenv("CARIS_PORT", "8080")
	monkeypatch.setenv("CARIS_WAITRESS_THREADS", "12")

	settings = load_server_settings()

	assert settings.host == "0.0.0.0"
	assert settings.port == 8080
	assert settings.threads == 12


def test_load_server_settings_rejects_invalid_port(monkeypatch) -> None:
	monkeypatch.setenv("CARIS_PORT", "not-a-port")

	with pytest.raises(EntrypointConfigError):
		load_server_settings()


def test_configure_logging_accepts_warn_alias() -> None:
	configure_logging("WARN")

	assert logging.getLogger().level == logging.WARNING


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
		lambda app, host, port, threads: events.append(("serve", host, port, threads)),
	)

	assert main() == 0
	assert events == [
		"logging",
		"rag_setup",
		"sanity_check",
		"settings",
		("create_app", ingestion_result),
		("serve", "127.0.0.1", 5000, 8),
	]
