"""Flask app tests that do not require Postgres (unauthenticated paths only)."""

from __future__ import annotations

from redteam.app import create_redteam_app


def _client():
	# A fixed key and no study file keep this offline and deterministic.
	return create_redteam_app(study_path=None, secret_key="x" * 64).test_client()


def test_login_page_renders_with_security_headers() -> None:
	response = _client().get("/login")
	assert response.status_code == 200
	assert b"Access code" in response.data
	assert "no-store" in response.headers.get("Cache-Control", "")
	assert response.headers.get("X-Frame-Options") == "DENY"


def test_dashboard_redirects_to_login_without_a_grader() -> None:
	response = _client().get("/")
	assert response.status_code == 302
	assert "/login" in response.headers["Location"]


def test_admin_is_denied_without_a_product_admin_session() -> None:
	assert _client().get("/admin").status_code == 403
	assert _client().get("/admin/export.json").status_code == 403


def test_post_without_csrf_token_is_rejected() -> None:
	# No prior GET means no session CSRF token; the POST must be refused.
	assert _client().post("/login", data={"code": "whatever"}).status_code == 400
