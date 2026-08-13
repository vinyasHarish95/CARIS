"""Authentication helpers and routes for CARIS."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
import re
import secrets
import string
import threading
from typing import Any, Literal, TypeVar, cast

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError, VerificationError
from flask import (
	Flask,
	abort,
	current_app,
	g,
	jsonify,
	redirect,
	render_template,
	request,
	session,
	url_for,
)
from psycopg import sql
from psycopg.errors import UniqueViolation
from werkzeug.exceptions import BadRequest

from backend.admin_dashboard import (
	admin_time_window_options,
	compute_effective_filters,
	dashboard_view_options,
	escalation_type_filter_options,
	load_admin_dashboard,
	load_admin_preferences,
	load_admin_turn_detail,
	load_escalation_queue,
	resolve_dashboard_persona,
	save_admin_preferences,
	update_escalation_group_review,
	update_escalation_review,
)
from backend.calibration import PRIORITY_LADDER
from backend.onboarding import onboarding_survey_submitted
from backend.rag import (
	DEFAULT_OBSERVABILITY_TABLES,
	ObservabilityTableNames,
	initialize_observability_schema,
	new_rag_id,
	run_rag_transaction,
)
from config import (
	ADMIN_LOW_AGREEMENT_THRESHOLD,
	ADMIN_LOW_CONFIDENCE_THRESHOLD,
	ADMIN_LOW_RETRIEVAL_SCORE_THRESHOLD,
	USER_DATA_CONSENT_TEXT,
	USER_DATA_CONSENT_VERSION,
)
from version import CARIS_VERSION


UserRole = Literal["user", "admin"]
F = TypeVar("F", bound=Callable[..., Any])

_PASSWORD_HASHER = PasswordHasher()
# Argon2 hashing and verification are deliberately memory- and CPU-intensive.
# Serialize them behind a process-wide lock so a burst of concurrent
# authentication attempts cannot run many Argon2 operations at once and exhaust
# memory/CPU across the bounded request-thread pool (a resource-exhaustion / DoS
# vector); attempts queue instead.
_PASSWORD_HASHER_LOCK = threading.Lock()
# A throwaway valid Argon2 hash, used only to spend comparable verification time
# when authentication is attempted against a username that does not exist. This
# keeps "no such account" indistinguishable, by response timing, from "account
# exists but wrong password", closing a username-enumeration side channel. The
# plaintext is random and never used for real authentication.
_DUMMY_PASSWORD_HASH = _PASSWORD_HASHER.hash(secrets.token_hex(32))
_VALID_ROLES: set[str] = {"user", "admin"}
_USERNAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9]|_(?!_)){1,62}[a-z0-9]$")
# Deliberately permissive email shape check (single '@', a dotted domain, no
# whitespace). It is a sanity filter for an optional contact field, not an
# attempt at full RFC 5322 validation. 320 = 64-char local part + '@' + 255-char
# domain. Mirrored by the CHECK constraint on the user_emails table.
_EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
_MAX_EMAIL_LENGTH = 320
_CSRF_SESSION_KEY = "csrf_token"
_SESSION_GENERATION_SESSION_KEY = "session_generation"
_CSRF_FIELD_NAME = "csrf_token"
_AGREE_FIELD_NAME = "agree"
_UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
# The Terms of Service and Privacy Policy must be readable before consent,
# because the /agree gate links to them; otherwise a not-yet-consented user
# clicking those links would be bounced back to /agree.
_CSRF_EXEMPT_ENDPOINTS = {"acs_events", "acs_callback"}
_CONSENT_EXEMPT_ENDPOINTS = {
	"agree",
	"logout",
	"healthz",
	"static",
	"terms",
	"privacy",
	"acs_events",
	"acs_callback",
}
# The onboarding gate is strictly softer than the consent gate, so anything that
# must stay reachable before a user has agreed must also stay reachable before
# they have submitted the survey. The survey itself is the only addition; it is
# what the gate redirects to, so gating it would loop.
_ONBOARDING_EXEMPT_ENDPOINTS = _CONSENT_EXEMPT_ENDPOINTS | {"onboarding"}
_AGREEMENT_TRUE_VALUES = {"1", "true", "yes", "on", "agree"}
_FAST_TRACK_USERNAME_LENGTH = 12
_FAST_TRACK_USERNAME_ALPHABET = string.ascii_lowercase + string.digits
_FAST_TRACK_USERNAME_ATTEMPTS = 20


class AuthError(Exception):
	"""Base exception for authentication/user failures."""


class AuthInputError(AuthError):
	"""Raised when user/auth inputs are invalid."""


class CSRFError(BadRequest):
	"""Raised when an unsafe request lacks a valid CSRF token.

	A dedicated `BadRequest` subclass so the app-level error handler can give
	CSRF failures a recoverable response (fresh page, fresh token) instead of a
	dead-end 400, without matching on description strings. The mismatch is a
	normal patient-side event, not an attack signal: the session cookie can be
	lost to a browser restart, a cookie-blocking webview, or a logout in
	another tab while a stale form stays open.
	"""

	description = (
		"Your session was refreshed for security, so that action could not be "
		"completed. Please try again."
	)


@dataclass(frozen=True)
class User:
	user_id: str
	username: str
	role: UserRole


@dataclass(frozen=True)
class UserProfile:
	user_id: str
	first_name: str
	last_name: str


@dataclass(frozen=True)
class _StoredUser:
	user_id: str
	username: str
	password_hash: str
	role: UserRole
	session_generation: str

	def public(self) -> User:
		return User(user_id=self.user_id, username=self.username, role=self.role)


def create_user(
	username: str,
	password: str,
	role: UserRole = "user",
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> User:
	tables.validate()
	clean_username = _validate_username(username)
	_validate_password(password, clean_username)
	clean_role = _validate_role(role)
	password_hash = _hash_password(password)
	session_generation = _new_session_generation()
	user_id = new_rag_id()

	def _insert(conn) -> None:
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
			).format(sql.Identifier(tables.users)),
			(
				user_id,
				clean_username,
				password_hash,
				clean_role,
				session_generation,
			),
		)

	run_rag_transaction(_insert)
	return User(user_id=user_id, username=clean_username, role=clean_role)


def create_fast_track_user(
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> User:
	tables.validate()

	for _ in range(_FAST_TRACK_USERNAME_ATTEMPTS):
		username = _generate_fast_track_username()
		password = secrets.token_urlsafe(32)
		try:
			_validate_password(password, username)
		except AuthInputError:
			continue
		password_hash = _hash_password(password)
		session_generation = _new_session_generation()
		user_id = new_rag_id()
		def _insert(conn) -> bool:
			row = conn.execute(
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
					ON CONFLICT DO NOTHING
					RETURNING user_id
					"""
				).format(sql.Identifier(tables.users)),
				(user_id, username, password_hash, "user", session_generation),
			).fetchone()
			if row is None:
				return False
			conn.execute(
				sql.SQL("INSERT INTO {} (user_id) VALUES (%s)").format(
					sql.Identifier(tables.fast_track_users)
				),
				(user_id,),
			)
			return True

		if run_rag_transaction(_insert):
			return User(user_id=user_id, username=username, role="user")

	raise AuthError("Could not create a fast-track account. Please try again.")


def authenticate_user(
	username: str,
	password: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> User | None:
	stored_user = _authenticate_stored_user(username, password, tables)
	return stored_user.public() if stored_user is not None else None


def _authenticate_stored_user(
	username: str,
	password: str,
	tables: ObservabilityTableNames,
) -> _StoredUser | None:
	tables.validate()
	# Login is case-insensitive: stored usernames are canonical lowercase (DB
	# CHECK + signup validation), and the lookup compares lower(username), so
	# fold the typed value before validation. Mobile keyboards autocapitalize
	# the first letter, and the target audience should not be locked out by it.
	if isinstance(username, str):
		username = username.lower()
	try:
		clean_username = _validate_username(username)
	except AuthInputError:
		return None
	if not isinstance(password, str) or not password:
		return None
	stored_user = _load_stored_user_by_username(clean_username, tables)
	if stored_user is None:
		# Spend comparable Argon2 time against a throwaway hash so a missing
		# account is not distinguishable from a wrong password by timing.
		_verify_password(_DUMMY_PASSWORD_HASH, password)
		return None
	valid_password, needs_rehash = _verify_password(stored_user.password_hash, password)
	if not valid_password:
		return None
	if needs_rehash:
		# Rehashing is opportunistic maintenance after successful verification.
		# Compare against the verified hash so this maintenance write cannot
		# overwrite a password change that committed between verification and
		# the rehash update.
		_update_password_hash_if_current(
			stored_user.user_id,
			stored_user.password_hash,
			_hash_password(password),
			tables,
		)
	return stored_user


def load_user(
	user_id: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> User | None:
	tables.validate()
	if not _is_hex_id(user_id):
		return None
	def _load(conn):
		return conn.execute(
			sql.SQL(
				"""
				SELECT user_id, username, role
				FROM {}
				WHERE user_id = %s
				"""
			).format(sql.Identifier(tables.users)),
			(user_id,),
		).fetchone()

	row = run_rag_transaction(_load)
	if row is None:
		return None
	role = _validate_role(row[2])
	return User(user_id=row[0], username=row[1], role=role)


def has_user_data_consent(
	user_id: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> bool:
	tables.validate()
	if not _is_hex_id(user_id):
		return False
	def _load(conn):
		return conn.execute(
			sql.SQL(
				"""
				SELECT 1
				FROM {}
				WHERE user_id = %s
				AND agreement_version = %s
				"""
			).format(sql.Identifier(tables.user_data_consents)),
			(user_id, USER_DATA_CONSENT_VERSION),
		).fetchone()

	row = run_rag_transaction(_load)
	return row is not None


def record_user_data_consent(
	user_id: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> None:
	tables.validate()
	if not _is_hex_id(user_id):
		raise AuthInputError("User not found.")
	def _record(conn) -> None:
		row = conn.execute(
			sql.SQL("SELECT user_id FROM {} WHERE user_id = %s").format(
				sql.Identifier(tables.users)
			),
			(user_id,),
		).fetchone()
		if row is None:
			raise AuthInputError("User not found.")
		conn.execute(
			sql.SQL(
				"""
				INSERT INTO {} (
					user_id,
					agreed_at,
					agreement_version,
					agreement_text,
					caris_version
				)
				VALUES (%s, now(), %s, %s, %s)
				ON CONFLICT (user_id) DO UPDATE
				SET agreed_at = excluded.agreed_at,
					agreement_version = excluded.agreement_version,
					agreement_text = excluded.agreement_text,
					caris_version = excluded.caris_version
				"""
			).format(sql.Identifier(tables.user_data_consents)),
			(
				user_id,
				USER_DATA_CONSENT_VERSION,
				USER_DATA_CONSENT_TEXT,
				CARIS_VERSION,
			),
		)

	run_rag_transaction(_record)


def get_user_profile(
	user_id: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> UserProfile | None:
	tables.validate()
	if not _is_hex_id(user_id):
		return None
	def _load(conn):
		return conn.execute(
			sql.SQL(
				"""
				SELECT user_id, first_name, last_name
				FROM {}
				WHERE user_id = %s
				"""
			).format(sql.Identifier(tables.user_profiles)),
			(user_id,),
		).fetchone()

	row = run_rag_transaction(_load)
	if row is None:
		return None
	return UserProfile(user_id=row[0], first_name=row[1], last_name=row[2])


def get_user_email(
	user_id: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> str | None:
	tables.validate()
	if not _is_hex_id(user_id):
		return None
	def _load(conn):
		return conn.execute(
			sql.SQL(
				"""
				SELECT email
				FROM {}
				WHERE user_id = %s
				"""
			).format(sql.Identifier(tables.user_emails)),
			(user_id,),
		).fetchone()

	row = run_rag_transaction(_load)
	return row[0] if row is not None else None


def set_user_email(
	user_id: str,
	email: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> str:
	tables.validate()
	if not _is_hex_id(user_id):
		raise AuthInputError("User not found.")
	clean_email = _validate_email(email)

	def _set(conn) -> None:
		row = conn.execute(
			sql.SQL("SELECT user_id FROM {} WHERE user_id = %s").format(
				sql.Identifier(tables.users)
			),
			(user_id,),
		).fetchone()
		if row is None:
			raise AuthInputError("User not found.")
		conn.execute(
			sql.SQL(
				"""
				INSERT INTO {} (user_id, email, created_at, updated_at, caris_version)
				VALUES (%s, %s, now(), now(), %s)
				ON CONFLICT (user_id) DO UPDATE
				SET email = excluded.email,
					updated_at = now(),
					caris_version = excluded.caris_version
				"""
			).format(sql.Identifier(tables.user_emails)),
			(user_id, clean_email, CARIS_VERSION),
		)

	run_rag_transaction(_set)
	return clean_email


def delete_user_account(
	user_id: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> None:
	# Deleting the users row cascades to all per-user product tables (profile,
	# email, onboarding, fast-track, consent, memories, chats, admin prefs) via
	# ON DELETE CASCADE, while observability rows keep their history with user_id
	# set to NULL (ON DELETE SET NULL). This is the self-service deletion the
	# Privacy Policy promises.
	tables.validate()
	if not _is_hex_id(user_id):
		raise AuthInputError("User not found.")

	def _delete(conn) -> None:
		result = conn.execute(
			sql.SQL("DELETE FROM {} WHERE user_id = %s").format(
				sql.Identifier(tables.users)
			),
			(user_id,),
		)
		if result.rowcount != 1:
			raise AuthInputError("User not found.")

	run_rag_transaction(_delete)


def fast_track_password_needs_set(
	user_id: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> bool:
	tables.validate()
	if not _is_hex_id(user_id):
		return False
	def _load(conn):
		return conn.execute(
			sql.SQL(
				"""
				SELECT password_set_at IS NULL
				FROM {}
				WHERE user_id = %s
				"""
			).format(sql.Identifier(tables.fast_track_users)),
			(user_id,),
		).fetchone()

	row = run_rag_transaction(_load)
	return bool(row[0]) if row is not None else False


def change_user_password(
	user_id: str,
	current_password: str,
	new_password: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> str:
	tables.validate()
	if not isinstance(current_password, str) or not current_password:
		raise AuthInputError("Current password is required.")
	stored_user = _load_stored_user_by_id(user_id, tables)
	if stored_user is None:
		raise AuthInputError("User not found.")
	valid_password, _ = _verify_password(stored_user.password_hash, current_password)
	if not valid_password:
		raise AuthInputError("Current password is incorrect.")
	_validate_password(new_password, stored_user.username)
	new_session_generation = _new_session_generation()
	_update_password_hash_and_session_generation(
		stored_user.user_id,
		_hash_password(new_password),
		new_session_generation,
		tables,
	)
	return new_session_generation


def set_fast_track_user_password(
	user_id: str,
	new_password: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> str:
	tables.validate()
	stored_user = _load_stored_user_by_id(user_id, tables)
	if stored_user is None:
		raise AuthInputError("User not found.")
	if not fast_track_password_needs_set(user_id, tables):
		raise AuthInputError("This account already has a password set.")
	_validate_password(new_password, stored_user.username)
	password_hash = _hash_password(new_password)
	new_session_generation = _new_session_generation()

	def _set(conn) -> None:
		row = conn.execute(
			sql.SQL(
				"""
				UPDATE {}
				SET password_hash = %s,
					session_generation = %s
				WHERE user_id = %s
				"""
			).format(sql.Identifier(tables.users)),
			(password_hash, new_session_generation, user_id),
		)
		if row.rowcount != 1:
			raise AuthInputError("User not found.")
		updated = conn.execute(
			sql.SQL(
				"""
				UPDATE {}
				SET password_set_at = now()
				WHERE user_id = %s
				AND password_set_at IS NULL
				RETURNING user_id
				"""
			).format(sql.Identifier(tables.fast_track_users)),
			(user_id,),
		).fetchone()
		if updated is None:
			raise AuthInputError("This account already has a password set.")

	run_rag_transaction(_set)
	return new_session_generation


def current_user() -> User | None:
	user = getattr(g, "current_user", None)
	return user if isinstance(user, User) else None


def current_user_id() -> str | None:
	user = current_user()
	return user.user_id if user is not None else None


def load_current_user() -> User | None:
	"""Resolve the logged-in user from the session, bypassing the `g` cache.

	`current_user()` alone only sees whatever this app's own before_request hook
	or `login_required`/`admin_required` already cached on `g` for this request.
	A request handled by a different Flask app in the same process (`redteam/`,
	mounted alongside the product but with none of its auth wiring) never gets
	that cache populated, even though it shares the product's signing key and
	session cookie. This is what lets such an app recognise a logged-in product
	user without a second login.
	"""
	return current_user() or _load_session_user()


def login_required(func: F) -> F:
	@wraps(func)
	def wrapper(*args, **kwargs):
		if not current_app.config.get("CARIS_AUTH_ENABLED", True):
			return func(*args, **kwargs)
		user = load_current_user()
		if user is None:
			return _unauthenticated_response()
		g.current_user = user
		return func(*args, **kwargs)

	return cast(F, wrapper)


def admin_required(func: F) -> F:
	@wraps(func)
	def wrapper(*args, **kwargs):
		if not current_app.config.get("CARIS_AUTH_ENABLED", True):
			return func(*args, **kwargs)
		user = load_current_user()
		if user is None:
			return _unauthenticated_response()
		g.current_user = user
		if user.role != "admin":
			if request.is_json:
				return jsonify({"error": "Admin role required."}), 403
			return "Admin role required.", 403
		return func(*args, **kwargs)

	return cast(F, wrapper)


def register_auth_routes(
	app: Flask,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> None:
	app.jinja_env.globals["csrf_token"] = csrf_token

	@app.before_request
	def load_user_refresh_session_and_check_csrf():
		if current_app.config.get("CARIS_AUTH_ENABLED", True):
			user = _load_session_user()
			if user is not None:
				g.current_user = user
				session.permanent = True
				session.modified = True
		if (
			current_app.config.get("CARIS_AUTH_ENABLED", True)
			and request.method in _UNSAFE_METHODS
			# An unmatched URL has no endpoint and executes nothing, so let it
			# surface as a 404 instead of failing CSRF validation first.
			and request.endpoint is not None
			and request.endpoint not in _CSRF_EXEMPT_ENDPOINTS
		):
			_validate_csrf_request()
		loaded_user = current_user()
		if (
			current_app.config.get("CARIS_AUTH_ENABLED", True)
			and loaded_user is not None
			and not _is_consent_exempt_endpoint(request.endpoint)
			and _user_requires_data_consent(loaded_user, tables)
		):
			return _agreement_required_response()
		# Onboarding is gated after consent so a brand-new account meets the legal
		# agreement first and then lands on the survey.
		if (
			current_app.config.get("CARIS_AUTH_ENABLED", True)
			and loaded_user is not None
			and not _is_onboarding_exempt_endpoint(request.endpoint)
			and _user_requires_onboarding(loaded_user, tables)
		):
			return _onboarding_required_response()

	@app.route("/login", methods=["GET", "POST"])
	def login():
		error: str | None = None
		next_path = _safe_next_path(request.values.get("next"))
		if request.method == "GET" and current_user() is not None:
			return redirect(url_for("home"), code=303)
		if request.method == "POST":
			existing_user = current_user()
			if existing_user is not None:
				# A stale login form must not silently switch an authenticated
				# browser to a different account; sign-out is the explicit boundary.
				if request.is_json:
					return jsonify(_auth_json_payload(existing_user, tables))
				return redirect(url_for("home"), code=303)
			username, password = _request_credentials()
			try:
				stored_user = _authenticate_stored_user(username, password, tables)
			except AuthInputError:
				stored_user = None
			if stored_user is None:
				error = "Invalid username or password."
			else:
				user = stored_user.public()
				_clear_session_preserving_csrf()
				refresh_authenticated_session(user, stored_user.session_generation)
				if request.is_json:
					return jsonify(_auth_json_payload(user, tables))
				return redirect(_post_auth_redirect_url(user, next_path, tables), code=303)
			if request.is_json:
				return jsonify({"error": error}), 401

		return render_template("login.html", error=error, next_path=next_path)

	@app.route("/signup", methods=["GET", "POST"])
	def signup():
		error: str | None = None
		next_path = _safe_next_path(request.values.get("next"))
		if request.method == "GET" and current_user() is not None:
			return redirect(url_for("home"), code=303)
		if request.method == "POST":
			existing_user = current_user()
			if existing_user is not None:
				# A stale signup form must never replace the authenticated session
				# with a newly created account.
				if request.is_json:
					return jsonify(_auth_json_payload(existing_user, tables))
				return redirect(url_for("home"), code=303)
			username, password = _request_credentials()
			confirm_password = _request_confirm_password()
			if password != confirm_password:
				error = "Passwords do not match."
			else:
				try:
					user = create_user(username, password, "user", tables)
				except UniqueViolation:
					error = "Username already exists."
				except AuthInputError as exc:
					error = str(exc)
				else:
					_start_authenticated_session(user, tables)
					if request.is_json:
						return (
							jsonify(_auth_json_payload(user, tables)),
							201,
						)
					return redirect(_post_auth_redirect_url(user, next_path, tables), code=303)
			if request.is_json:
				return jsonify({"error": error}), 400

		return render_template("signup.html", error=error, next_path=next_path)

	@app.route("/fast-track", methods=["GET", "POST"])
	def fast_track():
		if not current_app.config.get("CARIS_FAST_TRACK_ENABLED", True):
			return abort(404)
		error: str | None = None
		if request.method == "GET" and current_user() is not None:
			return redirect(url_for("home"), code=303)
		if request.method == "POST":
			existing_user = current_user()
			if existing_user is not None:
				# A stale tab or double submit while already signed in must not
				# silently create and switch to a fresh account: fast-track
				# accounts get a random, never-shown password, so switching
				# would permanently orphan the current account and its chats.
				if request.is_json:
					return jsonify(_auth_json_payload(existing_user, tables))
				return redirect(url_for("home"), code=303)
			try:
				user = create_fast_track_user(tables)
			except AuthError as exc:
				error = str(exc)
			else:
				_start_authenticated_session(user, tables)
				if request.is_json:
					return (
						jsonify(_auth_json_payload(user, tables)),
						201,
					)
				return redirect(_post_auth_redirect_url(user, None, tables), code=303)
			if request.is_json:
				return jsonify({"error": error}), 400

		return render_template("fast_track.html", error=error)

	@app.route("/agree", methods=["GET", "POST"])
	@login_required
	def agree():
		user = current_user()
		if user is None:
			if request.is_json:
				return jsonify({"status": "ok", "agreement_required": False})
			return redirect(url_for("home"), code=303)

		next_path = _agreement_next_path(request.values.get("next"), user)
		if not _user_requires_data_consent(user, tables):
			if request.is_json:
				return jsonify({"status": "ok", "agreement_required": False})
			return redirect(next_path, code=303)

		error: str | None = None
		if request.method == "POST":
			if _request_agreement():
				record_user_data_consent(user.user_id, tables)
				if request.is_json:
					return jsonify({"status": "ok", "agreement_required": False})
				return redirect(next_path, code=303)
			error = "You must check I agree to continue."
			if request.is_json:
				return jsonify({"error": error, "agreement_required": True}), 400

		agreement_intro, agreement_points = _consent_text_sections(USER_DATA_CONSENT_TEXT)
		return render_template(
			"agree.html",
			agreement_intro=agreement_intro,
			agreement_points=agreement_points,
			agreement_version=USER_DATA_CONSENT_VERSION,
			error=error,
			next_path=next_path,
		)

	@app.post("/logout")
	def logout():
		session.clear()
		if request.is_json:
			return jsonify({"status": "ok"})
		return redirect(url_for("login"), code=303)

	@app.get("/admin")
	@admin_required
	def admin_dashboard():
		# Persona, type filter, threshold, and time window all come from persisted
		# prefs. The page, its polling refresh, and grouped ack recompute these
		# same filters server-side so they cannot show or act on different rows.
		prefs = load_admin_preferences(current_user_id(), tables)
		filters = compute_effective_filters(prefs)
		persona = resolve_dashboard_persona(prefs.dashboard_view)
		return render_template(
			"admin_dashboard.html",
			dashboard=load_admin_dashboard(tables, escalation_filters=filters),
			time_window_options=admin_time_window_options(),
			dashboard_view_options=dashboard_view_options(),
			escalation_type_filter_options=escalation_type_filter_options(persona),
			persona=persona,
			visible_sections=persona.sections,
			prefs=prefs,
			priority_ladder=PRIORITY_LADDER,
			metric_thresholds={
				"confidence": ADMIN_LOW_CONFIDENCE_THRESHOLD,
				"source_agreement": ADMIN_LOW_AGREEMENT_THRESHOLD,
				"retrieval_score": ADMIN_LOW_RETRIEVAL_SCORE_THRESHOLD,
			},
			user=current_user(),
			new_chat_url=url_for("simple_chat", chat_id=new_rag_id()),
		)

	@app.post("/admin/preferences")
	@admin_required
	def admin_preferences():
		# CSRF is enforced for unsafe methods by the before_request hook. The
		# "Apply" control persists the dashboard knobs per admin so they survive
		# refresh/browser/device (policies/admin_dashboard.md).
		admin_user_id = current_user_id()
		if admin_user_id is None:
			if request.is_json:
				return jsonify({"error": "Authenticated admin required."}), 400
			return "Authenticated admin required.", 400
		current_prefs = load_admin_preferences(admin_user_id, tables)
		if request.is_json:
			payload = request.get_json(silent=True) or {}
			source = payload if isinstance(payload, dict) else {}
			dashboard_view = source.get("dashboard_view", "")
			time_window_key = source.get("time_window_key", "")
			threshold_raw = source.get("escalation_priority_threshold")
			type_filter_raw = source.get("escalation_type_filter")
		else:
			dashboard_view = request.form.get("dashboard_view", "")
			time_window_key = request.form.get("time_window_key", "")
			threshold_raw = request.form.get("escalation_priority_threshold")
			type_filter_raw = request.form.get("escalation_type_filter")
		threshold = current_prefs.escalation_priority_threshold
		if threshold_raw is not None and not isinstance(threshold_raw, bool):
			if isinstance(threshold_raw, str):
				threshold_raw = threshold_raw.strip()
			if threshold_raw != "":
				try:
					threshold = int(threshold_raw)
				except (TypeError, ValueError):
					pass
		escalation_type_filter = current_prefs.escalation_type_filter
		if type_filter_raw is not None and not isinstance(type_filter_raw, bool):
			if isinstance(type_filter_raw, str):
				type_filter_raw = type_filter_raw.strip()
			if type_filter_raw != "":
				escalation_type_filter = str(type_filter_raw)
		save_admin_preferences(
			admin_user_id,
			dashboard_view,
			time_window_key,
			threshold,
			escalation_type_filter,
			tables,
		)
		if request.is_json:
			return jsonify({"status": "ok"})
		return redirect(url_for("admin_dashboard"), code=303)

	@app.get("/admin/escalations-queue")
	@admin_required
	def admin_escalation_queue():
		# Read-only live-polling partial for the escalation queue only. Uses the
		# same persisted effective filters as the rendered page.
		prefs = load_admin_preferences(current_user_id(), tables)
		filters = compute_effective_filters(prefs)
		return render_template(
			"_escalation_queue.html",
			queue=load_escalation_queue(filters, tables),
		)

	@app.get("/admin/turns/<turn_id>")
	@admin_required
	def admin_turn_detail(turn_id: str):
		detail = load_admin_turn_detail(turn_id, tables)
		if detail is None:
			if request.is_json:
				return jsonify({"error": "turn not found"}), 404
			return "Turn not found.", 404
		return render_template(
			"admin_turn_detail.html",
			detail=detail,
			user=current_user(),
			new_chat_url=url_for("simple_chat", chat_id=new_rag_id()),
		)

	@app.post("/admin/escalations/<escalation_id>")
	@admin_required
	def admin_escalation_review(escalation_id: str):
		# `scope=group` ack/un-acks the whole chat queue group the
		# representative belongs to, respecting the acking admin's effective
		# filters; default `scope=row` toggles a single escalation (used by the
		# turn-detail page). Both paths are idempotent and CSRF-protected.
		if request.is_json:
			payload = request.get_json(silent=True) or {}
			source = payload if isinstance(payload, dict) else {}
			review_status = source.get("review_status", "")
			review_notes = source.get("review_notes")
			scope = source.get("scope", "row")
		else:
			review_status = request.form.get("review_status", "")
			review_notes = request.form.get("review_notes")
			scope = request.form.get("scope", "row")
		try:
			if scope == "group":
				prefs = load_admin_preferences(current_user_id(), tables)
				filters = compute_effective_filters(prefs)
				updated = update_escalation_group_review(
					escalation_id,
					cast(Any, review_status),
					current_user_id(),
					filters,
					tables,
				)
			else:
				update_escalation_review(
					escalation_id,
					cast(Any, review_status),
					current_user_id(),
					review_notes,
					tables,
				)
				updated = 1
		except ValueError:
			return "Invalid review status.", 400
		if request.is_json:
			# Row-scope keeps the original {"status": "ok"} contract; grouped ack
			# also reports how many rows it changed (the queue JS may use it).
			response: dict[str, Any] = {"status": "ok"}
			if scope == "group":
				response["updated"] = updated
			return jsonify(response)
		return redirect(url_for("admin_dashboard"), code=303)


def _load_session_user() -> User | None:
	raw_user_id = session.get("user_id")
	if not isinstance(raw_user_id, str):
		return None
	raw_session_generation = session.get(_SESSION_GENERATION_SESSION_KEY)
	if not isinstance(raw_session_generation, str) or not _is_hex_id(
		raw_session_generation
	):
		_clear_session_preserving_csrf()
		return None
	stored_user = _load_stored_user_by_id(
		raw_user_id,
		_current_observability_tables(),
	)
	if stored_user is None:
		_clear_session_preserving_csrf()
		return None
	if not secrets.compare_digest(
		stored_user.session_generation,
		raw_session_generation,
	):
		_clear_session_preserving_csrf()
		return None
	return stored_user.public()


def csrf_token() -> str:
	token = session.get(_CSRF_SESSION_KEY)
	if not isinstance(token, str) or not token:
		token = secrets.token_urlsafe(32)
		session[_CSRF_SESSION_KEY] = token
	# Anonymous pages mint the token before any login exists. Promote even an
	# existing or preserved token to a permanent session so cookies created by an
	# older release, or retained while an invalid login session is cleared,
	# survive browser restarts instead of stranding an open form.
	session.permanent = True
	return token


def _clear_session_preserving_csrf() -> None:
	token = session.get(_CSRF_SESSION_KEY)
	session.clear()
	if isinstance(token, str) and token:
		session[_CSRF_SESSION_KEY] = token


def refresh_authenticated_session(user: User, session_generation: str) -> None:
	if not _is_hex_id(session_generation):
		raise AuthInputError("Invalid session generation.")
	session.permanent = True
	session["user_id"] = user.user_id
	session["role"] = user.role
	session[_SESSION_GENERATION_SESSION_KEY] = session_generation
	session.modified = True


def _validate_csrf_request() -> None:
	expected = session.get(_CSRF_SESSION_KEY)
	submitted = request.form.get(_CSRF_FIELD_NAME) or request.headers.get(
		"X-CSRF-Token"
	)
	if not (
		isinstance(expected, str)
		and isinstance(submitted, str)
		and secrets.compare_digest(expected, submitted)
	):
		raise CSRFError()


def _current_observability_tables() -> ObservabilityTableNames:
	tables = current_app.config.get(
		"CARIS_OBSERVABILITY_TABLES",
		DEFAULT_OBSERVABILITY_TABLES,
	)
	return tables if isinstance(tables, ObservabilityTableNames) else DEFAULT_OBSERVABILITY_TABLES


def _unauthenticated_response():
	if request.is_json:
		return jsonify({"error": "Authentication required."}), 401
	return redirect(url_for("login", next=request.full_path), code=303)


def _agreement_required_response():
	if request.is_json:
		return (
			jsonify(
				{
					"error": "Data use agreement required.",
					"agreement_required": True,
					"agree_url": url_for("agree"),
				}
			),
			403,
		)
	return redirect(
		url_for("agree", next=_current_request_path()),
		code=303,
	)


def _onboarding_required_response():
	if request.is_json:
		return (
			jsonify(
				{
					"error": "Onboarding survey required.",
					"onboarding_required": True,
					"onboarding_url": url_for("onboarding"),
				}
			),
			403,
		)
	# No `next` round trip, unlike the consent gate: the survey is submitted once,
	# at account creation, before the account has any chat to return to, and
	# saving it already lands on /home with the confirmation notice.
	return redirect(url_for("onboarding"), code=303)


def _post_auth_redirect_url(
	user: User,
	next_path: str | None,
	tables: ObservabilityTableNames,
) -> str:
	target = next_path or _default_post_agreement_path(user)
	if _user_requires_data_consent(user, tables):
		return url_for("agree", next=target)
	return target


def _auth_json_payload(
	user: User,
	tables: ObservabilityTableNames,
) -> dict[str, str | bool]:
	agreement_required = _user_requires_data_consent(user, tables)
	payload: dict[str, str | bool] = {
		"user_id": user.user_id,
		"username": user.username,
		"role": user.role,
		"agreement_required": agreement_required,
	}
	if agreement_required:
		payload["agree_url"] = url_for("agree")
	return payload


def _start_authenticated_session(
	user: User,
	tables: ObservabilityTableNames,
) -> None:
	session_generation = _load_user_session_generation(user.user_id, tables)
	if session_generation is None:
		raise AuthInputError("User not found.")
	_clear_session_preserving_csrf()
	refresh_authenticated_session(user, session_generation)


def _agreement_next_path(raw_next: str | None, user: User) -> str:
	next_path = _safe_next_path(raw_next)
	if next_path is None or next_path == url_for("agree"):
		return _default_post_agreement_path(user)
	if next_path.startswith(f"{url_for('agree')}?"):
		return _default_post_agreement_path(user)
	return next_path


def _default_post_agreement_path(user: User) -> str:
	return url_for("admin_dashboard" if user.role == "admin" else "home")


def _user_requires_data_consent(
	user: User,
	tables: ObservabilityTableNames,
) -> bool:
	return user.role == "user" and not has_user_data_consent(user.user_id, tables)


def _user_requires_onboarding(
	user: User,
	tables: ObservabilityTableNames,
) -> bool:
	# Admin accounts have no patient profile and never onboard.
	return user.role == "user" and not onboarding_survey_submitted(
		user.user_id, tables
	)


def onboarding_gate_active(
	user: User | None,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> bool:
	"""Report whether the onboarding gate is currently holding this user.

	The survey page needs the same answer the `before_request` gate reaches so it
	can hide the ways out that the gate would immediately undo. Sharing one
	predicate keeps the page from claiming a gate that is not there, or offering
	an exit that is.
	"""
	if not current_app.config.get("CARIS_AUTH_ENABLED", True):
		return False
	if user is None:
		return False
	return _user_requires_onboarding(user, tables)


def _current_request_path() -> str:
	path = request.full_path
	return path[:-1] if path.endswith("?") else path


def _is_consent_exempt_endpoint(endpoint: str | None) -> bool:
	return endpoint in _CONSENT_EXEMPT_ENDPOINTS


def _is_onboarding_exempt_endpoint(endpoint: str | None) -> bool:
	return endpoint in _ONBOARDING_EXEMPT_ENDPOINTS


def _request_credentials() -> tuple[str, str]:
	if request.is_json:
		data = request.get_json(silent=True) or {}
		username = data.get("username", "")
		password = data.get("password", "")
	else:
		username = request.form.get("username", "")
		password = request.form.get("password", "")
	return (
		username if isinstance(username, str) else "",
		password if isinstance(password, str) else "",
	)


def _request_confirm_password() -> str:
	if request.is_json:
		data = request.get_json(silent=True) or {}
		confirm_password = data.get("confirm_password", "")
	else:
		confirm_password = request.form.get("confirm_password", "")
	return confirm_password if isinstance(confirm_password, str) else ""


def _request_agreement() -> bool:
	if request.is_json:
		data = request.get_json(silent=True) or {}
		value = data.get(_AGREE_FIELD_NAME) if isinstance(data, dict) else None
	else:
		value = request.form.get(_AGREE_FIELD_NAME)
	if isinstance(value, bool):
		return value
	if isinstance(value, str):
		return value.strip().lower() in _AGREEMENT_TRUE_VALUES
	return False


def _consent_text_sections(text: str) -> tuple[str, list[str]]:
	"""Split the stored consent text into its intro and bullet points.

	The agreement is stored verbatim (an intro line followed by "- " bullet
	lines); `/agree` renders the bullets as a real list rather than inline "- "
	markers. Returns the joined intro text and the list of point strings.
	"""
	intro_lines: list[str] = []
	points: list[str] = []
	for raw_line in text.split("\n"):
		line = raw_line.strip()
		if not line:
			continue
		if line.startswith("- "):
			points.append(line[2:].strip())
		else:
			intro_lines.append(line)
	return " ".join(intro_lines), points


def _load_stored_user_by_username(
	username: str,
	tables: ObservabilityTableNames,
) -> _StoredUser | None:
	def _load(conn):
		return conn.execute(
			sql.SQL(
				"""
				SELECT user_id, username, password_hash, role, session_generation
				FROM {}
				WHERE lower(username) = lower(%s)
				"""
			).format(sql.Identifier(tables.users)),
			(username,),
		).fetchone()

	row = run_rag_transaction(_load)
	if row is None:
		return None
	role = _validate_role(row[3])
	return _StoredUser(
		user_id=row[0],
		username=row[1],
		password_hash=row[2],
		role=role,
		session_generation=row[4],
	)


def _load_stored_user_by_id(
	user_id: str,
	tables: ObservabilityTableNames,
) -> _StoredUser | None:
	if not _is_hex_id(user_id):
		return None
	def _load(conn):
		return conn.execute(
			sql.SQL(
				"""
				SELECT user_id, username, password_hash, role, session_generation
				FROM {}
				WHERE user_id = %s
				"""
			).format(sql.Identifier(tables.users)),
			(user_id,),
		).fetchone()

	row = run_rag_transaction(_load)
	if row is None:
		return None
	role = _validate_role(row[3])
	return _StoredUser(
		user_id=row[0],
		username=row[1],
		password_hash=row[2],
		role=role,
		session_generation=row[4],
	)


def _load_user_session_generation(
	user_id: str,
	tables: ObservabilityTableNames,
) -> str | None:
	if not _is_hex_id(user_id):
		return None
	def _load(conn):
		return conn.execute(
			sql.SQL(
				"""
				SELECT session_generation
				FROM {}
				WHERE user_id = %s
				"""
			).format(sql.Identifier(tables.users)),
			(user_id,),
		).fetchone()

	row = run_rag_transaction(_load)
	if row is None or not isinstance(row[0], str) or not _is_hex_id(row[0]):
		return None
	return row[0]


def _update_password_hash_if_current(
	user_id: str,
	current_password_hash: str,
	password_hash: str,
	tables: ObservabilityTableNames,
) -> None:
	def _update(conn) -> None:
		conn.execute(
			sql.SQL(
				"""
				UPDATE {}
				SET password_hash = %s
				WHERE user_id = %s
				AND password_hash = %s
				"""
			).format(sql.Identifier(tables.users)),
			(password_hash, user_id, current_password_hash),
		)

	run_rag_transaction(_update)


def _update_password_hash_and_session_generation(
	user_id: str,
	password_hash: str,
	session_generation: str,
	tables: ObservabilityTableNames,
) -> None:
	def _update(conn) -> None:
		conn.execute(
			sql.SQL(
				"""
				UPDATE {}
				SET password_hash = %s,
					session_generation = %s
				WHERE user_id = %s
				"""
			).format(sql.Identifier(tables.users)),
			(password_hash, session_generation, user_id),
		)

	run_rag_transaction(_update)


def _validate_username(username: str) -> str:
	if not isinstance(username, str):
		raise AuthInputError("Username must be a string.")
	clean_username = username.strip()
	if not _USERNAME_RE.fullmatch(clean_username):
		raise AuthInputError(
			"Username must be 3-64 lowercase letters, numbers, or underscores; "
			"underscores cannot be leading, trailing, or consecutive."
		)
	return clean_username


def _validate_password(password: str, username: str) -> None:
	if not isinstance(password, str):
		raise AuthInputError("Password must be a string.")
	if len(password) < 12 or len(password) > 256:
		raise AuthInputError("Password must be 12-256 characters.")
	if not password.strip():
		raise AuthInputError("Password must not be all whitespace.")
	if username.casefold() in password.casefold():
		raise AuthInputError("Password must not contain the username.")


def _validate_email(email: str) -> str:
	if not isinstance(email, str):
		raise AuthInputError("Email must be a string.")
	clean_email = email.strip()
	if not clean_email:
		raise AuthInputError("Email is required.")
	if len(clean_email) > _MAX_EMAIL_LENGTH:
		raise AuthInputError(f"Email must be at most {_MAX_EMAIL_LENGTH} characters.")
	if not _EMAIL_RE.fullmatch(clean_email):
		raise AuthInputError("Enter a valid email address.")
	return clean_email


def _generate_fast_track_username() -> str:
	return "".join(
		secrets.choice(_FAST_TRACK_USERNAME_ALPHABET)
		for _ in range(_FAST_TRACK_USERNAME_LENGTH)
	)


def _hash_password(password: str) -> str:
	with _PASSWORD_HASHER_LOCK:
		return _PASSWORD_HASHER.hash(password)


def _verify_password(password_hash: str, password: str) -> tuple[bool, bool]:
	with _PASSWORD_HASHER_LOCK:
		try:
			valid = bool(_PASSWORD_HASHER.verify(password_hash, password))
			needs_rehash = _PASSWORD_HASHER.check_needs_rehash(password_hash)
		except (InvalidHashError, VerificationError, VerifyMismatchError):
			return False, False
	return valid, needs_rehash


def _new_session_generation() -> str:
	return secrets.token_hex(32)


def _validate_role(role: str) -> UserRole:
	if role not in _VALID_ROLES:
		raise AuthInputError("Role must be 'user' or 'admin'.")
	return cast(UserRole, role)


def _is_hex_id(value: str) -> bool:
	return (
		isinstance(value, str)
		and len(value) == 64
		and all(char in "0123456789abcdef" for char in value)
	)


def _safe_next_path(raw_next: str | None) -> str | None:
	if not isinstance(raw_next, str):
		return None
	next_path = raw_next.strip()
	# Only allow site-relative paths. Reject protocol-relative targets so `next`
	# cannot be abused as an open redirect to another origin. This includes the
	# backslash variant (e.g. "/\\evil.com"): browsers normalize "\" to "/" in
	# the Location header, turning it into a protocol-relative "//evil.com".
	if (
		not next_path
		or not next_path.startswith("/")
		or next_path.startswith("//")
		or "\\" in next_path
	):
		return None
	return next_path


def initialize_auth_schema() -> None:
	initialize_observability_schema()
