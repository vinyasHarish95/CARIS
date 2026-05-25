"""Authentication helpers and routes for CARIS."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
import re
import secrets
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

from backend.admin_dashboard import (
	load_admin_dashboard,
	load_admin_turn_detail,
	update_escalation_review,
)
from backend.rag import (
	DEFAULT_OBSERVABILITY_TABLES,
	ObservabilityTableNames,
	connect_rag,
	initialize_observability_schema,
	new_rag_id,
)


UserRole = Literal["user", "admin"]
F = TypeVar("F", bound=Callable[..., Any])

_PASSWORD_HASHER = PasswordHasher()
_PASSWORD_HASHER_LOCK = threading.Lock()
_VALID_ROLES: set[str] = {"user", "admin"}
_USERNAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9]|_(?!_)){1,62}[a-z0-9]$")
_CSRF_SESSION_KEY = "csrf_token"
_CSRF_FIELD_NAME = "csrf_token"
_UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


class AuthError(Exception):
	"""Base exception for authentication/user failures."""


class AuthInputError(AuthError):
	"""Raised when user/auth inputs are invalid."""


@dataclass(frozen=True)
class User:
	user_id: str
	username: str
	role: UserRole


@dataclass(frozen=True)
class _StoredUser:
	user_id: str
	username: str
	password_hash: str
	role: UserRole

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
	user_id = new_rag_id()

	with connect_rag() as conn:
		with conn.transaction():
			conn.execute(
				sql.SQL(
					"""
					INSERT INTO {} (user_id, username, password_hash, role)
					VALUES (%s, %s, %s, %s)
					"""
				).format(sql.Identifier(tables.users)),
				(user_id, clean_username, password_hash, clean_role),
			)
	return User(user_id=user_id, username=clean_username, role=clean_role)


def authenticate_user(
	username: str,
	password: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> User | None:
	tables.validate()
	try:
		clean_username = _validate_username(username)
	except AuthInputError:
		return None
	if not isinstance(password, str) or not password:
		return None
	stored_user = _load_stored_user_by_username(clean_username, tables)
	if stored_user is None:
		return None
	valid_password, needs_rehash = _verify_password(stored_user.password_hash, password)
	if not valid_password:
		return None
	if needs_rehash:
		_update_password_hash(stored_user.user_id, _hash_password(password), tables)
	return stored_user.public()


def load_user(
	user_id: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> User | None:
	tables.validate()
	if not _is_hex_id(user_id):
		return None
	with connect_rag() as conn:
		with conn.transaction():
			row = conn.execute(
				sql.SQL(
					"""
					SELECT user_id, username, role
					FROM {}
					WHERE user_id = %s
					"""
				).format(sql.Identifier(tables.users)),
				(user_id,),
			).fetchone()
	if row is None:
		return None
	role = _validate_role(row[2])
	return User(user_id=row[0], username=row[1], role=role)


def current_user() -> User | None:
	user = getattr(g, "current_user", None)
	return user if isinstance(user, User) else None


def current_user_id() -> str | None:
	user = current_user()
	return user.user_id if user is not None else None


def login_required(func: F) -> F:
	@wraps(func)
	def wrapper(*args, **kwargs):
		if not current_app.config.get("CARIS_AUTH_ENABLED", True):
			return func(*args, **kwargs)
		user = current_user() or _load_session_user()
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
		user = current_user() or _load_session_user()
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
			and not request.is_json
		):
			_validate_csrf_request()

	@app.route("/login", methods=["GET", "POST"])
	def login():
		error: str | None = None
		next_path = _safe_next_path(request.values.get("next"))
		if request.method == "GET" and current_user() is not None:
			return redirect(url_for("home"), code=303)
		if request.method == "POST":
			username, password = _request_credentials()
			try:
				user = authenticate_user(username, password, tables)
			except AuthInputError:
				user = None
			if user is None:
				error = "Invalid username or password."
			else:
				session.clear()
				session.permanent = True
				session["user_id"] = user.user_id
				session["role"] = user.role
				if request.is_json:
					return jsonify({"user_id": user.user_id, "username": user.username, "role": user.role})
				return redirect(next_path or url_for("home"), code=303)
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
					session.clear()
					session.permanent = True
					session["user_id"] = user.user_id
					session["role"] = user.role
					if request.is_json:
						return (
							jsonify(
								{
									"user_id": user.user_id,
									"username": user.username,
									"role": user.role,
								}
							),
							201,
						)
					return redirect(next_path or url_for("home"), code=303)
			if request.is_json:
				return jsonify({"error": error}), 400

		return render_template("signup.html", error=error, next_path=next_path)

	@app.post("/logout")
	def logout():
		session.clear()
		if request.is_json:
			return jsonify({"status": "ok"})
		return redirect(url_for("login"), code=303)

	@app.get("/admin")
	@admin_required
	def admin_dashboard():
		return render_template(
			"admin_dashboard.html",
			dashboard=load_admin_dashboard(tables),
			user=current_user(),
			new_chat_url=url_for("simple_chat", chat_id=new_rag_id()),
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
		review_status = request.form.get("review_status", "")
		review_notes = request.form.get("review_notes")
		try:
			update_escalation_review(
				escalation_id,
				cast(Any, review_status),
				current_user_id(),
				review_notes,
				tables,
			)
		except ValueError:
			return "Invalid review status.", 400
		if request.is_json:
			return jsonify({"status": "ok"})
		return redirect(url_for("admin_dashboard"), code=303)


def _load_session_user() -> User | None:
	raw_user_id = session.get("user_id")
	if not isinstance(raw_user_id, str):
		return None
	user = load_user(raw_user_id, _current_observability_tables())
	if user is None:
		session.clear()
	return user


def csrf_token() -> str:
	token = session.get(_CSRF_SESSION_KEY)
	if not isinstance(token, str) or not token:
		token = secrets.token_urlsafe(32)
		session[_CSRF_SESSION_KEY] = token
	return token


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
		if request.is_json:
			return
		return abort(400, description="Invalid CSRF token.")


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


def _load_stored_user_by_username(
	username: str,
	tables: ObservabilityTableNames,
) -> _StoredUser | None:
	with connect_rag() as conn:
		with conn.transaction():
			row = conn.execute(
				sql.SQL(
					"""
					SELECT user_id, username, password_hash, role
					FROM {}
					WHERE lower(username) = lower(%s)
					"""
				).format(sql.Identifier(tables.users)),
				(username,),
			).fetchone()
	if row is None:
		return None
	role = _validate_role(row[3])
	return _StoredUser(
		user_id=row[0],
		username=row[1],
		password_hash=row[2],
		role=role,
	)


def _update_password_hash(
	user_id: str,
	password_hash: str,
	tables: ObservabilityTableNames,
) -> None:
	with connect_rag() as conn:
		with conn.transaction():
			conn.execute(
				sql.SQL(
					"""
					UPDATE {}
					SET password_hash = %s
					WHERE user_id = %s
					"""
				).format(sql.Identifier(tables.users)),
				(password_hash, user_id),
			)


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
	if not next_path or not next_path.startswith("/") or next_path.startswith("//"):
		return None
	return next_path


def initialize_auth_schema() -> None:
	initialize_observability_schema()
