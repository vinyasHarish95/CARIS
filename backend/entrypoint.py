"""Single process entrypoint for the CARIS backend."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import timedelta
import logging
import os
import time
from pathlib import Path
import secrets
import sys
from urllib.parse import urlsplit


if __package__ in {None, ""}:
	sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flask import Flask, jsonify, redirect, render_template, request, session, url_for
from psycopg import sql
from waitress import serve
from werkzeug.middleware.dispatcher import DispatcherMiddleware

from backend.auth import (
	AuthInputError,
	CSRFError,
	admin_required,
	change_user_password,
	current_user,
	current_user_id,
	delete_user_account,
	fast_track_password_needs_set,
	get_user_email,
	get_user_profile,
	login_required,
	onboarding_gate_active,
	refresh_authenticated_session,
	register_auth_routes,
	set_fast_track_user_password,
	set_user_email,
)
from backend.observability import write_chat_turn_observation
from backend.rag import (
	DEFAULT_RAG_DOCS_DIR,
	DEFAULT_OBSERVABILITY_TABLES,
	DEFAULT_RAG_TABLES,
	EXTRACTOR_SLUG,
	ObservabilityTableNames,
	RagIngestionResult,
	RagTableNames,
	hash_bytes,
	initialize_observability_schema,
	ingest_rag_documents,
	load_manifest,
	new_rag_id,
	run_rag_transaction,
	try_write_rag_log,
)
from backend.memory import (
	ANCHORED_MEMORY_TOMBSTONE,
	GLOBAL_MEMORY_TIME_ZONE,
	GlobalMemoryError,
	GlobalMemoryItem,
	GlobalMemoryUpdate,
	PostgresGlobalMemoryStore,
	PostgresPersonalMemoryStore,
	parse_global_memory_updates,
	parse_personal_memory_updates,
	validate_memory_updates_against_items,
)
from backend.onboarding import (
	EDUCATION_OPTIONS,
	HOUSING_OPTIONS,
	LANGUAGE_OPTIONS,
	LIVING_WITH_OPTIONS,
	SUPPORT_OPTIONS,
	OnboardingInputError,
	backfill_fixed_hospital_onboarding_memory,
	dismiss_onboarding_optional,
	get_onboarding_progress,
	onboarding_survey_submitted,
	parse_onboarding_answers,
	save_onboarding_answers,
)
from backend.phone_calls import (
	PhoneCallService,
	PhoneInputError,
	delete_user_phone_number,
	list_user_phone_numbers,
	register_phone_call_routes,
	start_phone_number_link,
)
from backend.simple_chat import (
	PostgresSimpleChatStore,
	SimpleChatService,
	SimpleChatToolDispatcher,
	group_chat_list_by_created_date,
	register_simple_chat_routes,
)
from config import (
	CONTACT_EMAIL,
	CONTACT_EMAIL_TOKEN,
	ACS_MEDIA_TOKEN_SECRET_ENV,
	ACS_PHONE_NUMBER_ENV,
	EMBEDDING_MODEL_SLUG,
	FAST_TRACK_ENABLED_DEFAULT,
	FAST_TRACK_ENABLED_ENV,
	MAX_REQUEST_BODY_BYTES,
	MAX_REQUEST_HEADER_BYTES,
	PRIVACY_POLICY_FILENAME,
	SESSION_COOKIE_SECURE_DEFAULT,
	SESSION_COOKIE_SECURE_ENV,
	SESSION_REFRESH_DAYS,
	TERMS_DIR,
	TERMS_OF_SERVICE_FILENAME,
	VOICE_ENABLED_DEFAULT,
	VOICE_ENABLED_ENV,
	WAITRESS_THREADS_DEFAULT,
	WAITRESS_THREADS_ENV,
)
from version import CARIS_VERSION


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5000
DEFAULT_LOG_LEVEL = "INFO"
SECRET_KEY_FILENAME = ".secret_key"
WAITRESS_QUEUE_DEPTH_LOG_SUPPRESS_MAX = 10
WAITRESS_QUEUE_DEPTH_LOG_PREFIX = "Task queue depth is "
HOME_INTRO_DISMISSED_SESSION_KEY = "home_intro_dismissed"

LOG_LEVELS: dict[str, int] = {
	"DEBUG": logging.DEBUG,
	"INFO": logging.INFO,
	"WARN": logging.WARNING,
	"WARNING": logging.WARNING,
	"ERROR": logging.ERROR,
}

logger = logging.getLogger(__name__)


class _ColorFormatter(logging.Formatter):
	"""Console log formatter that colorizes WARNING+ without truncating logs.

	Colors are applied via ANSI escapes from `colorama` (which also installs a
	Windows console fixup so the codes render correctly in Win11 / cmd / PS). The
	VM deployment redirects console output to service log files, so the formatter
	must preserve full exception tracebacks for post-failure diagnosis.
	"""

	def __init__(self, fmt: str) -> None:
		super().__init__(fmt)
		try:
			from colorama import Fore, Style, just_fix_windows_console

			if sys.platform == "win32":
				just_fix_windows_console()
			self._level_colors: dict[int, str] = {
				logging.WARNING: Fore.YELLOW + Style.BRIGHT,
				logging.ERROR: Fore.RED + Style.BRIGHT,
				logging.CRITICAL: Fore.MAGENTA + Style.BRIGHT,
			}
			self._reset = Style.RESET_ALL
		except ImportError:
			self._level_colors = {}
			self._reset = ""

	def format(self, record: logging.LogRecord) -> str:
		formatted = super().format(record)
		color = self._level_colors.get(record.levelno)
		if color:
			return f"{color}{formatted}{self._reset}"
		return formatted


class _WaitressQueueDepthFilter(logging.Filter):
	def __init__(
		self,
		max_suppressed_depth: int = WAITRESS_QUEUE_DEPTH_LOG_SUPPRESS_MAX,
	) -> None:
		super().__init__()
		self._max_suppressed_depth = max_suppressed_depth

	def filter(self, record: logging.LogRecord) -> bool:
		if record.name != "waitress.queue":
			return True

		message = record.getMessage()
		if not message.startswith(WAITRESS_QUEUE_DEPTH_LOG_PREFIX):
			return True

		depth_text = message[len(WAITRESS_QUEUE_DEPTH_LOG_PREFIX) :]
		if not depth_text.isdecimal():
			return True

		depth = int(depth_text)
		return not (1 <= depth <= self._max_suppressed_depth)


class EntrypointConfigError(Exception):
	"""Raised when backend runtime configuration is invalid."""


class RagDatabaseSanityCheckError(Exception):
	"""Raised when final startup RAG database validation fails."""


@dataclass(frozen=True)
class ServerSettings:
	host: str
	port: int
	threads: int


@dataclass(frozen=True)
class RagDatabaseSanityCheckResult:
	expected_documents: int
	actual_documents: int
	total_chunks: int
	total_embeddings: int


@dataclass(frozen=True)
class _ExpectedRagDocument:
	name: str
	filename: str
	content_hash: str


@dataclass(frozen=True)
class _ActualRagDocument:
	name: str
	filename: str
	content_hash: str
	extractor_slug: str
	emb_mod_slug: str
	chunk_count: int
	embedding_count: int
	chunks_with_invalid_direct_count: int
	chunks_with_incomplete_augmented_generation_count: int
	chunks_without_augmented_embeddings_count: int


def configure_logging(level_name: str | None = None) -> None:
	raw_level = (level_name or os.environ.get("CARIS_LOG_LEVEL", DEFAULT_LOG_LEVEL)).strip()
	normalized_level = raw_level.upper()
	if normalized_level not in LOG_LEVELS:
		valid_levels = ", ".join(LOG_LEVELS)
		raise EntrypointConfigError(
			f"CARIS_LOG_LEVEL must be one of {valid_levels}; got {raw_level!r}"
		)

	handler = logging.StreamHandler()
	handler.setFormatter(
		_ColorFormatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
	)
	logging.basicConfig(
		level=LOG_LEVELS[normalized_level],
		handlers=[handler],
		force=True,
	)
	_install_waitress_queue_depth_filter()


def _install_waitress_queue_depth_filter() -> None:
	queue_logger = logging.getLogger("waitress.queue")
	queue_logger.filters = [
		log_filter
		for log_filter in queue_logger.filters
		if not isinstance(log_filter, _WaitressQueueDepthFilter)
	]
	queue_logger.addFilter(_WaitressQueueDepthFilter())


def load_server_settings() -> ServerSettings:
	return ServerSettings(
		host=os.environ.get("CARIS_HOST", DEFAULT_HOST).strip() or DEFAULT_HOST,
		port=_read_int_env("CARIS_PORT", DEFAULT_PORT),
		threads=_read_int_env(WAITRESS_THREADS_ENV, WAITRESS_THREADS_DEFAULT),
	)


def load_or_create_secret_key(secret_key_path: str | Path) -> str:
	path = Path(secret_key_path)
	try:
		secret_key = path.read_text(encoding="utf-8").strip()
	except FileNotFoundError:
		secret_key = None
	if secret_key:
		return secret_key
	if secret_key is not None:
		# Never silently regenerate over an existing-but-empty file: another
		# process may already hold a key it read from it, and an operator can
		# delete the file when regeneration is genuinely intended.
		raise EntrypointConfigError(
			f"Secret key file {path} exists but is empty; delete it to regenerate."
		)

	path.parent.mkdir(parents=True, exist_ok=True)
	new_secret_key = secrets.token_hex(32)
	# The supervisor starts the Flask app and the ACS media gateway together, so
	# both processes can reach first-boot creation concurrently. Exclusive
	# creation guarantees exactly one writer; the loser re-reads the winner's
	# key so the deployment never runs with two different signing keys.
	try:
		with path.open("x", encoding="utf-8") as secret_key_file:
			secret_key_file.write(f"{new_secret_key}\n")
	except FileExistsError:
		for _ in range(40):
			concurrent_key = path.read_text(encoding="utf-8").strip()
			if concurrent_key:
				return concurrent_key
			# The winner has created the file but not finished writing it yet.
			time.sleep(0.025)
		raise EntrypointConfigError(
			f"Secret key file {path} was created concurrently but stayed empty."
		)
	return new_secret_key


def create_app(
	rag_ingestion_result: RagIngestionResult | None = None,
	simple_chat_service: SimpleChatService | None = None,
	auth_enabled: bool = True,
	fast_track_enabled: bool | None = None,
	secret_key_path: str | Path | None = None,
	observability_tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
	rag_tables: RagTableNames = DEFAULT_RAG_TABLES,
) -> Flask:
	repo_root = Path(__file__).resolve().parents[1]
	app = Flask(
		__name__,
		template_folder=str(repo_root / "templates"),
		static_folder=str(repo_root / "static"),
	)
	app.secret_key = load_or_create_secret_key(
		secret_key_path or repo_root / SECRET_KEY_FILENAME
	)
	app.config.update(
		MAX_CONTENT_LENGTH=MAX_REQUEST_BODY_BYTES,
		PERMANENT_SESSION_LIFETIME=timedelta(days=SESSION_REFRESH_DAYS),
		SESSION_COOKIE_HTTPONLY=True,
		SESSION_COOKIE_SAMESITE="Lax",
		SESSION_COOKIE_SECURE=_read_bool_env(
			SESSION_COOKIE_SECURE_ENV,
			SESSION_COOKIE_SECURE_DEFAULT,
		),
		SESSION_REFRESH_EACH_REQUEST=True,
	)
	app.config["RAG_INGESTION_RESULT"] = rag_ingestion_result
	app.config["CARIS_AUTH_ENABLED"] = auth_enabled
	app.config["CARIS_FAST_TRACK_ENABLED"] = (
		_read_bool_env(FAST_TRACK_ENABLED_ENV, FAST_TRACK_ENABLED_DEFAULT)
		if fast_track_enabled is None
		else fast_track_enabled
	)
	app.config["CARIS_VOICE_ENABLED"] = _read_bool_env(
		VOICE_ENABLED_ENV,
		VOICE_ENABLED_DEFAULT,
	)
	app.config["CARIS_OBSERVABILITY_TABLES"] = observability_tables
	app.config["RAG_TABLES"] = rag_tables
	app.config["SIMPLE_CHAT_SERVICE"] = simple_chat_service or SimpleChatService(
		store=PostgresSimpleChatStore(tables=observability_tables),
		dispatcher=SimpleChatToolDispatcher(tables=rag_tables),
		observation_writer=lambda observation: write_chat_turn_observation(
			observation,
			tables=observability_tables,
			rag_tables=rag_tables,
		),
		memory_store=PostgresGlobalMemoryStore(tables=observability_tables),
		personal_memory_store=PostgresPersonalMemoryStore(tables=observability_tables),
	)
	app.config["PHONE_CALL_SERVICE"] = PhoneCallService(
		tables=observability_tables,
		simple_chat_service=app.config["SIMPLE_CHAT_SERVICE"],
		voice_enabled=app.config["CARIS_VOICE_ENABLED"],
		media_token_secret=os.environ.get(ACS_MEDIA_TOKEN_SECRET_ENV, "").strip()
		or app.secret_key,
	)

	@app.context_processor
	def inject_global_template_context():
		return {
			"user": current_user(),
			"auth_enabled": app.config["CARIS_AUTH_ENABLED"],
			"fast_track_enabled": app.config["CARIS_FAST_TRACK_ENABLED"],
			"voice_enabled": app.config["CARIS_VOICE_ENABLED"],
			"contact_email": CONTACT_EMAIL,
			"caris_version": CARIS_VERSION,
		}

	@app.after_request
	def add_no_cache_headers(response):
		response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
		response.headers["Pragma"] = "no-cache"
		response.headers["Expires"] = "0"
		response.headers["X-Frame-Options"] = "DENY"
		response.headers["Content-Security-Policy"] = "frame-ancestors 'none'"
		response.headers["X-Content-Type-Options"] = "nosniff"
		response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
		# The SimpleChat page document needs same-origin microphone access for
		# speech-to-text (getUserMedia); every other page keeps it disabled.
		if request.endpoint == "simple_chat":
			response.headers["Permissions-Policy"] = "camera=(), microphone=(self), geolocation=()"
		else:
			response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
		return response

	# Friendly error handling. Without handlers, Werkzeug's bare default pages
	# are a dead end for the patient-facing audience; every handler below keeps
	# JSON clients on a structured contract and gives browsers a styled page
	# with a way forward. CSRF failures get special recovery treatment because
	# they occur in normal use (stale tab, evicted session cookie,
	# cookie-blocking webview, logout in another tab) and always heal with a
	# fresh GET, which re-mints the token.
	_CSRF_FRESH_FORM_ENDPOINTS = {"login", "signup", "fast_track", "agree"}

	@app.errorhandler(CSRFError)
	def handle_csrf_error(error):
		del error
		if _wants_json_error():
			return (
				jsonify(
					{
						"error": (
							"Your session was refreshed. Please reload the page "
							"and try again."
						),
						"code": "csrf_token_mismatch",
					}
				),
				400,
			)
		if request.endpoint in _CSRF_FRESH_FORM_ENDPOINTS:
			# These form pages support GET and render a notice for this flag, so
			# recovery is seamless: fresh page, fresh token, press the button
			# again. Preserve `next`; each destination route applies its existing
			# safe-path validation before it can redirect there.
			redirect_values: dict[str, str | int] = {"session_refreshed": 1}
			next_path = request.values.get("next")
			if isinstance(next_path, str) and next_path:
				redirect_values["next"] = next_path
			return redirect(url_for(request.endpoint, **redirect_values), code=303)
		return _render_error_page(
			400,
			title="Please try again",
			message=(
				"Your session was refreshed for security, so that action could "
				"not be completed. Nothing was changed. Please go back and try "
				"again."
			),
			retry_url=_same_origin_referrer() or url_for("index"),
			retry_label="Go back and try again",
		)

	@app.errorhandler(400)
	def handle_bad_request(error):
		del error
		if _wants_json_error():
			return jsonify({"error": "Bad request."}), 400
		return _render_error_page(
			400,
			title="That request could not be completed",
			message="Please check what you entered, then go back and try again.",
			retry_url=_same_origin_referrer() or url_for("index"),
			retry_label="Go back and try again",
		)

	@app.errorhandler(404)
	def handle_not_found(error):
		del error
		if _wants_json_error():
			return jsonify({"error": "Not found."}), 404
		return _render_error_page(
			404,
			title="Page not found",
			message="That page does not exist or may have moved.",
		)

	@app.errorhandler(405)
	def handle_method_not_allowed(error):
		del error
		if _wants_json_error():
			return jsonify({"error": "Method not allowed."}), 405
		return _render_error_page(
			405,
			title="That action is not available",
			message="That request is not supported here. Please go back and try again.",
			retry_url=_same_origin_referrer() or url_for("index"),
			retry_label="Go back",
		)

	@app.errorhandler(413)
	def handle_request_too_large(error):
		del error
		if _wants_json_error():
			return (
				jsonify(
					{
						"error": (
							"That upload was too large. Please try a smaller "
							"file or a shorter recording."
						)
					}
				),
				413,
			)
		return _render_error_page(
			413,
			title="That upload was too large",
			message=(
				"The file or recording you sent was too large. Please go back "
				"and try a smaller one."
			),
			retry_url=_same_origin_referrer() or url_for("index"),
			retry_label="Go back and try again",
		)

	@app.errorhandler(500)
	def handle_internal_error(error):
		del error
		if _wants_json_error():
			return jsonify({"error": "Something went wrong. Please try again."}), 500
		return _render_error_page(
			500,
			title="Something went wrong",
			message=(
				"Sorry, something went wrong on our side. Nothing you did "
				"caused this. Please try again in a moment."
			),
			retry_url=_same_origin_referrer(),
			retry_label="Go back and try again",
		)

	@app.get("/healthz")
	def healthz():
		return jsonify({"status": "ok"})

	@app.get("/")
	def index():
		user = current_user()
		if user is not None and user.role == "admin":
			return redirect(url_for("admin_dashboard"), code=303)
		if not app.config["CARIS_AUTH_ENABLED"] or user is not None:
			return redirect(url_for("home"), code=303)
		return render_template(
			"index.html",
		)

	@app.get("/home")
	@login_required
	def home():
		user = current_user()
		if user is not None and user.role == "admin":
			return redirect(url_for("admin_dashboard"), code=303)
		service = app.config["SIMPLE_CHAT_SERVICE"]
		user_id = current_user_id()
		chats = service.list_chats_for_user(user_id)
		pinned_chats = sorted(
			(chat for chat in chats if chat.is_pinned and not chat.is_archived),
			key=lambda chat: (chat.pinned_at or 0, chat.created_at),
			reverse=True,
		)
		standard_chats = sorted(
			(chat for chat in chats if not chat.is_pinned and not chat.is_archived),
			key=lambda chat: (chat.created_at, chat.chat_id),
			reverse=True,
		)
		archived_chats = sorted(
			(chat for chat in chats if chat.is_archived),
			key=lambda chat: (chat.created_at, chat.chat_id),
			reverse=True,
		)
		# Two persistent /home nudges, shown one at a time (neither is the
		# dismissable welcome intro). The onboarding nudge takes precedence: amber
		# while the core survey facts are missing, blue while only optional facts
		# remain (until the user dismisses it), then gone. The email nudge yields
		# until onboarding is complete or dismissed; it disappears once an email is
		# saved. Fast-track accounts in particular start with no email at all.
		#
		# The email nudge is currently commented out of home.html. Its state is
		# still computed here so re-enabling the banner needs no backend change.
		if user is not None:
			onboarding_nudge_state = get_onboarding_progress(
				user_id, observability_tables
			).nudge_state
			show_email_nudge = (
				onboarding_nudge_state is None
				and get_user_email(user_id, observability_tables) is None
			)
		else:
			onboarding_nudge_state = None
			show_email_nudge = False
		return render_template(
			"home.html",
			chats=chats,
			pinned_chats=pinned_chats,
			chat_sections=group_chat_list_by_created_date(standard_chats),
			archived_chat_sections=group_chat_list_by_created_date(archived_chats),
			new_chat_url=url_for("simple_chat", chat_id=new_rag_id()),
			show_home_intro=not bool(session.get(HOME_INTRO_DISMISSED_SESSION_KEY)),
			show_email_nudge=show_email_nudge,
			onboarding_nudge_state=onboarding_nudge_state,
			onboarding_saved=bool(request.args.get("onboarding_saved")),
		)

	@app.post("/home/intro-dismiss")
	@login_required
	def dismiss_home_intro():
		session[HOME_INTRO_DISMISSED_SESSION_KEY] = True
		if request.is_json:
			return jsonify({"status": "ok", "show_home_intro": False})
		return redirect(url_for("home"), code=303)

	@app.route("/onboarding", methods=["GET", "POST"])
	@login_required
	def onboarding():
		user = current_user()
		# Onboarding captures patient context; admin accounts have no patient profile.
		if user is not None and user.role == "admin":
			return redirect(url_for("admin_dashboard"), code=303)
		error: str | None = None
		if request.method == "POST":
			if user is None:
				error = "Authentication is required."
			else:
				form_data = (
					request.get_json(silent=True) if request.is_json else request.form
				)
				try:
					answers = parse_onboarding_answers(form_data or {})
					save_onboarding_answers(user.user_id, answers, observability_tables)
				except OnboardingInputError as exc:
					error = str(exc)
				if error is None:
					if request.is_json:
						progress = get_onboarding_progress(
							user.user_id, observability_tables
						)
						return jsonify(
							{
								"status": "ok",
								"onboarding_nudge_state": progress.nudge_state,
							}
						)
					return redirect(url_for("home", onboarding_saved=1), code=303)
				if request.is_json:
					return jsonify({"error": error}), 400
		# While the gate holds this account here, the page drops the ways back out
		# to a product surface the request cannot reach yet; once the survey has
		# been submitted it is an ordinary edit form reached from the account page.
		return render_template(
			"onboarding.html",
			error=error,
			survey_required=onboarding_gate_active(user, observability_tables),
			language_options=LANGUAGE_OPTIONS,
			education_options=EDUCATION_OPTIONS,
			housing_options=HOUSING_OPTIONS,
			living_with_options=LIVING_WITH_OPTIONS,
			support_options=SUPPORT_OPTIONS,
		)

	@app.post("/onboarding/dismiss")
	@login_required
	def dismiss_onboarding():
		user = current_user()
		if user is None:
			if request.is_json:
				return jsonify({"error": "Authentication is required."}), 400
			return redirect(url_for("home"), code=303)
		# Only patient accounts onboard; ignore the action for admins.
		if user.role == "user":
			try:
				dismiss_onboarding_optional(user.user_id, observability_tables)
			except OnboardingInputError:
				pass
		if request.is_json:
			return jsonify({"status": "ok"})
		return redirect(url_for("home"), code=303)

	@app.route("/account", methods=["GET", "POST"])
	@login_required
	def account():
		user = current_user()
		profile = get_user_profile(user.user_id, observability_tables) if user else None
		password_needs_set = (
			fast_track_password_needs_set(user.user_id, observability_tables)
			if user
			else False
		)
		error: str | None = None
		success: str | None = None
		phone_verification_code: str | None = None

		if request.method == "POST":
			if user is None:
				error = "Authentication is required."
			else:
				form_data = request.get_json(silent=True) if request.is_json else request.form
				form_data = form_data or {}
				if not hasattr(form_data, "get"):
					form_data = {}
				action = form_data.get("action", "password")
				if action == "email":
					email_value = form_data.get("email", "")
					if not isinstance(email_value, str):
						email_value = ""
					try:
						set_user_email(user.user_id, email_value, observability_tables)
						success = "Email saved."
					except AuthInputError as exc:
						error = str(exc)
				elif (
					action == "phone_link_start"
					and user.role == "user"
					and app.config["CARIS_VOICE_ENABLED"]
				):
					phone_value = form_data.get("phone_number", "")
					if not isinstance(phone_value, str):
						phone_value = ""
					try:
						attempt = start_phone_number_link(
							user.user_id,
							phone_value,
							observability_tables,
						)
						phone_verification_code = attempt.verification_code
						caris_phone_number = _configured_caris_phone_number()
						if caris_phone_number:
							success = (
								f"Verification code: {attempt.verification_code}. "
								f"Call {caris_phone_number} from that phone and enter "
								"this code when prompted."
							)
						else:
							success = (
								f"Verification code: {attempt.verification_code}. "
								"Call the CARIS phone number from that phone and enter "
								"this code when prompted."
							)
					except PhoneInputError as exc:
						error = str(exc)
				elif (
					action == "phone_delete"
					and user.role == "user"
					and app.config["CARIS_VOICE_ENABLED"]
				):
					phone_id = form_data.get("phone_id", "")
					if not isinstance(phone_id, str):
						phone_id = ""
					try:
						if delete_user_phone_number(
							user.user_id,
							phone_id,
							observability_tables,
						):
							success = "Phone number removed."
						else:
							error = "Phone number not found."
					except PhoneInputError as exc:
						error = str(exc)
				elif (
					action in {"phone_link_start", "phone_delete"}
					and user.role == "user"
				):
					error = "Phone calling is not enabled."
				elif action == "password":
					new_password = form_data.get("new_password", "")
					confirm_password = form_data.get("confirm_password", "")
					if not isinstance(new_password, str):
						new_password = ""
					if not isinstance(confirm_password, str):
						confirm_password = ""
					if new_password != confirm_password:
						error = "Passwords do not match."
					else:
						try:
							if password_needs_set:
								new_session_generation = set_fast_track_user_password(
									user.user_id,
									new_password,
									observability_tables,
								)
								refresh_authenticated_session(
									user,
									new_session_generation,
								)
								success = "Password set."
							else:
								current_password = form_data.get("current_password", "")
								new_session_generation = change_user_password(
									user.user_id,
									current_password if isinstance(current_password, str) else "",
									new_password,
									observability_tables,
								)
								refresh_authenticated_session(
									user,
									new_session_generation,
								)
								success = "Password changed."
						except AuthInputError as exc:
							error = str(exc)
				else:
					error = "Unknown account action."
				password_needs_set = fast_track_password_needs_set(
					user.user_id,
					observability_tables,
				)
			if request.is_json:
				if error is not None:
					return jsonify({"error": error}), 400
				return jsonify(
					{
						"status": "ok",
						"password_needs_set": password_needs_set,
						"email": (
							get_user_email(user.user_id, observability_tables)
							if user
							else None
						),
						"phone_numbers": [
							{
								"phone_id": phone.phone_id,
								"phone_number_mask": phone.phone_number_mask,
								"verified_at": phone.verified_at.isoformat(),
							}
							for phone in (
								list_user_phone_numbers(
									user.user_id,
									observability_tables,
								)
								if user and user.role == "user"
								else ()
							)
						],
						"caris_phone_number": _configured_caris_phone_number(),
						"phone_verification_code": phone_verification_code,
					}
				)

		email = get_user_email(user.user_id, observability_tables) if user else None
		# Self-service deletion is offered to patient accounts only; admin accounts
		# are managed through backend.users_cli.
		can_delete_account = user is not None and user.role == "user"
		return render_template(
			"account.html",
			profile=profile,
			email=email,
			phone_numbers=(
				list_user_phone_numbers(user.user_id, observability_tables)
				if user and user.role == "user"
				else ()
			),
			password_needs_set=password_needs_set,
			can_delete_account=can_delete_account,
			caris_phone_number=_configured_caris_phone_number(),
			error=error,
			success=success,
		)

	@app.route("/account/memory", methods=["GET", "POST"])
	@login_required
	def account_memory():
		user = current_user()
		if user is None:
			if request.is_json:
				return jsonify({"error": "Authentication is required."}), 400
			return redirect(url_for("login"), code=303)
		if user.role != "user":
			return redirect(url_for("account"), code=303)

		service = app.config["SIMPLE_CHAT_SERVICE"]
		error: str | None = None
		success: str | None = _account_memory_success_message()

		if request.method == "POST":
			success = None
			form_data = request.get_json(silent=True) if request.is_json else request.form
			form_data = form_data or {}
			if not hasattr(form_data, "get"):
				form_data = {}
			action = form_data.get("action", "")
			memory_surface = form_data.get("memory_surface", "")
			memory_id = form_data.get("memory_id", "")
			content = form_data.get("content", "")
			try:
				_apply_account_memory_action(
					user.user_id,
					service,
					action=action,
					memory_surface=memory_surface,
					memory_id=memory_id,
					content=content,
				)
			except GlobalMemoryError as exc:
				error = str(exc)
			else:
				if request.is_json:
					return jsonify({"status": "ok"})
				query_arg = "deleted" if action == "delete" else "updated"
				return redirect(url_for("account_memory", **{query_arg: 1}), code=303)
			if request.is_json:
				return jsonify({"error": error}), 400

		return render_template(
			"account_memory.html",
			error=error,
			success=success,
			memory_sections=_account_memory_sections(user.user_id, service),
		)

	@app.post("/account/delete")
	@login_required
	def delete_account():
		user = current_user()
		if user is None:
			if request.is_json:
				return jsonify({"error": "Authentication is required."}), 400
			return redirect(url_for("login"), code=303)
		if user.role != "user":
			message = "Admin accounts cannot be deleted here."
			if request.is_json:
				return jsonify({"error": message}), 403
			return redirect(url_for("account"), code=303)
		try:
			delete_user_account(user.user_id, observability_tables)
		except AuthInputError as exc:
			if request.is_json:
				return jsonify({"error": str(exc)}), 400
			return redirect(url_for("account"), code=303)
		session.clear()
		if request.is_json:
			return jsonify({"status": "ok", "deleted": True})
		return redirect(url_for("login", account_deleted=1), code=303)

	@app.get("/terms")
	def terms():
		return render_template(
			"legal_document.html",
			document_title="Terms of Service",
			document_markdown=_read_legal_document(TERMS_OF_SERVICE_FILENAME),
		)

	@app.get("/privacy")
	def privacy():
		return render_template(
			"legal_document.html",
			document_title="Privacy Policy",
			document_markdown=_read_legal_document(PRIVACY_POLICY_FILENAME),
		)

	@app.get("/rag/status")
	@admin_required
	def rag_status():
		result = app.config["RAG_INGESTION_RESULT"]
		payload = {
			"status": "ok" if result is not None else "not_initialized",
			"ingestion": asdict(result) if result is not None else None,
		}
		if _prefers_html():
			return render_template("rag_status.html", status_payload=payload)
		return jsonify(payload)

	register_auth_routes(app, observability_tables)
	register_simple_chat_routes(app, app.config["SIMPLE_CHAT_SERVICE"])
	register_phone_call_routes(app, app.config["PHONE_CALL_SERVICE"])

	return app


def _prefers_html() -> bool:
	accept = request.accept_mimetypes
	return (
		accept.accept_html
		and accept["text/html"] >= accept["application/json"]
	)


def _wants_json_error() -> bool:
	if request.is_json:
		return True
	accept = request.accept_mimetypes
	return accept["application/json"] > accept["text/html"]


def _same_origin_referrer() -> str | None:
	referrer = request.referrer
	if not referrer:
		return None
	parts = urlsplit(referrer)
	# Scheme comparison is deliberately omitted: TLS commonly terminates at
	# nginx, so Flask may see HTTP while the browser's same-origin URL is HTTPS.
	if parts.scheme not in {"http", "https"} or parts.netloc != request.host:
		return None
	return referrer


def _render_error_page(
	status_code: int,
	*,
	title: str,
	message: str,
	retry_url: str | None = None,
	retry_label: str = "Try again",
):
	return (
		render_template(
			"error.html",
			status_code=status_code,
			title=title,
			message=message,
			retry_url=retry_url,
			retry_label=retry_label,
		),
		status_code,
	)


def _configured_caris_phone_number() -> str:
	return os.environ.get(ACS_PHONE_NUMBER_ENV, "").strip()


def _account_memory_success_message() -> str | None:
	if request.args.get("updated"):
		return "Memory saved."
	if request.args.get("deleted"):
		return "Memory deleted."
	return None


def _account_memory_sections(user_id: str, service: SimpleChatService) -> list[dict]:
	return [
		{
			"key": "global",
			"title": "Care and recovery memory",
			"description": (
				"Durable details CARIS uses to personalize future recovery chats."
			),
			"memories": _account_memory_items(service.memory_store.load(user_id)),
		},
		{
			"key": "personal",
			"title": "Personal context memory",
			"description": (
				"Low-stakes details CARIS uses for conversational continuity."
			),
			"memories": _account_memory_items(
				service.personal_memory_store.load(user_id)
			),
		},
	]


def _account_memory_items(items: list[GlobalMemoryItem]) -> list[dict[str, object]]:
	return [
		{
			"memory_id": item.memory_id,
			"content": item.content,
			"updated_iso": item.updated_at.isoformat(),
			"updated_label": item.updated_at.astimezone(
				GLOBAL_MEMORY_TIME_ZONE
			).strftime("%Y-%m-%d %H:%M %Z"),
		}
		for item in items
		if item.content != ANCHORED_MEMORY_TOMBSTONE
	]


def _apply_account_memory_action(
	user_id: str,
	service: SimpleChatService,
	*,
	action: object,
	memory_surface: object,
	memory_id: object,
	content: object,
) -> None:
	if action not in {"edit", "delete"}:
		raise GlobalMemoryError("Choose a memory action.")
	if memory_surface == "global":
		store = service.memory_store
		parser = parse_global_memory_updates
		memory_label = "care and recovery memory"
	elif memory_surface == "personal":
		store = service.personal_memory_store
		parser = parse_personal_memory_updates
		memory_label = "personal context memory"
	else:
		raise GlobalMemoryError("Choose a valid memory list.")

	if isinstance(store, PostgresGlobalMemoryStore):
		def _apply(conn) -> None:
			items = [
				GlobalMemoryItem(
					memory_id=row[0],
					content=row[1],
					updated_at=row[2],
					deletable=row[3],
				)
				for row in store.load_in_transaction(conn, user_id)
			]
			updates = _account_memory_validated_updates(
				action=action,
				memory_id=memory_id,
				content=content,
				items=items,
				parser=parser,
				memory_label=memory_label,
			)
			store.apply_updates_in_transaction(conn, user_id, updates)

		run_rag_transaction(_apply)
		return

	items = store.load(user_id)
	updates = _account_memory_validated_updates(
		action=action,
		memory_id=memory_id,
		content=content,
		items=items,
		parser=parser,
		memory_label=memory_label,
	)
	store.apply_updates(user_id, updates)


def _account_memory_validated_updates(
	*,
	action: object,
	memory_id: object,
	content: object,
	items: list[GlobalMemoryItem],
	parser: Callable[[object], tuple[GlobalMemoryUpdate, ...]],
	memory_label: str,
) -> tuple[GlobalMemoryUpdate, ...]:
	if not isinstance(memory_id, str):
		raise GlobalMemoryError("Memory item not found.")

	visible_ids = {
		item.memory_id
		for item in items
		if item.content != ANCHORED_MEMORY_TOMBSTONE
	}
	if memory_id not in visible_ids:
		raise GlobalMemoryError("Memory item not found.")

	operation = "upd" if action == "edit" else "del"
	update_key = f"{memory_id}__{operation}"
	if action == "edit":
		if not isinstance(content, str) or not " ".join(content.split()).strip():
			raise GlobalMemoryError("Memory text is required.")
		update_payload = {update_key: content}
	else:
		update_payload = {update_key: ""}
	updates = parser(update_payload)
	validate_memory_updates_against_items(
		updates,
		items,
		memory_label=memory_label,
	)
	return updates


def _read_legal_document(filename: str) -> str:
	# Read the Terms of Service / Privacy Policy Markdown straight from terms/ on
	# each request (no caching, per policies/cache.md) so edits to the prose are
	# picked up without a restart. The {{CONTACT_EMAIL}} token is substituted here
	# so the contact address stays single-sourced in config.CONTACT_EMAIL.
	repo_root = Path(__file__).resolve().parents[1]
	text = (repo_root / TERMS_DIR / filename).read_text(encoding="utf-8")
	return text.replace(CONTACT_EMAIL_TOKEN, CONTACT_EMAIL)


def run_rag_setup() -> RagIngestionResult:
	logger.info("Starting RAG setup")
	import _env  # noqa: F401

	result = ingest_rag_documents()
	initialize_observability_schema()
	backfilled_onboarding_rows = backfill_fixed_hospital_onboarding_memory()
	if backfilled_onboarding_rows:
		logger.info(
			"Backfilled fixed hospital onboarding memory: rows=%s",
			backfilled_onboarding_rows,
		)
	logger.info(
		"Finished RAG setup: configured=%s reused=%s prepared=%s",
		result.configured_count,
		result.reused_count,
		result.prepared_count,
	)
	return result


def sanity_check_rag_database(
	rag_docs_dir: str | Path = DEFAULT_RAG_DOCS_DIR,
	tables: RagTableNames = DEFAULT_RAG_TABLES,
) -> RagDatabaseSanityCheckResult:
	logger.info("Starting final RAG database sanity check")
	tables.validate()
	expected_documents = _load_expected_rag_documents(rag_docs_dir)
	actual_documents = _load_actual_rag_documents(tables)
	try:
		_validate_rag_database_documents(expected_documents, actual_documents)
	except Exception as exc:
		try_write_rag_log(
			"ERROR",
			"sanity_check.failed",
			{
				"rag_docs_dir": str(rag_docs_dir),
				"expected_documents": len(expected_documents),
				"actual_documents": len(actual_documents),
				"exception_type": type(exc).__name__,
				"exception_message": str(exc),
			},
			tables=tables,
			source=__name__,
		)
		raise

	result = RagDatabaseSanityCheckResult(
		expected_documents=len(expected_documents),
		actual_documents=len(actual_documents),
		total_chunks=sum(document.chunk_count for document in actual_documents),
		total_embeddings=sum(document.embedding_count for document in actual_documents),
	)
	logger.info(
		"Finished final RAG database sanity check: documents=%s chunks=%s embeddings=%s",
		result.actual_documents,
		result.total_chunks,
		result.total_embeddings,
	)
	try_write_rag_log(
		"INFO",
		"sanity_check.finished",
		asdict(result),
		tables=tables,
		source=__name__,
	)
	return result

def _register_pillow_heif() -> None:
	"""Make PIL able to decode HEIF/HEIC streams embedded in PDFs.

	OpenAI Responses' `input_image` does not accept HEIF directly, so we still
	re-encode to PNG via PIL in `_display_compatible_image_bytes`. But PIL only
	recognizes HEIF after `pillow_heif.register_heif_opener()` is called once at
	process startup. Failure to import is non-fatal because most PDFs do not
	contain HEIF/HEIC image streams.
	"""
	try:
		import pillow_heif  # type: ignore[import-not-found]

		pillow_heif.register_heif_opener()
		logger.info("Registered pillow_heif PIL opener for HEIF/HEIC support")
	except Exception:
		logger.warning("pillow_heif unavailable; HEIF/HEIC PDF images will not decode")


# Operand for the assertion self-probe in `assertions_enabled`. It is always
# False, but it is declared as a module-level `bool` instead of being inlined as
# a literal `assert False` so static type checkers do not treat the
# assertions-stripped fall-through as unreachable dead code.
_ASSERT_PROBE_FALSE: bool = False


def assertions_enabled() -> bool:
	"""Empirically report whether `assert` statements execute in this interpreter.

	Returns ``True`` under a normal interpreter and ``False`` when Python runs
	with ``-O`` / ``-OO`` (or ``PYTHONOPTIMIZE``), which strips every ``assert``
	from the compiled bytecode. The check probes the actual runtime behavior
	rather than only reading ``__debug__`` / ``sys.flags.optimize`` so the guard
	verifies the exact property CARIS relies on.
	"""
	try:
		assert _ASSERT_PROBE_FALSE, "CARIS assertion self-probe"
	except AssertionError:
		return True
	return False


def ensure_assertions_enabled() -> None:
	"""Fail fast if Python assertions are stripped (``-O`` / ``-OO``).

	CARIS treats ``assert`` as a load-bearing runtime check in places (for example
	type-narrowing guards), so silently running with assertions disabled could
	mask real failures instead of surfacing them. Refuse to start in that mode.
	"""
	if not assertions_enabled():
		raise EntrypointConfigError(
			"CARIS refuses to start with Python assertions disabled. Detected an "
			f"optimized interpreter (sys.flags.optimize={sys.flags.optimize}, "
			f"__debug__={__debug__}); -O/-OO strip 'assert' statements. Re-run "
			"without -O/-OO and unset PYTHONOPTIMIZE."
		)


def main() -> int:
	ensure_assertions_enabled()
	configure_logging()
	_register_pillow_heif()
	logger.info("Starting CARIS backend")
	try:
		rag_ingestion_result = run_rag_setup()
		sanity_check_rag_database()
		settings = load_server_settings()
		app = create_app(rag_ingestion_result)
		app = _mount_redteam(app)
		logger.info(
			"Starting Waitress server: host=%s port=%s threads=%s",
			settings.host,
			settings.port,
			settings.threads,
		)
		serve(
			app,
			host=settings.host,
			port=settings.port,
			threads=settings.threads,
			max_request_body_size=MAX_REQUEST_BODY_BYTES,
			max_request_header_size=MAX_REQUEST_HEADER_BYTES,
		)
	except Exception:
		logger.exception("CARIS backend failed")
		raise
	return 0


def _mount_redteam(app: Flask) -> Flask | DispatcherMiddleware:
	"""Mount the separate red-team annotation component at /redteam (default on).

	The component is a distinct top-level WSGI app served on the same port via
	Werkzeug DispatcherMiddleware. It shares the product signing key so a
	logged-in admin is recognised through the product session; grader logins use
	a distinct session key. If the component is absent or fails to load, the
	product surface is served unaffected. Set CARIS_REDTEAM_ENABLED to a false
	value to disable it.
	"""
	try:
		from redteam.config import ENABLED_DEFAULT, ENABLED_ENV, MOUNT_PREFIX
	except Exception:
		logger.exception("Red-team component is unavailable; serving product only")
		return app
	# Outside the try: a malformed flag value is a configuration error the
	# operator must see, not a reason to silently serve without the component.
	if not _read_bool_env(ENABLED_ENV, ENABLED_DEFAULT):
		return app
	try:
		from redteam.app import create_redteam_app

		redteam_app = create_redteam_app(
			secret_key=app.secret_key,
			observability_tables=app.config.get("CARIS_OBSERVABILITY_TABLES"),
		)
	except Exception:
		logger.exception("Failed to mount the red-team component; serving product only")
		return app
	logger.info("Mounting red-team annotation component at %s", MOUNT_PREFIX)
	return DispatcherMiddleware(app, {MOUNT_PREFIX: redteam_app})


def _read_int_env(env_var: str, default: int) -> int:
	raw_value = os.environ.get(env_var)
	if raw_value is None or not raw_value.strip():
		return default
	try:
		value = int(raw_value)
	except ValueError as exc:
		raise EntrypointConfigError(f"{env_var} must be an integer") from exc
	if value < 1:
		raise EntrypointConfigError(f"{env_var} must be at least 1")
	return value


def _read_bool_env(env_var: str, default: bool) -> bool:
	raw_value = os.environ.get(env_var)
	if raw_value is None or not raw_value.strip():
		return default
	normalized = raw_value.strip().lower()
	if normalized in {"1", "true", "yes", "on"}:
		return True
	if normalized in {"0", "false", "no", "off"}:
		return False
	raise EntrypointConfigError(f"{env_var} must be true or false")


def _load_expected_rag_documents(
	rag_docs_dir: str | Path,
) -> tuple[_ExpectedRagDocument, ...]:
	return tuple(
		_ExpectedRagDocument(
			name=entry.name,
			filename=entry.filename,
			content_hash=hash_bytes(entry.source_path.read_bytes()),
		)
		for entry in load_manifest(rag_docs_dir)
	)


def _load_actual_rag_documents(
	tables: RagTableNames,
) -> tuple[_ActualRagDocument, ...]:
	def _load(conn):
		return conn.execute(
			sql.SQL(
				"""
				WITH chunk_embedding_counts AS (
					SELECT
						dc.dc_id,
						dc.source_doc_id,
						dc.augmented_generation_completed,
						count(dce.dce_id) AS embedding_count,
						count(dce.dce_id) FILTER (WHERE dce.typ = 'direct') AS direct_count,
						count(dce.dce_id) FILTER (
							WHERE dce.typ IN ('qa', 'completion')
						) AS augmented_count
					FROM {} dc
					LEFT JOIN {} dce ON dce.source_dc_id = dc.dc_id
					GROUP BY
						dc.dc_id,
						dc.source_doc_id,
						dc.augmented_generation_completed
				)
				SELECT
					d.name,
					d.filename,
					d.content_hash,
					d.extractor_slug,
					d.emb_mod_slug,
					count(cec.dc_id) AS chunk_count,
					coalesce(sum(cec.embedding_count), 0) AS embedding_count,
					count(cec.dc_id) FILTER (WHERE cec.direct_count <> 1)
						AS chunks_with_invalid_direct_count,
					count(cec.dc_id) FILTER (
						WHERE cec.augmented_generation_completed IS NOT true
					) AS chunks_with_incomplete_augmented_generation_count,
					count(cec.dc_id) FILTER (
						WHERE cec.augmented_count < 1
					) AS chunks_without_augmented_embeddings_count
				FROM {} d
				LEFT JOIN chunk_embedding_counts cec ON cec.source_doc_id = d.doc_id
				WHERE d.deleted_at IS NULL
				GROUP BY
					d.doc_id,
					d.name,
					d.filename,
					d.content_hash,
					d.extractor_slug,
					d.emb_mod_slug
				ORDER BY d.name, d.filename
				"""
			).format(
				sql.Identifier(tables.document_chunks),
				sql.Identifier(tables.document_chunk_embeddings),
				sql.Identifier(tables.documents),
			)
		).fetchall()

	rows = run_rag_transaction(_load)

	return tuple(
		_ActualRagDocument(
			name=row[0],
			filename=row[1],
			content_hash=row[2],
			extractor_slug=row[3],
			emb_mod_slug=row[4],
			chunk_count=int(row[5]),
			embedding_count=int(row[6]),
			chunks_with_invalid_direct_count=int(row[7]),
			chunks_with_incomplete_augmented_generation_count=int(row[8]),
			chunks_without_augmented_embeddings_count=int(row[9]),
		)
		for row in rows
	)


def _validate_rag_database_documents(
	expected_documents: tuple[_ExpectedRagDocument, ...],
	actual_documents: tuple[_ActualRagDocument, ...],
) -> None:
	expected_by_pair = {
		(document.name, document.filename): document
		for document in expected_documents
	}
	actual_by_pair = {
		(document.name, document.filename): document
		for document in actual_documents
	}
	errors: list[str] = []

	if len(actual_by_pair) != len(actual_documents):
		errors.append("Duplicate RAG document rows are present")

	missing_pairs = set(expected_by_pair) - set(actual_by_pair)
	unexpected_pairs = set(actual_by_pair) - set(expected_by_pair)
	if missing_pairs:
		errors.append(f"Missing RAG document rows: {_format_pairs(missing_pairs)}")
	if unexpected_pairs:
		errors.append(f"Unexpected RAG document rows: {_format_pairs(unexpected_pairs)}")

	for pair, expected_document in expected_by_pair.items():
		actual_document = actual_by_pair.get(pair)
		if actual_document is None:
			continue
		if actual_document.content_hash != expected_document.content_hash:
			errors.append(f"RAG document hash mismatch: {_format_pair(pair)}")
		if actual_document.extractor_slug != EXTRACTOR_SLUG:
			errors.append(f"RAG document extractor slug mismatch: {_format_pair(pair)}")
		if actual_document.emb_mod_slug != EMBEDDING_MODEL_SLUG:
			errors.append(f"RAG document embedding model mismatch: {_format_pair(pair)}")
		if actual_document.chunk_count < 1:
			errors.append(f"RAG document has no chunks: {_format_pair(pair)}")
		if actual_document.chunks_with_invalid_direct_count != 0:
			errors.append(
				"RAG document has chunks without exactly one direct embedding: "
				f"{_format_pair(pair)}"
			)
		if actual_document.chunks_with_incomplete_augmented_generation_count != 0:
			errors.append(
				"RAG document has chunks without completed augmented generation: "
				f"{_format_pair(pair)}"
			)
		if actual_document.chunks_without_augmented_embeddings_count != 0:
			errors.append(
				"RAG document has chunks without a QA or completion embedding: "
				f"{_format_pair(pair)}"
			)

	if errors:
		for error in errors:
			logger.error("RAG database sanity check failed: %s", error)
		raise RagDatabaseSanityCheckError("; ".join(errors))


def _format_pairs(pairs: set[tuple[str, str]]) -> str:
	return ", ".join(_format_pair(pair) for pair in sorted(pairs))


def _format_pair(pair: tuple[str, str]) -> str:
	name, filename = pair
	return f"{name!r} ({filename!r})"


if __name__ == "__main__":
	raise SystemExit(main())
