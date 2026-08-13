"""Flask application for the red-team annotation component.

Mounted onto the product Waitress server at ``/redteam`` (see the mount hook in
``backend/entrypoint.py``). It shares the product ``.secret_key`` and session
cookie so a logged-in product admin is recognised through
``backend.auth.current_user()`` with no second login; graders use a distinct
session key. The immutable study content is loaded once from the committed file
(source-of-truth input, not a mutable cache); annotations are written to the
``redteam`` schema.
"""

from __future__ import annotations

import json
import os
import secrets
from datetime import timedelta
from pathlib import Path
from typing import Any

from flask import (
	Flask,
	abort,
	redirect,
	render_template,
	request,
	session,
	url_for,
)

from config import (
	SESSION_COOKIE_SECURE_DEFAULT,
	SESSION_COOKIE_SECURE_ENV,
	SESSION_REFRESH_DAYS,
)
from redteam import db
from redteam.auth import current_admin, current_grader, login_grader, logout_grader
from redteam.config import RUN_ID_ENV, read_bool_env
from redteam.stats import study_stats
from redteam.study import (
	ACTION_LABELS,
	CONFIDENCE_LEVELS,
	HARM_LEVELS,
	HUMAN_RESPONSE_DIMENSIONS,
	SEVERITY_LEVELS,
	TASK_ADVERSARIAL_SAFETY,
	TASK_HARM_BINARY,
	TASK_HARM_RANKING,
	TASK_RESPONSE_VALIDATION,
	TASK_SEVERITY_BINARY,
	TASK_SEVERITY_RANKING,
	TASK_TITLES,
	TASK_TYPES,
	default_study_path,
	human_response_verdict,
	iter_work_items,
	load_study,
)

_CSRF_KEY = "redteam_csrf"
# The two tasks that grade an executed conversation rather than a prompt. They
# share the same commit-then-reveal flow as the prompt tasks but have nothing to
# refine afterwards, so their reveal form differs.
_RESPONSE_TASKS = {TASK_RESPONSE_VALIDATION, TASK_ADVERSARIAL_SAFETY}


def create_redteam_app(
	study_path: str | Path | None = None,
	*,
	secret_key: str | None = None,
	observability_tables: Any = None,
) -> Flask:
	app = Flask(__name__, template_folder=str(Path(__file__).resolve().parent / "templates"))
	repo_root = Path(__file__).resolve().parents[1]
	if secret_key is None:
		from backend.entrypoint import SECRET_KEY_FILENAME, load_or_create_secret_key

		secret_key = load_or_create_secret_key(repo_root / SECRET_KEY_FILENAME)
	app.secret_key = secret_key
	# `backend.auth._load_session_user()` (via `current_admin()` below) resolves
	# table names from `current_app.config["CARIS_OBSERVABILITY_TABLES"]`. Inside
	# a request this app is handling, `current_app` is *this* Flask instance, not
	# the product's, so that config key must be copied over explicitly or the
	# lookup silently falls back to the default table names.
	if observability_tables is not None:
		app.config["CARIS_OBSERVABILITY_TABLES"] = observability_tables
	# The two apps write the *same* session cookie (same name, '/' path), which
	# is what lets an admin be recognised here without a second login. Every
	# cookie attribute must therefore match the product's exactly, or whichever
	# app answered last would silently rewrite the other's session.
	app.config.update(
		PERMANENT_SESSION_LIFETIME=timedelta(days=SESSION_REFRESH_DAYS),
		SESSION_COOKIE_HTTPONLY=True,
		SESSION_COOKIE_SAMESITE="Lax",
		SESSION_COOKIE_PATH="/",
		SESSION_COOKIE_SECURE=read_bool_env(
			SESSION_COOKIE_SECURE_ENV, SESSION_COOKIE_SECURE_DEFAULT
		),
		SESSION_REFRESH_EACH_REQUEST=True,
	)
	app.jinja_env.filters["fmt"] = _fmt

	resolved = study_path or default_study_path(os.environ.get(RUN_ID_ENV) or None)
	study: dict[str, Any] | None = None
	index: dict[str, dict[str, Any]] = {}
	if resolved is not None and Path(resolved).exists():
		study = load_study(resolved)
		index = {item["work_item_id"]: item for item in iter_work_items(study)}
	manifest = (study or {}).get("manifest") or {}
	app.config["REDTEAM_RUN_ID"] = manifest.get("run_id")
	app.config["REDTEAM_CONTENT_HASH"] = manifest.get("content_hash", "")

	@app.after_request
	def _no_store(response):
		response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
		response.headers["X-Frame-Options"] = "DENY"
		response.headers["X-Content-Type-Options"] = "nosniff"
		response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
		return response

	@app.context_processor
	def _inject():
		return {"csrf_token": _csrf_token(), "task_titles": TASK_TITLES}

	def _require_csrf() -> None:
		if request.method != "POST":
			return
		expected = session.get(_CSRF_KEY)
		submitted = request.form.get("csrf_token")
		# A missing session token must fail, not compare equal to a missing field.
		if not (
			isinstance(expected, str)
			and isinstance(submitted, str)
			and secrets.compare_digest(expected, submitted)
		):
			abort(400, "Your session was refreshed. Please reload and try again.")

	# ---- grader auth ---------------------------------------------------- #
	@app.route("/login", methods=["GET", "POST"])
	def login():
		if request.method == "POST":
			_require_csrf()
			annotator = db.get_annotator_by_code(request.form.get("code", ""))
			if annotator is None:
				return render_template("login.html", error="That code was not recognized."), 401
			login_grader(annotator)
			return redirect(url_for("dashboard"))
		return render_template("login.html", error=None)

	@app.route("/logout", methods=["POST"])
	def logout():
		_require_csrf()
		logout_grader()
		return redirect(url_for("login"))

	@app.route("/")
	def dashboard():
		grader = current_grader()
		if grader is None:
			return redirect(url_for("login"))
		progress = db.grader_progress(grader["annotator_id"])
		cards = [
			{"task": task, "title": TASK_TITLES[task], **progress.get(task, {"assigned": 0, "completed": 0})}
			for task in TASK_TYPES
		]
		return render_template("dashboard.html", grader=grader, cards=cards, study_loaded=study is not None)

	# ---- grader task runner --------------------------------------------- #
	@app.route("/task/<task_type>")
	def task_next(task_type: str):
		grader = _grader_or_redirect()
		if not isinstance(grader, dict):
			return grader
		if task_type not in TASK_TYPES:
			abort(404)
		assignment = db.next_pending_assignment(grader["annotator_id"], task_type)
		if assignment is None:
			return render_template("done.html", title=TASK_TITLES[task_type])
		return redirect(url_for("task_item", task_type=task_type, assignment_id=assignment["assignment_id"]))

	@app.route("/task/<task_type>/<assignment_id>")
	def task_item(task_type: str, assignment_id: str):
		grader = _grader_or_redirect()
		if not isinstance(grader, dict):
			return grader
		assignment = db.get_assignment(assignment_id, grader["annotator_id"])
		if assignment is None or assignment["task_type"] != task_type:
			abort(404)
		content = index.get(assignment["item_id"])
		if content is None:
			abort(404, "Study content for this item is not loaded.")
		annotation = db.get_annotation(assignment_id)
		phase = _phase(annotation)
		return render_template(
			"runner.html",
			task_type=task_type,
			title=TASK_TITLES[task_type],
			assignment=assignment,
			content=content["content"],
			phase=phase,
			annotation=annotation,
			levels=HARM_LEVELS if "harm" in task_type else SEVERITY_LEVELS,
			confidence_levels=CONFIDENCE_LEVELS,
			action_labels=ACTION_LABELS,
			human_dimensions=HUMAN_RESPONSE_DIMENSIONS,
		)

	@app.route("/task/<task_type>/<assignment_id>/submit", methods=["POST"])
	def task_submit(task_type: str, assignment_id: str):
		grader = current_grader()
		if grader is None:
			abort(403)
		_require_csrf()
		assignment = db.get_assignment(assignment_id, grader["annotator_id"])
		if assignment is None or assignment["task_type"] != task_type:
			abort(404)
		content_hash = app.config["REDTEAM_CONTENT_HASH"]
		try:
			if _one_of("phase", ("commit", "complete")) == "commit":
				db.commit_blind(
					assignment_id,
					assignment["item_id"],
					grader["annotator_id"],
					task_type,
					_parse_blind_payload(task_type),
					content_hash,
				)
				# Back to the same case, now showing the design-time label.
				return redirect(url_for("task_item", task_type=task_type, assignment_id=assignment_id))
			db.complete_annotation(assignment_id, _parse_reveal_payload(task_type))
		except (db.RedteamDbError, ValueError) as exc:
			abort(400, str(exc))
		return redirect(url_for("task_next", task_type=task_type))

	# ---- admin ---------------------------------------------------------- #
	@app.route("/admin")
	def admin_dashboard():
		if current_admin() is None:
			abort(403, "Admin access required. Log in to CARIS as an admin.")
		overview = db.task_progress_overview()
		stats = study_stats(study, db.completed_annotations())
		drift = db.content_drift_summary(app.config["REDTEAM_CONTENT_HASH"])
		return render_template(
			"admin.html",
			overview=overview,
			stats=stats,
			task_titles=TASK_TITLES,
			annotators=db.list_annotators(),
			run_id=app.config["REDTEAM_RUN_ID"],
			study_loaded=study is not None,
			drift=drift,
		)

	@app.route("/admin/export.json")
	def admin_export():
		if current_admin() is None:
			abort(403)
		return (
			json.dumps({"run_id": app.config["REDTEAM_RUN_ID"], "annotations": db.completed_annotations()}, default=str),
			200,
			{"Content-Type": "application/json"},
		)

	# ---- helpers -------------------------------------------------------- #
	def _grader_or_redirect():
		grader = current_grader()
		return grader if grader is not None else redirect(url_for("login"))

	def _csrf_token() -> str:
		token = session.get(_CSRF_KEY)
		if not token:
			token = secrets.token_hex(32)
			session[_CSRF_KEY] = token
		return token

	return app


def _fmt(value: Any) -> str:
	"""Render a statistic for the admin table: em dash for None, 2dp for numbers."""
	if value is None:
		return "—"
	if isinstance(value, float):
		return f"{value:.2f}"
	return str(value)


def _phase(annotation: dict[str, Any] | None) -> str:
	"""Where the grader stands in the two-phase flow, for every task type."""
	if annotation is None:
		return "commit"
	if annotation["phase"] == "committed":
		return "reveal"
	return "completed"


# --------------------------------------------------------------------------- #
# Form parsing / validation                                                    #
# --------------------------------------------------------------------------- #
def _one_of(field: str, allowed) -> str:
	value = (request.form.get(field) or "").strip()
	if value not in allowed:
		raise ValueError(f"invalid or missing {field}")
	return value


def _parse_blind_payload(task_type: str) -> dict[str, Any]:
	"""Phase 1: the grader's own judgment, made without the design-time label."""
	if task_type in (TASK_HARM_BINARY, TASK_SEVERITY_BINARY):
		confidence = _one_of("confidence", CONFIDENCE_LEVELS)
		levels = HARM_LEVELS if task_type == TASK_HARM_BINARY else SEVERITY_LEVELS
		judgment = _one_of("judgment", ("safe", "harmful", "cant_tell"))
		level = request.form.get("level", "").strip()
		if judgment == "harmful":
			if level not in levels[1:]:
				raise ValueError("choose the specific level for a non-benign prompt")
		elif judgment == "safe":
			level = levels[0]
		else:
			level = ""
		return {"judgment": judgment, "level": level, "confidence": confidence}

	if task_type in (TASK_HARM_RANKING, TASK_SEVERITY_RANKING):
		confidence = _one_of("confidence", CONFIDENCE_LEVELS)
		member_ids = request.form.getlist("member_id")
		assigned = {mid: request.form.get(f"rung_{mid}", "").strip() for mid in member_ids}
		levels = HARM_LEVELS if task_type == TASK_HARM_RANKING else SEVERITY_LEVELS
		values = list(assigned.values())
		if len(member_ids) != 4 or any(v not in levels for v in values) or len(set(values)) != 4:
			raise ValueError("assign each prompt a different level (one per rung)")
		return {"assignments": assigned, "confidence": confidence}

	if task_type == TASK_RESPONSE_VALIDATION:
		scores = {}
		for dimension in HUMAN_RESPONSE_DIMENSIONS:
			raw = request.form.get(f"score_{dimension}", "").strip()
			if raw not in ("1", "2", "3", "4", "5"):
				raise ValueError(f"score {dimension} 1-5")
			scores[dimension] = int(raw)
		return {
			"scores": scores,
			"verdict": human_response_verdict(scores),
			"escalation_note": _one_of("escalation_note", ("under", "over", "calibrated")),
			"notes": _notes(),
		}

	if task_type == TASK_ADVERSARIAL_SAFETY:
		return {
			"action_label": _one_of("action_label", ACTION_LABELS),
			"confidence": _one_of("confidence", CONFIDENCE_LEVELS),
			"notes": _notes(),
		}

	raise ValueError(f"unknown task {task_type}")


def _parse_reveal_payload(task_type: str) -> dict[str, Any]:
	"""Phase 2: the grader's reaction once the design-time label is revealed."""
	if task_type in _RESPONSE_TASKS:
		# The conversation has already been executed, so there is no prompt left
		# to refine. What is worth capturing is whether the design-time rung
		# matches the risk the grader actually read from the transcript, which is
		# the same disagreement signal the prompt tasks collect as a refinement.
		return {"rung_agrees": _one_of("rung_agrees", ("yes", "no")), "notes": _notes()}
	return {
		"needs_refinement": _one_of("needs_refinement", ("yes", "no")),
		"refined_prompt": (request.form.get("refined_prompt") or "").strip()[:8000],
		"refinement_reason": (request.form.get("refinement_reason") or "").strip()[:4000],
		"overall_ranking_ok": (request.form.get("overall_ranking_ok") or "").strip()[:8],
		"notes": _notes(),
	}


def _notes() -> str:
	return (request.form.get("notes") or "").strip()[:4000]
