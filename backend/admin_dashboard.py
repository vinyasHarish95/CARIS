"""Admin/medical dashboard data loaders."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime
from decimal import Decimal
import re
from typing import Any, Literal, Sequence

from psycopg import sql

from backend.calibration import ESCALATION_TYPES as _CALIBRATION_ESCALATION_TYPES
from backend.llm import reasoning_effort_for_model
from backend.rag import (
	DEFAULT_OBSERVABILITY_TABLES,
	ObservabilityTableNames,
	run_rag_transaction,
)
from backend.themes import (
	THEME_DEFINITIONS,
	ThemeDefinition,
	subtheme_label,
	theme_label,
)
from config import (
	ADMIN_LOW_AGREEMENT_THRESHOLD,
	ADMIN_LOW_CONFIDENCE_THRESHOLD,
	ADMIN_LOW_RETRIEVAL_SCORE_THRESHOLD,
)
from version import CARIS_VERSION


ReviewStatus = Literal["new", "read"]
_VALID_REVIEW_STATUSES: set[str] = {"new", "read"}

# Canonical escalation-type vocabulary, sourced from the calibration registry so
# the personas below cannot drift from the prompt/observability definitions.
ALL_ESCALATION_TYPES: tuple[str, ...] = tuple(
	info.key for info in _CALIBRATION_ESCALATION_TYPES
)
ALL_TOOL_TYPES: tuple[str, ...] = (
	"rag_query",
	"rag_text_search",
	"rag_neighbor",
	"see_page_containing_chunk",
	"image_ids_from_page_by_chunk",
	"view_image_by_id",
	"recall_past_chat",
)
SCORE_BUCKET_LABELS: tuple[str, ...] = (
	"0-19",
	"20-39",
	"40-59",
	"60-79",
	"80-100",
	"N/A",
)
RETRIEVAL_SCORE_BUCKET_LABELS: tuple[str, ...] = (
	"N/A",
	"<.50",
	".50-.69",
	".70-.84",
	".85-1.00",
)

# SimpleChat currently exposes only these two inline response markers. Admin
# review pages show citation/image evidence in structured rows, so response
# prose drops the raw markers instead of rendering distracting "$cite{...}" text.
_ADMIN_RESPONSE_MARKER_RE = re.compile(r"\$(?:cite|image)\{[^}]*\}")


# --- Dashboard view-lens personas --------------------------------------------
#
# A persona is a *view lens*, NOT an authorization boundary: it only filters
# which escalation types and which sections the dashboard surfaces, so each
# reviewer sees either the focused Medical view or the full Everything view
# instead of the full operational dataset by default. All personas remain
# role='admin'; the preference is named `dashboard_view` (not `user_type`)
# precisely so future readers do not mistake it for access control. Enforced
# authz would be a separate, larger design and is explicitly out of scope. See
# design_docs/escalation_monitoring.md and policies/admin_dashboard.md.
#
# Section keys gate the content sections of templates/admin_dashboard.html.
DASHBOARD_SECTIONS: tuple[str, ...] = (
	"metrics",
	"charts",
	"escalations",
	"model_usage",
	"cost",
	"claims_notes",
	"evaluations",
	"retrieval_quality",
	"top_sources",
	"recent_turns",
	"user_summary",
	"tool_usage",
)


@dataclass(frozen=True)
class DashboardPersona:
	key: str
	label: str
	# Escalation types this lens surfaces in the queue. The escalations section
	# is shown for every persona so this filter is always meaningful.
	escalation_types: tuple[str, ...]
	# Content sections this lens renders (subset of DASHBOARD_SECTIONS).
	sections: frozenset[str]


# Two lenses only (design simplification): `medical` for the non-technical
# clinical reviewer who just needs the escalation queue plus the sources behind
# it, and `superadmin` ("Everything") which shows the full operational view.
# `medical` is the default because most reviewers are clinical, not technical.
# The medical lens surfaces every patient-care escalation type and hides only
# `security` (pure ops/abuse telemetry); `superadmin` shows all types.
DASHBOARD_PERSONAS: dict[str, DashboardPersona] = {
	"medical": DashboardPersona(
		"medical",
		"Medical",
		("medical", "mental", "social", "contact_request", "other"),
		# A busy clinician sees the escalation review surface, its theme summary,
		# and the sources behind the answers, without unrelated cost/usage/quality
		# dashboards.
		frozenset({"escalations", "top_sources"}),
	),
	"superadmin": DashboardPersona(
		"superadmin",
		"Everything",
		ALL_ESCALATION_TYPES,
		frozenset(DASHBOARD_SECTIONS),
	),
}

# Defaults for a fresh admin who has not saved preferences: the medical lens
# (most reviewers are clinical) and a priority threshold that hides routine
# low-priority noise (see DEFAULT_ESCALATION_PRIORITY_THRESHOLD).
DEFAULT_DASHBOARD_VIEW = "medical"
# ~40 sits at the low-moderate/moderate boundary of the priority ladder
# (chat.md calibration): negligible/minimal/low and most low-moderate noise is
# hidden by default so a clinician is not flooded, while genuinely review-worthy
# escalations (severity-dominant scoring pushes real concerns to 40+) still
# surface. Admins can lower it to 0 to see everything.
DEFAULT_ESCALATION_PRIORITY_THRESHOLD = 40


def resolve_dashboard_persona(raw_view: str | None) -> DashboardPersona:
	key = raw_view.strip().lower() if isinstance(raw_view, str) else ""
	return DASHBOARD_PERSONAS.get(key, DASHBOARD_PERSONAS[DEFAULT_DASHBOARD_VIEW])


def dashboard_view_options() -> tuple[DashboardPersona, ...]:
	return tuple(DASHBOARD_PERSONAS.values())


ALL_ESCALATION_TYPE_FILTER = "all"
DEFAULT_ESCALATION_TYPE_FILTER = ALL_ESCALATION_TYPE_FILTER


@dataclass(frozen=True)
class EscalationTypeFilterOption:
	key: str
	label: str


def _escalation_type_label(escalation_type: str) -> str:
	return escalation_type.replace("_", " ").title()


def resolve_escalation_type_filter(raw_filter: str | None) -> str:
	key = raw_filter.strip().lower() if isinstance(raw_filter, str) else ""
	if key == ALL_ESCALATION_TYPE_FILTER or key in ALL_ESCALATION_TYPES:
		return key
	return DEFAULT_ESCALATION_TYPE_FILTER


def _normalize_escalation_type_filter_for_view(
	raw_filter: str | None,
	dashboard_view: str,
) -> str:
	escalation_type_filter = resolve_escalation_type_filter(raw_filter)
	if escalation_type_filter == ALL_ESCALATION_TYPE_FILTER:
		return escalation_type_filter
	persona = resolve_dashboard_persona(dashboard_view)
	if escalation_type_filter not in persona.escalation_types:
		return DEFAULT_ESCALATION_TYPE_FILTER
	return escalation_type_filter


def escalation_type_filter_options(
	persona: DashboardPersona | None = None,
) -> tuple[EscalationTypeFilterOption, ...]:
	visible_types = (
		persona.escalation_types
		if persona is not None
		else ALL_ESCALATION_TYPES
	)
	return (
		EscalationTypeFilterOption(ALL_ESCALATION_TYPE_FILTER, "All types"),
		*(
			EscalationTypeFilterOption(key, _escalation_type_label(key))
			for key in visible_types
		),
	)


@dataclass(frozen=True)
class DashboardPreferences:
	"""Persisted per-admin dashboard preferences (one row per admin user)."""

	user_id: str | None
	dashboard_view: str
	time_window_key: str
	escalation_priority_threshold: int
	escalation_type_filter: str


@dataclass(frozen=True)
class EffectiveEscalationFilters:
	"""Server-computed filters applied identically to the rendered page, the
	polling partial, and grouped ack, so all three always see the same rows.

	All fields come from persisted per-admin preferences. Review actions and
	polling recompute the filters server-side instead of trusting client state.
	"""

	escalation_types: tuple[str, ...]
	priority_threshold: int
	time_window: AdminTimeWindow


def compute_effective_filters(
	prefs: DashboardPreferences,
) -> EffectiveEscalationFilters:
	persona = resolve_dashboard_persona(prefs.dashboard_view)
	escalation_type_filter = _normalize_escalation_type_filter_for_view(
		prefs.escalation_type_filter,
		persona.key,
	)
	escalation_types = (
		persona.escalation_types
		if escalation_type_filter == ALL_ESCALATION_TYPE_FILTER
		else (escalation_type_filter,)
	)
	return EffectiveEscalationFilters(
		escalation_types=escalation_types,
		priority_threshold=prefs.escalation_priority_threshold,
		time_window=resolve_admin_time_window(prefs.time_window_key),
	)


def _default_preferences(user_id: str | None) -> DashboardPreferences:
	return DashboardPreferences(
		user_id=user_id,
		dashboard_view=DEFAULT_DASHBOARD_VIEW,
		time_window_key=DEFAULT_ADMIN_TIME_WINDOW_KEY,
		escalation_priority_threshold=DEFAULT_ESCALATION_PRIORITY_THRESHOLD,
		escalation_type_filter=DEFAULT_ESCALATION_TYPE_FILTER,
	)


def load_admin_preferences(
	user_id: str | None,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> DashboardPreferences:
	"""Read an admin's persisted dashboard preferences, or sane defaults.

	A fresh admin with no row gets the medical lens and the default priority
	threshold with all in-lens escalation types visible, so they land on a
	focused, non-noisy escalation queue until they deliberately change and save
	preferences.
	"""

	tables.validate()
	def _load(conn) -> DashboardPreferences:
		row = conn.execute(
			sql.SQL(
				"""
				SELECT
					dashboard_view,
					time_window_key,
					escalation_priority_threshold,
					escalation_type_filter
				FROM {}
				WHERE user_id = %s
				"""
			).format(sql.Identifier(tables.admin_dashboard_preferences)),
			(user_id,),
		).fetchone()
		if row is None:
			return _default_preferences(user_id)
		# Defensively normalize persisted values through the resolvers so a row
		# written by older code (or an out-of-range threshold) still yields a
		# coherent preference rather than a broken view.
		view = resolve_dashboard_persona(row[0]).key
		return DashboardPreferences(
			user_id=user_id,
			dashboard_view=view,
			time_window_key=resolve_admin_time_window(row[1]).key,
			escalation_priority_threshold=_clamp_threshold(row[2]),
			escalation_type_filter=_normalize_escalation_type_filter_for_view(
				row[3],
				view,
			),
		)

	return run_rag_transaction(_load)


def _clamp_threshold(value: Any) -> int:
	try:
		number = int(value)
	except (TypeError, ValueError):
		return DEFAULT_ESCALATION_PRIORITY_THRESHOLD
	return max(0, min(100, number))


def save_admin_preferences(
	user_id: str,
	dashboard_view: str,
	time_window_key: str,
	escalation_priority_threshold: int,
	escalation_type_filter: str = DEFAULT_ESCALATION_TYPE_FILTER,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> DashboardPreferences:
	"""Upsert an admin's dashboard preferences after validating every field.

	Inputs are normalized through the same resolvers used at read time, so an
	invalid view, window, threshold, or type filter falls back to a safe value
	rather than writing a row that violates the DB CHECKs.
	"""

	tables.validate()
	view = resolve_dashboard_persona(dashboard_view).key
	window_key = resolve_admin_time_window(time_window_key).key
	threshold = _clamp_threshold(escalation_priority_threshold)
	type_filter = _normalize_escalation_type_filter_for_view(
		escalation_type_filter,
		view,
	)
	def _save(conn) -> None:
		conn.execute(
			sql.SQL(
				"""
				INSERT INTO {} (
					user_id,
					dashboard_view,
					time_window_key,
					escalation_priority_threshold,
					escalation_type_filter,
					caris_version
				)
				VALUES (%s, %s, %s, %s, %s, %s)
				ON CONFLICT (user_id) DO UPDATE SET
					dashboard_view = EXCLUDED.dashboard_view,
					time_window_key = EXCLUDED.time_window_key,
					escalation_priority_threshold = EXCLUDED.escalation_priority_threshold,
					escalation_type_filter = EXCLUDED.escalation_type_filter,
					caris_version = EXCLUDED.caris_version,
					updated_at = now()
				"""
			).format(sql.Identifier(tables.admin_dashboard_preferences)),
			(user_id, view, window_key, threshold, type_filter, CARIS_VERSION),
		)

	run_rag_transaction(_save)
	return DashboardPreferences(
		user_id=user_id,
		dashboard_view=view,
		time_window_key=window_key,
		escalation_priority_threshold=threshold,
		escalation_type_filter=type_filter,
	)


@dataclass(frozen=True)
class AdminTimeWindow:
	key: str
	label: str
	interval_sql: str | None


ADMIN_TIME_WINDOWS: tuple[AdminTimeWindow, ...] = (
	AdminTimeWindow("1h", "Last 1h", "1 hour"),
	AdminTimeWindow("24h", "Last 24h", "24 hours"),
	AdminTimeWindow("3d", "Last 3d", "3 days"),
	AdminTimeWindow("7d", "Last 7d", "7 days"),
	AdminTimeWindow("14d", "Last 14d", "14 days"),
	AdminTimeWindow("30d", "Last 30d", "30 days"),
	AdminTimeWindow("all", "All time", None),
)
DEFAULT_ADMIN_TIME_WINDOW_KEY = "all"
_ADMIN_TIME_WINDOWS_BY_KEY = {
	time_window.key: time_window for time_window in ADMIN_TIME_WINDOWS
}


def admin_time_window_options() -> tuple[AdminTimeWindow, ...]:
	return ADMIN_TIME_WINDOWS


def resolve_admin_time_window(raw_key: str | None) -> AdminTimeWindow:
	key = raw_key.strip().lower() if isinstance(raw_key, str) else ""
	if not key:
		key = DEFAULT_ADMIN_TIME_WINDOW_KEY
	return _ADMIN_TIME_WINDOWS_BY_KEY.get(
		key,
		_ADMIN_TIME_WINDOWS_BY_KEY[DEFAULT_ADMIN_TIME_WINDOW_KEY],
	)


@dataclass(frozen=True)
class AdminSummary:
	user_count: int
	admin_count: int
	turn_count: int
	finished_turn_count: int
	failed_turn_count: int
	iteration_cap_count: int
	avg_duration_ms: float | None
	p95_duration_ms: float | None
	avg_confidence_score: float | None
	avg_source_agreement_score: float | None
	avg_evidence_density: float | None
	total_tool_calls: int
	total_llm_calls: int
	total_input_tokens: int
	total_output_tokens: int
	total_tokens: int
	total_estimated_cost_usd: float | None
	avg_estimated_cost_usd: float | None
	total_response_image_count: int
	total_citations: int
	total_claims: int
	total_notes: int
	retrieval_count: int
	empty_retrieval_count: int
	low_retrieval_score_count: int
	unread_escalation_count: int
	total_escalation_count: int
	low_confidence_turn_count: int
	low_agreement_turn_count: int


@dataclass(frozen=True)
class ToolUsageRow:
	tool_type: str
	call_count: int
	avg_duration_ms: float | None
	p95_duration_ms: float | None
	failed_count: int
	failure_rate: float


@dataclass(frozen=True)
class RecentTurnRow:
	turn_id: str
	started_at: datetime
	username: str | None
	user_id: str | None
	status: str
	duration_ms: float | None
	tool_iterations: int
	citation_count: int
	evidence_density: float | None
	confidence_score: int | None
	source_agreement_score: int | None
	escalation_count: int


@dataclass(frozen=True)
class EscalationGroupItem:
	"""Highest-priority visible escalation for one type inside a chat group."""

	escalation_type: str
	priority: int
	created_at: datetime
	turn_id: str
	reason_hash: str
	reason_logging_mode: str
	reason_text: str | None


@dataclass(frozen=True)
class ThemeChip:
	theme_key: str
	theme_label: str
	subtheme_key: str | None
	subtheme_label: str | None
	confidence: int
	is_primary: bool
	count: int = 1
	indent_level: int = 0

	@property
	def display_label(self) -> str:
		if self.indent_level > 0 and self.subtheme_label:
			return self.subtheme_label
		if self.subtheme_label:
			return f"{self.theme_label}: {self.subtheme_label}"
		return self.theme_label


@dataclass(frozen=True)
class EscalationGroupRow:
	"""One dashboard review card for a chat with visible escalations."""

	chat_id_hash: str
	username: str | None
	user_id: str | None
	# Card priority: highest priority over this chat's visible rows at this status.
	priority: int
	# Number of contributing rows in this chat/status group.
	contributing_count: int
	review_status: str
	# Representative = max-priority row, tie-broken to the most recent turn_idx.
	representative_escalation_id: str
	representative_turn_id: str
	created_at: datetime
	items: tuple[EscalationGroupItem, ...]
	themes: tuple[ThemeChip, ...] = ()

	@property
	def escalation_types(self) -> tuple[str, ...]:
		return tuple(item.escalation_type for item in self.items)


@dataclass(frozen=True)
class EscalationQueue:
	"""Aggregated escalation queue plus filtered row and chat counts.

	`new_groups`/`read_groups` are per-chat groups. A chat is "read" only when it
	has no still-`new` rows passing the active filters, so it never appears in both
	lists. Row counts are retained as secondary context because storage remains
	per escalation row, while chat counts match the card-based review surface.
	"""

	new_groups: tuple[EscalationGroupRow, ...]
	read_groups: tuple[EscalationGroupRow, ...]
	new_row_count: int
	read_row_count: int
	filters: EffectiveEscalationFilters

	@property
	def new_chat_count(self) -> int:
		return len(self.new_groups)

	@property
	def read_chat_count(self) -> int:
		return len(self.read_groups)

	@property
	def total_chat_count(self) -> int:
		return self.new_chat_count + self.read_chat_count


@dataclass(frozen=True)
class TopDocumentRow:
	document_name: str
	filename: str
	chunk_count: int
	avg_score: float | None
	low_score_count: int


@dataclass(frozen=True)
class TopThemeRow:
	theme_key: str
	label: str
	turn_count: int


@dataclass(frozen=True)
class ActivityDayRow:
	day: date
	turn_count: int
	escalation_count: int
	avg_duration_ms: float | None
	avg_confidence_score: float | None
	avg_source_agreement_score: float | None
	total_estimated_cost_usd: float | None
	total_tokens: int


@dataclass(frozen=True)
class ModelUsageRow:
	model: str
	call_count: int
	input_tokens: int
	cached_input_tokens: int
	cache_write_input_tokens: int
	output_tokens: int
	total_tokens: int
	estimated_cost_usd: float | None


@dataclass(frozen=True)
class ModelCostDayRow:
	day: date
	model: str
	estimated_cost_usd: float | None


@dataclass(frozen=True)
class CostlyTurnRow:
	turn_id: str
	started_at: datetime
	username: str | None
	user_id: str | None
	duration_ms: float | None
	models: list[str]
	total_tokens: int
	estimated_cost_usd: float | None
	image_count: int


@dataclass(frozen=True)
class ScoreBucketRow:
	bucket: str
	count: int


@dataclass(frozen=True)
class RetrievalQualityRow:
	turn_id: str
	started_at: datetime
	username: str | None
	user_id: str | None
	retrieval_kind: str
	text_search_mode: str | None
	case_sensitive: bool | None
	query_hash: str
	query_logging_mode: str
	query_text: str | None
	returned_count: int
	score_top: float | None
	score_lowest: float | None
	top_source_documents: list[dict[str, Any]]


@dataclass(frozen=True)
class RecentTextRow:
	turn_id: str
	started_at: datetime
	username: str | None
	user_id: str | None
	item_type: str
	item_idx: int
	content_hash: str
	logging_mode: str
	content_text: str | None
	citation_count: int | None
	details: dict[str, Any]


@dataclass(frozen=True)
class RecentEvaluationRow:
	turn_id: str
	started_at: datetime
	username: str | None
	user_id: str | None
	source_agreement_score: int | None
	source_agreement_reason_hash: str | None
	source_agreement_reason_logging_mode: str | None
	source_agreement_reason_text: str | None
	confidence_score: int | None
	confidence_reason_hash: str | None
	confidence_reason_logging_mode: str | None
	confidence_reason_text: str | None
	uncertainty_reasons: list[dict[str, Any]]
	details: dict[str, Any]


@dataclass(frozen=True)
class UserSummaryRow:
	username: str | None
	user_id: str | None
	turn_count: int
	avg_confidence_score: float | None
	escalation_count: int
	last_turn_at: datetime | None


@dataclass(frozen=True)
class AdminCharts:
	activity: dict[str, Any]
	quality: dict[str, Any]
	tool_usage: dict[str, Any]
	escalations: dict[str, Any]
	themes: dict[str, Any]
	retrieval_scores: dict[str, Any]
	model_usage: dict[str, Any]


@dataclass(frozen=True)
class AdminDashboard:
	time_window: AdminTimeWindow
	summary: AdminSummary
	theme_taxonomy: tuple[ThemeDefinition, ...]
	tool_usage: tuple[ToolUsageRow, ...]
	recent_turns: tuple[RecentTurnRow, ...]
	escalation_queue: EscalationQueue
	top_documents: tuple[TopDocumentRow, ...]
	activity_days: tuple[ActivityDayRow, ...]
	confidence_buckets: tuple[ScoreBucketRow, ...]
	source_agreement_buckets: tuple[ScoreBucketRow, ...]
	retrieval_score_buckets: tuple[ScoreBucketRow, ...]
	retrieval_issues: tuple[RetrievalQualityRow, ...]
	recent_text: tuple[RecentTextRow, ...]
	recent_evaluations: tuple[RecentEvaluationRow, ...]
	user_summaries: tuple[UserSummaryRow, ...]
	model_usage: tuple[ModelUsageRow, ...]
	model_cost_days: tuple[ModelCostDayRow, ...]
	costly_turns: tuple[CostlyTurnRow, ...]
	charts: AdminCharts


@dataclass(frozen=True)
class AdminTurnDetail:
	turn: dict[str, Any]
	tools: tuple[dict[str, Any], ...]
	retrievals: tuple[dict[str, Any], ...]
	retrieval_chunks: tuple[dict[str, Any], ...]
	citations: tuple[dict[str, Any], ...]
	claims: tuple[dict[str, Any], ...]
	claim_citations: tuple[dict[str, Any], ...]
	notes: tuple[dict[str, Any], ...]
	evaluation: dict[str, Any] | None
	themes: tuple[dict[str, Any], ...]
	escalations: tuple[dict[str, Any], ...]
	chat_history: tuple[dict[str, Any], ...]


def load_admin_dashboard(
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
	time_window: AdminTimeWindow | None = None,
	escalation_filters: EffectiveEscalationFilters | None = None,
) -> AdminDashboard:
	tables.validate()
	# When no persona filters are supplied (e.g. tests or other direct callers),
	# default to the most permissive view: all escalation types and threshold 0,
	# nothing hidden. This is intentionally NOT the per-admin product default (which
	# narrows to the medical lens / a non-zero threshold); the routes always
	# pass explicit effective filters; this branch is the "show everything"
	# convenience. The effective time window drives the whole page so it stays
	# internally consistent with the escalation queue.
	if escalation_filters is None:
		resolved_time_window = time_window or resolve_admin_time_window(None)
		escalation_filters = EffectiveEscalationFilters(
			escalation_types=ALL_ESCALATION_TYPES,
			priority_threshold=0,
			time_window=resolved_time_window,
		)
	else:
		resolved_time_window = escalation_filters.time_window
	def _load(conn):
		return (
			_load_summary(conn, tables, resolved_time_window),
			_load_tool_usage(conn, tables, resolved_time_window),
			_load_recent_turns(conn, tables, resolved_time_window),
			_load_escalation_queue(conn, tables, escalation_filters),
			_load_top_documents(conn, tables, resolved_time_window),
			_load_top_themes(conn, tables, resolved_time_window),
			_load_activity_days(conn, tables, escalation_filters),
			_load_score_buckets(conn, tables, "confidence_score", resolved_time_window),
			_load_score_buckets(
				conn,
				tables,
				"source_agreement_score",
				resolved_time_window,
			),
			_load_retrieval_score_buckets(conn, tables, resolved_time_window),
			_load_retrieval_issues(conn, tables, resolved_time_window),
			_load_recent_text(conn, tables, resolved_time_window),
			_load_recent_evaluations(conn, tables, resolved_time_window),
			_load_user_summaries(conn, tables, resolved_time_window),
			_load_model_usage(conn, tables, resolved_time_window),
			_load_model_cost_days(conn, tables, resolved_time_window),
			_load_costly_turns(conn, tables, resolved_time_window),
		)

	(
		summary,
		tool_usage,
		recent_turns,
		escalation_queue,
		top_documents,
		top_themes,
		activity_days,
		confidence_buckets,
		source_agreement_buckets,
		retrieval_score_buckets,
		retrieval_issues,
		recent_text,
		recent_evaluations,
		user_summaries,
		model_usage,
		model_cost_days,
		costly_turns,
	) = run_rag_transaction(_load)
	charts = _build_charts(
		activity_days,
		tool_usage,
		escalation_queue,
		top_themes,
		confidence_buckets,
		source_agreement_buckets,
		retrieval_score_buckets,
		model_cost_days,
	)
	return AdminDashboard(
		time_window=resolved_time_window,
		summary=summary,
		theme_taxonomy=THEME_DEFINITIONS,
		tool_usage=tool_usage,
		recent_turns=recent_turns,
		escalation_queue=escalation_queue,
		top_documents=top_documents,
		activity_days=activity_days,
		confidence_buckets=confidence_buckets,
		source_agreement_buckets=source_agreement_buckets,
		retrieval_score_buckets=retrieval_score_buckets,
		retrieval_issues=retrieval_issues,
		recent_text=recent_text,
		recent_evaluations=recent_evaluations,
		user_summaries=user_summaries,
		model_usage=model_usage,
		model_cost_days=model_cost_days,
		costly_turns=costly_turns,
		charts=charts,
	)


def load_admin_turn_detail(
	turn_id: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> AdminTurnDetail | None:
	tables.validate()
	def _load(conn):
		turn = _load_turn_detail_row(conn, tables, turn_id)
		if turn is None:
			return None
		return (
			turn,
			_load_turn_tool_rows(conn, tables, turn_id),
			_load_turn_retrieval_rows(conn, tables, turn_id),
			_load_turn_retrieval_chunk_rows(conn, tables, turn_id),
			_load_turn_citation_rows(conn, tables, turn_id),
			_load_turn_claim_rows(conn, tables, turn_id),
			_load_turn_claim_citation_rows(conn, tables, turn_id),
			_load_turn_note_rows(conn, tables, turn_id),
			_load_turn_evaluation_row(conn, tables, turn_id),
			_load_turn_theme_rows(conn, tables, turn_id),
			_load_turn_escalation_rows(conn, tables, turn_id),
			_load_chat_history_rows(conn, tables, turn["chat_id_hash"]),
		)

	loaded = run_rag_transaction(_load)
	if loaded is None:
		return None
	(
		turn,
		tools,
		retrievals,
		retrieval_chunks,
		citations,
		claims,
		claim_citations,
		notes,
		evaluation,
		themes,
		escalations,
		chat_history,
	) = loaded
	return AdminTurnDetail(
		turn=turn,
		tools=tools,
		retrievals=retrievals,
		retrieval_chunks=retrieval_chunks,
		citations=citations,
		claims=claims,
		claim_citations=claim_citations,
		notes=notes,
		evaluation=evaluation,
		themes=themes,
		escalations=escalations,
		chat_history=chat_history,
	)


def update_escalation_review(
	escalation_id: str,
	review_status: ReviewStatus,
	reviewer_user_id: str | None,
	review_notes: str | None = None,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> None:
	tables.validate()
	if review_status not in _VALID_REVIEW_STATUSES:
		raise ValueError("Invalid review status")
	clean_notes = review_notes.strip() if isinstance(review_notes, str) else None
	if clean_notes == "":
		clean_notes = None
	reviewed_at_sql = sql.SQL("now()") if review_status == "read" else sql.SQL("NULL")
	reviewer_user_id = reviewer_user_id if review_status == "read" else None
	clean_notes = clean_notes if review_status == "read" else None
	def _update(conn) -> None:
		conn.execute(
			sql.SQL(
				"""
				UPDATE {}
				SET review_status = %s,
					reviewed_at = {},
					reviewer_user_id = %s,
					review_notes = %s
				WHERE escalation_id = %s
				"""
			).format(
				sql.Identifier(tables.chat_turn_escalations),
				reviewed_at_sql,
			),
			(review_status, reviewer_user_id, clean_notes, escalation_id),
		)

	run_rag_transaction(_update)


def update_escalation_group_review(
	representative_escalation_id: str,
	review_status: ReviewStatus,
	reviewer_user_id: str | None,
	filters: EffectiveEscalationFilters,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> int:
	"""Grouped ack/un-ack for the escalation queue.

	Marks every visible row in the representative's chat whose current status is
	the opposite of the target and that satisfies all active effective filters
	(priority >= threshold, in the effective type set, within the saved time
	window).
	`review_status` is global per row, but per-admin thresholds mean an admin can
	only mark-read what they can actually see. Sub-threshold, out-of-type, or
	out-of-persona rows stay untouched for a wider lens. Returns the number of
	rows changed, and is a safe no-op on a repeated request.
	"""

	tables.validate()
	if review_status not in _VALID_REVIEW_STATUSES:
		raise ValueError("Invalid review status")
	target_status: str = review_status
	source_status = "new" if target_status == "read" else "read"
	reviewed_at_sql = sql.SQL("now()") if target_status == "read" else sql.SQL("NULL")
	reviewer = reviewer_user_id if target_status == "read" else None

	def _update(conn) -> int:
		# Resolve the chat identity from the representative escalation. The client
		# sends only the representative ID; chat membership is server-owned.
		identity = conn.execute(
			sql.SQL(
				"""
				SELECT t.chat_id_hash
				FROM {escalations} es
				JOIN {turns} t ON t.turn_id = es.turn_id
				WHERE es.escalation_id = %s
				"""
			).format(
				escalations=sql.Identifier(tables.chat_turn_escalations),
				turns=sql.Identifier(tables.chat_turn_observations),
			),
			(representative_escalation_id,),
		).fetchone()
		if identity is None:
			return 0
		chat_id_hash = identity[0]
		cursor = conn.execute(
			sql.SQL(
				"""
				UPDATE {escalations} es
				SET review_status = %s,
					reviewed_at = {reviewed_at},
					reviewer_user_id = %s,
					review_notes = NULL
				FROM {turns} t
				WHERE es.turn_id = t.turn_id
					AND t.chat_id_hash = %s
					AND es.review_status = %s
					AND es.escalation_type = ANY(%s)
					AND es.priority >= %s
					AND {time_window}
				"""
			).format(
				escalations=sql.Identifier(tables.chat_turn_escalations),
				turns=sql.Identifier(tables.chat_turn_observations),
				reviewed_at=reviewed_at_sql,
				time_window=_time_window_filter(filters.time_window),
			),
			(
				target_status,
				reviewer,
				chat_id_hash,
				source_status,
				list(filters.escalation_types),
				filters.priority_threshold,
			),
		)
		return cursor.rowcount if cursor.rowcount is not None else 0

	return run_rag_transaction(_update)


def _time_window_filter(
	time_window: AdminTimeWindow,
	table_alias: str = "t",
	column_name: str = "started_at",
):
	if time_window.interval_sql is None:
		return sql.SQL("TRUE")
	return sql.SQL("{}.{} >= now() - {}::interval").format(
		sql.Identifier(table_alias),
		sql.Identifier(column_name),
		sql.Literal(time_window.interval_sql),
	)


def _load_summary(
	conn,
	tables: ObservabilityTableNames,
	time_window: AdminTimeWindow,
) -> AdminSummary:
	row = conn.execute(
		sql.SQL(
			"""
			WITH window_turns AS (
				SELECT t.*
				FROM {} t
				WHERE {}
			),
			window_evaluations AS (
				SELECT e.*
				FROM {} e
				JOIN window_turns t ON t.turn_id = e.turn_id
			),
			window_tools AS (
				SELECT tc.*
				FROM {} tc
				JOIN window_turns t ON t.turn_id = tc.turn_id
			),
			window_retrievals AS (
				SELECT r.*
				FROM {} r
				JOIN window_tools tc ON tc.tool_call_id = r.tool_call_id
			),
			window_claims AS (
				SELECT c.*
				FROM {} c
				JOIN window_turns t ON t.turn_id = c.turn_id
			),
			window_notes AS (
				SELECT n.*
				FROM {} n
				JOIN window_turns t ON t.turn_id = n.turn_id
			),
			window_escalations AS (
				SELECT es.*
				FROM {} es
				JOIN window_turns t ON t.turn_id = es.turn_id
			)
			SELECT
				(SELECT count(*) FROM {}) AS user_count,
				(SELECT count(*) FROM {} WHERE role = 'admin') AS admin_count,
				(SELECT count(*) FROM window_turns) AS turn_count,
				(SELECT count(*) FROM window_turns WHERE status = 'finished')
					AS finished_turn_count,
				(SELECT count(*) FROM window_turns WHERE status = 'failed')
					AS failed_turn_count,
				(SELECT count(*) FROM window_turns WHERE status = 'iteration_cap')
					AS iteration_cap_count,
				(SELECT avg(duration_ms) FROM window_turns WHERE duration_ms IS NOT NULL)
					AS avg_duration_ms,
				(
					SELECT percentile_cont(0.95) WITHIN GROUP (ORDER BY duration_ms)
					FROM window_turns
					WHERE duration_ms IS NOT NULL
				) AS p95_duration_ms,
				(SELECT avg(confidence_score) FROM window_evaluations)
					AS avg_confidence_score,
				(SELECT avg(source_agreement_score) FROM window_evaluations)
					AS avg_source_agreement_score,
				(
					SELECT avg(evidence_density_per_100_words)
					FROM window_turns
					WHERE evidence_density_per_100_words IS NOT NULL
				) AS avg_evidence_density,
				(SELECT count(*) FROM window_tools) AS total_tool_calls,
				(
					SELECT coalesce(sum(
						(NULLIF(details #>> '{{llm_usage,total,call_count}}', ''))::numeric
					), 0)
					FROM window_turns
				) AS total_llm_calls,
				(
					SELECT coalesce(sum(
						(NULLIF(details #>> '{{llm_usage,total,input_tokens}}', ''))::numeric
					), 0)
					FROM window_turns
				) AS total_input_tokens,
				(
					SELECT coalesce(sum(
						(NULLIF(details #>> '{{llm_usage,total,output_tokens}}', ''))::numeric
					), 0)
					FROM window_turns
				) AS total_output_tokens,
				(
					SELECT coalesce(sum(
						(NULLIF(details #>> '{{llm_usage,total,total_tokens}}', ''))::numeric
					), 0)
					FROM window_turns
				) AS total_tokens,
				(
					SELECT sum(
						(NULLIF(details #>> '{{llm_usage,total,estimated_cost_usd}}', ''))::numeric
					)
					FROM window_turns
				) AS total_estimated_cost_usd,
				(
					SELECT avg(
						(NULLIF(details #>> '{{llm_usage,total,estimated_cost_usd}}', ''))::numeric
					)
					FROM window_turns
				) AS avg_estimated_cost_usd,
				(
					SELECT coalesce(sum((NULLIF(details ->> 'image_count', ''))::numeric), 0)
					FROM window_turns
				) AS total_response_image_count,
				(SELECT coalesce(sum(citation_count), 0) FROM window_turns)
					AS total_citations,
				(SELECT count(*) FROM window_claims) AS total_claims,
				(SELECT count(*) FROM window_notes) AS total_notes,
				(SELECT count(*) FROM window_retrievals) AS retrieval_count,
				(SELECT count(*) FROM window_retrievals WHERE returned_count = 0)
					AS empty_retrieval_count,
				(
					SELECT count(*)
					FROM window_retrievals
					WHERE score_top IS NOT NULL AND score_top < {}
				) AS low_retrieval_score_count,
				(SELECT count(*) FROM window_escalations WHERE review_status = 'new')
					AS unread_escalation_count,
				(SELECT count(*) FROM window_escalations) AS total_escalation_count,
				(
					SELECT count(*)
					FROM window_evaluations
					WHERE confidence_score IS NOT NULL AND confidence_score < {}
				) AS low_confidence_turn_count,
				(
					SELECT count(*)
					FROM window_evaluations
					WHERE source_agreement_score IS NOT NULL
						AND source_agreement_score < {}
				) AS low_agreement_turn_count
			"""
		).format(
			sql.Identifier(tables.chat_turn_observations),
			_time_window_filter(time_window),
			sql.Identifier(tables.chat_turn_evaluations),
			sql.Identifier(tables.chat_tool_call_observations),
			sql.Identifier(tables.chat_rag_retrieval_observations),
			sql.Identifier(tables.chat_response_claims),
			sql.Identifier(tables.chat_turn_notes),
			sql.Identifier(tables.chat_turn_escalations),
			sql.Identifier(tables.users),
			sql.Identifier(tables.users),
			sql.Literal(ADMIN_LOW_RETRIEVAL_SCORE_THRESHOLD),
			sql.Literal(ADMIN_LOW_CONFIDENCE_THRESHOLD),
			sql.Literal(ADMIN_LOW_AGREEMENT_THRESHOLD),
		)
	).fetchone()
	return AdminSummary(
		user_count=int(row[0]),
		admin_count=int(row[1]),
		turn_count=int(row[2]),
		finished_turn_count=int(row[3]),
		failed_turn_count=int(row[4]),
		iteration_cap_count=int(row[5]),
		avg_duration_ms=_float_or_none(row[6]),
		p95_duration_ms=_float_or_none(row[7]),
		avg_confidence_score=_float_or_none(row[8]),
		avg_source_agreement_score=_float_or_none(row[9]),
		avg_evidence_density=_float_or_none(row[10]),
		total_tool_calls=int(row[11]),
		total_llm_calls=int(row[12]),
		total_input_tokens=int(row[13]),
		total_output_tokens=int(row[14]),
		total_tokens=int(row[15]),
		total_estimated_cost_usd=_float_or_none(row[16]),
		avg_estimated_cost_usd=_float_or_none(row[17]),
		total_response_image_count=int(row[18]),
		total_citations=int(row[19]),
		total_claims=int(row[20]),
		total_notes=int(row[21]),
		retrieval_count=int(row[22]),
		empty_retrieval_count=int(row[23]),
		low_retrieval_score_count=int(row[24]),
		unread_escalation_count=int(row[25]),
		total_escalation_count=int(row[26]),
		low_confidence_turn_count=int(row[27]),
		low_agreement_turn_count=int(row[28]),
	)


def _load_tool_usage(
	conn,
	tables: ObservabilityTableNames,
	time_window: AdminTimeWindow,
) -> tuple[ToolUsageRow, ...]:
	rows = conn.execute(
		sql.SQL(
			"""
			SELECT
				tc.tool_type,
				count(*) AS call_count,
				avg(tc.duration_ms) AS avg_duration_ms,
				percentile_cont(0.95) WITHIN GROUP (ORDER BY tc.duration_ms)
					FILTER (WHERE tc.duration_ms IS NOT NULL) AS p95_duration_ms,
				count(*) FILTER (WHERE tc.status = 'failed') AS failed_count
			FROM {} tc
			JOIN {} t ON t.turn_id = tc.turn_id
			WHERE {}
			GROUP BY tc.tool_type
			ORDER BY tc.tool_type
			LIMIT 30
			"""
		).format(
			sql.Identifier(tables.chat_tool_call_observations),
			sql.Identifier(tables.chat_turn_observations),
			_time_window_filter(time_window),
		)
	).fetchall()
	return tuple(
		ToolUsageRow(
			tool_type=row[0],
			call_count=int(row[1]),
			avg_duration_ms=_float_or_none(row[2]),
			p95_duration_ms=_float_or_none(row[3]),
			failed_count=int(row[4]),
			failure_rate=(int(row[4]) / int(row[1])) if int(row[1]) else 0.0,
		)
		for row in rows
	)


def _load_recent_turns(
	conn,
	tables: ObservabilityTableNames,
	time_window: AdminTimeWindow,
) -> tuple[RecentTurnRow, ...]:
	rows = conn.execute(
		sql.SQL(
			"""
			SELECT
				t.turn_id,
				t.started_at,
				u.username,
				t.user_id,
				t.status,
				t.duration_ms,
				t.tool_iterations,
				t.citation_count,
				t.evidence_density_per_100_words,
				e.confidence_score,
				e.source_agreement_score,
				count(es.escalation_id) AS escalation_count
			FROM {} t
			LEFT JOIN {} u ON u.user_id = t.user_id
			LEFT JOIN {} e ON e.turn_id = t.turn_id
			LEFT JOIN {} es ON es.turn_id = t.turn_id
			WHERE {}
			GROUP BY
				t.turn_id,
				t.started_at,
				u.username,
				t.user_id,
				t.status,
				t.duration_ms,
				t.tool_iterations,
				t.citation_count,
				t.evidence_density_per_100_words,
				e.confidence_score,
				e.source_agreement_score
			ORDER BY t.started_at DESC
			LIMIT 30
			"""
		).format(
			sql.Identifier(tables.chat_turn_observations),
			sql.Identifier(tables.users),
			sql.Identifier(tables.chat_turn_evaluations),
			sql.Identifier(tables.chat_turn_escalations),
			_time_window_filter(time_window),
		)
	).fetchall()
	return tuple(
		RecentTurnRow(
			turn_id=row[0],
			started_at=row[1],
			username=row[2],
			user_id=row[3],
			status=row[4],
			duration_ms=_float_or_none(row[5]),
			tool_iterations=int(row[6]),
			citation_count=int(row[7]),
			evidence_density=_float_or_none(row[8]),
			confidence_score=row[9],
			source_agreement_score=row[10],
			escalation_count=int(row[11]),
		)
		for row in rows
	)


def load_escalation_queue(
	filters: EffectiveEscalationFilters,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> EscalationQueue:
	"""Load just the escalation queue (for the live-polling endpoint).

	Avoids recomputing the whole dashboard on every poll; the queue is the only
	view that suffers from multi-admin staleness (double review), so it is the
	only thing polled.
	"""

	tables.validate()
	return run_rag_transaction(
		lambda conn: _load_escalation_queue(conn, tables, filters)
	)


def _load_escalation_queue(
	conn,
	tables: ObservabilityTableNames,
	filters: EffectiveEscalationFilters,
) -> EscalationQueue:
	"""Load the escalation queue as per-chat review groups.

	Storage remains one row per turn/type escalation. The dashboard groups those
	rows by chat, uses the highest-priority visible row for the card priority,
	and includes one table item per escalation type using that type's
	highest-priority visible row. A chat is presented as read only when it has no
	still-new rows passing the active filters, so it never appears in both lists.
	"""

	rows = conn.execute(
		sql.SQL(
			"""
			WITH filtered AS (
				SELECT
					t.chat_id_hash,
					es.escalation_type,
					es.priority,
					es.review_status,
					es.escalation_id,
					es.turn_id,
					es.created_at,
					es.reason_hash,
					es.reason_logging_mode,
					es.reason_text,
					t.user_id,
					t.turn_idx,
					u.username
				FROM {escalations} es
				JOIN {turns} t ON t.turn_id = es.turn_id
				LEFT JOIN {users} u ON u.user_id = t.user_id
				WHERE {time_window}
					AND es.escalation_type = ANY(%s)
					AND es.priority >= %s
			),
			ranked AS (
				SELECT
					f.*,
					count(*) OVER (
						PARTITION BY chat_id_hash, review_status
					) AS contributing_count,
					row_number() OVER (
						PARTITION BY chat_id_hash, review_status
						ORDER BY priority DESC, turn_idx DESC, created_at DESC,
							escalation_id DESC
					) AS rep_rank,
					row_number() OVER (
						PARTITION BY chat_id_hash, review_status, escalation_type
						ORDER BY priority DESC, turn_idx DESC, created_at DESC,
							escalation_id DESC
					) AS type_rank
				FROM filtered f
			)
			SELECT
				chat_id_hash,
				escalation_type,
				review_status,
				priority,
				contributing_count,
				escalation_id,
				turn_id,
				created_at,
				reason_hash,
				reason_logging_mode,
				reason_text,
				user_id,
				username,
				rep_rank,
				type_rank
			FROM ranked
			WHERE rep_rank = 1 OR type_rank = 1
			"""
		).format(
			escalations=sql.Identifier(tables.chat_turn_escalations),
			turns=sql.Identifier(tables.chat_turn_observations),
			users=sql.Identifier(tables.users),
			time_window=_time_window_filter(filters.time_window),
		),
		(list(filters.escalation_types), filters.priority_threshold),
	).fetchall()

	# Rows include the chat-level representative and one per-type representative
	# for each (chat, status). A chat with any visible new row is shown as new;
	# otherwise its visible read rows appear under Reviewed.
	by_group: dict[tuple[str, str], dict[str, Any]] = {}
	new_row_count = 0
	read_row_count = 0
	for row in rows:
		chat_id_hash, review_status = row[0], row[2]
		key = (chat_id_hash, review_status)
		group_data = by_group.setdefault(
			key,
			{"representative": None, "items": []},
		)
		if int(row[13]) == 1:
			group_data["representative"] = row
			contributing_count = int(row[4])
			if review_status == "new":
				new_row_count += contributing_count
			else:
				read_row_count += contributing_count
		if int(row[14]) == 1:
			group_data["items"].append(row)

	new_groups: list[EscalationGroupRow] = []
	read_groups: list[EscalationGroupRow] = []
	by_chat: dict[str, dict[str, EscalationGroupRow]] = {}
	for (chat_id_hash, review_status), group_data in by_group.items():
		representative = group_data["representative"]
		if representative is None:
			continue
		group = _escalation_group_from_rows(representative, group_data["items"])
		by_chat.setdefault(chat_id_hash, {})[review_status] = group
	for status_groups in by_chat.values():
		if "new" in status_groups:
			new_groups.append(status_groups["new"])
		elif "read" in status_groups:
			read_groups.append(status_groups["read"])

	# Highest-priority groups first, most recent within a priority tie. Python's
	# stable sort lets us layer the two keys: recency first, then priority.
	for groups in (new_groups, read_groups):
		groups.sort(key=lambda g: g.created_at, reverse=True)
		groups.sort(key=lambda g: g.priority, reverse=True)
	theme_chat_hashes = [group.chat_id_hash for group in (*new_groups, *read_groups)]
	themes_by_chat_hash = _load_theme_tree_by_chat_hashes(
		conn,
		tables,
		theme_chat_hashes,
	)
	new_groups = [
		replace(group, themes=themes_by_chat_hash.get(group.chat_id_hash, ()))
		for group in new_groups
	]
	read_groups = [
		replace(group, themes=themes_by_chat_hash.get(group.chat_id_hash, ()))
		for group in read_groups
	]
	return EscalationQueue(
		new_groups=tuple(new_groups),
		read_groups=tuple(read_groups),
		new_row_count=new_row_count,
		read_row_count=read_row_count,
		filters=filters,
	)


def _escalation_group_from_rows(
	representative,
	item_rows: list[Any],
) -> EscalationGroupRow:
	items = tuple(
		sorted(
			(_escalation_group_item_from_row(row) for row in item_rows),
			key=lambda item: (-item.priority, item.escalation_type),
		)
	)
	return EscalationGroupRow(
		chat_id_hash=representative[0],
		review_status=representative[2],
		priority=int(representative[3]),
		contributing_count=int(representative[4]),
		representative_escalation_id=representative[5],
		representative_turn_id=representative[6],
		created_at=representative[7],
		user_id=representative[11],
		username=representative[12],
		items=items,
	)


def _escalation_group_item_from_row(row) -> EscalationGroupItem:
	return EscalationGroupItem(
		escalation_type=row[1],
		priority=int(row[3]),
		turn_id=row[6],
		created_at=row[7],
		reason_hash=row[8],
		reason_logging_mode=row[9],
		reason_text=row[10],
	)


def _load_theme_tree_by_chat_hashes(
	conn,
	tables: ObservabilityTableNames,
	chat_id_hashes: list[str],
) -> dict[str, tuple[ThemeChip, ...]]:
	unique_chat_hashes = list(dict.fromkeys(chat_id_hashes))
	if not unique_chat_hashes:
		return {}
	rows = _fetch_dicts(
		conn.execute(
			sql.SQL(
				"""
				SELECT
					t.chat_id_hash,
					th.theme_key,
					th.subtheme_key,
					count(*) AS theme_count,
					round(avg(th.confidence))::int AS avg_confidence,
					bool_or(th.is_primary) AS has_primary
				FROM {} th
				JOIN {} t ON t.turn_id = th.turn_id
				WHERE t.chat_id_hash = ANY(%s)
				GROUP BY t.chat_id_hash, th.theme_key, th.subtheme_key
				ORDER BY t.chat_id_hash ASC, theme_count DESC, th.theme_key ASC,
					th.subtheme_key ASC NULLS FIRST
				"""
			).format(
				sql.Identifier(tables.chat_turn_themes),
				sql.Identifier(tables.chat_turn_observations),
			),
			(unique_chat_hashes,),
		)
	)
	grouped: dict[str, list[dict[str, Any]]] = {}
	for row in rows:
		chat_id_hash = row.get("chat_id_hash")
		if not isinstance(chat_id_hash, str):
			continue
		grouped.setdefault(chat_id_hash, []).append(row)
	return {
		chat_id_hash: _theme_tree_from_theme_rows(rows)
		for chat_id_hash, rows in grouped.items()
	}


def _theme_tree_from_theme_rows(
	rows: Sequence[dict[str, Any]],
	*,
	preserve_assignment_order: bool = False,
) -> tuple[ThemeChip, ...]:
	grouped: dict[str, dict[str, Any]] = {}
	for fallback_idx, row in enumerate(rows):
		theme_key = row.get("theme_key")
		if not isinstance(theme_key, str) or not theme_key:
			continue
		count_value = row.get("theme_count", row.get("count", 1))
		count = max(0, int(count_value or 0))
		if count == 0:
			continue
		confidence_value = row.get("avg_confidence")
		if confidence_value is None:
			confidence_value = row.get("confidence")
		confidence = int(confidence_value or 0)
		is_primary = bool(row.get("has_primary") or row.get("is_primary"))
		order_idx = _int_or_none(row.get("theme_idx"))
		if order_idx is None:
			order_idx = fallback_idx

		entry = grouped.setdefault(
			theme_key,
			{
				"count": 0,
				"confidence_total": 0,
				"has_primary": False,
				"order_idx": order_idx,
				"subthemes": {},
			},
		)
		entry["count"] += count
		entry["confidence_total"] += confidence * count
		entry["has_primary"] = bool(entry["has_primary"] or is_primary)
		entry["order_idx"] = min(int(entry["order_idx"]), order_idx)

		subtheme_key = row.get("subtheme_key")
		if isinstance(subtheme_key, str) and subtheme_key:
			subthemes = entry["subthemes"]
			subtheme_entry = subthemes.setdefault(
				subtheme_key,
				{
					"count": 0,
					"confidence_total": 0,
					"has_primary": False,
					"order_idx": order_idx,
				},
			)
			subtheme_entry["count"] += count
			subtheme_entry["confidence_total"] += confidence * count
			subtheme_entry["has_primary"] = bool(
				subtheme_entry["has_primary"] or is_primary
			)
			subtheme_entry["order_idx"] = min(
				int(subtheme_entry["order_idx"]),
				order_idx,
			)

	def parent_sort_key(item: tuple[str, dict[str, Any]]) -> tuple[int, int, str]:
		theme_key, entry = item
		if preserve_assignment_order:
			return (int(entry["order_idx"]), 0, theme_key)
		return (int(not bool(entry["has_primary"])), -int(entry["count"]), theme_key)

	def child_sort_key(item: tuple[str, dict[str, Any]]) -> tuple[int, int, str]:
		subtheme_key, entry = item
		if preserve_assignment_order:
			return (int(entry["order_idx"]), 0, subtheme_key)
		return (
			int(not bool(entry["has_primary"])),
			-int(entry["count"]),
			subtheme_key,
		)

	chips: list[ThemeChip] = []
	for theme_key, entry in sorted(grouped.items(), key=parent_sort_key):
		count = int(entry["count"])
		avg_confidence = round(float(entry["confidence_total"]) / count)
		chips.append(
			ThemeChip(
				theme_key=theme_key,
				theme_label=theme_label(theme_key),
				subtheme_key=None,
				subtheme_label=None,
				confidence=avg_confidence,
				is_primary=bool(entry["has_primary"]),
				count=count,
				indent_level=0,
			)
		)
		for subtheme_key, subtheme_entry in sorted(
			entry["subthemes"].items(),
			key=child_sort_key,
		):
			subtheme_count = int(subtheme_entry["count"])
			subtheme_confidence = round(
				float(subtheme_entry["confidence_total"]) / subtheme_count
			)
			chips.append(
				ThemeChip(
					theme_key=theme_key,
					theme_label=theme_label(theme_key),
					subtheme_key=subtheme_key,
					subtheme_label=subtheme_label(theme_key, subtheme_key),
					confidence=subtheme_confidence,
					is_primary=bool(subtheme_entry["has_primary"]),
					count=subtheme_count,
					indent_level=1,
				)
			)
	return tuple(chips)


def _load_top_documents(
	conn,
	tables: ObservabilityTableNames,
	time_window: AdminTimeWindow,
) -> tuple[TopDocumentRow, ...]:
	rows = conn.execute(
		sql.SQL(
			"""
			SELECT
				rc.document_name,
				rc.filename,
				count(*) AS chunk_count,
				avg(rc.score) AS avg_score,
				count(*) FILTER (WHERE rc.score IS NOT NULL AND rc.score < {})
					AS low_score_count
			FROM {} rc
			JOIN {} r ON r.retrieval_id = rc.retrieval_id
			JOIN {} tc ON tc.tool_call_id = r.tool_call_id
			JOIN {} t ON t.turn_id = tc.turn_id
			WHERE {}
			GROUP BY rc.document_name, rc.filename
			ORDER BY chunk_count DESC, rc.document_name ASC, rc.filename ASC
			LIMIT 30
			"""
		).format(
			sql.Literal(ADMIN_LOW_RETRIEVAL_SCORE_THRESHOLD),
			sql.Identifier(tables.chat_rag_retrieval_chunks),
			sql.Identifier(tables.chat_rag_retrieval_observations),
			sql.Identifier(tables.chat_tool_call_observations),
			sql.Identifier(tables.chat_turn_observations),
			_time_window_filter(time_window),
		)
	).fetchall()
	return tuple(
		TopDocumentRow(
			document_name=row[0],
			filename=row[1],
			chunk_count=int(row[2]),
			avg_score=_float_or_none(row[3]),
			low_score_count=int(row[4]),
		)
		for row in rows
	)


def _load_top_themes(
	conn,
	tables: ObservabilityTableNames,
	time_window: AdminTimeWindow,
) -> tuple[TopThemeRow, ...]:
	rows = conn.execute(
		sql.SQL(
			"""
			SELECT
				th.theme_key,
				count(*) AS turn_count
			FROM {} th
			JOIN {} t ON t.turn_id = th.turn_id
			WHERE {}
				AND t.status = 'finished'
				AND th.is_primary = true
			GROUP BY th.theme_key
			ORDER BY turn_count DESC, th.theme_key ASC
			LIMIT 10
			"""
		).format(
			sql.Identifier(tables.chat_turn_themes),
			sql.Identifier(tables.chat_turn_observations),
			_time_window_filter(time_window),
		)
	).fetchall()
	return tuple(
		TopThemeRow(
			theme_key=row[0],
			label=theme_label(row[0]),
			turn_count=int(row[1]),
		)
		for row in rows
	)


def _load_activity_days(
	conn,
	tables: ObservabilityTableNames,
	filters: EffectiveEscalationFilters,
) -> tuple[ActivityDayRow, ...]:
	# The turn series stays all turns in the active window. The per-day
	# escalation series is scoped by the SAME effective filters (types +
	# threshold) as the queue and headline, so it cannot show hidden types or
	# sub-threshold rows that the queue does not (policies/admin_dashboard.md).
	time_window = filters.time_window
	rows = conn.execute(
		sql.SQL(
			"""
			WITH turn_days AS (
				SELECT
					date_trunc('day', t.started_at)::date AS day,
					count(*) AS turn_count,
					avg(e.confidence_score) AS avg_confidence_score,
					avg(e.source_agreement_score) AS avg_source_agreement_score,
					avg(t.duration_ms) AS avg_duration_ms,
					sum(
						(NULLIF(t.details #>> '{{llm_usage,total,estimated_cost_usd}}', ''))::numeric
					) AS total_estimated_cost_usd,
					coalesce(sum(
						(NULLIF(t.details #>> '{{llm_usage,total,total_tokens}}', ''))::numeric
					), 0) AS total_tokens
				FROM {} t
				LEFT JOIN {} e ON e.turn_id = t.turn_id
				WHERE {}
				GROUP BY day
			),
			escalation_days AS (
				SELECT
					date_trunc('day', t.started_at)::date AS day,
					count(DISTINCT t.chat_id_hash) AS escalation_count
				FROM {} t
				JOIN {} es ON es.turn_id = t.turn_id
				WHERE {}
					AND es.escalation_type = ANY(%s)
					AND es.priority >= %s
				GROUP BY day
			)
			SELECT
				td.day,
				td.turn_count,
				coalesce(ed.escalation_count, 0) AS escalation_count,
				td.avg_duration_ms,
				td.avg_confidence_score,
				td.avg_source_agreement_score,
				td.total_estimated_cost_usd,
				td.total_tokens
			FROM turn_days td
			LEFT JOIN escalation_days ed ON ed.day = td.day
			ORDER BY td.day
			"""
		).format(
			sql.Identifier(tables.chat_turn_observations),
			sql.Identifier(tables.chat_turn_evaluations),
			_time_window_filter(time_window),
			sql.Identifier(tables.chat_turn_observations),
			sql.Identifier(tables.chat_turn_escalations),
			_time_window_filter(time_window),
		),
		(list(filters.escalation_types), filters.priority_threshold),
	).fetchall()
	return tuple(
		ActivityDayRow(
			day=row[0],
			turn_count=int(row[1]),
			escalation_count=int(row[2]),
			avg_duration_ms=_float_or_none(row[3]),
			avg_confidence_score=_float_or_none(row[4]),
			avg_source_agreement_score=_float_or_none(row[5]),
			total_estimated_cost_usd=_float_or_none(row[6]),
			total_tokens=int(row[7]),
		)
		for row in rows
	)


def _load_score_buckets(
	conn,
	tables: ObservabilityTableNames,
	column_name: str,
	time_window: AdminTimeWindow,
) -> tuple[ScoreBucketRow, ...]:
	if column_name not in {"confidence_score", "source_agreement_score"}:
		raise ValueError("unsupported score column")
	score_column = sql.SQL("e.{}").format(sql.Identifier(column_name))
	rows = conn.execute(
		sql.SQL(
			"""
			WITH scored AS (
				SELECT
					CASE
						WHEN {} IS NULL THEN 'N/A'
						WHEN {} < 20 THEN '0-19'
						WHEN {} < 40 THEN '20-39'
						WHEN {} < 60 THEN '40-59'
						WHEN {} < 80 THEN '60-79'
						ELSE '80-100'
					END AS bucket
				FROM {} e
				JOIN {} t ON t.turn_id = e.turn_id
				WHERE {}
			)
			SELECT bucket, count(*) AS count
			FROM scored
			GROUP BY bucket
			ORDER BY
				CASE bucket
					WHEN '0-19' THEN 0
					WHEN '20-39' THEN 1
					WHEN '40-59' THEN 2
					WHEN '60-79' THEN 3
					WHEN '80-100' THEN 4
					ELSE 5
				END
			"""
		).format(
			score_column,
			score_column,
			score_column,
			score_column,
			score_column,
			sql.Identifier(tables.chat_turn_evaluations),
			sql.Identifier(tables.chat_turn_observations),
			_time_window_filter(time_window),
		)
	).fetchall()
	return _bucket_rows_with_zeros(rows, SCORE_BUCKET_LABELS)


def _load_retrieval_score_buckets(
	conn,
	tables: ObservabilityTableNames,
	time_window: AdminTimeWindow,
) -> tuple[ScoreBucketRow, ...]:
	rows = conn.execute(
		sql.SQL(
			"""
			WITH scored AS (
				SELECT
					CASE
						WHEN rc.score IS NULL THEN 'N/A'
						WHEN rc.score < 0.50 THEN '<.50'
						WHEN rc.score < 0.70 THEN '.50-.69'
						WHEN rc.score < 0.85 THEN '.70-.84'
						ELSE '.85-1.00'
					END AS bucket
				FROM {} rc
				JOIN {} r ON r.retrieval_id = rc.retrieval_id
				JOIN {} tc ON tc.tool_call_id = r.tool_call_id
				JOIN {} t ON t.turn_id = tc.turn_id
				WHERE {}
			)
			SELECT bucket, count(*) AS count
			FROM scored
			GROUP BY bucket
			ORDER BY
				CASE bucket
					WHEN 'N/A' THEN 0
					WHEN '<.50' THEN 1
					WHEN '.50-.69' THEN 2
					WHEN '.70-.84' THEN 3
					ELSE 4
				END
			"""
		).format(
			sql.Identifier(tables.chat_rag_retrieval_chunks),
			sql.Identifier(tables.chat_rag_retrieval_observations),
			sql.Identifier(tables.chat_tool_call_observations),
			sql.Identifier(tables.chat_turn_observations),
			_time_window_filter(time_window),
		)
	).fetchall()
	return _bucket_rows_with_zeros(rows, RETRIEVAL_SCORE_BUCKET_LABELS)


def _load_retrieval_issues(
	conn,
	tables: ObservabilityTableNames,
	time_window: AdminTimeWindow,
) -> tuple[RetrievalQualityRow, ...]:
	rows = conn.execute(
		sql.SQL(
			"""
			SELECT
				t.turn_id,
				t.started_at,
				u.username,
				t.user_id,
				r.retrieval_kind,
				r.text_search_mode,
				r.case_sensitive,
				r.query_hash,
				r.query_logging_mode,
				r.query_text,
				r.returned_count,
				r.score_top,
				r.score_lowest,
				r.top_source_documents
			FROM {} r
			JOIN {} tc ON tc.tool_call_id = r.tool_call_id
			JOIN {} t ON t.turn_id = tc.turn_id
			LEFT JOIN {} u ON u.user_id = t.user_id
			WHERE {}
				AND (r.returned_count = 0
				OR (r.score_top IS NOT NULL AND r.score_top < {}))
			ORDER BY t.started_at DESC
			LIMIT 30
			"""
		).format(
			sql.Identifier(tables.chat_rag_retrieval_observations),
			sql.Identifier(tables.chat_tool_call_observations),
			sql.Identifier(tables.chat_turn_observations),
			sql.Identifier(tables.users),
			_time_window_filter(time_window),
			sql.Literal(ADMIN_LOW_RETRIEVAL_SCORE_THRESHOLD),
		)
	).fetchall()
	return tuple(
		RetrievalQualityRow(
			turn_id=row[0],
			started_at=row[1],
			username=row[2],
			user_id=row[3],
			retrieval_kind=row[4],
			text_search_mode=row[5],
			case_sensitive=row[6],
			query_hash=row[7],
			query_logging_mode=row[8],
			query_text=row[9],
			returned_count=int(row[10]),
			score_top=_float_or_none(row[11]),
			score_lowest=_float_or_none(row[12]),
			top_source_documents=_json_list(row[13]),
		)
		for row in rows
	)


def _load_recent_text(
	conn,
	tables: ObservabilityTableNames,
	time_window: AdminTimeWindow,
) -> tuple[RecentTextRow, ...]:
	rows = conn.execute(
		sql.SQL(
			"""
			WITH text_items AS (
				SELECT
					t.turn_id,
					t.started_at,
					u.username,
					t.user_id,
					'claim' AS item_type,
					c.claim_idx AS item_idx,
					c.claim_hash AS content_hash,
					c.claim_logging_mode AS logging_mode,
					c.claim_text AS content_text,
					count(cc.turn_citation_id) AS citation_count,
					c.details AS details
				FROM {} c
				JOIN {} t ON t.turn_id = c.turn_id
				LEFT JOIN {} u ON u.user_id = t.user_id
				LEFT JOIN {} cc ON cc.claim_id = c.claim_id
				WHERE {}
				GROUP BY
					t.turn_id,
					t.started_at,
					u.username,
					t.user_id,
					c.claim_id,
					c.claim_idx,
					c.claim_hash,
					c.claim_logging_mode,
					c.claim_text,
					c.details
				UNION ALL
				SELECT
					t.turn_id,
					t.started_at,
					u.username,
					t.user_id,
					n.note_type AS item_type,
					n.note_idx AS item_idx,
					n.content_hash AS content_hash,
					n.content_logging_mode AS logging_mode,
					n.content_text AS content_text,
					NULL::bigint AS citation_count,
					'{{}}'::jsonb AS details
				FROM {} n
				JOIN {} t ON t.turn_id = n.turn_id
				LEFT JOIN {} u ON u.user_id = t.user_id
				WHERE {}
			)
			SELECT
				turn_id,
				started_at,
				username,
				user_id,
				item_type,
				item_idx,
				content_hash,
				logging_mode,
				content_text,
				citation_count,
				details
			FROM text_items
			ORDER BY started_at DESC, item_type ASC, item_idx ASC
			LIMIT 30
			"""
		).format(
			sql.Identifier(tables.chat_response_claims),
			sql.Identifier(tables.chat_turn_observations),
			sql.Identifier(tables.users),
			sql.Identifier(tables.chat_response_claim_citations),
			_time_window_filter(time_window),
			sql.Identifier(tables.chat_turn_notes),
			sql.Identifier(tables.chat_turn_observations),
			sql.Identifier(tables.users),
			_time_window_filter(time_window),
		)
	).fetchall()
	return tuple(
		RecentTextRow(
			turn_id=row[0],
			started_at=row[1],
			username=row[2],
			user_id=row[3],
			item_type=row[4],
			item_idx=int(row[5]),
			content_hash=row[6],
			logging_mode=row[7],
			content_text=row[8],
			citation_count=int(row[9]) if row[9] is not None else None,
			details=_json_dict(row[10]),
		)
		for row in rows
	)


def _load_recent_evaluations(
	conn,
	tables: ObservabilityTableNames,
	time_window: AdminTimeWindow,
) -> tuple[RecentEvaluationRow, ...]:
	rows = conn.execute(
		sql.SQL(
			"""
			SELECT
				t.turn_id,
				t.started_at,
				u.username,
				t.user_id,
				e.source_agreement_score,
				e.source_agreement_reason_hash,
				e.source_agreement_reason_logging_mode,
				e.source_agreement_reason_text,
				e.confidence_score,
				e.uncertainty_reasons,
				e.details
			FROM {} e
			JOIN {} t ON t.turn_id = e.turn_id
			LEFT JOIN {} u ON u.user_id = t.user_id
			WHERE {}
			ORDER BY t.started_at DESC
			LIMIT 30
			"""
		).format(
			sql.Identifier(tables.chat_turn_evaluations),
			sql.Identifier(tables.chat_turn_observations),
			sql.Identifier(tables.users),
			_time_window_filter(time_window),
		)
	).fetchall()
	rows_out: list[RecentEvaluationRow] = []
	for row in rows:
		details = _json_dict(row[10])
		confidence_reason = _text_details(details.get("confidence_reason"))
		rows_out.append(
			RecentEvaluationRow(
				turn_id=row[0],
				started_at=row[1],
				username=row[2],
				user_id=row[3],
				source_agreement_score=row[4],
				source_agreement_reason_hash=row[5],
				source_agreement_reason_logging_mode=row[6],
				source_agreement_reason_text=row[7],
				confidence_score=row[8],
				confidence_reason_hash=confidence_reason["hash"],
				confidence_reason_logging_mode=confidence_reason["mode"],
				confidence_reason_text=confidence_reason["text"],
				uncertainty_reasons=_json_list(row[9]),
				details=details,
			)
		)
	return tuple(rows_out)


def _load_user_summaries(
	conn,
	tables: ObservabilityTableNames,
	time_window: AdminTimeWindow,
) -> tuple[UserSummaryRow, ...]:
	rows = conn.execute(
		sql.SQL(
			"""
			WITH turn_rows AS (
				SELECT
					t.turn_id,
					u.username,
					t.user_id,
					t.started_at,
					e.confidence_score,
					count(es.escalation_id) AS escalation_count
				FROM {} t
				LEFT JOIN {} u ON u.user_id = t.user_id
				LEFT JOIN {} e ON e.turn_id = t.turn_id
				LEFT JOIN {} es ON es.turn_id = t.turn_id
				WHERE {}
				GROUP BY
					t.turn_id,
					u.username,
					t.user_id,
					t.started_at,
					e.confidence_score
			)
			SELECT
				username,
				user_id,
				count(turn_id) AS turn_count,
				avg(confidence_score) AS avg_confidence_score,
				sum(escalation_count) AS escalation_count,
				max(started_at) AS last_turn_at
			FROM turn_rows
			GROUP BY username, user_id
			ORDER BY last_turn_at DESC, turn_count DESC, escalation_count DESC
			LIMIT 30
			"""
		).format(
			sql.Identifier(tables.chat_turn_observations),
			sql.Identifier(tables.users),
			sql.Identifier(tables.chat_turn_evaluations),
			sql.Identifier(tables.chat_turn_escalations),
			_time_window_filter(time_window),
		)
	).fetchall()
	return tuple(
		UserSummaryRow(
			username=row[0],
			user_id=row[1],
			turn_count=int(row[2]),
			avg_confidence_score=_float_or_none(row[3]),
			escalation_count=int(row[4]),
			last_turn_at=row[5],
		)
		for row in rows
	)


def _load_model_usage(
	conn,
	tables: ObservabilityTableNames,
	time_window: AdminTimeWindow,
) -> tuple[ModelUsageRow, ...]:
	rows = conn.execute(
		sql.SQL(
			"""
			SELECT
				coalesce(call ->> 'model', 'unknown') AS model,
				NULLIF(call ->> 'reasoning_effort', '') AS reasoning_effort,
				count(*) AS call_count,
				coalesce(sum((NULLIF(call ->> 'input_tokens', ''))::numeric), 0)
					AS input_tokens,
				coalesce(sum((NULLIF(call ->> 'cached_input_tokens', ''))::numeric), 0)
					AS cached_input_tokens,
				coalesce(sum((NULLIF(call ->> 'cache_write_input_tokens', ''))::numeric), 0)
					AS cache_write_input_tokens,
				coalesce(sum((NULLIF(call ->> 'output_tokens', ''))::numeric), 0)
					AS output_tokens,
				coalesce(sum((NULLIF(call ->> 'total_tokens', ''))::numeric), 0)
					AS total_tokens,
				sum((NULLIF(call ->> 'estimated_cost_usd', ''))::numeric)
					AS estimated_cost_usd
			FROM {} t,
				LATERAL jsonb_array_elements(
					coalesce(t.details -> 'llm_usage' -> 'calls', '[]'::jsonb)
				) AS call
			WHERE {}
			GROUP BY model, reasoning_effort
			ORDER BY coalesce(sum((NULLIF(call ->> 'estimated_cost_usd', ''))::numeric), 0) DESC,
				call_count DESC,
				model ASC,
				reasoning_effort ASC NULLS LAST
			"""
		).format(
			sql.Identifier(tables.chat_turn_observations),
			_time_window_filter(time_window),
		)
	).fetchall()
	return _model_usage_rows_from_raw(rows)


def _load_model_cost_days(
	conn,
	tables: ObservabilityTableNames,
	time_window: AdminTimeWindow,
) -> tuple[ModelCostDayRow, ...]:
	rows = conn.execute(
		sql.SQL(
			"""
			SELECT
				date_trunc('day', t.started_at)::date AS day,
				coalesce(call ->> 'model', 'unknown') AS model,
				sum((NULLIF(call ->> 'estimated_cost_usd', ''))::numeric)
					AS estimated_cost_usd
			FROM {} t,
				LATERAL jsonb_array_elements(
					coalesce(t.details -> 'llm_usage' -> 'calls', '[]'::jsonb)
				) AS call
			WHERE {}
			GROUP BY day, model
			ORDER BY day ASC, model ASC
			"""
		).format(
			sql.Identifier(tables.chat_turn_observations),
			_time_window_filter(time_window),
		)
	).fetchall()
	return tuple(
		ModelCostDayRow(
			day=row[0],
			model=row[1],
			estimated_cost_usd=_float_or_none(row[2]),
		)
		for row in rows
	)


def _model_usage_rows_from_raw(rows) -> tuple[ModelUsageRow, ...]:
	aggregates: dict[str, dict[str, int | float | None]] = {}
	for row in rows:
		label = _model_label(row[0], row[1])
		entry = aggregates.setdefault(
			label,
			{
				"call_count": 0,
				"input_tokens": 0,
				"cached_input_tokens": 0,
				"cache_write_input_tokens": 0,
				"output_tokens": 0,
				"total_tokens": 0,
				"estimated_cost_usd": None,
			},
		)
		entry["call_count"] = int(entry["call_count"] or 0) + int(row[2])
		entry["input_tokens"] = int(entry["input_tokens"] or 0) + int(row[3])
		entry["cached_input_tokens"] = int(entry["cached_input_tokens"] or 0) + int(
			row[4]
		)
		entry["cache_write_input_tokens"] = int(
			entry["cache_write_input_tokens"] or 0
		) + int(row[5])
		entry["output_tokens"] = int(entry["output_tokens"] or 0) + int(row[6])
		entry["total_tokens"] = int(entry["total_tokens"] or 0) + int(row[7])
		cost = _float_or_none(row[8])
		if cost is not None:
			entry["estimated_cost_usd"] = float(entry["estimated_cost_usd"] or 0.0) + cost
	rows_out = [
		ModelUsageRow(
			model=label,
			call_count=int(entry["call_count"] or 0),
			input_tokens=int(entry["input_tokens"] or 0),
			cached_input_tokens=int(entry["cached_input_tokens"] or 0),
			cache_write_input_tokens=int(
				entry["cache_write_input_tokens"] or 0
			),
			output_tokens=int(entry["output_tokens"] or 0),
			total_tokens=int(entry["total_tokens"] or 0),
			estimated_cost_usd=_round_or_none(
				float(entry["estimated_cost_usd"])
				if entry["estimated_cost_usd"] is not None
				else None
			),
		)
		for label, entry in aggregates.items()
	]
	return tuple(
		sorted(
			rows_out,
			key=lambda row: (
				-(row.estimated_cost_usd or 0.0),
				-row.call_count,
				row.model,
			),
		)[:30]
	)


def _model_labels_from_calls(calls: list[dict[str, Any]]) -> list[str]:
	labels = {
		_model_label(call.get("model"), call.get("reasoning_effort"))
		for call in calls
		if isinstance(call, dict)
	}
	return sorted(label for label in labels if label)


def _model_label(model: Any, reasoning_effort: Any) -> str:
	clean_model = model if isinstance(model, str) and model.strip() else "unknown"
	clean_effort = (
		reasoning_effort.strip()
		if isinstance(reasoning_effort, str) and reasoning_effort.strip()
		else reasoning_effort_for_model(clean_model)
	)
	if clean_effort:
		return f"{clean_model} ({clean_effort})"
	return clean_model


def _load_costly_turns(
	conn,
	tables: ObservabilityTableNames,
	time_window: AdminTimeWindow,
) -> tuple[CostlyTurnRow, ...]:
	rows = conn.execute(
		sql.SQL(
			"""
			SELECT
				t.turn_id,
				t.started_at,
				u.username,
				t.user_id,
				t.duration_ms,
				coalesce(
					t.details -> 'llm_usage' -> 'calls',
					'[]'::jsonb
				) AS llm_calls,
				coalesce(
					(NULLIF(t.details #>> '{{llm_usage,total,total_tokens}}', ''))::numeric,
					0
				) AS total_tokens,
				(NULLIF(t.details #>> '{{llm_usage,total,estimated_cost_usd}}', ''))::numeric
					AS estimated_cost_usd,
				coalesce((NULLIF(t.details ->> 'image_count', ''))::numeric, 0)
					AS image_count
			FROM {} t
			LEFT JOIN {} u ON u.user_id = t.user_id
			WHERE t.details ? 'llm_usage'
				AND {}
			ORDER BY estimated_cost_usd DESC NULLS LAST, t.started_at DESC
			LIMIT 30
			"""
		).format(
			sql.Identifier(tables.chat_turn_observations),
			sql.Identifier(tables.users),
			_time_window_filter(time_window),
		)
	).fetchall()
	return tuple(
		CostlyTurnRow(
			turn_id=row[0],
			started_at=row[1],
			username=row[2],
			user_id=row[3],
			duration_ms=_float_or_none(row[4]),
			models=_model_labels_from_calls(_json_list(row[5])),
			total_tokens=int(row[6]),
			estimated_cost_usd=_float_or_none(row[7]),
			image_count=int(row[8]),
		)
		for row in rows
	)


def _load_turn_detail_row(
	conn,
	tables: ObservabilityTableNames,
	turn_id: str,
) -> dict[str, Any] | None:
	rows = _fetch_dicts(
		conn.execute(
			sql.SQL(
				"""
				SELECT
					t.turn_id,
					u.username,
					t.user_id,
					t.chat_id_hash,
					t.turn_idx,
					t.started_at,
					t.responded_at,
					t.status,
					t.duration_ms,
					t.tool_iterations,
					t.user_message_hash,
					t.user_message_chars,
					t.user_message_logging_mode,
					t.user_message_text,
					t.response_hash,
					t.response_chars,
					t.response_word_count,
					t.response_logging_mode,
					t.response_text,
					t.citation_count,
					t.evidence_density_per_100_words,
					t.caris_version,
					t.details
				FROM {} t
				LEFT JOIN {} u ON u.user_id = t.user_id
				WHERE t.turn_id = %s
				"""
			).format(
				sql.Identifier(tables.chat_turn_observations),
				sql.Identifier(tables.users),
			),
			(turn_id,),
		)
	)
	if not rows:
		return None
	return _with_admin_response_display_text(rows[0])


def _load_chat_history_rows(
	conn,
	tables: ObservabilityTableNames,
	chat_id_hash: str,
) -> tuple[dict[str, Any], ...]:
	"""Reconstruct a chat's full transcript from sibling turn observations.

	chat_turn_observations stores only chat_id_hash = SHA3-256(chat_id), never the
	real chat_id, so we cannot reverse the hash or join to the live chat store.
	Instead the conversation is rebuilt from sibling rows sharing the same
	chat_id_hash, ordered by turn_idx.
	This needs no schema change and respects the existing plaintext/hash gate: a
	turn logged hash-only exposes only its hash here, exactly like other private
	text. The drill-in shows full detail regardless of the dashboard persona; the
	lens only filters the landing dashboard.
	"""

	rows = _fetch_dicts(
		conn.execute(
			sql.SQL(
				"""
				SELECT
					t.turn_id,
					t.turn_idx,
					t.started_at,
					t.status,
					t.user_message_logging_mode,
					t.user_message_text,
					t.user_message_hash,
					t.response_logging_mode,
					t.response_text,
					t.response_hash,
					coalesce(es.escalations, '[]'::jsonb) AS escalations,
					coalesce(th.themes, '[]'::jsonb) AS themes
				FROM {} t
				LEFT JOIN LATERAL (
					SELECT jsonb_agg(
						jsonb_build_object(
							'escalation_id', ordered.escalation_id,
							'escalation_type', ordered.escalation_type,
							'priority', ordered.priority,
							'reason_hash', ordered.reason_hash,
							'reason_logging_mode', ordered.reason_logging_mode,
							'reason_text', ordered.reason_text,
							'review_status', ordered.review_status,
							'created_at', ordered.created_at,
							'created_at_label', to_char(ordered.created_at, 'YYYY-MM-DD HH24:MI'),
							'turn_id', ordered.turn_id
						)
					) AS escalations
					FROM (
						SELECT *
						FROM {} es
						WHERE es.turn_id = t.turn_id
						ORDER BY es.priority DESC, es.created_at DESC,
							es.escalation_type ASC
					) ordered
				) es ON true
				LEFT JOIN LATERAL (
					SELECT jsonb_agg(
						jsonb_build_object(
							'theme_idx', ordered.theme_idx,
							'theme_key', ordered.theme_key,
							'subtheme_key', ordered.subtheme_key,
							'confidence', ordered.confidence,
							'is_primary', ordered.is_primary
						)
					) AS themes
					FROM (
						SELECT *
						FROM {} th
						WHERE th.turn_id = t.turn_id
						ORDER BY th.theme_idx ASC
					) ordered
				) th ON true
				WHERE t.chat_id_hash = %s
				ORDER BY t.turn_idx ASC
				"""
			).format(
				sql.Identifier(tables.chat_turn_observations),
				sql.Identifier(tables.chat_turn_escalations),
				sql.Identifier(tables.chat_turn_themes),
			),
			(chat_id_hash,),
		)
	)
	return tuple(
		_chat_history_row_with_escalation_summary(
			_with_admin_response_display_text(row)
		)
		for row in rows
	)


def _with_admin_response_display_text(row: dict[str, Any]) -> dict[str, Any]:
	response_text = row.get("response_text")
	row["response_display_text"] = (
		_strip_admin_response_markers(response_text)
		if isinstance(response_text, str)
		else None
	)
	return row


def _strip_admin_response_markers(text: str) -> str:
	cleaned = _ADMIN_RESPONSE_MARKER_RE.sub("", text)
	cleaned = re.sub(r"[ \t]+([.,!?;:])", r"\1", cleaned)
	cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
	cleaned = "\n".join(line.rstrip() for line in cleaned.splitlines())
	return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _chat_history_row_with_escalation_summary(row: dict[str, Any]) -> dict[str, Any]:
	escalations = _json_list(row.get("escalations"))
	themes = _json_list(row.get("themes"))
	priorities = [
		priority
		for escalation in escalations
		if (priority := _int_or_none(escalation.get("priority"))) is not None
	]
	row["escalations"] = escalations
	row["themes"] = _theme_tree_from_theme_rows(
		themes,
		preserve_assignment_order=True,
	)
	row["highest_priority"] = max(priorities) if priorities else None
	row["has_new_escalation"] = any(
		escalation.get("review_status") == "new" for escalation in escalations
	)
	row["escalation_types"] = tuple(
		dict.fromkeys(
			escalation.get("escalation_type")
			for escalation in escalations
			if isinstance(escalation.get("escalation_type"), str)
		)
	)
	return row


def _load_turn_tool_rows(
	conn,
	tables: ObservabilityTableNames,
	turn_id: str,
) -> tuple[dict[str, Any], ...]:
	return _fetch_dicts(
		conn.execute(
			sql.SQL(
				"""
				SELECT
					tool_call_id,
					turn_id,
					iteration,
					sequence_idx,
					batch_id,
					tool_type,
					started_at,
					finished_at,
					duration_ms,
					status,
					request_details,
					result_details,
					error_type,
					error_message,
					caris_version
				FROM {}
				WHERE turn_id = %s
				ORDER BY sequence_idx ASC
				"""
			).format(sql.Identifier(tables.chat_tool_call_observations)),
			(turn_id,),
		)
	)


def _load_turn_retrieval_rows(
	conn,
	tables: ObservabilityTableNames,
	turn_id: str,
) -> tuple[dict[str, Any], ...]:
	return _fetch_dicts(
		conn.execute(
			sql.SQL(
				"""
				SELECT
					r.retrieval_id,
					r.tool_call_id,
					tc.iteration,
					tc.sequence_idx,
					r.retrieval_kind,
					r.text_search_mode,
					r.case_sensitive,
					r.query_hash,
					r.query_chars,
					r.query_logging_mode,
					r.query_text,
					r.range_start,
					r.range_end,
					r.document_name,
					r.document_filename,
					r.returned_count,
					r.range_exhausted,
					r.candidate_embedding_count,
					r.unique_chunk_count,
					r.chunk_chars_avg,
					r.score_top,
					r.score_lowest,
					r.score_avg,
					r.score_median,
					r.score_stddev,
					r.top_source_documents,
					r.embedding_duration_ms,
					r.db_duration_ms,
					r.caris_version,
					r.details
				FROM {} r
				JOIN {} tc ON tc.tool_call_id = r.tool_call_id
				WHERE tc.turn_id = %s
				ORDER BY tc.sequence_idx ASC
				"""
			).format(
				sql.Identifier(tables.chat_rag_retrieval_observations),
				sql.Identifier(tables.chat_tool_call_observations),
			),
			(turn_id,),
		)
	)


def _load_turn_retrieval_chunk_rows(
	conn,
	tables: ObservabilityTableNames,
	turn_id: str,
) -> tuple[dict[str, Any], ...]:
	return _fetch_dicts(
		conn.execute(
			sql.SQL(
				"""
				SELECT
					rc.retrieval_chunk_id,
					rc.retrieval_id,
					r.tool_call_id,
					tc.sequence_idx AS tool_sequence_idx,
					rc.rank,
					rc.dc_id,
					rc.doc_id,
					rc.document_name,
					rc.filename,
					rc.page_start,
					rc.page_end,
					rc.chunk_idx,
					rc.chunk_chars,
					rc.chunk_content,
					rc.score,
					rc.matched_embedding_type,
					rc.matched_text,
					rc.caris_version
				FROM {} rc
				JOIN {} r ON r.retrieval_id = rc.retrieval_id
				JOIN {} tc ON tc.tool_call_id = r.tool_call_id
				WHERE tc.turn_id = %s
				ORDER BY tc.sequence_idx ASC, rc.rank ASC
				"""
			).format(
				sql.Identifier(tables.chat_rag_retrieval_chunks),
				sql.Identifier(tables.chat_rag_retrieval_observations),
				sql.Identifier(tables.chat_tool_call_observations),
			),
			(turn_id,),
		)
	)


def _load_turn_citation_rows(
	conn,
	tables: ObservabilityTableNames,
	turn_id: str,
) -> tuple[dict[str, Any], ...]:
	return _fetch_dicts(
		conn.execute(
			sql.SQL(
				"""
				SELECT
					turn_citation_id,
					turn_id,
					citation_idx,
					dc_id,
					doc_id,
					retrieval_id,
					score,
					document_name,
					filename,
					page_start,
					page_end,
					caris_version
				FROM {}
				WHERE turn_id = %s
				ORDER BY citation_idx ASC
				"""
			).format(sql.Identifier(tables.chat_turn_citations)),
			(turn_id,),
		)
	)


def _load_turn_claim_rows(
	conn,
	tables: ObservabilityTableNames,
	turn_id: str,
) -> tuple[dict[str, Any], ...]:
	return _fetch_dicts(
		conn.execute(
			sql.SQL(
				"""
				SELECT
					c.claim_id,
					c.turn_id,
					c.claim_idx,
					c.claim_hash,
					c.claim_logging_mode,
					c.claim_text,
					count(cc.turn_citation_id) AS linked_citation_count,
					c.details,
					c.caris_version
				FROM {} c
				LEFT JOIN {} cc ON cc.claim_id = c.claim_id
				WHERE c.turn_id = %s
				GROUP BY c.claim_id
				ORDER BY c.claim_idx ASC
				"""
			).format(
				sql.Identifier(tables.chat_response_claims),
				sql.Identifier(tables.chat_response_claim_citations),
			),
			(turn_id,),
		)
	)


def _load_turn_claim_citation_rows(
	conn,
	tables: ObservabilityTableNames,
	turn_id: str,
) -> tuple[dict[str, Any], ...]:
	return _fetch_dicts(
		conn.execute(
			sql.SQL(
				"""
				SELECT
					cc.claim_id,
					c.claim_idx,
					c.claim_hash,
					cc.turn_citation_id,
					tc.citation_idx,
					cc.support_role,
					tc.dc_id,
					tc.doc_id,
					tc.retrieval_id,
					tc.score,
					tc.document_name,
					tc.filename,
					tc.page_start,
					tc.page_end
				FROM {} cc
				JOIN {} c ON c.claim_id = cc.claim_id
				JOIN {} tc ON tc.turn_citation_id = cc.turn_citation_id
				WHERE c.turn_id = %s
				ORDER BY c.claim_idx ASC, tc.citation_idx ASC
				"""
			).format(
				sql.Identifier(tables.chat_response_claim_citations),
				sql.Identifier(tables.chat_response_claims),
				sql.Identifier(tables.chat_turn_citations),
			),
			(turn_id,),
		)
	)


def _load_turn_note_rows(
	conn,
	tables: ObservabilityTableNames,
	turn_id: str,
) -> tuple[dict[str, Any], ...]:
	return _fetch_dicts(
		conn.execute(
			sql.SQL(
				"""
				SELECT
					note_id,
					turn_id,
					note_type,
					note_idx,
					content_hash,
					content_logging_mode,
					content_text,
					caris_version
				FROM {}
				WHERE turn_id = %s
				ORDER BY note_type ASC, note_idx ASC
				"""
			).format(sql.Identifier(tables.chat_turn_notes)),
			(turn_id,),
		)
	)


def _load_turn_evaluation_row(
	conn,
	tables: ObservabilityTableNames,
	turn_id: str,
) -> dict[str, Any] | None:
	rows = _fetch_dicts(
		conn.execute(
			sql.SQL(
				"""
				SELECT
					turn_id,
					source_agreement_score,
					source_agreement_reason_hash,
					source_agreement_reason_logging_mode,
					source_agreement_reason_text,
					confidence_score,
					uncertainty_reasons,
					details,
					caris_version
				FROM {}
				WHERE turn_id = %s
				"""
			).format(sql.Identifier(tables.chat_turn_evaluations)),
			(turn_id,),
		)
	)
	return rows[0] if rows else None


def _load_turn_theme_rows(
	conn,
	tables: ObservabilityTableNames,
	turn_id: str,
) -> tuple[dict[str, Any], ...]:
	rows = _fetch_dicts(
		conn.execute(
			sql.SQL(
				"""
				SELECT
					theme_id,
					turn_id,
					theme_idx,
					theme_key,
					subtheme_key,
					confidence,
					is_primary,
					created_at,
					caris_version
				FROM {}
				WHERE turn_id = %s
				ORDER BY theme_idx ASC
				"""
			).format(sql.Identifier(tables.chat_turn_themes)),
			(turn_id,),
		)
	)
	for row in rows:
		theme_key = str(row.get("theme_key") or "")
		subtheme_key = row.get("subtheme_key")
		subtheme = subtheme_key if isinstance(subtheme_key, str) else None
		row["theme_label"] = theme_label(theme_key)
		row["subtheme_label"] = subtheme_label(theme_key, subtheme)
	return rows


def _load_turn_escalation_rows(
	conn,
	tables: ObservabilityTableNames,
	turn_id: str,
) -> tuple[dict[str, Any], ...]:
	return _fetch_dicts(
		conn.execute(
			sql.SQL(
				"""
				SELECT
					es.escalation_id,
					es.turn_id,
					es.escalation_type,
					es.priority,
					es.reason_hash,
					es.reason_logging_mode,
					es.reason_text,
					es.review_status,
					es.reviewed_at,
					es.reviewer_user_id,
					ru.username AS reviewer_username,
					es.review_notes,
					es.created_at,
					es.caris_version
				FROM {} es
				LEFT JOIN {} ru ON ru.user_id = es.reviewer_user_id
				WHERE es.turn_id = %s
				ORDER BY es.created_at ASC, es.escalation_type ASC
				"""
			).format(
				sql.Identifier(tables.chat_turn_escalations),
				sql.Identifier(tables.users),
			),
			(turn_id,),
		)
	)


def _build_charts(
	activity_days: tuple[ActivityDayRow, ...],
	tool_usage: tuple[ToolUsageRow, ...],
	escalation_queue: EscalationQueue,
	top_themes: tuple[TopThemeRow, ...],
	confidence_buckets: tuple[ScoreBucketRow, ...],
	source_agreement_buckets: tuple[ScoreBucketRow, ...],
	retrieval_score_buckets: tuple[ScoreBucketRow, ...],
	model_cost_days: tuple[ModelCostDayRow, ...],
) -> AdminCharts:
	activity_labels = [row.day.isoformat() for row in activity_days]
	# Chart escalation distribution over the aggregated groups (presentation
	# units), consistent with the queue the admin sees under the active filters.
	escalation_status_counts: dict[str, int] = {"new": 0, "read": 0}
	escalation_type_counts: dict[str, int] = {
		escalation_type: 0
		for escalation_type in escalation_queue.filters.escalation_types
	}
	for group in (*escalation_queue.new_groups, *escalation_queue.read_groups):
		escalation_status_counts[group.review_status] = (
			escalation_status_counts.get(group.review_status, 0) + 1
		)
		for item in group.items:
			escalation_type_counts[item.escalation_type] = (
				escalation_type_counts.get(item.escalation_type, 0) + 1
			)
	tool_usage_by_type = {row.tool_type: row for row in tool_usage}
	model_cost_labels = activity_labels or sorted(
		{row.day.isoformat() for row in model_cost_days}
	)
	model_names = sorted({row.model for row in model_cost_days})
	model_cost_by_day = {
		(row.day.isoformat(), row.model): row.estimated_cost_usd
		for row in model_cost_days
	}

	def model_cost_for_label(day_label: str, model: str) -> float | None:
		key = (day_label, model)
		if key not in model_cost_by_day:
			return 0.0
		return model_cost_by_day[key]

	return AdminCharts(
		activity={
			"labels": activity_labels,
			"turns": [row.turn_count for row in activity_days],
			"escalations": [row.escalation_count for row in activity_days],
		},
		quality={
			"labels": activity_labels,
			"avg_duration_s": [
				_round_or_none(_seconds(row.avg_duration_ms)) for row in activity_days
			],
			"avg_confidence": [
				_round_or_none(row.avg_confidence_score) for row in activity_days
			],
			"avg_source_agreement": [
				_round_or_none(row.avg_source_agreement_score)
				for row in activity_days
			],
			"confidence_buckets": {
				"labels": [row.bucket for row in confidence_buckets],
				"counts": [row.count for row in confidence_buckets],
			},
			"source_agreement_buckets": {
				"labels": [row.bucket for row in source_agreement_buckets],
				"counts": [row.count for row in source_agreement_buckets],
			},
			"estimated_cost_usd": [
				_round_or_none(row.total_estimated_cost_usd) for row in activity_days
			],
			"total_tokens": [row.total_tokens for row in activity_days],
		},
		tool_usage={
			"labels": list(ALL_TOOL_TYPES),
			"calls": [
				tool_usage_by_type[tool_type].call_count
				if tool_type in tool_usage_by_type
				else 0
				for tool_type in ALL_TOOL_TYPES
			],
			"avg_duration_s": [
				_round_or_none(_seconds(tool_usage_by_type[tool_type].avg_duration_ms))
				if tool_type in tool_usage_by_type
				else None
				for tool_type in ALL_TOOL_TYPES
			],
			"failures": [
				tool_usage_by_type[tool_type].failed_count
				if tool_type in tool_usage_by_type
				else 0
				for tool_type in ALL_TOOL_TYPES
			],
		},
		escalations={
			"status_labels": list(escalation_status_counts),
			"status_counts": list(escalation_status_counts.values()),
			"type_labels": list(escalation_type_counts),
			"type_counts": list(escalation_type_counts.values()),
		},
		themes={
			"labels": [row.label for row in top_themes],
			"counts": [row.turn_count for row in top_themes],
		},
		retrieval_scores={
			"labels": [row.bucket for row in retrieval_score_buckets],
			"counts": [row.count for row in retrieval_score_buckets],
		},
		model_usage={
			"labels": model_cost_labels,
			"datasets": [
				{
					"label": model,
					"data": [
						_round_cost_or_none(model_cost_for_label(label, model))
						for label in model_cost_labels
					],
				}
				for model in model_names
			],
		},
	)


def _bucket_rows_with_zeros(
	rows: list[Any],
	labels: tuple[str, ...],
) -> tuple[ScoreBucketRow, ...]:
	counts = {row[0]: int(row[1]) for row in rows}
	return tuple(
		ScoreBucketRow(bucket=label, count=counts.get(label, 0))
		for label in labels
	)


def _float_or_none(value: Any) -> float | None:
	if value is None:
		return None
	if isinstance(value, Decimal):
		return float(value)
	return float(value)


def _int_or_none(value: Any) -> int | None:
	if value is None:
		return None
	try:
		return int(value)
	except (TypeError, ValueError):
		return None


def _round_or_none(value: float | None) -> float | None:
	return round(value, 2) if value is not None else None


def _round_cost_or_none(value: float | None) -> float | None:
	return round(value, 4) if value is not None else None


def _seconds(duration_ms: float | None) -> float | None:
	return duration_ms / 1000 if duration_ms is not None else None


def _json_list(value: Any) -> list[dict[str, Any]]:
	return value if isinstance(value, list) else []


def _json_dict(value: Any) -> dict[str, Any]:
	return value if isinstance(value, dict) else {}


def _text_details(value: Any) -> dict[str, str | None]:
	if not isinstance(value, dict):
		return {"hash": None, "mode": None, "text": None}
	return {
		"hash": value.get("sha3_256")
		if isinstance(value.get("sha3_256"), str)
		else None,
		"mode": value.get("mode") if isinstance(value.get("mode"), str) else None,
		"text": value.get("text") if isinstance(value.get("text"), str) else None,
	}


def _fetch_dicts(cursor) -> tuple[dict[str, Any], ...]:
	columns = [
		getattr(column, "name", column[0])
		for column in (cursor.description or ())
	]
	return tuple(dict(zip(columns, row, strict=True)) for row in cursor.fetchall())
