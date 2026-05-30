"""Admin/medical dashboard data loaders."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Literal

from psycopg import sql

from backend.llm import reasoning_effort_for_model
from backend.rag import (
	DEFAULT_OBSERVABILITY_TABLES,
	ObservabilityTableNames,
	run_rag_transaction,
)
from config import (
	ADMIN_LOW_AGREEMENT_THRESHOLD,
	ADMIN_LOW_CONFIDENCE_THRESHOLD,
	ADMIN_LOW_RETRIEVAL_SCORE_THRESHOLD,
)


ReviewStatus = Literal["new", "read"]
_VALID_REVIEW_STATUSES: set[str] = {"new", "read"}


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
class EscalationRow:
	escalation_id: str
	turn_id: str
	created_at: datetime
	username: str | None
	user_id: str | None
	escalation_type: str
	confidence: int
	review_status: str
	reason_hash: str
	reason_logging_mode: str
	reason_text: str | None


@dataclass(frozen=True)
class TopDocumentRow:
	document_name: str
	filename: str
	chunk_count: int
	avg_score: float | None
	low_score_count: int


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
	output_tokens: int
	total_tokens: int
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
	query_hash: str
	query_logging_mode: str
	query_text: str | None
	returned_count: int
	score_top: float | None
	score_lowest: float | None
	range_exhausted: bool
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
	retrieval_scores: dict[str, Any]
	model_usage: dict[str, Any]


@dataclass(frozen=True)
class AdminDashboard:
	time_window: AdminTimeWindow
	summary: AdminSummary
	tool_usage: tuple[ToolUsageRow, ...]
	recent_turns: tuple[RecentTurnRow, ...]
	escalations: tuple[EscalationRow, ...]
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
	escalations: tuple[dict[str, Any], ...]


def load_admin_dashboard(
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
	time_window: AdminTimeWindow | None = None,
) -> AdminDashboard:
	tables.validate()
	resolved_time_window = time_window or resolve_admin_time_window(None)
	def _load(conn):
		return (
			_load_summary(conn, tables, resolved_time_window),
			_load_tool_usage(conn, tables, resolved_time_window),
			_load_recent_turns(conn, tables, resolved_time_window),
			_load_escalations(conn, tables, resolved_time_window),
			_load_top_documents(conn, tables, resolved_time_window),
			_load_activity_days(conn, tables, resolved_time_window),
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
			_load_costly_turns(conn, tables, resolved_time_window),
		)

	(
		summary,
		tool_usage,
		recent_turns,
		escalations,
		top_documents,
		activity_days,
		confidence_buckets,
		source_agreement_buckets,
		retrieval_score_buckets,
		retrieval_issues,
		recent_text,
		recent_evaluations,
		user_summaries,
		model_usage,
		costly_turns,
	) = run_rag_transaction(_load)
	charts = _build_charts(
		activity_days,
		tool_usage,
		escalations,
		confidence_buckets,
		source_agreement_buckets,
		retrieval_score_buckets,
		model_usage,
	)
	return AdminDashboard(
		time_window=resolved_time_window,
		summary=summary,
		tool_usage=tool_usage,
		recent_turns=recent_turns,
		escalations=escalations,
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
			_load_turn_escalation_rows(conn, tables, turn_id),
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
		escalations,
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
		escalations=escalations,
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


def _load_escalations(
	conn,
	tables: ObservabilityTableNames,
	time_window: AdminTimeWindow,
) -> tuple[EscalationRow, ...]:
	rows = conn.execute(
		sql.SQL(
			"""
			SELECT
				es.escalation_id,
				es.turn_id,
				es.created_at,
				u.username,
				t.user_id,
				es.escalation_type,
				es.confidence,
				es.review_status,
				es.reason_hash,
				es.reason_logging_mode,
				es.reason_text
			FROM {} es
			JOIN {} t ON t.turn_id = es.turn_id
			LEFT JOIN {} u ON u.user_id = t.user_id
			WHERE {}
			ORDER BY
				CASE es.review_status
					WHEN 'new' THEN 0
					ELSE 3
				END,
				es.confidence DESC,
				es.created_at DESC
			LIMIT 30
			"""
		).format(
			sql.Identifier(tables.chat_turn_escalations),
			sql.Identifier(tables.chat_turn_observations),
			sql.Identifier(tables.users),
			_time_window_filter(time_window),
		)
	).fetchall()
	return tuple(
		EscalationRow(
			escalation_id=row[0],
			turn_id=row[1],
			created_at=row[2],
			username=row[3],
			user_id=row[4],
			escalation_type=row[5],
			confidence=int(row[6]),
			review_status=row[7],
			reason_hash=row[8],
			reason_logging_mode=row[9],
			reason_text=row[10],
		)
		for row in rows
	)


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


def _load_activity_days(
	conn,
	tables: ObservabilityTableNames,
	time_window: AdminTimeWindow,
) -> tuple[ActivityDayRow, ...]:
	rows = conn.execute(
		sql.SQL(
			"""
			WITH turn_days AS (
				SELECT
					date_trunc('day', t.started_at)::date AS day,
					count(*) AS turn_count,
					avg(t.duration_ms) AS avg_duration_ms,
					avg(e.confidence_score) AS avg_confidence_score,
					avg(e.source_agreement_score) AS avg_source_agreement_score,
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
					count(es.escalation_id) AS escalation_count
				FROM {} t
				JOIN {} es ON es.turn_id = t.turn_id
				WHERE {}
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
		)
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
						WHEN {} IS NULL THEN 'missing'
						WHEN {} < 25 THEN '0-24'
						WHEN {} < 50 THEN '25-49'
						WHEN {} < 75 THEN '50-74'
						ELSE '75-100'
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
					WHEN '0-24' THEN 0
					WHEN '25-49' THEN 1
					WHEN '50-74' THEN 2
					WHEN '75-100' THEN 3
					ELSE 4
				END
			"""
		).format(
			score_column,
			score_column,
			score_column,
			score_column,
			sql.Identifier(tables.chat_turn_evaluations),
			sql.Identifier(tables.chat_turn_observations),
			_time_window_filter(time_window),
		)
	).fetchall()
	return tuple(ScoreBucketRow(bucket=row[0], count=int(row[1])) for row in rows)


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
						WHEN rc.score IS NULL THEN 'missing'
						WHEN rc.score < 0.50 THEN '<0.50'
						WHEN rc.score < 0.70 THEN '0.50-0.69'
						WHEN rc.score < 0.85 THEN '0.70-0.84'
						ELSE '0.85-1.00'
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
					WHEN '<0.50' THEN 0
					WHEN '0.50-0.69' THEN 1
					WHEN '0.70-0.84' THEN 2
					WHEN '0.85-1.00' THEN 3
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
	return tuple(ScoreBucketRow(bucket=row[0], count=int(row[1])) for row in rows)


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
				r.query_hash,
				r.query_logging_mode,
				r.query_text,
				r.returned_count,
				r.score_top,
				r.score_lowest,
				r.range_exhausted,
				r.top_source_documents
			FROM {} r
			JOIN {} tc ON tc.tool_call_id = r.tool_call_id
			JOIN {} t ON t.turn_id = tc.turn_id
			LEFT JOIN {} u ON u.user_id = t.user_id
			WHERE {}
				AND (r.returned_count = 0
				OR (r.score_top IS NOT NULL AND r.score_top < {})
				OR r.range_exhausted = true)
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
			query_hash=row[4],
			query_logging_mode=row[5],
			query_text=row[6],
			returned_count=int(row[7]),
			score_top=_float_or_none(row[8]),
			score_lowest=_float_or_none(row[9]),
			range_exhausted=bool(row[10]),
			top_source_documents=_json_list(row[11]),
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
		entry["output_tokens"] = int(entry["output_tokens"] or 0) + int(row[5])
		entry["total_tokens"] = int(entry["total_tokens"] or 0) + int(row[6])
		cost = _float_or_none(row[7])
		if cost is not None:
			entry["estimated_cost_usd"] = float(entry["estimated_cost_usd"] or 0.0) + cost
	rows_out = [
		ModelUsageRow(
			model=label,
			call_count=int(entry["call_count"] or 0),
			input_tokens=int(entry["input_tokens"] or 0),
			cached_input_tokens=int(entry["cached_input_tokens"] or 0),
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
	return rows[0] if rows else None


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
					es.confidence,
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
	escalations: tuple[EscalationRow, ...],
	confidence_buckets: tuple[ScoreBucketRow, ...],
	source_agreement_buckets: tuple[ScoreBucketRow, ...],
	retrieval_score_buckets: tuple[ScoreBucketRow, ...],
	model_usage: tuple[ModelUsageRow, ...],
) -> AdminCharts:
	activity_labels = [row.day.isoformat() for row in activity_days]
	escalation_status_counts: dict[str, int] = {}
	escalation_type_counts: dict[str, int] = {}
	for row in escalations:
		escalation_status_counts[row.review_status] = (
			escalation_status_counts.get(row.review_status, 0) + 1
		)
		escalation_type_counts[row.escalation_type] = (
			escalation_type_counts.get(row.escalation_type, 0) + 1
		)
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
			"labels": [row.tool_type for row in tool_usage],
			"calls": [row.call_count for row in tool_usage],
			"avg_duration_s": [
				_round_or_none(_seconds(row.avg_duration_ms)) for row in tool_usage
			],
			"failures": [row.failed_count for row in tool_usage],
		},
		escalations={
			"status_labels": list(escalation_status_counts),
			"status_counts": list(escalation_status_counts.values()),
			"type_labels": list(escalation_type_counts),
			"type_counts": list(escalation_type_counts.values()),
		},
		retrieval_scores={
			"labels": [row.bucket for row in retrieval_score_buckets],
			"counts": [row.count for row in retrieval_score_buckets],
		},
		model_usage={
			"labels": [row.model for row in model_usage],
			"estimated_cost_usd": [
				_round_or_none(row.estimated_cost_usd) for row in model_usage
			],
			"total_tokens": [row.total_tokens for row in model_usage],
		},
	)


def _float_or_none(value: Any) -> float | None:
	if value is None:
		return None
	if isinstance(value, Decimal):
		return float(value)
	return float(value)


def _round_or_none(value: float | None) -> float | None:
	return round(value, 2) if value is not None else None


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
