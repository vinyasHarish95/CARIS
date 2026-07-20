from decimal import Decimal

from backend.admin_dashboard import (
	ALL_ESCALATION_TYPES,
	DEFAULT_ADMIN_TIME_WINDOW_KEY,
	DEFAULT_DASHBOARD_VIEW,
	DashboardPreferences,
	_model_label,
	_model_usage_rows_from_raw,
	compute_effective_filters,
	escalation_type_filter_options,
	resolve_admin_time_window,
	resolve_dashboard_persona,
	resolve_escalation_type_filter,
)
from config import RAG_INGESTION_LLM_MODEL, USER_FACING_LLM_MODEL


def test_resolve_admin_time_window_defaults_for_missing_or_unknown_keys() -> None:
	default_window = resolve_admin_time_window(DEFAULT_ADMIN_TIME_WINDOW_KEY)

	assert resolve_admin_time_window(None) == default_window
	assert resolve_admin_time_window("   ") == default_window
	assert resolve_admin_time_window("unknown") == default_window


def test_resolve_admin_time_window_normalizes_case_and_whitespace() -> None:
	window = resolve_admin_time_window("  24H ")

	assert window.key == "24h"
	assert window.interval_sql == "24 hours"


def test_escalation_type_vocabulary_is_consistent_across_modules() -> None:
	# The calibration registry, the observability Literal, and the dashboard
	# persona vocabulary must not drift apart.
	from typing import get_args

	from backend.calibration import ESCALATION_TYPES
	from backend.observability import EscalationType

	calibration_keys = tuple(info.key for info in ESCALATION_TYPES)
	assert set(calibration_keys) == set(get_args(EscalationType))
	assert set(calibration_keys) == set(ALL_ESCALATION_TYPES)


def test_calibration_ladders_are_contiguous_and_cover_0_to_100() -> None:
	from backend.calibration import (
		CONFIDENCE_LADDER,
		PRIORITY_LADDER,
		SOURCE_AGREEMENT_LADDER,
	)

	for ladder in (PRIORITY_LADDER, CONFIDENCE_LADDER, SOURCE_AGREEMENT_LADDER):
		assert len(ladder) == 10
		assert ladder[0].low == 0
		assert ladder[-1].high == 100
		for previous, current in zip(ladder, ladder[1:]):
			assert current.low == previous.high + 1


def test_resolve_dashboard_persona_defaults_to_medical_for_unknown() -> None:
	assert DEFAULT_DASHBOARD_VIEW == "medical"
	assert resolve_dashboard_persona(None).key == "medical"
	assert resolve_dashboard_persona("  ").key == "medical"
	assert resolve_dashboard_persona("not-a-view").key == "medical"
	# Retired lenses fall back to the default rather than erroring.
	assert resolve_dashboard_persona("social").key == "medical"
	assert resolve_dashboard_persona("technical").key == "medical"
	assert resolve_dashboard_persona("SUPERADMIN").key == "superadmin"


def test_dashboard_personas_are_two_lenses_only() -> None:
	# Medical shows every patient-care escalation type but hides `security`, which
	# is operational telemetry. Everything shows all types and dashboard sections.
	from backend.admin_dashboard import dashboard_view_options

	assert {p.key for p in dashboard_view_options()} == {"medical", "superadmin"}

	medical = resolve_dashboard_persona("medical")
	assert "security" not in medical.escalation_types
	assert set(medical.escalation_types) == set(ALL_ESCALATION_TYPES) - {"security"}
	assert medical.sections == frozenset({"escalations", "top_sources"})

	everything = resolve_dashboard_persona("superadmin")
	assert set(everything.escalation_types) == set(ALL_ESCALATION_TYPES)


def test_escalation_type_filter_options_follow_dashboard_lens() -> None:
	medical = resolve_dashboard_persona("medical")
	medical_options = escalation_type_filter_options(medical)

	assert [option.key for option in medical_options] == [
		"all",
		"medical",
		"mental",
		"social",
		"contact_request",
		"other",
	]
	assert "security" not in {option.key for option in medical_options}
	assert resolve_escalation_type_filter(" CONTACT_REQUEST ") == "contact_request"
	assert resolve_escalation_type_filter("unknown") == "all"


def test_compute_effective_filters_uses_persisted_preferences() -> None:
	prefs = DashboardPreferences(
		user_id="u" * 64,
		dashboard_view="medical",
		time_window_key="7d",
		escalation_priority_threshold=30,
		escalation_type_filter="medical",
	)
	filters = compute_effective_filters(prefs)

	assert filters.time_window.key == "7d"
	assert filters.priority_threshold == 30
	assert filters.escalation_types == ("medical",)


def test_compute_effective_filters_all_type_uses_view_lens_types() -> None:
	prefs = DashboardPreferences(
		user_id="u" * 64,
		dashboard_view="medical",
		time_window_key="all",
		escalation_priority_threshold=40,
		escalation_type_filter="all",
	)
	medical_types = ("medical", "mental", "social", "contact_request", "other")

	assert compute_effective_filters(prefs).escalation_types == medical_types


def test_compute_effective_filters_ignores_type_outside_view_lens() -> None:
	prefs = DashboardPreferences(
		user_id="u" * 64,
		dashboard_view="medical",
		time_window_key="all",
		escalation_priority_threshold=40,
		escalation_type_filter="security",
	)
	medical_types = ("medical", "mental", "social", "contact_request", "other")

	assert compute_effective_filters(prefs).escalation_types == medical_types


def test_model_usage_rows_aggregate_equivalent_model_effort_labels() -> None:
	rows = [
		(USER_FACING_LLM_MODEL, "low", 1, 10, 2, 1, 3, 13, Decimal("0.010")),
		(USER_FACING_LLM_MODEL, " low ", 2, 20, 4, 2, 6, 26, Decimal("0.025")),
		("unknown-model", None, 5, 1, 0, 0, 1, 2, None),
	]

	usage_rows = _model_usage_rows_from_raw(rows)

	assert usage_rows[0].model == f"{USER_FACING_LLM_MODEL} (low)"
	assert usage_rows[0].call_count == 3
	assert usage_rows[0].input_tokens == 30
	assert usage_rows[0].cached_input_tokens == 6
	assert usage_rows[0].cache_write_input_tokens == 3
	assert usage_rows[0].output_tokens == 9
	assert usage_rows[0].total_tokens == 39
	assert usage_rows[0].estimated_cost_usd == 0.04
	assert usage_rows[1].model == "unknown-model"
	assert usage_rows[1].estimated_cost_usd is None


def test_model_label_infers_reasoning_effort_for_configured_models() -> None:
	# Sol is shared by low-reasoning ingestion/chat and no-reasoning voice tiers,
	# so a model-only historical row cannot safely infer one effort.
	assert _model_label(RAG_INGESTION_LLM_MODEL, None) == RAG_INGESTION_LLM_MODEL
	assert _model_label(USER_FACING_LLM_MODEL, None) == USER_FACING_LLM_MODEL
	assert _model_label("custom-model", "  high ") == "custom-model (high)"
	assert _model_label("", None) == "unknown"
