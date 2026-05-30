from decimal import Decimal

from backend.admin_dashboard import (
	DEFAULT_ADMIN_TIME_WINDOW_KEY,
	_model_label,
	_model_usage_rows_from_raw,
	resolve_admin_time_window,
)


def test_resolve_admin_time_window_defaults_for_missing_or_unknown_keys() -> None:
	default_window = resolve_admin_time_window(DEFAULT_ADMIN_TIME_WINDOW_KEY)

	assert resolve_admin_time_window(None) == default_window
	assert resolve_admin_time_window("   ") == default_window
	assert resolve_admin_time_window("unknown") == default_window


def test_resolve_admin_time_window_normalizes_case_and_whitespace() -> None:
	window = resolve_admin_time_window("  24H ")

	assert window.key == "24h"
	assert window.interval_sql == "24 hours"


def test_model_usage_rows_aggregate_equivalent_model_effort_labels() -> None:
	rows = [
		("gpt-5.4-2026-03-05", None, 1, 10, 2, 3, 13, Decimal("0.010")),
		("gpt-5.4-2026-03-05", "low", 2, 20, 4, 6, 26, Decimal("0.025")),
		("unknown-model", None, 5, 1, 0, 1, 2, None),
	]

	usage_rows = _model_usage_rows_from_raw(rows)

	assert usage_rows[0].model == "gpt-5.4-2026-03-05 (low)"
	assert usage_rows[0].call_count == 3
	assert usage_rows[0].input_tokens == 30
	assert usage_rows[0].cached_input_tokens == 6
	assert usage_rows[0].output_tokens == 9
	assert usage_rows[0].total_tokens == 39
	assert usage_rows[0].estimated_cost_usd == 0.04
	assert usage_rows[1].model == "unknown-model"
	assert usage_rows[1].estimated_cost_usd is None


def test_model_label_infers_reasoning_effort_for_pinned_models() -> None:
	assert _model_label("gpt-5.4-mini-2026-03-17", None) == (
		"gpt-5.4-mini-2026-03-17 (none)"
	)
	assert _model_label("custom-model", "  high ") == "custom-model (high)"
	assert _model_label("", None) == "unknown"
