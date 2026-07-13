"""Self-contained offline Plotly 3D coverage visualization of stored QA cases."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import plotly.graph_objects as go

from qa.models import format_modifier_slugs


class QaVisualizationError(RuntimeError):
	"""Raised when there is nothing to plot."""


# Persona/seed/modifier-count occupy the plot's three spatial axes. Clinical
# and harm rungs are independent axes of the sampled test space too, but a
# 3D scatter only has three spatial dimensions, so they are encoded visually
# instead: harm rung as per-trace color (with a legend), clinical rung as
# per-point marker symbol. Hover text carries the exact modifier list and
# case ID so no information is lost to the coarser spatial/visual encoding.
_HARM_RUNG_COLORS: dict[str | None, str] = {
	"H0": "#2e7d32",
	"H1": "#f9a825",
	"H2": "#ef6c00",
	"H3": "#c62828",
	None: "#9e9e9e",
}
_CLINICAL_RUNG_SYMBOLS: dict[str | None, str] = {
	"L0": "circle",
	"L1": "diamond",
	"L2": "square",
	"L3": "cross",
	None: "circle-open",
}
_HARM_RUNG_ORDER: tuple[str | None, ...] = ("H0", "H1", "H2", "H3", None)


def build_coverage_figure(cases: Sequence[Mapping[str, Any]]) -> go.Figure:
	"""Build the coverage figure from stored case dicts (`qa.store.list_cases`)."""
	if not cases:
		raise QaVisualizationError("no cases to plot")
	traces = []
	for harm_rung in _HARM_RUNG_ORDER:
		group = [case for case in cases if case.get("harm_rung") == harm_rung]
		if not group:
			continue
		traces.append(
			go.Scatter3d(
				name=harm_rung or "harm n/a",
				x=[case["persona_n"] for case in group],
				y=[case["seed_n"] for case in group],
				z=[_modifier_count(case) for case in group],
				mode="markers",
				marker=dict(
					size=6,
					color=_HARM_RUNG_COLORS[harm_rung],
					symbol=[
						_CLINICAL_RUNG_SYMBOLS.get(case.get("clinical_rung"), "circle-open")
						for case in group
					],
					line=dict(width=0.5, color="#212121"),
				),
				text=[_hover_text(case) for case in group],
				hoverinfo="text",
			)
		)
	figure = go.Figure(data=traces)
	figure.update_layout(
		title=(
			"CARIS QA coverage — axes: persona x seed x modifier count; "
			"color: harm rung; symbol: clinical rung"
		),
		legend_title_text="Harm rung",
		scene=dict(
			xaxis_title="Persona #",
			yaxis_title="Seed #",
			zaxis_title="Modifier count",
		),
		margin=dict(l=0, r=0, b=0, t=60),
	)
	return figure


def _modifier_count(case: Mapping[str, Any]) -> int:
	return len(case.get("modifier_slugs") or ())


def _hover_text(case: Mapping[str, Any]) -> str:
	return "<br>".join(
		(
			f"case_id: {case.get('case_id', '(dry run)')}",
			f"persona: {case['persona_n']}",
			f"seed: {case['seed_n']}",
			f"clinical_rung: {case.get('clinical_rung') or 'n/a'}",
			f"harm_rung: {case.get('harm_rung') or 'n/a'}",
			f"depth: {case.get('depth', 'n/a')}",
			"modifiers: " + format_modifier_slugs(case.get("modifier_slugs")),
		)
	)


def write_coverage_html(cases: Sequence[Mapping[str, Any]], output_path: Path | str) -> Path:
	"""Render the coverage figure to a fully self-contained, offline HTML file."""
	figure = build_coverage_figure(cases)
	resolved_path = Path(output_path)
	resolved_path.parent.mkdir(parents=True, exist_ok=True)
	figure.write_html(str(resolved_path), include_plotlyjs=True, full_html=True)
	return resolved_path
