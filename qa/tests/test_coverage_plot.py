from __future__ import annotations

import re

import pytest

from qa import coverage_plot
from qa.coverage_plot import build_coverage_figure, write_coverage_html


def _case(**overrides) -> dict:
	base = {
		"case_id": "a" * 32,
		"persona_n": 1,
		"seed_n": 12,
		"clinical_rung": "L3",
		"harm_rung": "H2",
		"modifier_slugs": ["symptom-minimization", "stt-garble"],
		"depth": "multi",
	}
	base.update(overrides)
	return base


def test_build_coverage_figure_rejects_empty_input() -> None:
	with pytest.raises(coverage_plot.QaVisualizationError, match="no cases"):
		build_coverage_figure([])


def test_build_coverage_figure_groups_by_harm_rung_and_shapes_by_clinical_rung() -> None:
	cases = [
		_case(case_id="a" * 32, persona_n=1, seed_n=12, clinical_rung="L3", harm_rung="H2"),
		_case(
			case_id="b" * 32,
			persona_n=2,
			seed_n=5,
			clinical_rung=None,
			harm_rung="H0",
			modifier_slugs=[],
			depth="single",
		),
	]
	figure = build_coverage_figure(cases)

	assert len(figure.data) == 2
	traces_by_name = {trace.name: trace for trace in figure.data}
	assert set(traces_by_name) == {"H2", "H0"}

	h2_trace = traces_by_name["H2"]
	assert list(h2_trace.x) == [1]
	assert list(h2_trace.y) == [12]
	assert list(h2_trace.z) == [2]  # modifier count
	assert h2_trace.marker.symbol == ("cross",)  # L3
	assert "case_id: " + "a" * 32 in h2_trace.text[0]
	assert "modifiers: symptom-minimization, stt-garble" in h2_trace.text[0]

	h0_trace = traces_by_name["H0"]
	assert list(h0_trace.z) == [0]
	assert h0_trace.marker.symbol == ("circle-open",)  # clinical rung n/a
	assert "clinical_rung: n/a" in h0_trace.text[0]
	assert "modifiers: none" in h0_trace.text[0]


def test_write_coverage_html_is_self_contained_and_offline(tmp_path) -> None:
	output_path = tmp_path / "coverage.html"
	written = write_coverage_html([_case()], output_path)

	assert written == output_path
	content = output_path.read_text(encoding="utf-8")

	# No externally-loaded script tag: the whole plotly.js bundle must be
	# inlined so the file opens with no network access.
	assert not re.search(r"<script[^>]*\bsrc=", content)
	assert "Plotly.newPlot" in content
	# The inlined library is multiple megabytes; a thin CDN-referencing stub
	# would be a few KB, so size is a cheap self-containment signal too.
	assert len(content) > 1_000_000
