from __future__ import annotations

import re

import pytest

from qa import coverage_plot
from qa.coverage_plot import build_coverage_payload, write_coverage_html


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


def test_build_coverage_payload_rejects_empty_input() -> None:
	with pytest.raises(coverage_plot.QaVisualizationError, match="no cases"):
		build_coverage_payload([])


def test_build_coverage_payload_shapes_cases_and_rung_colors() -> None:
	cases = [
		_case(),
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

	payload = build_coverage_payload(cases)

	first, second = payload["cases"]
	assert first == {
		"caseId": "a" * 32,
		"persona": 1,
		"seed": 12,
		"modifierCount": 2,
		"modifiers": ["symptom-minimization", "stt-garble"],
		"clinical": "L3",
		"harm": "H2",
		"depth": "multi",
	}
	# A seed that does not declare an axis stays null so the scene renders
	# that half neutral instead of inventing a rung.
	assert second["clinical"] is None
	assert second["harm"] == "H0"
	assert second["modifierCount"] == 0
	assert set(payload["clinicalColors"]) == {"L0", "L1", "L2", "L3"}
	assert set(payload["harmColors"]) == {"H0", "H1", "H2", "H3"}
	assert payload["naColor"]


def test_build_coverage_payload_uses_full_corpus_extents_with_widening() -> None:
	# Coverage semantics: the axes span the whole corpus space so empty
	# regions are visible, and observed out-of-contract values widen rather
	# than clip.
	payload = build_coverage_payload([_case()])
	assert payload["personaMax"] == 100
	assert payload["seedMax"] == 70
	assert payload["modifierMax"] == 2

	widened = build_coverage_payload(
		[_case(persona_n=140, seed_n=90, modifier_slugs=["a", "b", "c", "d"])]
	)
	assert widened["personaMax"] == 140
	assert widened["seedMax"] == 90
	assert widened["modifierMax"] == 4


def test_write_coverage_html_is_self_contained_and_offline(tmp_path) -> None:
	output_path = tmp_path / "nested" / "coverage.html"
	written = write_coverage_html([_case()], output_path)

	assert written == output_path
	content = output_path.read_text(encoding="utf-8")

	# No externally-loaded script tag: three.js and the scene app must be
	# inlined so the file opens with no network access.
	assert not re.search(r"<script[^>]*\bsrc=", content)
	assert "Three.js Authors" in content
	assert "QA_COVERAGE_DATA" in content
	assert "symptom-minimization" in content
	# The inlined library alone is hundreds of KB; a thin CDN-referencing
	# stub would be a few KB, so size is a cheap self-containment signal too.
	assert len(content) > 600_000


def test_write_coverage_html_escapes_script_terminators_in_case_data(tmp_path) -> None:
	# A stored field containing "</script>" must not terminate the inline
	# data script mid-JSON.
	naughty = _case(modifier_slugs=["</script><script>alert(1)</script>"])
	content = write_coverage_html([naughty], tmp_path / "coverage.html").read_text(
		encoding="utf-8"
	)
	# Only the template's own three closing script tags remain unescaped.
	assert content.count("</script>") == 3
	assert "<\\/script>" in content
