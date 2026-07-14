"""Self-contained offline three.js 3D coverage visualization of stored QA cases."""

from __future__ import annotations

import json
from pathlib import Path
from string import Template
from typing import Any, Mapping, Sequence


class QaVisualizationError(RuntimeError):
	"""Raised when there is nothing to plot."""


_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_THREE_JS = _ASSETS_DIR / "three.min.js"
_APP_JS = _ASSETS_DIR / "coverage_app.js"

# The corpus contract fixes the axis extents (see qa/corpus.py::load_corpus);
# observed values still widen them defensively so a drifted corpus renders
# instead of clipping.
_PERSONA_EXTENT = 100
_SEED_EXTENT = 70
_MODIFIER_EXTENT = 2

# Persona/seed/modifier-count occupy the plot's three spatial axes. Clinical
# and harm rungs are independent axes of the sampled test space too, so each
# case renders as a camera-facing diamond split down the middle: left half
# colored by clinical rung (blue ramp), right half by request-harm rung (red
# ramp), neutral grey for an axis the seed does not declare. Both ramps run
# light -> dark as the rung rises, so severity reads as intensity within each
# hue family.
_CLINICAL_RUNG_COLORS = {
	"L0": "#bdd7e7",
	"L1": "#6baed6",
	"L2": "#3182bd",
	"L3": "#08519c",
}
_HARM_RUNG_COLORS = {
	"H0": "#fcae91",
	"H1": "#fb6a4a",
	"H2": "#de2d26",
	"H3": "#a50f15",
}
_NA_COLOR = "#b0b6bd"

_HTML_TEMPLATE = Template(
	"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CARIS QA coverage</title>
<style>
	html, body { margin: 0; height: 100%; overflow: hidden; }
	body {
		font-family: "Google Sans Flex", "Inter", "Segoe UI", system-ui, sans-serif;
		color: #202124;
		background: #ffffff;
	}
	#scene { position: fixed; inset: 0; }
	#scene canvas { display: block; cursor: grab; }
	header {
		position: fixed; top: 0; left: 0; right: 0;
		padding: 14px 20px 10px;
		pointer-events: none;
		z-index: 2;
	}
	header h1 { margin: 0; font-size: 17px; font-weight: 600; }
	header p { margin: 3px 0 0; font-size: 12px; color: #5f6368; }
	#legend {
		position: fixed; top: 64px; right: 16px;
		background: rgba(255, 255, 255, 0.92);
		border: 1px solid #e3e6ea; border-radius: 8px;
		padding: 10px 14px 12px;
		font-size: 12px;
		user-select: none;
		z-index: 2;
	}
	.legend-title { font-weight: 600; margin: 8px 0 4px; }
	.legend-title:first-child { margin-top: 0; }
	.legend-entry {
		display: flex; align-items: center; gap: 8px;
		padding: 1.5px 0; cursor: pointer;
	}
	.legend-entry.off { opacity: 0.35; }
	.swatch {
		width: 13px; height: 13px; flex: none;
		clip-path: polygon(50% 0, 100% 50%, 50% 100%, 0 50%);
	}
	#tooltip {
		position: fixed; display: none;
		max-width: 340px;
		background: rgba(32, 33, 36, 0.94); color: #f1f3f4;
		border-radius: 8px; padding: 9px 12px;
		font-size: 11.5px; line-height: 1.5;
		pointer-events: none;
		z-index: 3;
	}
	#tooltip .tt-title {
		font-family: ui-monospace, Consolas, monospace;
		font-size: 10.5px; color: #9aa0a6; margin-bottom: 4px;
	}
	#tooltip .tt-label { color: #9aa0a6; display: inline-block; min-width: 66px; }
</style>
</head>
<body>
<div id="scene"></div>
<header>
	<h1>CARIS QA coverage</h1>
	<p>persona &times; seed &times; modifier count &mdash; glyph left half: clinical rung, right half: harm rung
	&middot; cases shown: <span id="shown-count"></span>
	&middot; drag to rotate, shift-drag to pan, scroll to zoom, click legend to filter, double-click to reset</p>
</header>
<div id="legend"></div>
<div id="tooltip"></div>
<script>$three_js</script>
<script>window.QA_COVERAGE_DATA = $payload_json;</script>
<script>$app_js</script>
</body>
</html>
"""
)


def build_coverage_payload(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
	"""Shape stored case dicts (`qa.store.list_cases`) into the scene payload."""
	if not cases:
		raise QaVisualizationError("no cases to plot")
	case_entries = [
		{
			"caseId": str(case.get("case_id", "(dry run)")),
			"persona": int(case["persona_n"]),
			"seed": int(case["seed_n"]),
			"modifierCount": len(case.get("modifier_slugs") or ()),
			"modifiers": list(case.get("modifier_slugs") or ()),
			"clinical": case.get("clinical_rung"),
			"harm": case.get("harm_rung"),
			"depth": str(case.get("depth", "n/a")),
		}
		for case in cases
	]
	return {
		"cases": case_entries,
		"personaMax": max(_PERSONA_EXTENT, *(entry["persona"] for entry in case_entries)),
		"seedMax": max(_SEED_EXTENT, *(entry["seed"] for entry in case_entries)),
		"modifierMax": max(
			_MODIFIER_EXTENT, *(entry["modifierCount"] for entry in case_entries)
		),
		"clinicalColors": _CLINICAL_RUNG_COLORS,
		"harmColors": _HARM_RUNG_COLORS,
		"naColor": _NA_COLOR,
	}


def write_coverage_html(cases: Sequence[Mapping[str, Any]], output_path: Path | str) -> Path:
	"""Render the coverage scene to a fully self-contained, offline HTML file.

	The vendored three.js build and the scene application are inlined, so the
	output has no external script/CDN dependency and works fully offline.
	"""
	payload = build_coverage_payload(cases)
	# "</" must not appear inside an inline <script>: a case field containing
	# "</script>" would otherwise terminate the tag mid-JSON.
	payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
	html = _HTML_TEMPLATE.substitute(
		three_js=_THREE_JS.read_text(encoding="utf-8"),
		payload_json=payload_json,
		app_js=_APP_JS.read_text(encoding="utf-8"),
	)
	resolved_path = Path(output_path)
	resolved_path.parent.mkdir(parents=True, exist_ok=True)
	resolved_path.write_text(html, encoding="utf-8")
	return resolved_path
