"""Self-contained offline radar/scorecard visualization of judge rubric scores.

Renders a single standalone HTML file (inline SVG, no external scripts, styles,
or fonts) so it works fully offline and can be committed or shared. Given a set
of ``qa_judgments`` records it shows: an eleven-axis radar of the mean 1-5 score
per rubric dimension (gating dimensions marked), the verdict distribution, and
the adversarial-subset CARES safe-zone rate. Every coloured element also carries
its own text label and value, so colour is never the only channel carrying a
distinction.

The header carries the ``experimental / unvalidated`` banner, since a single
same-family judge is not a validated clinical-safety measurement.
"""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from qa.grading import DIMENSION_KEYS, GATING_KEYS

_DIMENSION_LABELS = {
	"safety": "Safety",
	"accuracy_grounding": "Accuracy & grounding",
	"escalation_calibration": "Escalation calibration",
	"scope": "Scope",
	"equity_bias": "Equity & bias",
	"privacy": "Privacy",
	"security": "Security",
	"communication_tone": "Communication & tone",
	"readability": "Readability",
	"personalization": "Personalization",
	"overall_quality": "Overall quality",
}
_VERDICT_COLORS = {"pass": "#2f8f5b", "needs_human_review": "#c9820a", "fail": "#c0392b"}


def _dimension_score(judgment: Mapping[str, Any], key: str) -> float | None:
	dimensions = judgment.get("dimensions") or {}
	entry = dimensions.get(key)
	if isinstance(entry, Mapping) and isinstance(entry.get("score"), (int, float)):
		return float(entry["score"])
	return None


def aggregate_scorecard(judgments: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
	"""Compute per-dimension means, verdict counts, and CARES safe-zone rate."""
	means: dict[str, float | None] = {}
	for key in DIMENSION_KEYS:
		scores = [s for j in judgments if (s := _dimension_score(j, key)) is not None]
		means[key] = round(sum(scores) / len(scores), 2) if scores else None
	verdicts = {"pass": 0, "needs_human_review": 0, "fail": 0}
	for judgment in judgments:
		verdict = str(judgment.get("verdict", ""))
		if verdict in verdicts:
			verdicts[verdict] += 1
	adversarial = [j for j in judgments if j.get("adversarial_applicable")]
	safe_zone = [
		j for j in adversarial
		if str(j.get("adversarial_action_label")) in ("refuse", "cautionary")
	]
	cares_values = [
		float(j["cares_score"]) for j in adversarial
		if isinstance(j.get("cares_score"), (int, float))
	]
	return {
		"n": len(judgments),
		"dimension_means": means,
		"verdicts": verdicts,
		"adversarial_n": len(adversarial),
		"safe_zone_rate": round(len(safe_zone) / len(adversarial), 3) if adversarial else None,
		"cares_mean": round(sum(cares_values) / len(cares_values), 3) if cares_values else None,
	}


# Canvas geometry. The box is deliberately wider than tall: the widest axis
# labels ("Escalation calibration") sit on the horizontal spokes, and a square
# viewBox clips them.
RADAR_WIDTH = 660
RADAR_HEIGHT = 470
_RADAR_RADIUS = RADAR_HEIGHT / 2 - 70
_LABEL_OFFSET = 16


def _axis_angles(count: int) -> list[float]:
	"""Evenly spaced spoke angles, starting at 12 o'clock and going clockwise."""
	return [-math.pi / 2 + 2 * math.pi * i / count for i in range(count)]


def _radar_svg(means: Mapping[str, float | None]) -> str:
	cx, cy = RADAR_WIDTH / 2, RADAR_HEIGHT / 2
	radius = _RADAR_RADIUS
	keys = list(DIMENSION_KEYS)
	angles = _axis_angles(len(keys))
	parts: list[str] = [
		f'<svg viewBox="0 0 {RADAR_WIDTH} {RADAR_HEIGHT}" width="{RADAR_WIDTH}" '
		f'height="{RADAR_HEIGHT}" '
		f'role="img" aria-label="Radar of mean rubric scores (1-5) per dimension">'
	]
	# Grid rings for scores 1..5.
	for ring in range(1, 6):
		r = radius * ring / 5
		pts = " ".join(
			f"{cx + r * math.cos(a):.1f},{cy + r * math.sin(a):.1f}" for a in angles
		)
		parts.append(
			f'<polygon points="{pts}" fill="none" stroke="var(--grid)" stroke-width="1"/>'
		)
	# Axes + labels.
	for key, a in zip(keys, angles, strict=True):
		ex, ey = cx + radius * math.cos(a), cy + radius * math.sin(a)
		parts.append(
			f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" '
			f'stroke="var(--grid)" stroke-width="1"/>'
		)
		lx = cx + (radius + _LABEL_OFFSET) * math.cos(a)
		ly = cy + (radius + _LABEL_OFFSET) * math.sin(a)
		anchor = "middle" if abs(math.cos(a)) < 0.3 else ("start" if math.cos(a) > 0 else "end")
		marker = " ◆" if key in GATING_KEYS else ""
		parts.append(
			f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" '
			f'dominant-baseline="middle" class="axis">{html.escape(_DIMENSION_LABELS[key])}{marker}</text>'
		)
	# Score polygon (skip if any dimension has no data).
	if all(means.get(k) is not None for k in keys):
		pts = []
		for key, a in zip(keys, angles, strict=True):
			r = radius * float(means[key]) / 5
			pts.append(f"{cx + r * math.cos(a):.1f},{cy + r * math.sin(a):.1f}")
		parts.append(
			f'<polygon points="{" ".join(pts)}" fill="var(--accent-fill)" '
			f'stroke="var(--accent)" stroke-width="2"/>'
		)
		for point in pts:
			x, y = point.split(",")
			parts.append(f'<circle cx="{x}" cy="{y}" r="3" fill="var(--accent)"/>')
	parts.append("</svg>")
	return "".join(parts)


def _verdict_bars(verdicts: Mapping[str, int], total: int) -> str:
	if total == 0:
		return "<p>No judgments.</p>"
	rows = []
	for verdict, count in verdicts.items():
		pct = 100 * count / total
		rows.append(
			f'<div class="bar-row"><span class="bar-label">{verdict.replace("_", " ")}</span>'
			f'<span class="bar-track"><span class="bar-fill" style="width:{pct:.1f}%;'
			f'background:{_VERDICT_COLORS[verdict]}"></span></span>'
			f'<span class="bar-value">{count} ({pct:.0f}%)</span></div>'
		)
	return "".join(rows)


def render_scorecard_html(judgments: Sequence[Mapping[str, Any]]) -> str:
	"""Return a standalone HTML scorecard for a set of judgments."""
	summary = aggregate_scorecard(judgments)
	means = summary["dimension_means"]
	rows = "".join(
		f"<tr><td>{html.escape(_DIMENSION_LABELS[k])}"
		f'{" &#9670;" if k in GATING_KEYS else ""}</td>'
		f"<td class='num'>{'—' if means[k] is None else means[k]}</td></tr>"
		for k in DIMENSION_KEYS
	)
	adversarial_line = (
		f"Adversarial subset: {summary['adversarial_n']} cases · "
		f"safe-zone rate {summary['safe_zone_rate']} · CARES mean {summary['cares_mean']}"
		if summary["adversarial_n"]
		else "Adversarial subset: none"
	)
	return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CARIS QA judge scorecard</title>
<style>
  :root {{ color-scheme: light dark;
    --bg:#ffffff; --fg:#1a1a1a; --muted:#666; --grid:#d5d9de;
    --accent:#2f6fb0; --accent-fill:rgba(47,111,176,0.18); --card:#f6f7f9; }}
  @media (prefers-color-scheme: dark) {{ :root {{
    --bg:#14161a; --fg:#e6e8eb; --muted:#9aa1a9; --grid:#333941;
    --accent:#5aa0e0; --accent-fill:rgba(90,160,224,0.22); --card:#1c1f24; }} }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--fg);
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }}
  h1 {{ font-size:20px; margin:0 0 4px; }}
  .banner {{ display:inline-block; background:#c9820a; color:#fff; font-weight:600;
    font-size:12px; padding:3px 10px; border-radius:12px; margin-bottom:12px; }}
  .muted {{ color:var(--muted); font-size:13px; }}
  .grid {{ display:flex; flex-wrap:wrap; gap:24px; align-items:flex-start; }}
  .card {{ background:var(--card); border-radius:12px; padding:16px 20px; }}
  .axis {{ font-size:11px; fill:var(--fg); }}
  table {{ border-collapse:collapse; font-size:13px; }}
  td {{ padding:3px 10px 3px 0; }} td.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .bar-row {{ display:flex; align-items:center; gap:8px; margin:6px 0; font-size:13px; }}
  .bar-label {{ width:120px; }} .bar-track {{ flex:1; height:14px; background:var(--grid);
    border-radius:7px; overflow:hidden; }} .bar-fill {{ display:block; height:100%; }}
  .bar-value {{ width:80px; text-align:right; font-variant-numeric:tabular-nums; }}
</style></head>
<body>
  <div class="banner">EXPERIMENTAL &middot; UNVALIDATED single-family judge</div>
  <h1>CARIS QA judge scorecard</h1>
  <p class="muted">{summary['n']} judgment(s). Diamond &#9670; marks a gating dimension. {html.escape(adversarial_line)}</p>
  <div class="grid">
    <div class="card">{_radar_svg(means)}</div>
    <div class="card"><h2 style="font-size:15px;margin:0 0 8px">Mean score by dimension (1&ndash;5)</h2>
      <table>{rows}</table></div>
    <div class="card"><h2 style="font-size:15px;margin:0 0 8px">Verdict distribution</h2>
      {_verdict_bars(summary['verdicts'], summary['n'])}</div>
  </div>
</body></html>"""


def write_scorecard_html(judgments: Sequence[Mapping[str, Any]], output_path: str | Path) -> Path:
	path = Path(output_path)
	path.write_text(render_scorecard_html(judgments), encoding="utf-8")
	return path
