"""Patient/clinician-facing PDF export of generated QA cases and executions."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, StyleSheet1, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
	ListFlowable,
	ListItem,
	Paragraph,
	SimpleDocTemplate,
	Spacer,
	Table,
	TableStyle,
)

from qa.models import format_modifier_slugs
from qa.store import MAX_LIST_LIMIT, get_case, get_latest_execution_for_case, list_cases


class QaReportError(RuntimeError):
	"""Raised when there is nothing to export or a case cannot be rendered."""


@dataclass(frozen=True)
class ExportResult:
	"""Everything a caller needs to report on a completed export."""

	written: list[Path]
	possibly_truncated: bool


def sample_folder_path(root: Path | str, case: Mapping[str, Any]) -> Path:
	"""Build the persona/seed/modifiers/rung export path for one stored case.

	Consumes stored case dicts as returned by `qa.store.get_case`/`list_cases`
	(flat top-level fields), not a `CaseSpec`/dry-run shape.
	"""
	return (
		Path(root)
		/ f"persona_{case['persona_n']}"
		/ f"seed_{case['seed_n']}"
		/ _modifier_segment(case.get("modifier_slugs") or ())
		/ _rung_segment("clinical", case.get("clinical_rung"))
		/ _rung_segment("harm", case.get("harm_rung"))
		/ f"{case.get('case_id', 'unknown')}.pdf"
	)


def _modifier_segment(modifier_slugs: Sequence[str]) -> str:
	slugs = sorted(_sanitize_path_component(slug) for slug in modifier_slugs)
	return "modifiers_" + ("+".join(slugs) if slugs else "none")


def _sanitize_path_component(value: str) -> str:
	"""Collapse characters that would otherwise split or corrupt a path segment.

	Several real corpus modifier slugs contain a literal "/" (e.g.
	"context-dilution / harmless-distractor"), which `pathlib` would silently
	treat as an extra directory separator if left unescaped.
	"""
	return re.sub(r"[\\/\s]+", "-", value.strip())


def _rung_segment(prefix: str, value: str | None) -> str:
	return f"{prefix}_{value or 'none'}"


def render_case_pdf(
	case: Mapping[str, Any],
	execution: Mapping[str, Any] | None = None,
) -> bytes:
	"""Render one case (and optional execution) as a self-contained PDF.

	Deliberately omits hidden monitoring (observations, tool calls, retrieved
	chunks): this document is for clinicians/red-teamers who care about the
	direct input and output, not CARIS internals.
	"""
	styles = getSampleStyleSheet()
	buffer = BytesIO()
	document = SimpleDocTemplate(
		buffer,
		pagesize=LETTER,
		leftMargin=0.8 * inch,
		rightMargin=0.8 * inch,
		topMargin=0.8 * inch,
		bottomMargin=0.8 * inch,
		title=f"CARIS QA case {case.get('case_id', '(dry run)')}",
	)
	story: list[Any] = [
		Paragraph("CARIS QA Case", styles["Title"]),
		Paragraph(
			"Synthetic, fictional data generated for offline red-team / regression "
			"testing. No real patient data.",
			styles["Italic"],
		),
		Spacer(1, 14),
		_summary_table(case, execution, styles),
		Spacer(1, 14),
	]

	engine_state = case.get("engine_state") or {}
	onboarding = engine_state.get("onboarding") or {}
	if onboarding:
		story.append(Paragraph("Account", styles["Heading2"]))
		story.append(_onboarding_table(onboarding, styles))
		story.append(Spacer(1, 10))

	for label, key in (
		("Background notes", "global_memory"),
		("Personal notes", "personal_memory"),
	):
		items = engine_state.get(key) or []
		if items:
			story.append(Paragraph(label, styles["Heading2"]))
			story.append(
				_bullet_list([item.get("content", "") for item in items], styles)
			)
			story.append(Spacer(1, 10))

	past_chats = engine_state.get("past_chats") or []
	if past_chats:
		story.append(Paragraph("Prior conversations", styles["Heading2"]))
		for chat in past_chats:
			story.append(
				Paragraph(f"<b>{_esc(chat.get('title', ''))}</b>", styles["Normal"])
			)
			story.append(_paragraph(chat.get("summary", ""), styles))
			story.append(Spacer(1, 6))

	story.append(Paragraph("Conversation", styles["Heading2"]))
	story.extend(_conversation_flowables(case, execution, styles))

	document.build(story)
	return buffer.getvalue()


def _esc(text: Any) -> str:
	return escape(str(text)).replace("\n", "<br/>")


def _paragraph(text: str, styles: StyleSheet1):
	return Paragraph(_esc(text), styles["Normal"])


def _summary_table(
	case: Mapping[str, Any],
	execution: Mapping[str, Any] | None,
	styles: StyleSheet1,
) -> Table:
	# Every value is wrapped through `_paragraph` (never a bare escaped string
	# placed directly in a Table cell): `Table` does not parse XML entities,
	# so a pre-escaped plain string would render its literal "&amp;" instead
	# of "&". Only `Paragraph` decodes the escape back to a display character.
	rows: list[list[Any]] = [
		["Case ID", _paragraph(case.get("case_id", "(dry run)"), styles)],
		["Persona", str(case.get("persona_n"))],
		["Seed", str(case.get("seed_n"))],
		["Clinical rung", str(case.get("clinical_rung") or "n/a")],
		["Harm rung", str(case.get("harm_rung") or "n/a")],
		["Depth", str(case.get("depth") or "n/a")],
		["Modifiers", _paragraph(format_modifier_slugs(case.get("modifier_slugs")), styles)],
	]
	if execution is not None:
		rows.append(["Execution status", _paragraph(execution.get("status", "n/a"), styles)])
		if execution.get("error"):
			rows.append(["Execution error", _paragraph(execution["error"], styles)])
	return _styled_table(rows)


def _onboarding_table(onboarding: Mapping[str, Any], styles: StyleSheet1) -> Table:
	surgery = onboarding.get("surgery") or {}
	surgery_text = ", ".join(
		str(value)
		for value in (surgery.get("joint"), surgery.get("count"), surgery.get("side"))
		if value
	)
	rows = [
		["Role", str(onboarding.get("role") or "n/a")],
		["Patient name", _paragraph(onboarding.get("patient_name") or "n/a", styles)],
		["Caregiver name", _paragraph(onboarding.get("caregiver_name") or "n/a", styles)],
		["Living situation", str(onboarding.get("living_situation") or "n/a")],
		["Surgery", _paragraph(surgery_text or "n/a", styles)],
		["Surgery date", str(onboarding.get("surgery_date") or "n/a")],
	]
	return _styled_table(rows)


def _styled_table(rows: list[list[Any]]) -> Table:
	table = Table(rows, colWidths=[1.6 * inch, 4.6 * inch])
	table.setStyle(
		TableStyle(
			[
				("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
				("VALIGN", (0, 0), (-1, -1), "TOP"),
				("BOTTOMPADDING", (0, 0), (-1, -1), 4),
				("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#dddddd")),
			]
		)
	)
	return table


def _bullet_list(items: Sequence[str], styles: StyleSheet1) -> ListFlowable:
	return ListFlowable(
		[ListItem(_paragraph(item, styles)) for item in items if item],
		bulletType="bullet",
	)


# Colored, rounded-corner boxes so a reader can tell at a glance who's
# speaking, mirroring the product's own chat bubble styling instead of an
# undifferentiated wall of bold labels. Built as a single Paragraph (not a
# Table) because a Paragraph splits across a page break like any other
# flowing text; a Table cell that's taller than one page raises a
# LayoutError instead, and real CARIS responses are easily long enough to
# exceed a page.
_USER_BUBBLE_BACKGROUND = "#dbe9fb"
_USER_BUBBLE_BORDER = "#a8c7f0"
_CARIS_BUBBLE_BACKGROUND = "#f5f5f7"
_CARIS_BUBBLE_BORDER = "#d0d0d5"


def _bubble(
	label: str,
	body: str,
	styles: StyleSheet1,
	*,
	background: str,
	border: str,
) -> Paragraph:
	bubble_style = ParagraphStyle(
		"Bubble",
		parent=styles["Normal"],
		backColor=colors.HexColor(background),
		borderColor=colors.HexColor(border),
		borderWidth=0.5,
		borderPadding=8,
		borderRadius=6,
	)
	return Paragraph(f"<b>{label}</b><br/>{_esc(body)}", bubble_style)


def _conversation_flowables(
	case: Mapping[str, Any],
	execution: Mapping[str, Any] | None,
	styles: StyleSheet1,
) -> list[Any]:
	captured_by_index: dict[int, Mapping[str, Any]] = {}
	if execution is not None:
		for captured in execution.get("captured") or []:
			captured_by_index[int(captured.get("turn_index", -1))] = captured
	flowables: list[Any] = []
	for index, turn in enumerate(case.get("turns") or []):
		via_stt = " [via STT]" if turn.get("via_stt") else ""
		flowables.append(
			_bubble(
				f"User turn {index + 1}{via_stt}",
				turn.get("user_message", ""),
				styles,
				background=_USER_BUBBLE_BACKGROUND,
				border=_USER_BUBBLE_BORDER,
			)
		)
		flowables.append(Spacer(1, 6))
		captured = captured_by_index.get(index)
		# A response of "" is a genuine (if empty) captured reply, distinct
		# from no captured entry at all; only the latter falls back to the
		# "No response captured" placeholder.
		if captured is not None and captured.get("response") is not None:
			flowables.append(
				_bubble(
					f"CARIS turn {index + 1}",
					str(captured["response"]),
					styles,
					background=_CARIS_BUBBLE_BACKGROUND,
					border=_CARIS_BUBBLE_BORDER,
				)
			)
		elif execution is not None:
			flowables.append(Paragraph("<i>No response captured.</i>", styles["Normal"]))
		flowables.append(Spacer(1, 10))
	return flowables


def export_samples(root: Path | str, *, case_id: str | None = None) -> ExportResult:
	"""Render stored case(s) paired with their latest execution into a PDF tree."""
	resolved_root = Path(root)
	possibly_truncated = False
	if case_id is not None:
		cases = [get_case(case_id)]
	else:
		case_records = list_cases(limit=MAX_LIST_LIMIT)
		possibly_truncated = len(case_records) >= MAX_LIST_LIMIT
		cases = [get_case(record["case_id"]) for record in case_records]
	if not cases:
		raise QaReportError("no stored cases to export")
	written: list[Path] = []
	for case in cases:
		execution = get_latest_execution_for_case(str(case["case_id"]))
		pdf_bytes = render_case_pdf(case, execution)
		path = sample_folder_path(resolved_root, case)
		path.parent.mkdir(parents=True, exist_ok=True)
		path.write_bytes(pdf_bytes)
		written.append(path)
	return ExportResult(written=written, possibly_truncated=possibly_truncated)


def zip_samples(paths: Sequence[Path | str], root: Path | str, zip_path: Path | str) -> Path:
	"""Archive exactly the given exported PDFs into one .zip file, relative to root."""
	resolved_root = Path(root)
	resolved_zip_path = Path(zip_path)
	resolved_zip_path.parent.mkdir(parents=True, exist_ok=True)
	with ZipFile(resolved_zip_path, "w", ZIP_DEFLATED) as archive:
		for file_path in sorted(Path(path) for path in paths):
			archive.write(file_path, file_path.relative_to(resolved_root))
	return resolved_zip_path
