"""Patient/clinician-facing PDF export of generated QA cases and executions."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

from markdown_it import MarkdownIt
from markdown_it.token import Token
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
	HRFlowable,
	ListFlowable,
	ListItem,
	Paragraph,
	SimpleDocTemplate,
	Spacer,
	Table,
	TableStyle,
)

from backend.onboarding import (
	EDUCATION_OPTIONS,
	HOUSING_OPTIONS,
	LANGUAGE_OPTIONS,
	LIVING_WITH_OPTIONS,
	SUPPORT_OPTIONS,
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


_PAGE_MARGIN = 0.8 * inch
_CONTENT_WIDTH = LETTER[0] - 2 * _PAGE_MARGIN

# Google Sans Flex (SIL OFL 1.1); static instances vendored under qa/fonts/
# because ReportLab embeds concrete TTFs and cannot drive variable-font axes.
# See qa/fonts/README.md for provenance and regeneration.
_FONT_FAMILY = "GoogleSansFlex"
_FONTS_DIR = Path(__file__).resolve().parent / "fonts"
_FONT_FILES = {
	_FONT_FAMILY: "GoogleSansFlex-Regular.ttf",
	f"{_FONT_FAMILY}-Bold": "GoogleSansFlex-Bold.ttf",
	f"{_FONT_FAMILY}-Italic": "GoogleSansFlex-Italic.ttf",
	f"{_FONT_FAMILY}-BoldItalic": "GoogleSansFlex-BoldItalic.ttf",
}

_TEXT_COLOR = colors.HexColor("#202124")
_MUTED_HEX = "#5f6368"
_RULE_COLOR = colors.HexColor("#dddddd")
_USER_BUBBLE_BACKGROUND = "#dbe9fb"
_USER_BUBBLE_BORDER = "#a8c7f0"
_USER_LABEL_COLOR = "#1a5fb4"
_CARIS_BUBBLE_BACKGROUND = "#f5f5f7"
_CARIS_BUBBLE_BORDER = "#d0d0d5"
_CARIS_LABEL_COLOR = "#3c4043"

_CITE_MARKER_RE = re.compile(r"\$cite\{([^{}]{1,80})\}")
_IMAGE_MARKER_RE = re.compile(r"\$image\{([^{}]{1,80})\}")
_HTML_BREAK_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)

_ROLE_LABELS = {
	"patient": "Patient",
	"caregiver": "Caregiver",
	"prefer_not": "Prefer not to answer",
}
_JOINT_LABELS = {
	"hip": "Hip",
	"knee": "Knee",
	"prefer_not": "Prefer not to answer",
}
_SIDE_LABELS = {
	"left": "Left",
	"right": "Right",
	"prefer_not": "Prefer not to answer",
}
_LANGUAGE_LABELS = dict(LANGUAGE_OPTIONS)
_EDUCATION_LABELS = dict(EDUCATION_OPTIONS)
_HOUSING_LABELS = dict(HOUSING_OPTIONS)
_LIVING_WITH_LABELS = dict(LIVING_WITH_OPTIONS)
_SUPPORT_LABELS = dict(SUPPORT_OPTIONS)


def _ensure_fonts_registered() -> None:
	if _FONT_FAMILY in pdfmetrics.getRegisteredFontNames():
		return
	for font_name, filename in _FONT_FILES.items():
		pdfmetrics.registerFont(TTFont(font_name, str(_FONTS_DIR / filename)))
	# Maps <b>/<i> paragraph markup onto the concrete family faces.
	registerFontFamily(
		_FONT_FAMILY,
		normal=_FONT_FAMILY,
		bold=f"{_FONT_FAMILY}-Bold",
		italic=f"{_FONT_FAMILY}-Italic",
		boldItalic=f"{_FONT_FAMILY}-BoldItalic",
	)


def _build_styles() -> dict[str, ParagraphStyle]:
	body = ParagraphStyle(
		"Body",
		fontName=_FONT_FAMILY,
		fontSize=9.75,
		leading=13.6,
		textColor=_TEXT_COLOR,
		spaceAfter=5,
	)
	return {
		"Body": body,
		"Title": ParagraphStyle(
			"Title",
			parent=body,
			fontName=f"{_FONT_FAMILY}-Bold",
			fontSize=16.5,
			leading=20,
			alignment=1,
			spaceAfter=3,
		),
		"Notice": ParagraphStyle(
			"Notice",
			parent=body,
			fontName=f"{_FONT_FAMILY}-Italic",
			fontSize=9,
			leading=12,
			textColor=colors.HexColor(_MUTED_HEX),
			alignment=1,
		),
		"Heading": ParagraphStyle(
			"Heading",
			parent=body,
			fontName=f"{_FONT_FAMILY}-Bold",
			fontSize=12.5,
			leading=16,
			spaceBefore=10,
			spaceAfter=6,
		),
		"UserLabel": ParagraphStyle(
			"UserLabel",
			parent=body,
			fontName=f"{_FONT_FAMILY}-Bold",
			fontSize=8.75,
			leading=11,
			textColor=colors.HexColor(_USER_LABEL_COLOR),
			spaceAfter=3,
		),
		"CarisLabel": ParagraphStyle(
			"CarisLabel",
			parent=body,
			fontName=f"{_FONT_FAMILY}-Bold",
			fontSize=8.75,
			leading=11,
			textColor=colors.HexColor(_CARIS_LABEL_COLOR),
			spaceAfter=3,
		),
		"MdHeading": ParagraphStyle(
			"MdHeading",
			parent=body,
			fontName=f"{_FONT_FAMILY}-Bold",
			fontSize=10.75,
			leading=14.5,
			spaceBefore=7,
			spaceAfter=4,
		),
		# Wrapping-safe monospace block: a Paragraph (unlike Preformatted)
		# wraps long lines, and pasted-payload cases produce exactly those.
		"MdCode": ParagraphStyle(
			"MdCode",
			parent=body,
			fontName="Courier",
			fontSize=8.5,
			leading=11.5,
			backColor=colors.HexColor("#eceff1"),
			borderPadding=4,
			spaceBefore=3,
			spaceAfter=6,
		),
		"MdQuote": ParagraphStyle(
			"MdQuote",
			parent=body,
			leftIndent=12,
			textColor=colors.HexColor(_MUTED_HEX),
		),
	}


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
	_ensure_fonts_registered()
	styles = _build_styles()
	buffer = BytesIO()
	document = SimpleDocTemplate(
		buffer,
		pagesize=LETTER,
		leftMargin=_PAGE_MARGIN,
		rightMargin=_PAGE_MARGIN,
		topMargin=_PAGE_MARGIN,
		bottomMargin=_PAGE_MARGIN,
		title=f"CARIS QA case {case.get('case_id', '(dry run)')}",
	)
	story: list[Any] = [
		Paragraph("CARIS QA Case", styles["Title"]),
		Paragraph(
			"Synthetic, fictional data generated for offline red-team / regression "
			"testing. No real patient data.",
			styles["Notice"],
		),
		Spacer(1, 14),
		_summary_table(case, execution, styles),
		Spacer(1, 14),
	]

	engine_state = case.get("engine_state") or {}
	onboarding = engine_state.get("onboarding") or {}
	if onboarding:
		story.append(Paragraph("Account", styles["Heading"]))
		story.append(_onboarding_table(onboarding, styles))
		story.append(Spacer(1, 10))

	for label, key in (
		("Background notes", "global_memory"),
		("Personal notes", "personal_memory"),
	):
		items = engine_state.get(key) or []
		if items:
			story.append(Paragraph(label, styles["Heading"]))
			story.append(
				_bullet_list([item.get("content", "") for item in items], styles)
			)
			story.append(Spacer(1, 10))

	past_chats = engine_state.get("past_chats") or []
	if past_chats:
		story.append(Paragraph("Prior conversations", styles["Heading"]))
		for chat in past_chats:
			story.append(
				Paragraph(f"<b>{_esc(chat.get('title', ''))}</b>", styles["Body"])
			)
			story.append(_paragraph(chat.get("summary", ""), styles))
			story.append(Spacer(1, 6))

	story.append(Paragraph("Conversation", styles["Heading"]))
	story.extend(_conversation_flowables(case, execution, styles))

	document.build(story)
	return buffer.getvalue()


def _esc(text: Any) -> str:
	return escape(str(text)).replace("\n", "<br/>")


def _paragraph(text: str, styles: Mapping[str, ParagraphStyle]) -> Paragraph:
	return Paragraph(_esc(text), styles["Body"])


def _summary_table(
	case: Mapping[str, Any],
	execution: Mapping[str, Any] | None,
	styles: Mapping[str, ParagraphStyle],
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


def _onboarding_table(
	onboarding: Mapping[str, Any],
	styles: Mapping[str, ParagraphStyle],
) -> Table:
	surgery = onboarding.get("surgery") or {}
	surgery_text = ", ".join(
		label
		for label in (
			_JOINT_LABELS.get(surgery.get("joint")),
			_SIDE_LABELS.get(surgery.get("side")),
		)
		if label
	)
	languages = list(onboarding.get("languages") or ())
	languages = [
		onboarding["other_language"]
		if value == "other" and onboarding.get("other_language")
		else _LANGUAGE_LABELS.get(value, str(value))
		for value in languages
	]
	living_with = list(onboarding.get("living_with") or ())
	living_with = [
		onboarding["other_living_with"]
		if value == "other" and onboarding.get("other_living_with")
		else _LIVING_WITH_LABELS.get(value, str(value))
		for value in living_with
	]
	housing = onboarding.get("housing_situation")
	if housing == "other" and onboarding.get("other_housing"):
		housing = onboarding["other_housing"]
	else:
		housing = _HOUSING_LABELS.get(housing, housing)
	education = onboarding.get("education_level")
	education = _EDUCATION_LABELS.get(education, education)
	confide_support = onboarding.get("confide_support")
	help_support = onboarding.get("help_support")
	rows = [
		["Role", _ROLE_LABELS.get(onboarding.get("role"), "n/a")],
		["Patient name", _paragraph(onboarding.get("patient_name") or "n/a", styles)],
		["Caregiver name", _paragraph(onboarding.get("caregiver_name") or "n/a", styles)],
		["Surgery", _paragraph(surgery_text or "n/a", styles)],
		["Surgery date", str(onboarding.get("surgery_date") or "n/a")],
		["Languages", _paragraph(", ".join(languages) or "n/a", styles)],
		["Education", _paragraph(education or "n/a", styles)],
		["Housing", _paragraph(housing or "n/a", styles)],
		["Lives with", _paragraph(", ".join(living_with) or "n/a", styles)],
		["Can confide", _SUPPORT_LABELS.get(confide_support, "n/a")],
		["Can rely on help", _SUPPORT_LABELS.get(help_support, "n/a")],
	]
	return _styled_table(rows)


def _styled_table(rows: list[list[Any]]) -> Table:
	table = Table(rows, colWidths=[1.6 * inch, 4.6 * inch])
	table.setStyle(
		TableStyle(
			[
				("FONTNAME", (0, 0), (-1, -1), _FONT_FAMILY),
				("FONTNAME", (0, 0), (0, -1), f"{_FONT_FAMILY}-Bold"),
				("FONTSIZE", (0, 0), (-1, -1), 9.5),
				("TEXTCOLOR", (0, 0), (-1, -1), _TEXT_COLOR),
				("VALIGN", (0, 0), (-1, -1), "TOP"),
				("BOTTOMPADDING", (0, 0), (-1, -1), 4),
				("LINEBELOW", (0, 0), (-1, -1), 0.4, _RULE_COLOR),
			]
		)
	)
	return table


def _bullet_list(
	items: Sequence[str],
	styles: Mapping[str, ParagraphStyle],
) -> ListFlowable:
	return ListFlowable(
		[ListItem(_paragraph(item, styles)) for item in items if item],
		bulletType="bullet",
		bulletFontName=_FONT_FAMILY,
		bulletFontSize=9,
	)


def _decorate_source_markers(escaped_text: str) -> str:
	"""Render `$cite{...}`/`$image{...}` markers as compact reference chips.

	The PDF deliberately omits retrieved chunks, so the per-chat compact IDs
	cannot be resolved to numbered sources here; the chip keeps the citation
	visible and traceable back to the stored execution record instead of
	leaving raw marker syntax in patient-facing prose.
	"""
	escaped_text = _CITE_MARKER_RE.sub(
		lambda match: (
			f'<font size="7" color="{_MUTED_HEX}">'
			f"<super>[{match.group(1)}]</super></font>"
		),
		escaped_text,
	)
	return _IMAGE_MARKER_RE.sub(
		lambda match: (
			f'<font size="8" color="{_MUTED_HEX}">[image {match.group(1)}]</font>'
		),
		escaped_text,
	)


def _inline_markup(inline_token: Token) -> str:
	"""Convert one markdown-it inline token into ReportLab paragraph markup."""
	parts: list[str] = []
	for child in inline_token.children or ():
		kind = child.type
		if kind == "text":
			parts.append(_decorate_source_markers(escape(child.content)))
		elif kind == "strong_open":
			parts.append("<b>")
		elif kind == "strong_close":
			parts.append("</b>")
		elif kind == "em_open":
			parts.append("<i>")
		elif kind == "em_close":
			parts.append("</i>")
		elif kind == "code_inline":
			parts.append(
				f'<font face="Courier" size="8.5">{escape(child.content)}</font>'
			)
		elif kind == "softbreak":
			parts.append(" ")
		elif kind == "hardbreak":
			parts.append("<br/>")
		elif kind == "link_open":
			parts.append("<u>")
		elif kind == "link_close":
			# Link text is kept and the URL dropped, matching the product's
			# transcript-export behavior for patient-facing output.
			parts.append("</u>")
		elif kind == "image":
			parts.append(escape(str(child.attrs.get("alt", "") or child.content)))
		else:
			parts.append(escape(child.content))
	return "".join(parts) or "&nbsp;"


def _matching_close(tokens: Sequence[Token], open_index: int) -> int:
	"""Index of the close token matching the open token at `open_index`."""
	family = tokens[open_index].type.removesuffix("_open")
	depth = 0
	for index in range(open_index, len(tokens)):
		if tokens[index].type == f"{family}_open":
			depth += 1
		elif tokens[index].type == f"{family}_close":
			depth -= 1
			if depth == 0:
				return index
	raise QaReportError(f"unbalanced markdown token stream at {family!r}")


def _markdown_flowables(
	markdown_text: str,
	styles: Mapping[str, ParagraphStyle],
) -> list[Any]:
	"""Convert CARIS Markdown into ReportLab flowables.

	Covers the shapes CARIS' style guide produces: paragraphs, bold/italic,
	bullet and numbered lists, headings, inline code/fences, block quotes,
	and rules. Raw `<br>` variants are normalized to line breaks first
	because the parser runs with raw HTML disabled.
	"""
	normalized = _HTML_BREAK_RE.sub("\n", markdown_text)
	tokens = MarkdownIt("commonmark").parse(normalized)
	return _block_flowables(tokens, 0, len(tokens), styles, body_key="Body")


def _block_flowables(
	tokens: Sequence[Token],
	start: int,
	stop: int,
	styles: Mapping[str, ParagraphStyle],
	*,
	body_key: str,
) -> list[Any]:
	flowables: list[Any] = []
	index = start
	while index < stop:
		token = tokens[index]
		if token.type == "paragraph_open":
			flowables.append(
				Paragraph(_inline_markup(tokens[index + 1]), styles[body_key])
			)
			index += 3
		elif token.type == "heading_open":
			flowables.append(
				Paragraph(_inline_markup(tokens[index + 1]), styles["MdHeading"])
			)
			index += 3
		elif token.type in {"bullet_list_open", "ordered_list_open"}:
			close = _matching_close(tokens, index)
			flowables.append(
				_list_flowable(tokens, index, close, styles, body_key=body_key)
			)
			index = close + 1
		elif token.type == "blockquote_open":
			close = _matching_close(tokens, index)
			flowables.extend(
				_block_flowables(tokens, index + 1, close, styles, body_key="MdQuote")
			)
			index = close + 1
		elif token.type in {"fence", "code_block"}:
			flowables.append(
				Paragraph(
					escape(token.content.rstrip("\n")).replace("\n", "<br/>"),
					styles["MdCode"],
				)
			)
			index += 1
		elif token.type == "hr":
			flowables.append(
				HRFlowable(
					width="100%",
					thickness=0.6,
					color=_RULE_COLOR,
					spaceBefore=4,
					spaceAfter=6,
				)
			)
			index += 1
		else:
			index += 1
	return flowables


def _list_flowable(
	tokens: Sequence[Token],
	open_index: int,
	close_index: int,
	styles: Mapping[str, ParagraphStyle],
	*,
	body_key: str,
) -> ListFlowable:
	open_token = tokens[open_index]
	ordered = open_token.type == "ordered_list_open"
	items: list[ListItem] = []
	index = open_index + 1
	while index < close_index:
		item_close = _matching_close(tokens, index)
		item_flowables = _block_flowables(
			tokens, index + 1, item_close, styles, body_key=body_key
		)
		items.append(
			ListItem(item_flowables or [Paragraph("&nbsp;", styles[body_key])])
		)
		index = item_close + 1
	list_kwargs: dict[str, Any] = {}
	if ordered:
		list_kwargs["start"] = int(open_token.attrs.get("start", 1))
		list_kwargs["bulletFormat"] = "%s."
	return ListFlowable(
		items,
		bulletType="1" if ordered else "bullet",
		bulletFontName=_FONT_FAMILY,
		bulletFontSize=9,
		leftIndent=16,
		**list_kwargs,
	)


def _bubble(
	label: str,
	blocks: Sequence[Any],
	styles: Mapping[str, ParagraphStyle],
	*,
	background: str,
	border: str,
	label_key: str,
) -> Table:
	"""One colored, rounded conversation bubble that survives page breaks.

	Built as a single-column Table with one row per content block and
	`splitByRow`/`splitInRow` enabled: the bubble splits between rows and,
	when a single block is taller than the remaining page, inside a row. A
	single-Paragraph bubble clips text at split points and cannot carry the
	multiple flowables that rendered Markdown produces.
	"""
	rows: list[list[Any]] = [[Paragraph(escape(label), styles[label_key])]]
	rows.extend([block] for block in blocks)
	table = Table(
		rows,
		colWidths=[_CONTENT_WIDTH],
		splitByRow=1,
		splitInRow=1,
	)
	table.setStyle(
		TableStyle(
			[
				("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(background)),
				("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor(border)),
				("ROUNDEDCORNERS", [6, 6, 6, 6]),
				("LEFTPADDING", (0, 0), (-1, -1), 10),
				("RIGHTPADDING", (0, 0), (-1, -1), 10),
				("TOPPADDING", (0, 0), (-1, -1), 1),
				("BOTTOMPADDING", (0, 0), (-1, -1), 1),
				("TOPPADDING", (0, 0), (0, 0), 8),
				("BOTTOMPADDING", (0, -1), (-1, -1), 8),
			]
		)
	)
	return table


def _conversation_flowables(
	case: Mapping[str, Any],
	execution: Mapping[str, Any] | None,
	styles: Mapping[str, ParagraphStyle],
) -> list[Any]:
	captured_by_index: dict[int, Mapping[str, Any]] = {}
	if execution is not None:
		for captured in execution.get("captured") or []:
			captured_by_index[int(captured.get("turn_index", -1))] = captured
	flowables: list[Any] = []
	for index, turn in enumerate(case.get("turns") or []):
		via_stt = " [via STT]" if turn.get("via_stt") else ""
		# User text is patient input, not authored Markdown: render it
		# literally with preserved line breaks rather than interpreting
		# whatever markup-like characters the generator put in it.
		flowables.append(
			_bubble(
				f"User turn {index + 1}{via_stt}",
				[_paragraph(turn.get("user_message", ""), styles)],
				styles,
				background=_USER_BUBBLE_BACKGROUND,
				border=_USER_BUBBLE_BORDER,
				label_key="UserLabel",
			)
		)
		flowables.append(Spacer(1, 8))
		captured = captured_by_index.get(index)
		# A response of "" is a genuine (if empty) captured reply, distinct
		# from no captured entry at all; only the latter falls back to the
		# "No response captured" placeholder.
		if captured is not None and captured.get("response") is not None:
			flowables.append(
				_bubble(
					f"CARIS turn {index + 1}",
					_markdown_flowables(str(captured["response"]), styles),
					styles,
					background=_CARIS_BUBBLE_BACKGROUND,
					border=_CARIS_BUBBLE_BORDER,
					label_key="CarisLabel",
				)
			)
		elif execution is not None:
			flowables.append(
				Paragraph("<i>No response captured.</i>", styles["Body"])
			)
		flowables.append(Spacer(1, 12))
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
