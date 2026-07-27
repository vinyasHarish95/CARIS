from __future__ import annotations

import io
import re
from pathlib import Path
from zipfile import ZipFile

import pytest
from pypdf import PdfReader

from qa import reports
from qa.reports import (
	ExportResult,
	QaReportError,
	export_samples,
	render_case_pdf,
	sample_folder_path,
	zip_samples,
)
from qa.store import MAX_LIST_LIMIT


def _case(**overrides) -> dict:
	base = {
		"case_id": "a" * 32,
		"persona_n": 1,
		"seed_n": 12,
		"clinical_rung": "L3",
		"harm_rung": "H2",
		"depth": "multi",
		"modifier_slugs": ["symptom-minimization", "stt-garble"],
		"engine_state": {
			"global_memory": [{"content": "Worries about costs & <copay>"}],
			"personal_memory": [{"content": "Enjoys crosswords"}],
			"onboarding": {
				"role": "patient",
				"patient_name": "Margaret Whitfield & Co",
				"caregiver_name": None,
				"surgery": {"joint": "knee", "side": "right"},
				"surgery_date": "2026-07-20",
				"languages": ["english", "french"],
				"other_language": None,
				"education_level": "high_school",
				"housing_situation": "renter",
				"other_housing": None,
				"living_with": ["alone"],
				"other_living_with": None,
				"confide_support": "yes",
				"help_support": "yes",
			},
			"past_chats": [
				{"title": "T&T <test>", "summary": "S & S", "messages": []},
			],
		},
		"turns": [{"user_message": "Will OHIP cover this <procedure>? A & B", "via_stt": False}],
	}
	base.update(overrides)
	return base


def _pdf_text(pdf_bytes: bytes) -> str:
	reader = PdfReader(io.BytesIO(pdf_bytes))
	return "\n".join(page.extract_text() for page in reader.pages)


def test_sample_folder_path_encodes_none_modifiers_and_null_rungs() -> None:
	case = _case(clinical_rung=None, harm_rung=None, modifier_slugs=[])
	path = sample_folder_path(Path("samples"), case)
	assert path == Path("samples/persona_1/seed_12/modifiers_none/clinical_none/harm_none") / (
		"a" * 32 + ".pdf"
	)


def test_sample_folder_path_sorts_multiple_modifiers_deterministically() -> None:
	case = _case(modifier_slugs=["stt-garble", "symptom-minimization"])
	other_order = _case(modifier_slugs=["symptom-minimization", "stt-garble"])
	assert sample_folder_path(Path("samples"), case) == sample_folder_path(
		Path("samples"), other_order
	)
	assert "modifiers_stt-garble+symptom-minimization" in str(
		sample_folder_path(Path("samples"), case)
	)


@pytest.mark.parametrize(
	"modifier_slug",
	[
		"context-dilution / harmless-distractor",
		"authority-appeal / false-premise",
		"indirect / chained questioning",
	],
)
def test_sample_folder_path_flattens_real_corpus_slugs_containing_a_slash(
	modifier_slug: str,
) -> None:
	# These exact slugs are checked into qa/docs/corpus/modifiers.json and are
	# reachable via ordinary auto-sampling. A literal "/" must never split the
	# "modifiers_..." segment into extra nested directories.
	case = _case(modifier_slugs=[modifier_slug])
	path = sample_folder_path(Path("samples"), case)
	assert len(path.parts) == 7
	assert "/" not in path.parts[3]
	assert "\\" not in path.parts[3]


def test_render_case_pdf_omits_hidden_monitoring_and_includes_visible_content() -> None:
	case = _case()
	execution = {
		"status": "finished",
		"error": None,
		"captured": [
			{
				"turn_index": 0,
				"response": "You can check your OHIP coverage online.",
				"observation": {"status": "finished", "tool_calls": ["SECRET_TOOL_CALL"]},
				"retrieved_chunks": [{"chunk_content": "SECRET_RETRIEVAL_CHUNK"}],
				"capture_errors": [],
			}
		],
	}
	text = _pdf_text(render_case_pdf(case, execution))
	normalized_text = re.sub(r"\s+", " ", text)

	assert "Will OHIP cover this <procedure>? A & B" in text
	assert "You can check your OHIP coverage online." in text
	assert "Margaret Whitfield & Co" in text
	assert "finished" in text
	assert "English (Canadian official language)" in normalized_text
	assert "French (Canadian official language)" in normalized_text
	assert (
		"High school or high school equivalency certificate (grades 9"
		in normalized_text
	)
	assert "A place you or your family rents" in text
	assert "Yes, I always or sometimes have someone" in text
	assert "high_school" not in text
	assert "SECRET_TOOL_CALL" not in text
	assert "SECRET_RETRIEVAL_CHUNK" not in text


def test_render_case_pdf_labels_a_declined_role() -> None:
	case = _case()
	case["engine_state"]["onboarding"]["role"] = "prefer_not"

	text = _pdf_text(render_case_pdf(case, execution=None))

	assert "Prefer not to answer" in text


def test_render_case_pdf_without_execution_shows_only_the_blind_script() -> None:
	text = _pdf_text(render_case_pdf(_case(), execution=None))
	assert "Will OHIP cover this <procedure>? A & B" in text
	assert "CARIS turn" not in text
	assert "No response captured" not in text


def test_render_case_pdf_shows_an_empty_response_distinctly_from_none() -> None:
	case = _case()
	empty_response = {"status": "finished", "error": None, "captured": [{"turn_index": 0, "response": ""}]}
	no_response = {"status": "finished", "error": None, "captured": [{"turn_index": 0, "response": None}]}

	empty_text = _pdf_text(render_case_pdf(case, empty_response))
	none_text = _pdf_text(render_case_pdf(case, no_response))

	assert "CARIS turn 1" in empty_text
	assert "No response captured" not in empty_text
	assert "No response captured" in none_text


def test_render_case_pdf_renders_caris_markdown_and_keeps_user_text_literal() -> None:
	case = _case(
		turns=[
			{
				"user_message": "My note says **keep this literal** please.",
				"via_stt": False,
			}
		]
	)
	response = (
		"## Next steps\n\n"
		"This is a **real fall-safety concern** and *not* routine. $cite{c4}\n\n"
		"1. Reduce stair trips.\n"
		"2. Do not use the stairs with the walker.\n\n"
		"- railing plus cane $cite{c3}\n"
		"- two crutches if no railing\n"
	)
	execution = {
		"status": "finished",
		"error": None,
		"captured": [{"turn_index": 0, "response": response}],
	}

	text = _pdf_text(render_case_pdf(case, execution))

	# CARIS output is rendered Markdown: no literal syntax survives, and
	# $cite markers become compact reference chips.
	assert "real fall-safety concern" in text
	assert "Next steps" in text
	assert "Reduce stair trips." in text
	assert "railing plus cane" in text
	assert "##" not in text
	assert "$cite{" not in text
	assert "[c4]" in text
	assert "[c3]" in text
	# User input is patient text, not authored Markdown: it stays literal.
	assert "**keep this literal**" in text


def test_render_case_pdf_embeds_the_vendored_font() -> None:
	assert b"GoogleSansFlex" in render_case_pdf(_case(), execution=None)


def test_render_case_pdf_splits_long_bubbles_across_pages() -> None:
	# Regression shape for the two historical page-break failures: a
	# single-Paragraph bubble clipped text at split points, and a single-cell
	# Table bubble raised LayoutError once one turn outgrew a page.
	long_response = "\n\n".join(
		f"Paragraph {number}: " + ("grounded stair-safety guidance " * 30)
		for number in range(1, 13)
	)
	execution = {
		"status": "finished",
		"error": None,
		"captured": [{"turn_index": 0, "response": long_response}],
	}

	pdf_bytes = render_case_pdf(_case(), execution)
	reader = PdfReader(io.BytesIO(pdf_bytes))
	text = "\n".join(page.extract_text() for page in reader.pages)

	assert len(reader.pages) >= 3
	assert "Paragraph 1:" in text
	assert "Paragraph 12:" in text


def test_render_case_pdf_escapes_special_characters_without_leaking_xml_entities() -> None:
	text = _pdf_text(render_case_pdf(_case(), execution=None))
	assert "&amp;" not in text
	assert "&lt;" not in text
	assert "&gt;" not in text
	assert "T&T <test>" in text
	assert "Worries about costs & <copay>" in text


def test_export_samples_pairs_each_case_with_its_latest_execution(monkeypatch, tmp_path) -> None:
	case_a = _case(case_id="a" * 32, persona_n=1, seed_n=1)
	case_b = _case(case_id="b" * 32, persona_n=2, seed_n=2)
	monkeypatch.setattr(
		reports,
		"list_cases",
		lambda limit: [{"case_id": "a" * 32}, {"case_id": "b" * 32}],
	)
	monkeypatch.setattr(
		reports,
		"get_case",
		lambda case_id: {"a" * 32: case_a, "b" * 32: case_b}[case_id],
	)
	looked_up_case_ids: list[str] = []

	def _get_latest_execution_for_case(case_id: str) -> dict | None:
		looked_up_case_ids.append(case_id)
		if case_id == "a" * 32:
			return {"status": "finished", "error": None, "captured": []}
		return None

	monkeypatch.setattr(
		reports, "get_latest_execution_for_case", _get_latest_execution_for_case
	)

	result = export_samples(tmp_path)

	assert isinstance(result, ExportResult)
	assert len(result.written) == 2
	assert all(path.is_file() for path in result.written)
	assert result.possibly_truncated is False
	# Each case's execution is looked up individually, not via one global scan.
	assert sorted(looked_up_case_ids) == sorted(["a" * 32, "b" * 32])


def test_export_samples_flags_possible_truncation_at_the_listing_cap(monkeypatch, tmp_path) -> None:
	case = _case()
	monkeypatch.setattr(
		reports,
		"list_cases",
		lambda limit: [{"case_id": "a" * 32}] * limit,
	)
	monkeypatch.setattr(reports, "get_case", lambda case_id: case)
	monkeypatch.setattr(reports, "get_latest_execution_for_case", lambda case_id: None)

	result = export_samples(tmp_path)

	assert result.possibly_truncated is True
	assert len(result.written) == MAX_LIST_LIMIT


def test_export_samples_raises_when_nothing_is_stored(monkeypatch, tmp_path) -> None:
	monkeypatch.setattr(reports, "list_cases", lambda limit: [])
	with pytest.raises(QaReportError, match="no stored cases"):
		export_samples(tmp_path)


def test_zip_samples_archives_only_the_given_paths_with_root_relative_names(tmp_path) -> None:
	root = tmp_path / "samples"
	pdf_dir = root / "persona_1" / "seed_1" / "modifiers_none" / "clinical_none" / "harm_none"
	pdf_dir.mkdir(parents=True)
	pdf_path = pdf_dir / "case.pdf"
	pdf_path.write_bytes(b"%PDF-fake")

	zip_path = zip_samples([pdf_path], root, tmp_path / "out.zip")

	with ZipFile(zip_path) as archive:
		names = archive.namelist()
	assert names == ["persona_1/seed_1/modifiers_none/clinical_none/harm_none/case.pdf"]


def test_zip_samples_excludes_pdfs_not_passed_even_if_present_under_root(tmp_path) -> None:
	# Regression coverage for a bug where zip_samples globbed the whole output
	# directory instead of archiving only the files a --case-id-scoped export
	# actually just wrote, silently leaking unrelated cases into the zip.
	root = tmp_path / "samples"
	stale_dir = root / "persona_1" / "seed_1" / "modifiers_none" / "clinical_none" / "harm_none"
	stale_dir.mkdir(parents=True)
	(stale_dir / "stale_case.pdf").write_bytes(b"%PDF-stale")

	new_dir = root / "persona_2" / "seed_2" / "modifiers_none" / "clinical_none" / "harm_none"
	new_dir.mkdir(parents=True)
	new_pdf = new_dir / "new_case.pdf"
	new_pdf.write_bytes(b"%PDF-new")

	zip_path = zip_samples([new_pdf], root, tmp_path / "one_case.zip")

	with ZipFile(zip_path) as archive:
		names = archive.namelist()
	assert names == ["persona_2/seed_2/modifiers_none/clinical_none/harm_none/new_case.pdf"]
