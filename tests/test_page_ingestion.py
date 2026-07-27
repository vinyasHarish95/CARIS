import base64
from dataclasses import replace
import json

import pytest

import backend.rag.page_ingestion as page_ingestion_module
from backend.llm import LLMStructuredResponse
from backend.rag import (
	MAX_ACCEPTED_AUGMENTED_TEXTS_PER_TYPE,
	MAX_AUGMENTED_TEXTS_PER_TYPE,
	MAX_PAGE_UNCERTAINTIES,
	PAGE_INGESTION_IMAGE_DETAIL,
	PageIngestionRequest,
	PageIngestionValidationError,
	PdfPageText,
	RenderedPdfPageImage,
	extract_pdf_text,
	generate_page_ingestion,
	load_manifest,
	render_pdf_page_image,
	validate_page_ingestion_result,
)
from constants import MAX_CHUNK_CHARS


def _rendered_image(page_number: int = 1) -> RenderedPdfPageImage:
	return RenderedPdfPageImage(
		page_number=page_number,
		mime_type="image/png",
		data=b"\x89PNG\r\n\x1a\nfake",
		width=1200,
		height=1600,
		scale=2.0,
	)


def _valid_payload() -> dict[str, object]:
	return {
		"snippets": [
			{
				"content": "Call the clinic at 416-555-0123 before surgery.",
				"questions": ["What number should the patient call?"],
				"completions": ["Before surgery, the patient should call"],
			}
		],
		"non_substantive": False,
		"uncertainties": [],
	}


def test_validate_page_ingestion_result_builds_grounded_snippets() -> None:
	result = validate_page_ingestion_result(_valid_payload(), page_number=7)

	assert result.page_number == 7
	assert result.non_substantive is False
	assert result.uncertainties == ()
	assert len(result.snippets) == 1
	assert result.snippets[0].content.startswith("Call the clinic")
	assert result.snippets[0].augmentations.questions == (
		"What number should the patient call?",
	)
	assert result.snippets[0].augmentations.completions == (
		"Before surgery, the patient should call",
	)


def test_validate_page_ingestion_result_allows_explicit_non_substantive_page() -> None:
	result = validate_page_ingestion_result(
		{
			"snippets": [],
			"non_substantive": True,
			"uncertainties": [],
		},
		page_number=1,
	)

	assert result.snippets == ()
	assert result.non_substantive is True


def test_validate_page_ingestion_result_tolerates_modest_over_generation() -> None:
	payload = _valid_payload()
	snippet = payload["snippets"][0]  # type: ignore[index]
	assert isinstance(snippet, dict)
	questions = [
		f"What about item {idx}?"
		for idx in range(MAX_AUGMENTED_TEXTS_PER_TYPE + 1)
	]
	completions = [
		f"The source describes item {idx}"
		for idx in range(MAX_AUGMENTED_TEXTS_PER_TYPE + 1)
	]
	snippet["questions"] = questions
	snippet["completions"] = completions

	result = validate_page_ingestion_result(payload, page_number=1)

	assert result.snippets[0].augmentations.questions == tuple(questions)
	assert result.snippets[0].augmentations.completions == tuple(completions)


@pytest.mark.parametrize(
	"mutator,match",
	(
		(
			lambda payload: payload.update(non_substantive=True),
			"exactly when snippets is empty",
		),
		(
			lambda payload: payload["snippets"][0].update(  # type: ignore[index]
				content="x" * (MAX_CHUNK_CHARS + 1)
			),
			"exceeds",
		),
		(
			lambda payload: payload["snippets"][0].update(  # type: ignore[index]
				questions=["Not actually a question"]
			),
			"trailing",
		),
		(
			lambda payload: payload["snippets"][0].update(  # type: ignore[index]
				completions=["Is this a question?"]
			),
			"completion that is a question",
		),
		(
			lambda payload: payload["snippets"][0].update(  # type: ignore[index]
				questions=[
					f"What about item {idx}?"
					for idx in range(
						MAX_ACCEPTED_AUGMENTED_TEXTS_PER_TYPE + 1
					)
				]
			),
			"more than",
		),
		(
			lambda payload: payload["snippets"][0].update(  # type: ignore[index]
				completions=[
					f"The source describes item {idx}"
					for idx in range(
						MAX_ACCEPTED_AUGMENTED_TEXTS_PER_TYPE + 1
					)
				]
			),
			"more than",
		),
		(
			lambda payload: payload.update(
				uncertainties=[
					f"Uncertainty {idx}"
					for idx in range(MAX_PAGE_UNCERTAINTIES + 1)
				]
			),
			"at most",
		),
	),
)
def test_validate_page_ingestion_result_rejects_invalid_output(
	mutator,
	match: str,
) -> None:
	payload = _valid_payload()
	mutator(payload)

	with pytest.raises(PageIngestionValidationError, match=match):
		validate_page_ingestion_result(payload, page_number=1)


def test_generate_page_ingestion_sends_text_and_high_detail_image(monkeypatch) -> None:
	calls = []

	def fake_generate(**kwargs):
		calls.append(kwargs)
		return LLMStructuredResponse(output_text=json.dumps(_valid_payload()))

	monkeypatch.setattr(
		page_ingestion_module,
		"generate_structured_llm_response",
		fake_generate,
	)
	request = PageIngestionRequest(
		document_name="Patient Guide",
		filename="guide.pdf",
		source_pdf_sha3_256="a" * 64,
		page=PdfPageText(page_number=1, text="Extracted text layer"),
		image=_rendered_image(),
	)

	result = generate_page_ingestion(request)

	assert result.snippets
	assert len(calls) == 1
	call = calls[0]
	assert call["tier"] == "rag_ingestion"
	assert call["schema_name"] == "rag_multimodal_page_ingestion"
	assert (
		f"generate up to {MAX_AUGMENTED_TEXTS_PER_TYPE} diverse"
		in call["instructions"]
	)
	assert (
		f"generate up to {MAX_ACCEPTED_AUGMENTED_TEXTS_PER_TYPE} diverse"
		not in call["instructions"]
	)
	content = call["input"][0]["content"]
	assert content[0]["type"] == "input_text"
	assert "Extracted text layer" in content[0]["text"]
	assert content[1]["type"] == "input_image"
	assert content[1]["detail"] == PAGE_INGESTION_IMAGE_DETAIL == "high"
	prefix, encoded = content[1]["image_url"].split(",", 1)
	assert prefix == "data:image/png;base64"
	assert base64.b64decode(encoded) == request.image.data


def test_generate_page_ingestion_rejects_mismatched_page_views() -> None:
	request = PageIngestionRequest(
		document_name="Patient Guide",
		filename="guide.pdf",
		source_pdf_sha3_256="a" * 64,
		page=PdfPageText(page_number=2, text="text"),
		image=_rendered_image(page_number=1),
	)

	with pytest.raises(PageIngestionValidationError, match="does not match"):
		generate_page_ingestion(request)


@pytest.mark.parametrize(
	"image,match",
	(
		(replace(_rendered_image(), mime_type="image/jpeg"), "PNG"),
		(replace(_rendered_image(), data=b""), "must not be empty"),
		(replace(_rendered_image(), width=0), "width"),
		(replace(_rendered_image(), height=0), "height"),
		(replace(_rendered_image(), scale=float("nan")), "scale"),
	),
)
def test_generate_page_ingestion_rejects_invalid_render_contract(
	image,
	match: str,
) -> None:
	request = PageIngestionRequest(
		document_name="Patient Guide",
		filename="guide.pdf",
		source_pdf_sha3_256="a" * 64,
		page=PdfPageText(page_number=1, text="text"),
		image=image,
	)

	with pytest.raises(PageIngestionValidationError, match=match):
		generate_page_ingestion(request)


def _manifest_entry(filename: str):
	return next(entry for entry in load_manifest() if entry.filename == filename)


def test_generate_page_ingestion_live_sol_sees_image_only_page() -> None:
	entry = _manifest_entry("chatGPT-peripheralNerveBlockVisual-nd.pdf")
	page = extract_pdf_text(entry.source_path).pages[0]
	assert page.text == ""
	image = render_pdf_page_image(entry.source_path, page.page_number)

	result = generate_page_ingestion(
		PageIngestionRequest(
			entry.name,
			entry.filename,
			"a" * 64,
			page,
			image,
		)
	)

	assert result.snippets
	assert all(len(snippet.content.split()) >= 3 for snippet in result.snippets)
	assert all(
		snippet.augmentations.questions
		or snippet.augmentations.completions
		for snippet in result.snippets
	)


def test_generate_page_ingestion_live_sol_reconciles_text_rich_page() -> None:
	entry = _manifest_entry("wch-frequentlyAskedQuestions-2026.pdf")
	pdf_text = extract_pdf_text(entry.source_path)
	page = max(pdf_text.pages, key=lambda candidate: len(candidate.text))
	assert page.text
	image = render_pdf_page_image(entry.source_path, page.page_number)

	result = generate_page_ingestion(
		PageIngestionRequest(
			entry.name,
			entry.filename,
			"a" * 64,
			page,
			image,
		)
	)

	assert result.snippets
	assert sum(len(snippet.content) for snippet in result.snippets) >= 100
	assert all(
		snippet.augmentations.questions
		or snippet.augmentations.completions
		for snippet in result.snippets
	)
