from backend.llm import (
	PAGE_INGESTION_MAX_OUTPUT_TOKENS,
	RAG_INGESTION_REASONING_EFFORT,
)
from backend.rag import (
	EXTRACTOR_SLUG,
	PAGE_INGESTION_IMAGE_DETAIL,
	PAGE_INGESTION_INPUT_TEMPLATE_VERSION,
	PAGE_INGESTION_PROMPT_VERSION,
	PdfPageText,
	PdfText,
	build_document_draft,
	build_page_local_chunks,
	hash_bytes,
	load_manifest,
)
from config import (
	EMBEDDING_MODEL_SLUG,
	RAG_INGESTION_LLM_MODEL,
	RAG_INGESTION_SERVICE_TIER,
)


def _assert_hex_hash(value: str) -> None:
	assert len(value) == 64
	int(value, 16)


def test_build_document_draft_uses_multimodal_chunks_and_source_hash() -> None:
	entry = load_manifest()[0]
	pdf_text = PdfText(
		filename=entry.filename,
		pages=(
			PdfPageText(page_number=1, text="extractable first page"),
			PdfPageText(page_number=2, text=""),
		),
		full_text="extractable first page\n\n",
	)
	chunks = build_page_local_chunks(
		(
			(1, "Text and visual content from page one"),
			(2, "Visual-only content recovered from page two"),
		),
		filename=entry.filename,
	)

	document = build_document_draft(entry, pdf_text, chunks)

	assert document.name == entry.name
	assert document.filename == entry.filename
	assert document.emb_mod_slug == EMBEDDING_MODEL_SLUG
	assert document.extractor_slug == EXTRACTOR_SLUG
	assert document.pdf_text == pdf_text
	assert document.chunks == chunks
	_assert_hex_hash(document.doc_id)
	_assert_hex_hash(document.content_hash)
	_assert_hex_hash(document.extracted_text_hash)
	assert document.content_hash == hash_bytes(entry.source_path.read_bytes())


def test_extractor_slug_captures_full_multimodal_rebuild_contract() -> None:
	assert EXTRACTOR_SLUG.startswith(PAGE_INGESTION_PROMPT_VERSION + ";")
	assert (
		f"input_template={PAGE_INGESTION_INPUT_TEMPLATE_VERSION}"
		in EXTRACTOR_SLUG
	)
	assert "pdfminer.six==" in EXTRACTOR_SLUG
	assert "pypdfium2==" in EXTRACTOR_SLUG
	assert "physical_page_count=pypdfium2" in EXTRACTOR_SLUG
	assert "render_scale=2" in EXTRACTOR_SLUG
	assert f"image_detail={PAGE_INGESTION_IMAGE_DETAIL}" in EXTRACTOR_SLUG
	assert f"model={RAG_INGESTION_LLM_MODEL}" in EXTRACTOR_SLUG
	assert f"reasoning={RAG_INGESTION_REASONING_EFFORT}" in EXTRACTOR_SLUG
	assert f"service_tier={RAG_INGESTION_SERVICE_TIER}" in EXTRACTOR_SLUG
	assert f"max_output_tokens={PAGE_INGESTION_MAX_OUTPUT_TOKENS}" in EXTRACTOR_SLUG
