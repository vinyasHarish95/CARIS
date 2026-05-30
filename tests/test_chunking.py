from pathlib import Path

from hypothesis import given, settings, strategies as st
import pytest

from backend.rag import (
	EmptyChunksError,
	PdfPageText,
	PdfText,
	chunk_pdf_text,
	extract_pdf_text,
	hash_text,
)
from backend.rag.chunking import split_page_text
from constants import MAX_CHUNK_CHARS


REPO_ROOT = Path(__file__).resolve().parents[1]
RAG_DOCS_DIR = REPO_ROOT / "rag_docs"


def test_every_rag_docs_pdf_chunks_page_local_content() -> None:
	for pdf_path in sorted(RAG_DOCS_DIR.glob("*.pdf")):
		chunks = chunk_pdf_text(extract_pdf_text(pdf_path))
		assert chunks
		assert [chunk.chunk_idx for chunk in chunks] == list(range(len(chunks)))
		for idx, chunk in enumerate(chunks):
			assert chunk.content.strip()
			assert len(chunk.content) <= MAX_CHUNK_CHARS
			assert chunk.content_hash == hash_text(chunk.content)
			assert chunk.page_start == chunk.page_end
			assert chunk.page_start >= 1
			assert len(chunk.dc_id) == 64
			int(chunk.dc_id, 16)
			assert chunk.above_dc_id == (chunks[idx - 1].dc_id if idx > 0 else None)
			assert chunk.below_dc_id == (
				chunks[idx + 1].dc_id if idx + 1 < len(chunks) else None
			)


def test_chunk_pdf_text_preserves_page_numbers() -> None:
	pdf_text = PdfText(
		filename="synthetic.pdf",
		pages=(
			PdfPageText(page_number=3, text="first page"),
			PdfPageText(page_number=7, text="second page"),
		),
		full_text="first page\n\nsecond page",
	)

	chunks = chunk_pdf_text(pdf_text)

	assert [chunk.chunk_idx for chunk in chunks] == [0, 1]
	assert [(chunk.page_start, chunk.page_end) for chunk in chunks] == [(3, 3), (7, 7)]


def test_split_page_text_uses_whole_page_when_it_fits() -> None:
	assert split_page_text(" short page ", max_chars=20) == ("short page",)


def test_split_page_text_splits_without_exceeding_limit() -> None:
	text = "alpha beta gamma\n\n" + "x" * 25

	chunks = split_page_text(text, max_chars=10)

	assert chunks
	assert all(chunk.strip() == chunk for chunk in chunks)
	assert all(len(chunk) <= 10 for chunk in chunks)
	assert chunks[-3:] == ("xxxxxxxxxx", "xxxxxxxxxx", "xxxxx")


@given(
	text=st.text(
		alphabet=st.characters(min_codepoint=32, max_codepoint=126) | st.just("\n"),
		max_size=300,
	),
	max_chars=st.integers(min_value=1, max_value=40),
)
@settings(max_examples=100, database=None)
def test_split_page_text_property_invariants(text: str, max_chars: int) -> None:
	chunks = split_page_text(text, max_chars=max_chars)

	assert all(chunk for chunk in chunks)
	assert all(chunk.strip() == chunk for chunk in chunks)
	assert all(len(chunk) <= max_chars for chunk in chunks)
	assert "".join("".join(chunk.split()) for chunk in chunks) == "".join(
		text.strip().split()
	)
	if not text.strip():
		assert chunks == ()


def test_split_page_text_rejects_nonpositive_max_chars() -> None:
	with pytest.raises(ValueError, match="max_chars"):
		split_page_text("content", max_chars=0)


def test_chunk_pdf_text_rejects_empty_extracted_pages() -> None:
	pdf_text = PdfText(
		filename="empty.pdf",
		pages=(PdfPageText(page_number=1, text="   "),),
		full_text="",
	)

	with pytest.raises(EmptyChunksError, match="empty.pdf"):
		chunk_pdf_text(pdf_text)
