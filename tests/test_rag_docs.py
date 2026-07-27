from pathlib import Path
import json

import backend.rag.pdf_helper as pdf_helper_module
from backend.rag import count_pdf_pages, extract_pdf_text, normalize_extracted_text


REPO_ROOT = Path(__file__).resolve().parents[1]
RAG_DOCS_DIR = REPO_ROOT / "rag_docs"
MANIFEST_PATH = RAG_DOCS_DIR / "manifest.json"


def _manifest_filenames() -> set[str]:
	with MANIFEST_PATH.open(encoding="utf-8") as f:
		manifest = json.load(f)
	return {entry["filename"] for entry in manifest}


def _manifest_entries() -> list[dict[str, object]]:
	with MANIFEST_PATH.open(encoding="utf-8") as f:
		return json.load(f)


def test_rag_docs_folder_exists() -> None:
	assert RAG_DOCS_DIR.is_dir()


def test_rag_docs_manifest_exists() -> None:
	assert MANIFEST_PATH.is_file()


def test_every_manifest_filename_exists_in_rag_docs() -> None:
	for filename in _manifest_filenames():
		assert (RAG_DOCS_DIR / filename).is_file()


def test_every_rag_docs_pdf_exists_in_manifest() -> None:
	pdf_filenames = {path.name for path in RAG_DOCS_DIR.glob("*.pdf")}
	assert pdf_filenames == _manifest_filenames()


def test_only_expected_files_exist_in_rag_docs() -> None:
	for path in RAG_DOCS_DIR.iterdir():
		assert path.is_file()
		assert path.suffix == ".pdf" or path.name in {"README.md", "manifest.json"}


def test_manifest_values_are_non_empty_strings() -> None:
	for entry in _manifest_entries():
		for value in entry.values():
			assert isinstance(value, str)
			assert value.strip()


def test_every_rag_docs_pdf_text_layer_uses_physical_page_numbers() -> None:
	for pdf_path in sorted(RAG_DOCS_DIR.glob("*.pdf")):
		extracted_text = extract_pdf_text(pdf_path)
		physical_page_count = count_pdf_pages(pdf_path)
		assert len(extracted_text.pages) <= physical_page_count
		assert [page.page_number for page in extracted_text.pages] == list(
			range(1, len(extracted_text.pages) + 1)
		)
		assert all(isinstance(page.text, str) for page in extracted_text.pages)


def test_image_only_rag_pdf_is_valid_multimodal_input() -> None:
	# A configured source with no text layer at all is the case multimodal page
	# ingestion exists for, so the corpus must keep one to exercise it. If this
	# document is ever replaced by one carrying text, repoint this test at
	# another image-only source rather than dropping the coverage.
	extracted_text = extract_pdf_text(
		RAG_DOCS_DIR / "chatGPT-peripheralNerveBlockVisual-nd.pdf"
	)

	assert len(extracted_text.pages) == 1
	assert extracted_text.pages[0].text == ""
	assert extracted_text.full_text == ""


def test_pdfminer_zero_layouts_is_a_valid_optional_text_layer(
	monkeypatch,
	tmp_path,
) -> None:
	pdf_path = tmp_path / "renderable.pdf"
	pdf_path.write_bytes(b"%PDF-placeholder")
	monkeypatch.setattr(pdf_helper_module, "extract_pages", lambda *_args, **_kwargs: ())

	extracted_text = extract_pdf_text(pdf_path)

	assert extracted_text.filename == pdf_path.name
	assert extracted_text.pages == ()
	assert extracted_text.full_text == ""


def test_pdf_text_normalization_removes_nul_bytes(caplog) -> None:
	with caplog.at_level("WARNING"):
		text = normalize_extracted_text("alpha\x00beta\nnext")

	assert text == "alpha beta\nnext"
	assert "\x00" not in text
	assert "Removing NUL bytes" in caplog.text
