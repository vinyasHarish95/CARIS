from pathlib import Path
import json

from backend.rag import extract_pdf_text, normalize_extracted_text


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


def test_every_rag_docs_pdf_extracts_non_empty_full_text() -> None:
	for pdf_path in sorted(RAG_DOCS_DIR.glob("*.pdf")):
		extracted_text = extract_pdf_text(pdf_path)
		assert extracted_text.full_text.strip()


def test_pdf_text_normalization_removes_nul_bytes(caplog) -> None:
	with caplog.at_level("WARNING"):
		text = normalize_extracted_text("alpha\x00beta\nnext")

	assert text == "alpha beta\nnext"
	assert "\x00" not in text
	assert "Removing NUL bytes" in caplog.text
