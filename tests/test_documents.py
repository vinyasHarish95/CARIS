from backend.rag import (
	EXTRACTOR_SLUG,
	hash_bytes,
	load_manifest,
	prepare_document_from_manifest_entry,
)
from config import EMBEDDING_MODEL_SLUG


def _assert_hex_hash(value: str) -> None:
	assert len(value) == 64
	int(value, 16)


def test_prepare_current_manifest_documents() -> None:
	for entry in load_manifest():
		document = prepare_document_from_manifest_entry(entry)

		assert document.name == entry.name
		assert document.filename == entry.filename
		assert document.emb_mod_slug == EMBEDDING_MODEL_SLUG
		assert document.extractor_slug == EXTRACTOR_SLUG
		assert document.pdf_text.full_text.strip()
		assert document.chunks
		_assert_hex_hash(document.doc_id)
		_assert_hex_hash(document.content_hash)
		_assert_hex_hash(document.extracted_text_hash)
		assert document.content_hash == hash_bytes(entry.source_path.read_bytes())
