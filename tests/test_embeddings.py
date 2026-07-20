from types import SimpleNamespace

import pytest

import backend.rag.embeddings as embeddings_module
from backend.rag import (
	DocumentChunkDraft,
	EmbeddingCountError,
	EmbeddingDimensionError,
	EmptyEmbeddingTextError,
	build_direct_embedding_drafts,
	embed_texts,
	hash_text,
)
from backend.rag.embeddings import EMBEDDING_MAX_RETRIES
from constants import N_EMBD


def _chunk(dc_id: str, chunk_idx: int, content: str) -> DocumentChunkDraft:
	return DocumentChunkDraft(
		dc_id=dc_id,
		chunk_idx=chunk_idx,
		content=content,
		content_hash=hash_text(content),
		page_start=1,
		page_end=1,
		above_dc_id=None,
		below_dc_id=None,
	)


def _embedding(value: float = 0.0) -> tuple[float, ...]:
	return (value,) * N_EMBD


def test_build_direct_embedding_drafts_creates_one_direct_embedding_per_chunk() -> None:
	chunks = (
		_chunk("a" * 64, 0, "alpha"),
		_chunk("b" * 64, 1, "beta"),
	)

	def fake_embedder(texts):
		assert tuple(texts) == ("alpha", "beta")
		return (_embedding(1.0), _embedding(2.0))

	embeddings = build_direct_embedding_drafts(chunks, embedder=fake_embedder)

	assert len(embeddings) == len(chunks)
	for chunk, embedding in zip(chunks, embeddings, strict=True):
		assert len(embedding.dce_id) == 64
		int(embedding.dce_id, 16)
		assert embedding.source_dc_id == chunk.dc_id
		assert embedding.embedded_text == chunk.content
		assert embedding.typ == "direct"
		assert len(embedding.embedding) == N_EMBD


def test_build_direct_embedding_drafts_rejects_wrong_embedding_count() -> None:
	chunks = (_chunk("a" * 64, 0, "alpha"),)

	with pytest.raises(EmbeddingCountError):
		build_direct_embedding_drafts(chunks, embedder=lambda texts: ())


def test_build_direct_embedding_drafts_rejects_wrong_embedding_dimension() -> None:
	chunks = (_chunk("a" * 64, 0, "alpha"),)

	with pytest.raises(EmbeddingDimensionError):
		build_direct_embedding_drafts(chunks, embedder=lambda texts: ((0.0,),))


def test_embed_texts_rejects_empty_text_before_openai_call() -> None:
	with pytest.raises(EmptyEmbeddingTextError):
		embed_texts([""])


@pytest.mark.parametrize("texts", [["valid", "   "], ["valid", None], [123]])
def test_embed_texts_rejects_invalid_batch_items_before_openai_call(texts) -> None:
	with pytest.raises(EmptyEmbeddingTextError):
		embed_texts(texts)


def test_embed_texts_uses_embedding_specific_transient_retry_budget(
	monkeypatch,
) -> None:
	seen = {}

	class FakeEmbeddings:
		def create(self, **kwargs):
			seen["create"] = kwargs
			return SimpleNamespace(
				data=[SimpleNamespace(embedding=[0.0] * N_EMBD)]
			)

	class FakeClient:
		def with_options(self, **kwargs):
			seen["options"] = kwargs
			return SimpleNamespace(embeddings=FakeEmbeddings())

	monkeypatch.setattr(
		embeddings_module,
		"get_openai_client",
		lambda: FakeClient(),
	)

	result = embed_texts(["retry-safe embedding"])

	assert len(result) == 1
	assert seen["options"] == {"max_retries": EMBEDDING_MAX_RETRIES}
	assert seen["create"]["input"] == ["retry-safe embedding"]


def test_embed_texts_live_openai_smoke() -> None:
	embeddings = embed_texts(["CARIS embedding smoke test"])

	assert len(embeddings) == 1
	assert len(embeddings[0]) == N_EMBD
