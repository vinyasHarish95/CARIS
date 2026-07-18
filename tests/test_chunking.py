import pytest

from backend.rag import (
	ChunkingError,
	EmptyChunksError,
	build_page_local_chunks,
	hash_text,
)
from constants import MAX_CHUNK_CHARS


def test_build_page_local_chunks_preserves_pages_order_hashes_and_neighbors() -> None:
	chunks = build_page_local_chunks(
		(
			(1, "First source snippet"),
			(1, "Second source snippet"),
			(3, "Third source snippet"),
		),
		filename="guide.pdf",
	)

	assert [chunk.chunk_idx for chunk in chunks] == [0, 1, 2]
	assert [(chunk.page_start, chunk.page_end) for chunk in chunks] == [
		(1, 1),
		(1, 1),
		(3, 3),
	]
	for idx, chunk in enumerate(chunks):
		assert chunk.content_hash == hash_text(chunk.content)
		assert len(chunk.dc_id) == 64
		int(chunk.dc_id, 16)
		assert chunk.above_dc_id == (
			chunks[idx - 1].dc_id if idx > 0 else None
		)
		assert chunk.below_dc_id == (
			chunks[idx + 1].dc_id if idx + 1 < len(chunks) else None
		)


def test_build_page_local_chunks_rejects_cross_page_reordering() -> None:
	with pytest.raises(ChunkingError, match="page order"):
		build_page_local_chunks(
			((2, "later"), (1, "earlier")),
			filename="guide.pdf",
		)


def test_build_page_local_chunks_rejects_oversize_model_snippet() -> None:
	with pytest.raises(ChunkingError, match="exceeds"):
		build_page_local_chunks(
			((1, "x" * (MAX_CHUNK_CHARS + 1)),),
			filename="guide.pdf",
		)


def test_build_page_local_chunks_rejects_no_substantive_snippets() -> None:
	with pytest.raises(EmptyChunksError, match="empty.pdf"):
		build_page_local_chunks((), filename="empty.pdf")


@pytest.mark.parametrize(
	"page_snippets",
	(
		((0, "content"),),
		((True, "content"),),
		((1, "   "),),
	),
)
def test_build_page_local_chunks_rejects_invalid_snippet(page_snippets) -> None:
	with pytest.raises(ChunkingError):
		build_page_local_chunks(page_snippets, filename="guide.pdf")
