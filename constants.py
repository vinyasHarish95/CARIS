"""Shared project constants."""

N_EMBD: int = 3072
# This is a safety ceiling, not a target chunk size. Multimodal page conversion
# still splits at semantic boundaries, but dense tables and reference-heavy
# pages need enough headroom that a faithful source transcription is not
# rejected after the expensive page call has already succeeded. For the
# English-language CARIS corpus, 16,000 characters also stays comfortably below
# the embedding model's 8,192-token input limit.
MAX_CHUNK_CHARS: int = 16_000
MAX_RAG_RESULTS: int = 256
