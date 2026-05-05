# RAG

Retrieval-Augmented Generation

https://en.wikipedia.org/wiki/Retrieval-augmented_generation

---

## Scope

CARIS RAG stores validated PDF documents, extracts text with page citations, embeds chunks, and exposes semantic retrieval tools to the LLM. The implementation must be deterministic, idempotent, and database-backed.

CARIS only accepts `.pdf` files for RAG input. Other source formats should be converted to PDF before configuration. This keeps page citations native and avoids format-specific ingestion logic.

PDFs always have physical pages, but not all PDFs have extractable text. Scanned or image-only PDFs must be OCRed before ingestion; `pdfminer.six` is not OCR software.

---

## Constants

Defined in `constants.py`:

```python
N_EMBD: int = 1536
MAX_CHUNK_CHARS: int = 3_000
MAX_RAG_RESULTS: int = 10
```

Use OpenAI's `text-embedding-3-small` model:

- Output vector size: `(1536,)`
- Input context window: 8192 tokens
- Working chunk cap: 3000 characters, approximately 450-600 words, ~1 page of text

Persist the database embedding model slug as `openai/text-embedding-3-small`.

---

## Data Model

Use 64-character random, unique hex IDs from `secrets.token_hex(32)` for primary keys/ID fields.

Hash raw bytes with `hashlib.sha3_256(<content>).hexdigest()`.

Hash text with `hashlib.sha3_256(<text>.encode("utf-8")).hexdigest()`.

```python
from dataclasses import dataclass
from typing import Literal


@dataclass
class Document:
	doc_id: str
	emb_mod_slug: str # e.g. "openai/text-embedding-3-small"
	extractor_slug: str # e.g. "pdfminer.six==20260107"

	name: str # e.g. "A Guide for Patients Having Hip or Knee Replacement"
	filename: str # e.g. "pr-99987-hipkneeguide_acc_aug_2024.pdf"
	content_hash: str # sha3_256
	extracted_text_hash: str # sha3_256 of pdfminer.six extracted text


@dataclass
class DocumentChunk:
	dc_id: str
	source_doc_id: str # REFERENCES Document.doc_id; ON DELETE CASCADE

	chunk_idx: int # 0-indexed chunk position within the source Document
	content: str
	content_hash: str # sha3_256

	page_start: int # 1-indexed physical PDF page
	page_end: int # 1-indexed physical PDF page

	above_dc_id: str | None # REFERENCES DocumentChunk.dc_id or None
	below_dc_id: str | None # REFERENCES DocumentChunk.dc_id or None


@dataclass
class DocumentChunkEmbedding:
	dce_id: str
	source_dc_id: str # REFERENCES DocumentChunk.dc_id; ON DELETE CASCADE

	embedded_text: str
	embedding: list[float] # persisted as pgvector vector(N_EMBD)
	typ: Literal["direct", "qa", "completion"]
```

---

## Database

Use Postgres with the `pgvector` extension. Use the Python `pgvector` package with psycopg so vectors are inserted and queried as first-class `vector` values instead of ad-hoc strings, JSON, or byte blobs.

Every DB operation, including reads, must happen inside a transaction. Use Postgres `SERIALIZABLE` isolation.

### Tables

(add `IF NOT EXISTS`, etc. where appropriate)

Table: `documents`

```sql
CREATE TABLE documents (
	doc_id char(64) PRIMARY KEY,
	emb_mod_slug text NOT NULL,
	extractor_slug text NOT NULL,
	name text NOT NULL,
	filename text NOT NULL,
	content_hash char(64) NOT NULL,
	extracted_text_hash char(64) NOT NULL
);
```

Table: `document_chunks`

```sql
CREATE TABLE document_chunks (
	dc_id char(64) PRIMARY KEY,
	source_doc_id char(64) NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
	chunk_idx integer NOT NULL CHECK (chunk_idx >= 0),
	content text NOT NULL,
	content_hash char(64) NOT NULL,
	page_start integer NOT NULL CHECK (page_start >= 1),
	page_end integer NOT NULL CHECK (page_end >= page_start),
	above_dc_id char(64) REFERENCES document_chunks(dc_id) ON DELETE SET NULL,
	below_dc_id char(64) REFERENCES document_chunks(dc_id) ON DELETE SET NULL,
	UNIQUE (source_doc_id, chunk_idx)
);
```

Table: `document_chunk_embeddings`

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE document_chunk_embeddings (
	dce_id char(64) PRIMARY KEY,
	source_dc_id char(64) NOT NULL REFERENCES document_chunks(dc_id) ON DELETE CASCADE,
	embedded_text text NOT NULL,
	embedding vector(1536) NOT NULL,
	typ text NOT NULL CHECK (typ IN ('direct', 'qa', 'completion'))
);
```

Use cosine distance (`embedding <=> query_embedding`) for nearest-neighbor ordering. Store raw OpenAI embeddings unless we intentionally request a smaller dimension from the embedding API. If dimensions are manually changed after generation, normalize consistently before saving.

### Connection Setup

For psycopg connection pools, register pgvector on every connection:

```python
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool


def configure_rag_connection(conn) -> None:
	register_vector(conn)


pool = ConnectionPool(..., configure=configure_rag_connection)
```

---

## Ingestion

Ingestion must be idempotent and must leave the database containing only fully prepared documents. Since the schema has no active/failed lifecycle columns, do not insert a document row until its chunks and required direct embeddings are ready to insert in the same transaction.

High-level startup flow:

1. Validate that every configured source is a `.pdf` and that configured `name` and `filename` values are unique.
2. For each source PDF, read bytes and compute `content_hash`.
3. In a short transaction, check for a `documents` row with the same `name`, `filename`, `content_hash`, `extractor_slug`, and `emb_mod_slug`.
4. If found, skip that document.
5. Otherwise, do this (outside of any DB transaction):
	1. Extract per-page text with `pdfminer.high_level.extract_pages`.
	2. Reject the document if no page has usable text after stripping whitespace.
	3. Compute `extracted_text_hash` from the full extracted text used for chunking.
	4. Build page-local chunks:
		See ### Chunking below for details
		Note: in all cases, call .strip() on items after .split() or wherever else reasonable for cleanliness
	5. Generate direct embeddings for every chunk.
	6. Use LLM calls to generate QA prompts and completion statements for every chunk as well, then embed the generated texts.
6. In one transaction:
	1. Delete any existing `documents` rows with the same `name` or `filename`.
	2. Insert the new `Document`.
	3. Insert all `DocumentChunk` rows with `above_dc_id` and `below_dc_id` initially null.
	4. Update chunk neighbor IDs after all chunk rows exist.
	5. Insert all `DocumentChunkEmbedding` rows.
	6. Commit.
7. After all configured documents are processed, delete `documents` rows whose `(name, filename)` pair is no longer configured.

### PDF Extraction

Use `pdfminer.six==20260107`:

```python
from pdfminer.high_level import extract_pages
from pdfminer.layout import LAParams, LTTextContainer


laparams = LAParams()

for page_idx, page_layout in enumerate(extract_pages(source_path, laparams=laparams)):
	page_number = page_idx + 1
	text_parts = [
		element.get_text()
		for element in page_layout
		if isinstance(element, LTTextContainer)
	]
	text = "".join(text_parts) # we should also do some whitespace cleaning to prevent no space, but also multi-space
```

Implementation constraints:

- Check file suffix before opening.
- Drop pages whose extracted text is empty after `.strip()` (but ensure page numbers, etc. are still correct).
- Preserve physical page number on every chunk.
- Do not merge chunks across pages. Page-local chunks make citations exact.

### Chunking

For each page:

1. Split page text by `"\n\n"`.
2. Strip each candidate.
3. Drop empty candidates.
4. If a candidate exceeds `MAX_CHUNK_CHARS`, split by `"\n"` and greedily pack lines.
5. If a line still exceeds `MAX_CHUNK_CHARS`, split by `" "` and greedily pack words.
6. If a word still exceeds `MAX_CHUNK_CHARS`, force-slice it.
7. Assign monotonically increasing `chunk_idx` across the whole document.
8. Set `page_start == page_end == physical_page_number`.
9. Link `above_dc_id` and `below_dc_id` after all chunk IDs are known.

Do not invent headings from layout heuristics. Paragraphs that visually continue across a page boundary should remain split into separate page-local chunks. `pdfminer.six` exposes layout objects and positions, but PDF text usually does not contain reliable semantic paragraph-continuation metadata. Keep stored chunks non-overlapping and use `above_dc_id` / `below_dc_id` plus retrieval-time neighbor expansion for continuity.

### Augmented Embeddings

For each chunk, generate a comprehensive set of additional strings that improve retrieval coverage:

- Questions whose answers could involve the chunk. Store each generated question in `embedded_text` with `typ = 'qa'`.
- Completion statements that can be completed from the chunk, not questions, e.g. condition/action or fact-completion phrasing. Store each generated statement in `embedded_text` with `typ = 'completion'`.

Initial policy:

- Generate up to 32 questions per chunk.
- Generate up to 32 completion statements per chunk.
- Can be less if there genuinely is not enough info in the chunk, or if the chunk is non-substantive.

---

## Retrieval

Expose retrieval as a function/tool for the LLM.

```python
@dataclass
class RetrievedChunk:
	chunk: DocumentChunk
	document: Document
	score: float # cosine similarity, 1 - cosine distance
	matched_embedding_type: Literal["direct", "qa", "completion"]
	matched_text: str


def find_similar_chunks(text: str, n_res: int) -> list[RetrievedChunk]:
	"""
	Embeds `text`, searches stored documents, deduplicates by source_dc_id,
	and returns the top `n_res` unique chunks with citation metadata and scores.

	Returns an empty list if and only if there are no stored document embeddings.
	May raise Exceptions for embedding or database failures.
	"""
```

Validation:

- `text.strip()` must be non-empty.
- `n_res` must be between 1 and `MAX_RAG_RESULTS`.
- The implementation must retrieve *all* embeddings in the database (yes, all) and create a RetrievedChunk internally for each, and only then pick the top `n_res` to return, because multiple direct, QA, and completion embeds can point at the same chunk. At our scale, a full retrieval has acceptable overhead and is simpler to implement reliably and correctly.
- Since one chunk can have multiple direct, QA, and completion embeddings, we must deduplicate before returning the top `n_res` unique chunks

---

## Neighbor Retrieval

The LLM should be able to request adjacent chunks when a retrieved chunk looks truncated.

```python
def get_neighbor_chunk(dc_id: str, direction: Literal["above", "below"]) -> DocumentChunk | None:
	"""
	Returns the immediate neighboring chunk if it exists. Returns None if there is no neighbor.
	May raise Exceptions for database failures.
	"""
```
