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

Use Postgres with the `pgvector` extension. Use the Python `pgvector` package with psycopg so vectors are inserted and queried as first-class `vector` values instead of ad hoc strings, JSON, or byte blobs.

Every DB operation, including reads, must happen inside a transaction. Use Postgres `SERIALIZABLE` isolation.

### Tables

Table: `documents`

```sql
CREATE TABLE documents (
	doc_id char(64) PRIMARY KEY,
	emb_mod_slug text NOT NULL,
	extractor_slug text NOT NULL,
	name text NOT NULL,
	source_uri text NOT NULL,
	source_type text NOT NULL CHECK (source_type = 'pdf'),
	content bytea NOT NULL,
	content_hash char(64) NOT NULL,
	extracted_text_hash char(64) NOT NULL,
	is_active boolean NOT NULL,
	ingest_status text NOT NULL CHECK (ingest_status IN ('ready', 'failed')),
	created_at timestamptz NOT NULL DEFAULT now(),
	updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX documents_active_source_idx
ON documents (source_uri)
WHERE is_active;

CREATE INDEX documents_ready_lookup_idx
ON documents (source_uri, content_hash, extractor_slug, emb_mod_slug)
WHERE is_active AND ingest_status = 'ready';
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
	section_path text[] NOT NULL DEFAULT '{}',
	above_dc_id char(64) REFERENCES document_chunks(dc_id) ON DELETE SET NULL,
	below_dc_id char(64) REFERENCES document_chunks(dc_id) ON DELETE SET NULL,
	created_at timestamptz NOT NULL DEFAULT now(),
	UNIQUE (source_doc_id, chunk_idx)
);

CREATE INDEX document_chunks_source_doc_idx
ON document_chunks (source_doc_id, chunk_idx);
```

Table: `document_chunk_embeddings`

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE document_chunk_embeddings (
	dce_id char(64) PRIMARY KEY,
	source_dc_id char(64) NOT NULL REFERENCES document_chunks(dc_id) ON DELETE CASCADE,
	embedded_text text NOT NULL,
	embedding vector(1536) NOT NULL,
	typ text NOT NULL CHECK (typ IN ('direct', 'qa')),
	created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX document_chunk_embeddings_source_dc_idx
ON document_chunk_embeddings (source_dc_id);

CREATE INDEX document_chunk_embeddings_embedding_hnsw_cosine_idx
ON document_chunk_embeddings
USING hnsw (embedding vector_cosine_ops);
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

Ingestion must be idempotent and must not make old ready data unusable until a replacement is fully ready.

High-level startup flow:

1. Load and validate the RAG config.
2. For each configured PDF, read bytes and compute `content_hash`.
3. In a short transaction, check for an active, ready `documents` row with the same `source_uri`, `content_hash`, `extractor_slug`, and `emb_mod_slug`.
4. If found, skip that document.
5. Outside any DB transaction:
	1. Extract per-page text with `pdfminer.high_level.extract_pages`.
	2. Reject the document if no page has usable text after stripping whitespace.
	3. Build page-local chunks.
	4. Generate direct embeddings for every chunk.
	5. If `qa_generation_model` is configured, generate QA prompts for every chunk, then embed the generated questions.
6. In one short transaction:
	1. Mark any old active row for the same `source_uri` inactive, or delete it if historical versions are not needed.
	2. Insert the new `Document`.
	3. Insert all `DocumentChunk` rows with `above_dc_id` and `below_dc_id` initially null.
	4. Update chunk neighbor IDs after all chunk rows exist.
	5. Insert all `DocumentChunkEmbedding` rows.
	6. Commit.
7. After all configured documents are processed, mark active documents whose `source_uri` is no longer configured inactive, or delete them if historical versions are not needed.

If extraction, embedding, QA generation, or insert preparation fails, do not modify the previously active ready row. Surface the failure clearly in startup logs or startup health state.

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
	text = "".join(text_parts)
```

Implementation constraints:

- Check file suffix before opening.
- Use `LAParams()` defaults initially; tune `char_margin`, `word_margin`, `line_margin`, `boxes_flow`, and `detect_vertical` only with corpus-specific evidence.
- Apply file size, page count, and extraction time limits before or during extraction to avoid pathological PDFs blocking startup.
- Drop pages whose extracted text is empty after `.strip()`.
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

`section_path` can be empty initially. Do not invent headings from layout heuristics in the first implementation.

Paragraphs that visually continue across a page boundary should remain split into separate page-local chunks. `pdfminer.six` exposes layout objects and positions, but PDF text usually does not contain reliable semantic paragraph-continuation metadata. Keep indexed chunks non-overlapping and use `above_dc_id` / `below_dc_id` plus retrieval-time neighbor expansion for continuity. Add overlapping indexed chunks only if evaluation shows boundary-related recall failures.

### QA Embeddings

For each chunk, generate a small set of possible user questions whose answers could involve the chunk. Store each generated question in `embedded_text` with `typ = 'qa'`.

Initial policy:

- Generate up to 3 questions per chunk.
- Skip QA embedding generation entirely when `qa_generation_model` is `None`.
- Do not generate QA embeddings for chunks shorter than 80 characters unless evaluation shows value.
- If QA generation fails for a chunk, still store the direct embedding and continue ingestion.
- Log QA-generation failures for visibility.

Readiness invariants:

- A ready document has at least one chunk.
- Every chunk in a ready document has exactly one direct embedding.
- QA embeddings are optional, but if present they must reference an existing chunk.
- Retrieval only reads active documents with `ingest_status = 'ready'`.

---

## Retrieval

Expose retrieval as a function/tool for the LLM.

```python
@dataclass
class RetrievedChunk:
	chunk: DocumentChunk
	document: Document
	score: float # cosine similarity, 1 - cosine distance
	matched_embedding_type: Literal["direct", "qa"]
	matched_text: str


def find_similar_chunks(text: str, n_res: int) -> list[RetrievedChunk]:
	"""
	Embeds `text`, searches active ready documents, deduplicates by source_dc_id,
	and returns the top `n_res` unique chunks with citation metadata and scores.

	Returns an empty list if and only if there are no active ready documents.
	May raise Exceptions for embedding or database failures.
	"""
```

Validation:

- `text.strip()` must be non-empty.
- `n_res` must be between 1 and `MAX_RAG_RESULTS`.
- The implementation should overfetch embedding candidates, e.g. `max(n_res * 5, 20)`, because direct and QA embeddings can point to the same chunk.

Deduplication:

1. Search `document_chunk_embeddings` joined to active ready documents.
2. Order candidate embeddings by cosine distance ascending.
3. Group by `source_dc_id`.
4. Keep the best match per chunk.
5. Convert distance to score with `1 - distance`.
6. Sort unique chunks by best score descending.
7. Return at most `n_res`.

Sketch SQL:

```sql
WITH candidate_embeddings AS (
	SELECT
		dce.source_dc_id,
		dce.typ,
		dce.embedded_text,
		dce.embedding <=> %(query_embedding)s AS distance
	FROM document_chunk_embeddings dce
	JOIN document_chunks dc ON dc.dc_id = dce.source_dc_id
	JOIN documents d ON d.doc_id = dc.source_doc_id
	WHERE d.is_active
	  AND d.ingest_status = 'ready'
	ORDER BY distance
	LIMIT %(candidate_limit)s
),
best_per_chunk AS (
	SELECT DISTINCT ON (source_dc_id)
		source_dc_id,
		typ,
		embedded_text,
		distance
	FROM candidate_embeddings
	ORDER BY source_dc_id, distance
)
SELECT
	d.*,
	dc.*,
	best_per_chunk.typ,
	best_per_chunk.embedded_text,
	1 - best_per_chunk.distance AS score
FROM best_per_chunk
JOIN document_chunks dc ON dc.dc_id = best_per_chunk.source_dc_id
JOIN documents d ON d.doc_id = dc.source_doc_id
ORDER BY score DESC
LIMIT %(n_res)s;
```

---

## Neighbor Retrieval

The LLM should be able to request adjacent chunks when a retrieved chunk looks truncated.

```python
def get_neighbor_chunk(dc_id: str, direction: Literal["above", "below"]) -> DocumentChunk | None:
	"""
	Returns the immediate neighboring chunk if it exists and belongs to an active,
	ready document. Returns None if there is no neighbor.
	May raise Exceptions for database failures.
	"""
```

Never return chunks from inactive or failed documents.

---

## Error Handling

Expected ingestion failures:

- Configured source is not `.pdf`.
- File is missing or unreadable.
- PDF is encrypted and cannot be read without a configured password.
- PDF has no usable extracted text.
- PDF content stream is too large to safely parse.
- OpenAI embedding or QA-generation call fails.
- Database transaction fails and must be retried or surfaced.

Expected retrieval failures:

- Empty query text.
- Invalid `n_res`.
- OpenAI embedding call fails.
- Database query fails.

The public retrieval tool should distinguish empty corpus from failure:

- Empty corpus: return `[]`.
- Invalid input or backend failure: raise.

---

## Implementation Checklist

Before writing feature code:

- Add an Alembic migration for the three tables and `CREATE EXTENSION IF NOT EXISTS vector`.
- Ensure the target Postgres environment has the pgvector extension installed.
- Register pgvector on every psycopg connection.
- Define the RAG config file path and schema.
- Decide whether old document versions are retained inactive or deleted.

Minimum tests:

- Reject non-PDF config entries.
- Extract a small multi-page PDF and preserve 1-indexed page numbers.
- Reject a PDF with no extractable text.
- Split oversized text without exceeding `MAX_CHUNK_CHARS`.
- Link chunk neighbors correctly.
- Skip re-ingestion when source, content hash, extractor slug, and embedding model match.
- Replace or deactivate the old active document after successful re-ingestion.
- Leave the old active document intact when replacement ingestion fails.
- Deduplicate direct and QA embedding matches for the same chunk.
- Never return chunks from inactive or failed documents.
