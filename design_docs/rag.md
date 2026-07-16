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
N_EMBD: int = 3072
MAX_CHUNK_CHARS: int = 3_000
MAX_RAG_RESULTS: int = 256
```

Use OpenAI's `text-embedding-3-large` model:

- Output vector size: `(3072,)`
- Input context window: 8192 tokens
- Working chunk cap: 3000 characters, approximately 450-600 words, ~1 page of text

Persist the database embedding model slug as `openai/text-embedding-3-large`.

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
	emb_mod_slug: str # e.g. "openai/text-embedding-3-large"
	extractor_slug: str # e.g. "pdfminer.six==20260107"

	name: str # e.g. "A Guide for Patients Having Hip or Knee Replacement"
	filename: str # e.g. "pr-99987-hipkneeguide_acc_aug_2024.pdf"
	content_hash: str # sha3_256
	extracted_text_hash: str # sha3_256 of pdfminer.six extracted text
	deleted_at: str | None # timestamptz soft-delete marker; None means active
	deletion_reason: str | None # non-empty when deleted_at is not None


@dataclass
class DocumentChunk:
	dc_id: str
	source_doc_id: str # REFERENCES Document.doc_id; ON DELETE CASCADE

	chunk_idx: int # 0-indexed chunk position within the source Document
	content: str
	content_hash: str # sha3_256

	page_start: int # 1-indexed physical PDF page
	page_end: int # 1-indexed physical PDF page
	augmented_generation_completed: bool # true after the chunk's QA/completion generation attempt completed

	above_dc_id: str | None # REFERENCES DocumentChunk.dc_id or None
	below_dc_id: str | None # REFERENCES DocumentChunk.dc_id or None


@dataclass
class DocumentChunkEmbedding:
	dce_id: str
	source_dc_id: str # REFERENCES DocumentChunk.dc_id; ON DELETE CASCADE

	embedded_text: str
	embedding: list[float] # persisted as pgvector vector(N_EMBD)
	typ: Literal["direct", "qa", "completion"]


@dataclass
class RagLog:
	rl_id: str
	created_at: str
	level: Literal["DEBUG", "INFO", "WARNING", "ERROR"]
	event: str
	source: str
	run_id: str | None
	details: dict # persisted as jsonb


@dataclass
class PdfVisualAsset:
	asset_id: str # e.g. "pdfpage_<chunk_id>" or "pdfimg_<chunk_id>_<idx>"
	source_doc_id: str # REFERENCES Document.doc_id; ON DELETE CASCADE
	source_dc_id: str # REFERENCES DocumentChunk.dc_id; ON DELETE CASCADE
	asset_kind: Literal["rendered_page", "extracted_image"]
	image_index: int
	page_number: int
	page_start: int
	page_end: int
	document_name: str
	filename: str
	name: str
	mime_type: str
	width: int | None
	height: int | None
	data: bytes # display-compatible image bytes
	data_hash: str # sha3_256 of display-compatible image bytes
	data_url: str # model-facing data URL
	data_url_hash: str # sha3_256 of the model-facing data URL
	generator_slug: str
	details: dict # persisted as jsonb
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
	extracted_text_hash char(64) NOT NULL,
	deleted_at timestamptz,
	deletion_reason text,
	CHECK (
		(deleted_at IS NULL AND deletion_reason IS NULL)
		OR (deleted_at IS NOT NULL AND deletion_reason IS NOT NULL)
	),
	CHECK (deletion_reason IS NULL OR length(btrim(deletion_reason)) > 0)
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
	augmented_generation_completed boolean NOT NULL DEFAULT false,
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
	embedding vector(3072) NOT NULL,
	typ text NOT NULL CHECK (typ IN ('direct', 'qa', 'completion'))
);
```

Table: `pdf_visual_assets`

`pdf_visual_assets` is an explicit approved exception to the no-cache policy.
It stores deterministic derived PDF visual assets so persisted chats can be
replayed with full visual fidelity without storing base64 image payloads inside
`simple_chats.model_messages`. The table is keyed by deterministic asset IDs,
has strong source FKs, and cascades on hard deletes so it does not grow
unbounded.

```sql
CREATE TABLE pdf_visual_assets (
	asset_id text PRIMARY KEY CHECK (
		asset_id ~ '^(pdfpage_[0-9a-f]{64}|pdfimg_[0-9a-f]{64}_[0-9]+)$'
	),
	source_doc_id char(64) NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
	source_dc_id char(64) NOT NULL REFERENCES document_chunks(dc_id) ON DELETE CASCADE,
	asset_kind text NOT NULL CHECK (asset_kind IN ('rendered_page', 'extracted_image')),
	image_index integer NOT NULL CHECK (image_index >= 0),
	page_number integer NOT NULL CHECK (page_number >= 1),
	page_start integer NOT NULL CHECK (page_start >= 1),
	page_end integer NOT NULL CHECK (page_end >= page_start),
	document_name text NOT NULL CHECK (length(btrim(document_name)) > 0),
	filename text NOT NULL CHECK (length(btrim(filename)) > 0),
	name text NOT NULL CHECK (length(btrim(name)) > 0),
	mime_type text NOT NULL CHECK (length(btrim(mime_type)) > 0),
	width integer CHECK (width IS NULL OR width >= 0),
	height integer CHECK (height IS NULL OR height >= 0),
	data bytea NOT NULL,
	data_hash char(64) NOT NULL,
	data_url text NOT NULL CHECK (length(btrim(data_url)) > 0),
	data_url_hash char(64) NOT NULL,
	generator_slug text NOT NULL CHECK (length(btrim(generator_slug)) > 0),
	details jsonb NOT NULL DEFAULT '{}'::jsonb,
	created_at timestamptz NOT NULL DEFAULT now(),
	updated_at timestamptz NOT NULL DEFAULT now(),
	caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0)
);
```

Table: `rag_logs`

```sql
CREATE TABLE rag_logs (
	rl_id char(64) PRIMARY KEY,
	created_at timestamptz NOT NULL DEFAULT now(),
	level text NOT NULL CHECK (level IN ('DEBUG', 'INFO', 'WARNING', 'ERROR')),
	event text NOT NULL CHECK (length(btrim(event)) > 0),
	source text NOT NULL CHECK (length(btrim(source)) > 0),
	run_id char(64),
	details jsonb NOT NULL DEFAULT '{}'::jsonb
);
```

Supporting indexes:

```sql
CREATE INDEX IF NOT EXISTS documents_name_idx ON documents (name);
CREATE INDEX IF NOT EXISTS documents_filename_idx ON documents (filename);
CREATE INDEX IF NOT EXISTS documents_active_name_idx
	ON documents (name) WHERE deleted_at IS NULL;
CREATE INDEX IF NOT EXISTS documents_active_filename_idx
	ON documents (filename) WHERE deleted_at IS NULL;
CREATE INDEX IF NOT EXISTS documents_deleted_at_idx ON documents (deleted_at);
CREATE INDEX IF NOT EXISTS document_chunk_embeddings_source_dc_id_idx
	ON document_chunk_embeddings (source_dc_id);
CREATE INDEX IF NOT EXISTS pdf_visual_assets_source_dc_id_idx
	ON pdf_visual_assets (source_dc_id);
CREATE INDEX IF NOT EXISTS pdf_visual_assets_source_doc_id_idx
	ON pdf_visual_assets (source_doc_id);
CREATE INDEX IF NOT EXISTS pdf_visual_assets_asset_kind_idx
	ON pdf_visual_assets (asset_kind);
CREATE INDEX IF NOT EXISTS pdf_visual_assets_updated_at_idx
	ON pdf_visual_assets (updated_at);
CREATE INDEX IF NOT EXISTS rag_logs_created_at_idx ON rag_logs (created_at);
```

Use cosine distance (`embedding <=> query_embedding`) for nearest-neighbor ordering; OpenAI [recommends](https://developers.openai.com/api/docs/guides/embeddings#which-distance-function-should-i-use) cosine similarity as the distance function. Store raw OpenAI embeddings unless we intentionally request a smaller dimension from the embedding API. If dimensions are manually changed after generation, normalize consistently before saving.

### Observability

Use `rag_logs` for persistent RAG operational events, usage metrics, diagnostics, and errors. Store structured data in `details` as `jsonb`.

Every `rag_logs.details` payload includes `caris_version` from `version.py` so future debugging can tie operational records back to the code that produced them.

User-specific inputs are always logged with `sha3_256` hashes. Plaintext user
input logging is controlled by the explicit
`CARIS_RAG_LOG_USER_INPUTS_PLAINTEXT` runtime toggle and is currently enabled in
conjunction with the `/agree` data-use agreement gate. Content from `rag_docs/`
and derivatives of those configured documents may be logged in plaintext because
it is not user-specific.

### Connection Setup

For psycopg connection pools, register pgvector on every connection after the
database has the `vector` extension enabled:

```python
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool


def configure_rag_connection(conn) -> None:
	register_vector(conn)


pool = ConnectionPool(..., configure=configure_rag_connection)
```

Startup must avoid a bootstrap deadlock: `register_vector(conn)` queries the
database for the `vector` type, so it fails if the `vector` extension has not
yet been created in that database. CARIS therefore allows initial schema setup
connections without pgvector adapter registration, runs
`CREATE EXTENSION IF NOT EXISTS vector`, registers pgvector on that bootstrap
connection, and refreshes the pool so future connections register pgvector in
their configure callback. CARIS may enable an already-installed server
extension, but it does not install the operating-system Postgres extension
package; missing server packages or insufficient `CREATE EXTENSION` privileges
must fail clearly.

Pool acquisition and database/network operations are explicitly finite. The
defaults are 30 seconds to connect, 60 seconds to obtain a pooled connection,
900 seconds per SQL statement, 120 seconds waiting for a lock, and 300 seconds
idle inside a transaction. The values are deployment-configurable through the
corresponding `CARIS_POSTGRES_*_TIMEOUT_SECONDS` variables, but must remain
positive; timeout failures unwind the surrounding transaction.

---

## Ingestion

Ingestion must be idempotent and all-or-nothing for a startup run. Prepare all
new/replaced documents fully before soft-deleting or replacing any active rows.
If any configured source fails extraction, chunking, direct embedding, augmented
generation, augmented embedding, or insert preparation, abort ingestion and
leave existing database contents unchanged.

Document replacement and removal use soft-delete, not hard-delete. A document row
is active only when `deleted_at IS NULL`; inactive documents keep their chunks
and embeddings for retrospective analysis and reference by database ID. Runtime
RAG retrieval, neighbor lookup, rendered-page lookup, and startup sanity checks
operate only on active documents. Hard deletes are reserved for explicit schema
reset/maintenance operations.

High-level startup flow:

1. Validate that every configured source is a `.pdf` and that configured `name` and `filename` values are unique.
2. Read bytes for every configured source PDF and compute `content_hash`.
3. In a short transaction, load existing `documents` rows needed to determine which configured documents are already current.
4. Reuse any active existing document with the same `name`, `filename`, `content_hash`, `extractor_slug`, and `emb_mod_slug`.
5. Outside any DB transaction, fully prepare every configured document that is not already current:
	1. Extract per-page text with `pdfminer.high_level.extract_pages`.
	2. Reject the document if no page has usable normalized text after stripping whitespace.
	3. Compute `extracted_text_hash` from the full extracted text used for chunking.
	4. Build page-local chunks according to [Chunking](#chunking).
	5. Generate direct embeddings for every chunk.
	6. Use LLM calls to generate QA prompts and completion statements for every chunk, then embed the generated texts.
6. In one transaction, after every configured document has either been reused or fully prepared:
	1. Soft-delete any active `documents` rows with the same `name` or `filename` as a prepared replacement document.
	2. Insert all prepared `Document` rows.
	3. Insert all prepared `DocumentChunk` rows with `above_dc_id` and `below_dc_id` initially null.
	4. Update chunk neighbor IDs after all prepared chunk rows exist.
	5. Insert all prepared `DocumentChunkEmbedding` rows.
	6. Soft-delete active `documents` rows whose `(name, filename)` pair is no longer configured.
	7. Commit.

Soft-delete events should be written to `rag_logs` with a structured list of the
affected document IDs, names, filenames, and deletion reasons. As with all
persistent logs, the details payload includes `caris_version`.

### PDF Extraction

Use `pdfminer.six==20260107`:

```python
import re

from pdfminer.high_level import extract_pages
from pdfminer.layout import LAParams, LTTextContainer


laparams = LAParams(all_texts=True)


def iter_text_containers(layout_object):
	if isinstance(layout_object, LTTextContainer):
		yield layout_object
		return

	if not hasattr(layout_object, "__iter__"):
		return

	try:
		children = iter(layout_object)
	except TypeError:
		return

	for child in children:
		yield from iter_text_containers(child)

for page_idx, page_layout in enumerate(extract_pages(source_path, laparams=laparams)):
	page_number = page_idx + 1
	text_parts = [
		element.get_text()
		for element in iter_text_containers(page_layout)
	]
	raw_text = "\n".join(part.strip() for part in text_parts if part.strip())
	text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
	text = "\n".join(" ".join(line.split()) for line in text.split("\n"))
	text = re.sub(r"\n{3,}", "\n\n", text).strip()
```

Implementation constraints:

- Check file suffix before opening.
- Drop pages whose normalized extracted text is empty after `.strip()`; preserve physical page numbering for retained pages.
- Preserve physical page number on every chunk.
- Do not merge chunks across pages. Page-local chunks make citations exact.
- Recursively collect text containers, including text under `LTFigure`, because OCR-created text layers may not appear as top-level page text containers.

### Chunking

For each page:

1. Use normalized page text from PDF extraction.
2. If the page text is no longer than `MAX_CHUNK_CHARS`, store it as one chunk.
3. Otherwise, split page text by `"\n\n"`, strip each candidate, drop empty candidates, and greedily pack chunks no larger than `MAX_CHUNK_CHARS`.
4. If any candidate still exceeds `MAX_CHUNK_CHARS`, split that candidate by `"\n"` and greedily pack lines.
5. If any line still exceeds `MAX_CHUNK_CHARS`, split that line by `" "` and greedily pack words.
6. If any word still exceeds `MAX_CHUNK_CHARS`, force-slice it.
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
- Augmented generation and embedding are required. Each chunk's augmented generation plus augmented embedding preparation gets 3 total attempts. If the LLM call, output validation, or embedding call still fails after all attempts, abort the startup ingestion run and leave existing database contents unchanged.
- Returning zero QA/completion strings is allowed only when the chunk is genuinely non-substantive; this should be an explicit generation result, not a swallowed failure.

Integrity invariants:

- Every stored document has at least one chunk.
- Every stored chunk has exactly one direct embedding.
- Every stored chunk has completed augmented generation, recorded by
  `document_chunks.augmented_generation_completed = true`, with zero or more QA
  embeddings and zero or more completion embeddings.
- Startup reuse and sanity checks must reject active chunks where
  `augmented_generation_completed` is false, so older direct-only rows are
  rebuilt rather than silently treated as current.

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


def find_similar_chunks(
	text: str,
	n_res: int,
	document_name: str | None = None,
	document_filename: str | None = None,
) -> list[RetrievedChunk]:
	"""
	Embeds `text`, searches stored documents, deduplicates by source_dc_id,
	and returns the top `n_res` unique chunks with citation metadata and scores.
	When document filters are provided, only embeddings from matching active
	documents are scored and ranked.

	Returns an empty list when the selected corpus has no stored embeddings.
	An exact document filter that matches no active document raises
	RetrievalInputError before query embedding.
	May raise Exceptions for embedding or database failures.
	"""
```

Validation:

- `text.strip()` must be non-empty.
- `n_res` must be between 1 and `MAX_RAG_RESULTS`.
- Optional `document_name` and `document_filename` filters must be exact matches against active `documents.name` and `documents.filename`; if both are provided, both must match. Empty string filters are invalid.
- A provided filter that matches no active document is an input error, not an
  empty retrieval result. Validate it before embedding the query so an unknown
  or mismatched source name cannot silently look like a corpus with no evidence.
- The implementation must score *all* embeddings in the selected active corpus (all active documents when no filter is provided, or all embeddings in the matching active document set when filtered), compute a candidate match for each embedding, deduplicate by `source_dc_id`, and only then return the top `n_res` unique chunks. Do this exact full scan in Postgres so only the top deduplicated chunk rows are transferred to application code.
- Keep the exact scan narrow: score embedding rows first, deduplicate by chunk ID, then join to chunk/document metadata only for the winning chunk rows.
- Each chunk must have exactly one direct embedding, and may have many QA and completion embeddings. Deduplication keeps the best-scoring embedding match per chunk before final sorting.
- Log retrieval duration metrics, including embedding time and SQL time, to `rag_logs`.

---

## Neighbor Retrieval

The LLM should be able to request adjacent chunks when a retrieved chunk looks truncated.

```python
def get_neighbor_chunk(dc_id: str, direction: Literal["above", "below"]) -> DocumentChunk | None:
	"""
	Returns the immediate neighboring chunk from the same active document if it exists.
	Returns None if there is no neighbor.
	May raise Exceptions for database failures.
	"""
```

If a stored neighbor ID points to a chunk with a different `source_doc_id`, treat that as database corruption and raise.

---

## Sources

- **Retrieval-augmented generation** (the foundational method CARIS applies):
  Lewis et al. (2020), "Retrieval-Augmented Generation for Knowledge-Intensive
  NLP Tasks," NeurIPS 2020, <https://arxiv.org/abs/2005.11401>
- **OpenAI embeddings guide** (semantics, cosine similarity, batching):
  <https://platform.openai.com/docs/guides/embeddings>
- **`text-embedding-3-large` model reference** (3072-dim output, 8192-token
  input window): <https://platform.openai.com/docs/models/text-embedding-3-large>
- **pgvector** (PostgreSQL extension, `vector` column type, `<=>` cosine
  distance operator, indexing options):
  <https://github.com/pgvector/pgvector>
- **pgvector-python** (the Python bindings used in
  `backend/rag/retrieval.py` and `backend/rag/db.py`):
  <https://github.com/pgvector/pgvector-python>
- **pdfminer.six** (text extraction layer used by `backend/rag/pdf_helper.py`):
  <https://pdfminersix.readthedocs.io/>
- **pypdfium2** (page rendering and image extraction used by
  `backend/rag/pdf_assets.py`, including the PDFium threading warning):
  <https://pypdfium2.readthedocs.io/>
- **pypdf** (the in-PDF image-extraction primary path; PDFium is the
  fallback): <https://pypdf.readthedocs.io/>
