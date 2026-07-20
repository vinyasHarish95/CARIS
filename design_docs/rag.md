# RAG

Retrieval-Augmented Generation

https://en.wikipedia.org/wiki/Retrieval-augmented_generation

---

## Scope

CARIS RAG stores validated PDF documents, converts every physical page from a
rendered image plus any available PDF text layer into page-local source
snippets, embeds those snippets, and exposes both semantic retrieval and direct
lexical search to the LLM. Database synchronization is idempotent and
all-or-nothing; the page-conversion model itself is probabilistic, so the
persisted ingestion contract determines when a corpus must be regenerated.

CARIS only accepts `.pdf` files for RAG input. Other source formats should be converted to PDF before configuration. This keeps page citations native and avoids format-specific ingestion logic.

PDFs always have physical pages, but not all PDFs have extractable text. CARIS
renders every page with PDFium and gives that image to the ingestion LLM, so
scanned, screenshot-only, and image-only PDFs are supported without a separate
OCR step. `pdfminer.six` text remains a useful transcription aid when present,
but it is never the only view of a page.

---

## Constants

Defined in `constants.py`:

```python
N_EMBD: int = 3072
MAX_CHUNK_CHARS: int = 16_000
MAX_RAG_RESULTS: int = 256
```

Use OpenAI's `text-embedding-3-large` model:

- Output vector size: `(3072,)`
- Input context window: 8192 tokens
- Stored snippet safety cap: 16,000 characters. This is deliberately generous
  enough for dense tables and reference-heavy physical pages while remaining
  comfortably within the embedding context window for the English-language
  CARIS corpus. Page ingestion still splits at semantic boundaries; the cap is
  not a target size.
- Page ingestion requests up to 32 questions and 32 completion statements per
  snippet. The validator accepts up to 128 of either type and up to 128 page
  uncertainties. These higher ceilings are bounded tolerance for model
  over-generation, not larger generation targets; a useful, expensive page
  conversion is not discarded merely because the model returns 33 items.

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
	extractor_slug: str # complete multimodal prompt/render/model contract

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
	1. Count physical pages with PDFium, then extract the optional text layer with `pdfminer.high_level.extract_pages`. PDFium's page set is authoritative; if pdfminer omits one or every page entry, retain each physical page with an empty auxiliary text layer.
	2. Render every PDFium physical page once as a PNG with `pypdfium2` at scale `2.0`.
	3. For each page, check the repository page-ingestion cache using the exact request contract described below. Reuse a valid hit; otherwise make one `gpt-5.6-sol` ingestion call with the rendered image at explicit `detail = "high"` and the optional extracted text, then append the validated result to the cache immediately. The live call uses reasoning effort `low`, service tier `default`, strict structured output, and the versioned page-ingestion prompt.
	4. Have that call produce faithful, non-overlapping source snippets in page reading order, plus retrieval questions and completion statements for each snippet. Tables, forms, lists, callouts, schedules, and meaningful visual content are converted into explicit text; unresolved visual ambiguity is reported rather than guessed.
	5. Reject the document if no page produces a substantive snippet.
	6. Compute `extracted_text_hash` from the complete optional pdfminer text layer. The source-byte hash and extractor slug separately cover visual/source and pipeline changes.
	7. Build linked page-local chunks according to [Chunking](#chunking).
	8. Generate direct embeddings for every chunk.
	9. Embed the questions and completion statements returned by the same page-ingestion calls.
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

The persisted `extractor_slug` includes the page-ingestion prompt and input-
template versions, pdfminer and PDFium versions, PDFium's physical-page-count
authority, render scale, image detail, model, reasoning effort, service tier,
output-token limit, snippet-character limit, and augmentation generation
targets. The first startup after a contract change therefore treats every older
active document as stale and fully regenerates the configured corpus before
atomically replacing it. Because the model is part of both the Postgres
extractor slug and the SQLite semantic request descriptor, changing ingestion
from Luna to Sol produces no reusable page-cache entries for the new contract.
Existing append-only Luna rows remain in SQLite but cannot satisfy a Sol lookup.
On the next backend startup, every configured Postgres document with the old
extractor slug is prepared from scratch under the Sol contract; each successful
page is appended as a new Sol cache row before the rebuilt corpus is published.

### Repository Page-Ingestion Cache

`cache/rag.sqlite3` is the approved repository-portable cache for the expensive
multimodal page-conversion result. It is committed to Git so a result generated
against one Postgres deployment can be reused when a local, temporary, QA
bootstrap, or production Postgres database needs the same configured corpus.
The file is created with its current schema when missing.

The canonical v2 cache key is the SHA3-256 digest of a minimal source-and-
contract tuple:

- cache-key version;
- SHA3-256 of the complete source PDF bytes;
- 1-indexed physical page number;
- SHA3-256 of the semantic page-conversion contract.

The semantic contract covers the prompt and input-template versions, exact
instructions and output schema, model and reasoning settings, output limit,
sampling/verbosity/truncation settings, image detail, render scale, and PDFium
and pdfminer versions. It deliberately excludes rendered PNG bytes and
dimensions, extracted text, document labels and filenames, service tier,
timeouts/retries, request IDs, timestamps, and other transport or downstream
values. The PDF bytes and page number identify the source material; rendering
and text extraction are derivations governed by the semantic contract.
Consequently, harmless platform differences in PNG encoding or rasterization
do not fragment a cache intended to move between Windows and Linux.

A source-byte, physical-page, prompt/schema, model, or semantic derivation
change produces a miss. Pure validation-ceiling or transport changes do not;
cached JSON is always revalidated under the current validator.

Every row stores the source PDF hash, page number, semantic-contract hash,
canonical result JSON, its SHA3-256 digest, the canonical request descriptor,
creation time, and the CARIS version that wrote it.
A hit is used only when the descriptor and result digest match and the JSON
passes the current page-ingestion validator. Invalid rows are retained for
diagnosis but skipped; a later valid live result is appended. Valid rows are
never updated or deleted, so the cache only grows.

The SQLite schema contains one result table,
`page_ingestion_results_v2`, plus `rag_cache_metadata`. This v2 schema is the
only supported cache format. Startup rejects additional tables, missing
columns, or incompatible metadata rather than running a compatibility or
promotion path; the tracked canonical cache must be deployed as one artifact.

Cache lookup and insertion use short SQLite transactions. A live provider call
never runs while holding a SQLite transaction. After a cache miss and successful
validated live response, insertion uses an immediate write transaction and
rechecks the key, allowing concurrent ingestors to converge on the first valid
row without duplicate valid inserts. A cache infrastructure/schema failure
aborts ingestion rather than silently spending through an unavailable cache;
the failure is not retried at the page layer because it may have happened after
the provider already returned.

Each successful page is cached immediately, before later pages, embeddings, or
the final Postgres publication. Therefore a failed document/run can reuse every
page that already completed on its next attempt, while the existing
all-or-nothing Postgres corpus publication remains unchanged. Cache hits still
occur after the normal renderer and optional text extractor construct the page
request, but those derived values do not participate in the canonical key.
The cache also does not store embeddings: a fresh Postgres database still
generates and inserts direct and augmented embeddings, but it avoids the much
more expensive Sol page-conversion calls when all page keys are present. Direct
texts remain one provider batch per document. Each snippet's generated
questions/completions remain one provider batch, with up to 32 such independent
batches running concurrently. Embedding requests use an embedding-specific
five-retry SDK budget for transient connection, 408, 409, 429, and 5xx errors;
the document layer does not multiply those provider retries.

The cache grows only when ingestion prepares a new, changed, or otherwise stale
document. If the current Postgres corpus already satisfies the persisted
ingestion contract, startup reuses that corpus and does not replay pages solely
to backfill an empty cache. This preserves the existing idempotent startup
behavior and avoids unexpected provider spend.

The cache contains configured-document-derived source snippets and retrieval
augmentations only. It must never contain user-specific inputs, secrets, image
bytes, embedding vectors, or results from other LLM workflows. SQLite
transaction sidecar files (`-journal`, `-wal`, and `-shm`) are transient and
Git-ignored; the canonical `cache/rag.sqlite3` file is tracked.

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
- Retain every page layout pdfminer reports, including entries whose normalized
  text is empty. An empty or incomplete pdfminer page sequence is aligned to
  PDFium's authoritative physical page set during preparation.
- Preserve physical page number on every chunk.
- Do not merge chunks across pages. Page-local chunks make citations exact.
- Recursively collect text containers, including text under `LTFigure`, because OCR-created text layers may not appear as top-level page text containers.

### Chunking

The ingestion LLM performs semantic splitting while it can see the complete
page:

1. Return zero or more non-overlapping snippets in physical-page reading order.
2. Preserve headings and local label/value context needed to make each snippet independently retrievable.
3. Keep each snippet at or below `MAX_CHUNK_CHARS`; output validation rejects an oversized snippet rather than silently slicing model-authored source text.
4. Assign monotonically increasing `chunk_idx` across the whole document.
5. Set `page_start == page_end == physical_page_number`.
6. Link `above_dc_id` and `below_dc_id` after all chunk IDs are known.

Pages with no substantive information may return no snippets, but every
physical page is still rendered and inspected. Paragraphs that visually
continue across a page boundary remain separate page-local chunks. Use
`above_dc_id` / `below_dc_id` plus retrieval-time neighbor expansion for
continuity.

### Augmented Embeddings

For each model-produced snippet, the same page-ingestion call generates a
comprehensive set of additional strings that improve retrieval coverage:

- Questions whose answers could involve the chunk. Store each generated question in `embedded_text` with `typ = 'qa'`.
- Completion statements that can be completed from the chunk, not questions, e.g. condition/action or fact-completion phrasing. Store each generated statement in `embedded_text` with `typ = 'completion'`.

Initial policy:

- Generate up to 32 questions per chunk.
- Generate up to 32 completion statements per chunk.
- Treat 32 as the generation target, not the hard acceptance boundary. Accept
  up to 128 of either type so modest model over-generation does not throw away
  an otherwise valid page response and trigger retries.
- Can be less if there genuinely is not enough information in the snippet, but
  every substantive snippet must produce at least one question or completion.
- Page ingestion is attempted up to 3 times without rerendering the page.
  Augmented embedding batches run with up to 32 workers and use the embedding
  client's transient retry/backoff policy. If the LLM call, output validation,
  or embedding call still fails, abort the startup ingestion run and leave
  existing database contents unchanged.
- A non-substantive page produces no stored snippet. Zero QA/completion strings
  for a stored snippet is invalid rather than a swallowed generation failure.

Integrity invariants:

- Every stored document has at least one chunk.
- Every stored chunk has exactly one direct embedding.
- Every stored chunk has completed augmented generation, recorded by
  `document_chunks.augmented_generation_completed = true`, with at least one QA
  or completion embedding.
- Startup reuse and sanity checks must reject active chunks where
  `augmented_generation_completed` is false or no QA/completion embedding
  remains, so incomplete or damaged rows are rebuilt rather than silently
  treated as current.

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

## Direct Text Search

Expose a second retrieval function/tool for cases where exact lexical matching
is more reliable than semantic similarity, such as names, phone numbers,
medication spellings, acronyms, form labels, and precise phrases.

```python
TextSearchMode = Literal["literal", "regex"]


@dataclass
class TextMatchedChunk:
	chunk: DocumentChunk
	document: Document


@dataclass
class RagTextSearchResult:
	results: list[TextMatchedChunk]
	matched_chunk_count: int
	db_duration_ms: float
	duration_ms: float


def find_chunks_by_text(
	pattern: str,
	n_res: int,
	search_mode: TextSearchMode = "literal",
	case_sensitive: bool = False,
	document_name: str | None = None,
	document_filename: str | None = None,
) -> RagTextSearchResult:
	"""Search canonical active chunk content without generating an embedding."""
```

Direct-search rules:

- `pattern` must contain at least one non-whitespace character and be no longer
  than 1,000 characters, with no NUL characters. Leading and trailing
  whitespace remain meaningful and are not stripped from the actual search.
- `literal` is a plain substring search. `regex` uses PostgreSQL advanced
  regular-expression syntax through `~` (case-sensitive) or `~*`
  (case-insensitive).
- Regex evaluation has a transaction-local 2-second statement timeout. This is
  intentionally much shorter than the deployment-wide database timeout because
  pathological regular expressions can consume arbitrary time and memory.
- Search only `document_chunks.content` belonging to active documents. Do not
  search generated QA/completion embedding text: it is retrieval scaffolding,
  not canonical source content.
- Apply the same exact active-document filters and result-count validation as
  semantic retrieval.
- Return matches in deterministic document/filename/chunk order. This order is
  source order, not a relevance ranking.
- Return the total matching-chunk count alongside the requested prefix so
  SimpleChat can paginate without guessing whether more exact matches exist.
- Each pattern is evaluated against one stored chunk at a time. A match cannot
  cross a chunk boundary; use neighbor retrieval when surrounding context is
  needed.
- Log the hashed/policy-gated pattern, mode, case sensitivity, filters, counts,
  duration, and returned source metadata to `rag_logs`.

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
- **OpenAI images and vision guide** (`input_image`, data URLs, and explicit
  `detail = "high"`):
  <https://developers.openai.com/api/docs/guides/images-vision>
- **OpenAI Responses API create reference** (multimodal content parts and
  strict response configuration):
  <https://developers.openai.com/api/reference/resources/responses/methods/create>
- **PostgreSQL pattern matching** (`~`, `~*`, advanced regular expressions,
  match-anywhere semantics, and the recommendation to impose a statement
  timeout on hostile patterns):
  <https://www.postgresql.org/docs/15/functions-matching.html>
- **pypdfium2** (page rendering and image extraction used by
  `backend/rag/pdf_assets.py`, including the PDFium threading warning):
  <https://pypdfium2.readthedocs.io/>
- **pypdf** (the in-PDF image-extraction primary path; PDFium is the
  fallback): <https://pypdf.readthedocs.io/>
