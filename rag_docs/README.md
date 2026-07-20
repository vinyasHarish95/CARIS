This folder stores all CARIS RAG documents. The documents themselves are `.pdf`
files.

The ingestion pipeline uses PDFium's physical page count and processes every
page multimodally: it renders the page to an image and sends that rendering,
together with any extractable PDF text layer, to the ingestion model. Scanned,
screenshot-only, and other image-only PDFs are therefore valid inputs and do
not require a separate OCR pass. A usable, non-corrupt PDF is still required so
every page can be rendered.

Validated page-ingestion results are checkpointed in the tracked
`cache/rag.sqlite3` file. When normal ingestion prepares a new or stale
document, it grows this cache; commit the grown cache together with document and
manifest changes so other Postgres deployments can reuse the exact page
conversions. A Postgres corpus that is already current is not replayed solely
to warm an empty cache. A missing cache is created automatically when page
preparation needs it, and existing rows must not be deleted or overwritten.
The canonical cache is keyed by source PDF hash, physical page number, and the
semantic ingestion contract rather than platform-specific rendered PNG bytes.
When upgrading a legacy cache, run
`uv run python -m backend.rag.cache_migration`; it performs an offline,
all-or-nothing promotion and never calls OpenAI.

There are also two additional non-PDF files in this folder:

1. This README.md
2. `manifest.json`: **keep this file up to date** whenever you add/delete/rename/etc. the PDFs in this folder

**Also: after making any updates to `rag_docs/`, bump `version.py`.**
