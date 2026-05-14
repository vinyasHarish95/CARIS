This folder stores all CARIS RAG documents. The documents themselves are .pdf files.

**Important:** the RAG pipeline only extracts text from .pdf files. For scanned PDFs (where there is no copiable text, only images of pages), etc., you must perform OCR or a similar method of extracting the text first before adding the text-extractable version into this folder.

There are also two additional non-PDF files in this folder:
1. This README.md
2. `manifest.json`: **keep this file up to date** whenever you add/delete/rename/etc. the PDFs in this folder

**Also: after making any updates to `rag_docs/`, bump `version.py`.**
