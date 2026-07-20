"""Offline promotion of exact legacy RAG page results into the portable cache."""

from __future__ import annotations

import argparse
from contextlib import closing
import logging
import os
from pathlib import Path
import shutil
import sqlite3

from backend.rag.documents import hash_bytes
from backend.rag.ingestion_cache import (
	DEFAULT_RAG_PAGE_CACHE_PATH,
	PageIngestionCache,
	PageIngestionCacheError,
	build_page_ingestion_cache_key,
)
from backend.rag.ingestion_contract import DEFAULT_PAGE_RENDER_SCALE
from backend.rag.manifest import DEFAULT_RAG_DOCS_DIR, load_manifest
from backend.rag.page_ingestion import PageIngestionRequest
from backend.rag.pdf_assets import count_pdf_pages, render_pdf_page_image
from backend.rag.pdf_helper import extract_pdf_text
from backend.rag.preparation import align_text_layer_to_physical_pages


logger = logging.getLogger(__name__)
_V2_TABLE = "page_ingestion_results_v2"


class RagCacheMigrationError(Exception):
	"""Raised when the repository cache cannot be promoted without ambiguity."""


def migrate_repository_cache(
	cache_path: str | Path = DEFAULT_RAG_PAGE_CACHE_PATH,
	rag_docs_dir: str | Path = DEFAULT_RAG_DOCS_DIR,
) -> int:
	"""
	Promote every current manifest page through a same-platform exact v1 match.

	The original cache is not modified until the complete temporary copy passes
	coverage, integrity, and foreign-key checks. No provider fallback exists in
	this path: a missing legacy result aborts the migration without spending.
	"""
	source_cache_path = Path(cache_path)
	if not source_cache_path.is_file():
		raise RagCacheMigrationError(
			f"Legacy RAG cache does not exist: {source_cache_path}"
		)
	temp_path = source_cache_path.with_name(
		f"{source_cache_path.name}.v2-migration.tmp"
	)
	if temp_path.exists():
		temp_path.unlink()
	shutil.copy2(source_cache_path, temp_path)

	try:
		cache = PageIngestionCache(temp_path)
		expected_keys: set[str] = set()
		promoted_pages = 0
		for entry in load_manifest(rag_docs_dir):
			source_pdf_hash = hash_bytes(entry.source_path.read_bytes())
			physical_page_count = count_pdf_pages(entry.source_path)
			pdf_text = align_text_layer_to_physical_pages(
				extract_pdf_text(entry.source_path),
				physical_page_count,
				expected_filename=entry.filename,
			)
			for page in pdf_text.pages:
				image = render_pdf_page_image(
					entry.source_path,
					page.page_number,
					DEFAULT_PAGE_RENDER_SCALE,
				)
				request = PageIngestionRequest(
					document_name=entry.name,
					filename=entry.filename,
					source_pdf_sha3_256=source_pdf_hash,
					page=page,
					image=image,
				)
				request_key = build_page_ingestion_cache_key(request)
				if request_key in expected_keys:
					raise RagCacheMigrationError(
						"Current manifest produced a duplicate portable cache key: "
						f"{entry.filename} page {page.page_number}"
					)
				expected_keys.add(request_key)
				if cache.promote_legacy_request(request) is None:
					raise RagCacheMigrationError(
						"Could not find an exact valid legacy cache result for "
						f"{entry.filename} page {page.page_number}"
					)
				promoted_pages += 1
				if (
					promoted_pages % 25 == 0
					or page.page_number == physical_page_count
				):
					logger.info(
						"Verified portable RAG cache progress: filename=%s "
						"page=%s completed=%s",
						entry.filename,
						page.page_number,
						promoted_pages,
					)
			# A mutable source could otherwise associate renderings from one file
			# revision with the hash of another. The temporary-copy transaction
			# model makes aborting here safe and leaves the repository cache intact.
			if hash_bytes(entry.source_path.read_bytes()) != source_pdf_hash:
				raise RagCacheMigrationError(
					f"Configured PDF changed during migration: {entry.filename}"
				)

		_verify_promoted_cache(temp_path, expected_keys)
		os.replace(temp_path, source_cache_path)
		return promoted_pages
	except Exception:
		if temp_path.exists():
			temp_path.unlink()
		raise


def _verify_promoted_cache(cache_path: Path, expected_keys: set[str]) -> None:
	with closing(sqlite3.connect(cache_path)) as conn:
		integrity_row = conn.execute("PRAGMA integrity_check").fetchone()
		if integrity_row != ("ok",):
			raise RagCacheMigrationError(
				f"SQLite integrity check failed: {integrity_row!r}"
			)
		foreign_key_rows = conn.execute("PRAGMA foreign_key_check").fetchall()
		if foreign_key_rows:
			raise RagCacheMigrationError(
				f"SQLite foreign-key check failed: {foreign_key_rows!r}"
			)
		stored_keys = {
			str(row[0])
			for row in conn.execute(
				f"SELECT DISTINCT request_key FROM {_V2_TABLE}"
			).fetchall()
		}
	missing_keys = expected_keys - stored_keys
	if missing_keys:
		raise RagCacheMigrationError(
			f"Portable cache is missing {len(missing_keys)} current page keys"
		)


def main() -> None:
	parser = argparse.ArgumentParser(
		description=(
			"Promote exact legacy RAG page results into the portable v2 cache "
			"without making provider calls."
		)
	)
	parser.add_argument(
		"--cache-path",
		type=Path,
		default=DEFAULT_RAG_PAGE_CACHE_PATH,
	)
	parser.add_argument(
		"--rag-docs-dir",
		type=Path,
		default=DEFAULT_RAG_DOCS_DIR,
	)
	args = parser.parse_args()
	logging.basicConfig(
		level=logging.INFO,
		format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
	)
	try:
		promoted_pages = migrate_repository_cache(
			args.cache_path,
			args.rag_docs_dir,
		)
	except (
		OSError,
		sqlite3.Error,
		PageIngestionCacheError,
		RagCacheMigrationError,
	) as exc:
		raise SystemExit(str(exc)) from exc
	logger.info(
		"Completed portable RAG cache migration: pages=%s cache_path=%s",
		promoted_pages,
		args.cache_path,
	)


if __name__ == "__main__":
	main()
