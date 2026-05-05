import json
from pathlib import Path
import shutil
import uuid

import pytest

from backend.rag import ManifestFormatError, load_manifest


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def workspace_tmp_dir():
	tmp_dir = REPO_ROOT / ".test_tmp" / uuid.uuid4().hex
	tmp_dir.mkdir(parents=True)
	try:
		yield tmp_dir
	finally:
		shutil.rmtree(tmp_dir, ignore_errors=True)


def _write_manifest(rag_docs_dir, manifest) -> None:
	rag_docs_dir.mkdir()
	(rag_docs_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
	for entry in manifest:
		filename = entry.get("filename")
		if isinstance(filename, str) and filename:
			(rag_docs_dir / filename).write_bytes(b"%PDF-1.7\n")


def test_load_manifest_returns_current_entries() -> None:
	entries = load_manifest()

	assert entries
	for entry in entries:
		assert entry.name
		assert entry.filename
		assert entry.source_path.is_file()


def test_load_manifest_rejects_duplicate_names(workspace_tmp_dir) -> None:
	rag_docs_dir = workspace_tmp_dir / "rag_docs"
	_write_manifest(
		rag_docs_dir,
		[
			{"name": "Guide", "filename": "one.pdf"},
			{"name": "Guide", "filename": "two.pdf"},
		],
	)

	with pytest.raises(ManifestFormatError):
		load_manifest(rag_docs_dir)


def test_load_manifest_rejects_duplicate_filenames(workspace_tmp_dir) -> None:
	rag_docs_dir = workspace_tmp_dir / "rag_docs"
	_write_manifest(
		rag_docs_dir,
		[
			{"name": "Guide A", "filename": "guide.pdf"},
			{"name": "Guide B", "filename": "guide.pdf"},
		],
	)

	with pytest.raises(ManifestFormatError):
		load_manifest(rag_docs_dir)


def test_load_manifest_rejects_extra_keys(workspace_tmp_dir) -> None:
	rag_docs_dir = workspace_tmp_dir / "rag_docs"
	_write_manifest(
		rag_docs_dir,
		[
			{"name": "Guide", "filename": "guide.pdf", "extra": "nope"},
		],
	)

	with pytest.raises(ManifestFormatError):
		load_manifest(rag_docs_dir)


def test_load_manifest_rejects_nested_filenames(workspace_tmp_dir) -> None:
	rag_docs_dir = workspace_tmp_dir / "rag_docs"
	_write_manifest(
		rag_docs_dir,
		[
			{"name": "Guide", "filename": "../guide.pdf"},
		],
	)

	with pytest.raises(ManifestFormatError):
		load_manifest(rag_docs_dir)
