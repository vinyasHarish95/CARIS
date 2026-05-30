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


def test_load_manifest_rejects_non_list_manifest(workspace_tmp_dir) -> None:
	rag_docs_dir = workspace_tmp_dir / "rag_docs"
	rag_docs_dir.mkdir()
	(rag_docs_dir / "manifest.json").write_text(
		json.dumps({"name": "Guide", "filename": "guide.pdf"}),
		encoding="utf-8",
	)

	with pytest.raises(ManifestFormatError, match="must be a list"):
		load_manifest(rag_docs_dir)


def test_load_manifest_rejects_non_object_entry(workspace_tmp_dir) -> None:
	rag_docs_dir = workspace_tmp_dir / "rag_docs"
	rag_docs_dir.mkdir()
	(rag_docs_dir / "manifest.json").write_text(
		json.dumps(["guide.pdf"]),
		encoding="utf-8",
	)

	with pytest.raises(ManifestFormatError, match="entry 0"):
		load_manifest(rag_docs_dir)


@pytest.mark.parametrize(
	"entry, expected_message",
	[
		({"name": "", "filename": "guide.pdf"}, "invalid name"),
		({"name": "Guide", "filename": ""}, "invalid filename"),
		({"name": "Guide", "filename": "guide.txt"}, "must end in .pdf"),
		({"name": "Guide", "filename": "missing.pdf"}, "missing PDF"),
	],
)
def test_load_manifest_rejects_invalid_entry_values(
	workspace_tmp_dir,
	entry,
	expected_message,
) -> None:
	rag_docs_dir = workspace_tmp_dir / "rag_docs"
	rag_docs_dir.mkdir()
	(rag_docs_dir / "manifest.json").write_text(
		json.dumps([entry]),
		encoding="utf-8",
	)
	if entry["filename"] == "guide.txt":
		(rag_docs_dir / "guide.txt").write_bytes(b"not a pdf")
	elif entry["filename"] == "guide.pdf":
		(rag_docs_dir / "guide.pdf").write_bytes(b"%PDF-1.7\n")

	with pytest.raises(ManifestFormatError, match=expected_message):
		load_manifest(rag_docs_dir)
