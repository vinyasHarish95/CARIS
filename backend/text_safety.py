"""Text normalization helpers for values that may be persisted to Postgres."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


NUL_CHAR = "\x00"
NUL_REPLACEMENT = " "


def replace_nul_chars(text: str) -> str:
	"""Replace NUL characters with spaces before text reaches Postgres.

	PostgreSQL text and jsonb values cannot contain NUL bytes. A space preserves
	word boundaries better than dropping the character, especially when the NUL
	came from a malformed Unicode escape inside generated prose.
	"""

	return text.replace(NUL_CHAR, NUL_REPLACEMENT)


def sanitize_nul_chars(value: Any) -> Any:
	"""Recursively replace NUL characters in JSON-like data."""

	if isinstance(value, str):
		return replace_nul_chars(value)
	if isinstance(value, Mapping):
		return {
			_sanitize_mapping_key(key): sanitize_nul_chars(item)
			for key, item in value.items()
		}
	if isinstance(value, Sequence) and not isinstance(value, bytes | bytearray):
		return [sanitize_nul_chars(item) for item in value]
	return value


def nul_char_paths(value: Any, *, root: str = "$", limit: int = 8) -> list[str]:
	"""Return up to `limit` JSON-style paths containing NUL characters."""

	paths: list[str] = []
	_collect_nul_char_paths(value, root=root, paths=paths, limit=limit)
	return paths


def _collect_nul_char_paths(
	value: Any,
	*,
	root: str,
	paths: list[str],
	limit: int,
) -> None:
	if len(paths) >= limit:
		return
	if isinstance(value, str):
		if NUL_CHAR in value:
			paths.append(root)
		return
	if isinstance(value, Mapping):
		for key, item in value.items():
			if len(paths) >= limit:
				return
			_collect_nul_char_paths(
				item,
				root=_child_path(root, key),
				paths=paths,
				limit=limit,
			)
		return
	if isinstance(value, Sequence) and not isinstance(value, bytes | bytearray):
		for idx, item in enumerate(value):
			if len(paths) >= limit:
				return
			_collect_nul_char_paths(
				item,
				root=f"{root}[{idx}]",
				paths=paths,
				limit=limit,
			)


def _child_path(root: str, key: Any) -> str:
	if isinstance(key, str) and key.isidentifier():
		return f"{root}.{key}"
	return f"{root}[{key!r}]"


def _sanitize_mapping_key(key: Any) -> Any:
	return replace_nul_chars(key) if isinstance(key, str) else key
