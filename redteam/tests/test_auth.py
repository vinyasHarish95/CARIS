"""Pure tests for grader access-code generation, hashing, and lookup."""

from __future__ import annotations

from redteam.auth import (
	code_lookup,
	generate_access_code,
	hash_access_code,
	verify_access_code,
)


def test_access_codes_are_unique_and_high_entropy() -> None:
	codes = {generate_access_code() for _ in range(50)}
	assert len(codes) == 50
	assert all(len(code) >= 24 for code in codes)


def test_hash_and_verify_roundtrip() -> None:
	code = generate_access_code()
	hashed = hash_access_code(code)
	assert hashed.startswith("$argon2")
	assert verify_access_code(hashed, code)
	assert not verify_access_code(hashed, generate_access_code())
	assert not verify_access_code("not-a-hash", code)


def test_code_lookup_is_deterministic_and_normalized() -> None:
	code = generate_access_code()
	assert len(code_lookup(code)) == 64
	# Forgiving of spacing, case, and dashes a grader might paste.
	assert code_lookup(code) == code_lookup(f"  {code.upper()} ")
	assert code_lookup("abc-def") == code_lookup("ABCDEF")
	assert hash_access_code("abc-def") != hash_access_code("abcdeg")
