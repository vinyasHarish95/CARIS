"""Authentication for the red-team component.

Two independent principal types:

- **Graders** log in with a high-entropy access code (no email / PII). The code
  is stored as an Argon2 hash (verification) plus a SHA3-256 lookup digest (a
  constant-work index to find the row without an O(n) Argon2 sweep). Graders use
  a distinct session key, so they never collide with the product session.
- **Admins** are existing product ``role='admin'`` accounts. Because the
  component shares the product's ``.secret_key`` and session cookie, the admin is
  recognised through ``backend.auth.current_user()`` with no second login and no
  duplicated auth logic — the one deliberate, contained dependency on the product.
"""

from __future__ import annotations

import base64
import hashlib
import secrets
from typing import Any, Mapping

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from flask import session

from redteam.config import (
	ACCESS_CODE_BYTES,
	GRADER_GENERATION_SESSION_KEY,
	GRADER_SESSION_KEY,
)

_HASHER = PasswordHasher()


def generate_access_code() -> str:
	"""A fresh ~160-bit access code as lowercase base32 (no padding)."""
	return base64.b32encode(secrets.token_bytes(ACCESS_CODE_BYTES)).decode("ascii").rstrip("=").lower()


def code_lookup(code: str) -> str:
	"""Deterministic SHA3-256 lookup digest for a normalized code."""
	return hashlib.sha3_256(_normalize_code(code).encode("utf-8")).hexdigest()


def hash_access_code(code: str) -> str:
	return _HASHER.hash(_normalize_code(code))


def verify_access_code(code_hash: str, code: str) -> bool:
	try:
		_HASHER.verify(code_hash, _normalize_code(code))
		return True
	except (VerifyMismatchError, VerificationError, InvalidHashError):
		return False


def _normalize_code(code: str) -> str:
	# Forgiving of spacing/case/dashes a grader might paste; the stored digest and
	# hash both use this normalized form.
	return "".join(code.split()).replace("-", "").lower()


# --------------------------------------------------------------------------- #
# Grader session                                                               #
# --------------------------------------------------------------------------- #
def login_grader(annotator: Mapping[str, Any]) -> None:
	session[GRADER_SESSION_KEY] = annotator["annotator_id"]
	session[GRADER_GENERATION_SESSION_KEY] = annotator["session_generation"]
	session.permanent = True


def logout_grader() -> None:
	session.pop(GRADER_SESSION_KEY, None)
	session.pop(GRADER_GENERATION_SESSION_KEY, None)


def current_grader() -> dict[str, Any] | None:
	"""The logged-in, active grader whose session generation still matches."""
	from redteam.db import get_annotator

	annotator_id = session.get(GRADER_SESSION_KEY)
	if not annotator_id:
		return None
	annotator = get_annotator(str(annotator_id))
	if (
		annotator is None
		or not annotator["active"]
		or annotator["session_generation"] != session.get(GRADER_GENERATION_SESSION_KEY)
	):
		return None
	return annotator


def current_admin() -> Any | None:
	"""The current product admin, recognised through the shared product session."""
	from backend.auth import load_current_user

	user = load_current_user()
	return user if (user is not None and getattr(user, "role", None) == "admin") else None
