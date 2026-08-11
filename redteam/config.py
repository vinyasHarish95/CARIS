"""Configuration for the red-team annotation component."""

from __future__ import annotations

import os
from pathlib import Path

REDTEAM_ROOT = Path(__file__).resolve().parent
DATA_DIR = REDTEAM_ROOT / "data"

# The component owns a dedicated Postgres schema in the product database; all
# table references are schema-qualified so nothing collides with product tables.
SCHEMA = "redteam"

# Mounted onto the product Waitress server at this path prefix.
MOUNT_PREFIX = "/redteam"

# Default-on so no deployment has to edit .env to enable it (mirrors
# CARIS_FAST_TRACK_ENABLED). Set the variable to a false value to disable.
ENABLED_ENV = "CARIS_REDTEAM_ENABLED"
ENABLED_DEFAULT = True
# Which committed study file to load; defaults to the last file in data/ by
# name, so every deployment of one commit loads the same study.
RUN_ID_ENV = "CARIS_REDTEAM_RUN_ID"

# Graders authenticate with a high-entropy access code (no email / PII). The
# code's entropy carries the security, since IP-based throttling is forbidden
# (policies/network_identity.md). Stored only as an Argon2 hash.
ACCESS_CODE_BYTES = 20  # 160 bits, rendered as ~32 base32 chars

# Graders use a distinct session key so they never collide with the product
# session (admins are recognised through the shared product session instead).
GRADER_SESSION_KEY = "redteam_annotator_id"
GRADER_GENERATION_SESSION_KEY = "redteam_annotator_generation"


def read_bool_env(env_var: str, default: bool) -> bool:
	"""Parse a boolean environment variable exactly as the product entrypoint does.

	Deliberately a local copy rather than an import of the private helper in
	``backend.entrypoint``: the component must not pull in the product's server
	module to read a flag. The accepted spellings must stay identical, because
	both apps read the same session-cookie variable and write the same cookie.
	"""
	raw_value = os.environ.get(env_var)
	if raw_value is None or not raw_value.strip():
		return default
	normalized = raw_value.strip().lower()
	if normalized in {"1", "true", "yes", "on"}:
		return True
	if normalized in {"0", "false", "no", "off"}:
		return False
	raise ValueError(f"{env_var} must be true or false")
