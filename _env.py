from dotenv import dotenv_values, load_dotenv

import os
from threading import Lock


class EnvConfigError(RuntimeError):
	"""Raised when required runtime environment configuration is missing."""


_env_lock = Lock()

_env_loaded = False

_env_file = ".env"
_env_example_file = ".env.example"


def _required_env_vars() -> tuple[str, ...]:
	required_env_vars = tuple(dotenv_values(_env_example_file).keys())
	if not required_env_vars:
		raise EnvConfigError(f"{_env_example_file} must define environment variables")
	return required_env_vars

with _env_lock:
	if not _env_loaded:
		load_dotenv(_env_file)
		for env_var in _required_env_vars():
			if not os.environ.get(env_var, "").strip():
				raise EnvConfigError(f"{env_var} must be set")
		_env_loaded = True
