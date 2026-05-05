from dotenv import load_dotenv

import os
from threading import Lock

_env_lock = Lock()

_env_loaded = False

_required_env_vars = ("OPENAI_API_KEY", "POSTGRES_URL")

with _env_lock:
	if not _env_loaded:
		assert load_dotenv(".env")
		for env_var in _required_env_vars:
			assert os.environ.get(env_var, "").strip()
		_env_loaded = True
