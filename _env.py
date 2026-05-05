from dotenv import load_dotenv

from threading import Lock

_env_lock = Lock()

_env_loaded = False

with _env_lock:
	if not _env_loaded:
		assert load_dotenv(".env")
		_env_loaded = True
