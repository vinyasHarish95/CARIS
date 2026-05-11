"""Process-wide OpenAI client singleton.

This is a connection/keep-alive primitive, not a derived data cache; see
`policies/cache.md`. The OpenAI SDK `Client` is thread-safe and its underlying
`httpx.Client` reuses HTTPS keep-alive sockets to `api.openai.com`. A single
shared instance therefore avoids paying the TLS handshake on every embedding
or chat completion call.
"""

from __future__ import annotations

import threading

from openai import OpenAI


_client: OpenAI | None = None
_lock = threading.Lock()


def get_openai_client() -> OpenAI:
	global _client
	if _client is None:
		with _lock:
			if _client is None:
				import _env  # noqa: F401

				_client = OpenAI()
	return _client
