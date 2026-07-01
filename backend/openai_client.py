"""Process-wide OpenAI client singleton with explicit network bounds."""

from __future__ import annotations

import math
import os
import threading

from openai import AsyncOpenAI, OpenAI

from config import (
	OPENAI_MAX_RETRIES_DEFAULT,
	OPENAI_MAX_RETRIES_ENV,
	OPENAI_TIMEOUT_SECONDS_DEFAULT,
	OPENAI_TIMEOUT_SECONDS_ENV,
)


_client: OpenAI | None = None
_async_client: AsyncOpenAI | None = None
_lock = threading.Lock()


def get_openai_client() -> OpenAI:
	global _client
	if _client is None:
		with _lock:
			if _client is None:
				import _env  # noqa: F401

				_client = OpenAI(
					timeout=_read_positive_float_env(
						OPENAI_TIMEOUT_SECONDS_ENV,
						OPENAI_TIMEOUT_SECONDS_DEFAULT,
					),
					max_retries=_read_nonnegative_int_env(
						OPENAI_MAX_RETRIES_ENV,
						OPENAI_MAX_RETRIES_DEFAULT,
					),
				)
	return _client


def get_async_openai_client() -> AsyncOpenAI:
	"""Async twin of ``get_openai_client`` for asyncio consumers.

	The realtime WebSocket surface is only usable as an async context manager on
	``AsyncOpenAI``; the sync client's realtime connection manager cannot be
	entered from async code. Keep both singletons configured with the same
	explicit network bounds.
	"""
	global _async_client
	if _async_client is None:
		with _lock:
			if _async_client is None:
				import _env  # noqa: F401

				_async_client = AsyncOpenAI(
					timeout=_read_positive_float_env(
						OPENAI_TIMEOUT_SECONDS_ENV,
						OPENAI_TIMEOUT_SECONDS_DEFAULT,
					),
					max_retries=_read_nonnegative_int_env(
						OPENAI_MAX_RETRIES_ENV,
						OPENAI_MAX_RETRIES_DEFAULT,
					),
				)
	return _async_client


def _read_positive_float_env(env_var: str, default: float) -> float:
	raw_value = os.environ.get(env_var)
	if raw_value is None or not raw_value.strip():
		return default
	try:
		value = float(raw_value)
	except ValueError as exc:
		raise ValueError(f"{env_var} must be a number") from exc
	if not math.isfinite(value) or value <= 0:
		raise ValueError(f"{env_var} must be a finite number greater than 0")
	return value


def _read_nonnegative_int_env(env_var: str, default: int) -> int:
	raw_value = os.environ.get(env_var)
	if raw_value is None or not raw_value.strip():
		return default
	try:
		value = int(raw_value)
	except ValueError as exc:
		raise ValueError(f"{env_var} must be an integer") from exc
	if value < 0:
		raise ValueError(f"{env_var} must be at least 0")
	return value
