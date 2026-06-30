"""Raw WebSocket media gateway for ACS phone calls."""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
import signal
import sys
from typing import Any

import websockets

if __package__ in {None, ""}:
	sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.entrypoint import SECRET_KEY_FILENAME, load_or_create_secret_key
from backend.observability import write_chat_turn_observation
from backend.phone_calls import PhoneCallService
from backend.rag import (
	DEFAULT_OBSERVABILITY_TABLES,
	DEFAULT_RAG_TABLES,
	ObservabilityTableNames,
	RagTableNames,
	initialize_observability_schema,
)
from backend.simple_chat import (
	PostgresSimpleChatStore,
	SimpleChatService,
	SimpleChatToolDispatcher,
)
from backend.memory import PostgresGlobalMemoryStore, PostgresPersonalMemoryStore
from config import (
	ACS_MEDIA_GATEWAY_HOST_DEFAULT,
	ACS_MEDIA_GATEWAY_HOST_ENV,
	ACS_MEDIA_GATEWAY_PORT_DEFAULT,
	ACS_MEDIA_GATEWAY_PORT_ENV,
	ACS_MEDIA_TOKEN_SECRET_ENV,
)

logger = logging.getLogger(__name__)


def create_phone_call_service(
	*,
	observability_tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
	rag_tables: RagTableNames = DEFAULT_RAG_TABLES,
) -> PhoneCallService:
	service = SimpleChatService(
		store=PostgresSimpleChatStore(tables=observability_tables),
		dispatcher=SimpleChatToolDispatcher(tables=rag_tables),
		observation_writer=lambda observation: write_chat_turn_observation(
			observation,
			tables=observability_tables,
			rag_tables=rag_tables,
		),
		memory_store=PostgresGlobalMemoryStore(tables=observability_tables),
		personal_memory_store=PostgresPersonalMemoryStore(tables=observability_tables),
	)
	repo_root = Path(__file__).resolve().parents[1]
	media_token_secret = os.environ.get(ACS_MEDIA_TOKEN_SECRET_ENV, "").strip()
	if not media_token_secret:
		# The media token is only a short-lived call-binding token. Falling back
		# to the Flask signing key keeps local tunnel development usable while
		# phone-number lookup itself remains independent of deployment secrets.
		media_token_secret = load_or_create_secret_key(repo_root / SECRET_KEY_FILENAME)
	return PhoneCallService(
		tables=observability_tables,
		simple_chat_service=service,
		media_token_secret=media_token_secret,
	)


async def serve_media_gateway(
	service: PhoneCallService,
	*,
	host: str,
	port: int,
) -> None:
	async def handler(websocket: Any) -> None:
		request = getattr(websocket, "request", None)
		path = getattr(request, "path", "") if request is not None else ""
		headers = getattr(request, "headers", {}) if request is not None else {}
		await service.handle_media_websocket(websocket, path=path, headers=headers)

	stop_event = asyncio.Event()
	loop = asyncio.get_running_loop()
	for sig in (signal.SIGINT, signal.SIGTERM):
		try:
			loop.add_signal_handler(sig, stop_event.set)
		except NotImplementedError:
			pass

	# ACS is already the active media peer and may keep a call open through
	# audio frames rather than WebSocket pong replies. The default websockets
	# keepalive can close a valid long-running call while CARIS is thinking.
	async with websockets.serve(handler, host, port, ping_interval=None):
		logger.info("CARIS ACS media gateway listening: host=%s port=%s", host, port)
		await stop_event.wait()


def main() -> int:
	import _env  # noqa: F401

	logging.basicConfig(
		level=os.environ.get("CARIS_LOG_LEVEL", "INFO").upper(),
		format="%(asctime)s %(levelname)s %(name)s %(message)s",
	)
	host = os.environ.get(ACS_MEDIA_GATEWAY_HOST_ENV, ACS_MEDIA_GATEWAY_HOST_DEFAULT)
	port = _read_int_env(ACS_MEDIA_GATEWAY_PORT_ENV, ACS_MEDIA_GATEWAY_PORT_DEFAULT)
	initialize_observability_schema(DEFAULT_OBSERVABILITY_TABLES, DEFAULT_RAG_TABLES)
	service = create_phone_call_service()
	asyncio.run(serve_media_gateway(service, host=host, port=port))
	return 0


def _read_int_env(env_var: str, default: int) -> int:
	raw_value = os.environ.get(env_var)
	if raw_value is None or not raw_value.strip():
		return default
	try:
		value = int(raw_value)
	except ValueError as exc:
		raise ValueError(f"{env_var} must be an integer") from exc
	if value < 1:
		raise ValueError(f"{env_var} must be at least 1")
	return value


if __name__ == "__main__":
	raise SystemExit(main())
