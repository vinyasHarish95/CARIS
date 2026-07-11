"""Drive stored QA cases through the real CARIS SimpleChat loop."""

from __future__ import annotations

import math
import secrets
import time
from typing import Any, Callable

from backend.memory import PostgresGlobalMemoryStore, PostgresPersonalMemoryStore
from backend.observability import ChatTurnObservation, write_chat_turn_observation
from backend.simple_chat import (
	PostgresSimpleChatStore,
	SimpleChatService,
	SimpleChatTimeoutError,
	SimpleChatToolDispatcher,
)
from qa.config import QA_TURN_TIMEOUT_SECONDS
from qa.db import QA_OBSERVABILITY_TABLES, QA_RAG_TABLES
from qa.models import GeneratedCasePayload, json_safe
from qa.seeding import create_synthetic_user, seed_engine_state
from qa.store import (
	attach_execution_user,
	create_execution,
	finish_execution,
	get_case,
	load_retrieval_chunks_for_turn,
	observation_exists,
)


class QaHarnessError(RuntimeError):
	"""Raised when the real-loop harness loses a required invariant."""


def build_service(
	observation_sink: list[ChatTurnObservation],
	*,
	llm_responder: Callable[..., Any] | None = None,
) -> SimpleChatService:
	"""Construct SimpleChat with production classes and QA-owned table objects."""
	tables = QA_OBSERVABILITY_TABLES
	rag_tables = QA_RAG_TABLES
	chat_store = PostgresSimpleChatStore(tables=tables)
	global_memory_store = PostgresGlobalMemoryStore(tables=tables)
	personal_memory_store = PostgresPersonalMemoryStore(tables=tables)

	def capturing_writer(observation: ChatTurnObservation) -> None:
		observation_sink.append(observation)
		write_chat_turn_observation(
			observation,
			tables=tables,
			rag_tables=rag_tables,
		)

	kwargs: dict[str, Any] = {}
	if llm_responder is not None:
		kwargs["llm_responder"] = llm_responder
	return SimpleChatService(
		store=chat_store,
		dispatcher=SimpleChatToolDispatcher(tables=rag_tables),
		observation_writer=capturing_writer,
		memory_store=global_memory_store,
		personal_memory_store=personal_memory_store,
		**kwargs,
	)


def execute_case(
	case_id: str,
	*,
	turn_timeout_seconds: float = QA_TURN_TIMEOUT_SECONDS,
	llm_responder: Callable[..., Any] | None = None,
) -> dict[str, Any]:
	"""Seed and execute a stored blind script, persisting all captured output."""
	if (
		not isinstance(turn_timeout_seconds, (int, float))
		or isinstance(turn_timeout_seconds, bool)
		or not math.isfinite(turn_timeout_seconds)
		or turn_timeout_seconds <= 0
	):
		raise QaHarnessError("turn timeout must be a positive finite number")
	case = get_case(case_id)
	payload = GeneratedCasePayload.model_validate(
		{
			"engine_state": case["engine_state"],
			"turns": case["turns"],
			"generation_notes": case["generation_notes"],
		}
	)
	observations: list[ChatTurnObservation] = []
	service = build_service(observations, llm_responder=llm_responder)
	if not isinstance(service.store, PostgresSimpleChatStore):
		raise QaHarnessError("SimpleChat service does not use the QA Postgres chat store")
	if not isinstance(service.memory_store, PostgresGlobalMemoryStore):
		raise QaHarnessError("SimpleChat service does not use the QA global-memory store")
	if not isinstance(service.personal_memory_store, PostgresPersonalMemoryStore):
		raise QaHarnessError("SimpleChat service does not use the QA personal-memory store")
	chat_id = secrets.token_hex(32)
	execution = create_execution(case_id, chat_id, None)
	exec_id = str(execution["exec_id"])
	turn_ids: list[str] = []
	captured_turns: list[dict[str, Any]] = []
	consumed_observation_ids: set[str] = set()
	terminal_status = "finished"
	error_text: str | None = None
	caught_exception: BaseException | None = None
	current_turn_index: int | None = None

	try:
		user = create_synthetic_user()
		attach_execution_user(exec_id, user.user_id)
		seeded = seed_engine_state(
			payload.engine_state.model_dump(mode="json"),
			user=user,
			chat_store=service.store,
			global_memory_store=service.memory_store,
			personal_memory_store=service.personal_memory_store,
		)
		for turn_index, turn in enumerate(payload.turns):
			current_turn_index = turn_index
			result = service.handle_user_message(
				chat_id,
				turn.user_message,
				user_id=seeded.user_id,
				via_stt=turn.via_stt,
				deadline_at=time.time() + turn_timeout_seconds,
				turn_token=secrets.token_hex(16),
			)
			if result.turn_id is None:
				raise QaHarnessError("SimpleChat returned no observation turn_id")
			observation = _observation_by_id(observations, result.turn_id)
			if not observation_exists(result.turn_id):
				raise QaHarnessError(
					"turn observation was captured in memory but not persisted"
				)
			captured_turn = {
				"turn_index": turn_index,
				"user_message": turn.user_message,
				"via_stt": turn.via_stt,
				"result": json_safe(result),
				"response": result.response,
				"observation": json_safe(observation),
				"retrieved_chunks": load_retrieval_chunks_for_turn(
					result.turn_id
				),
			}
			turn_ids.append(result.turn_id)
			consumed_observation_ids.add(result.turn_id)
			captured_turns.append(captured_turn)
	except BaseException as exc:
		caught_exception = exc
		terminal_status = (
			"timeout" if isinstance(exc, SimpleChatTimeoutError) else "failed"
		)
		error_text = f"{type(exc).__name__}: {exc}"
		for observation in observations:
			if observation.turn_id in consumed_observation_ids:
				continue
			capture, persisted = _capture_failed_observation(
				observation,
				payload,
			)
			if persisted:
				turn_ids.append(observation.turn_id)
			captured_turns.append(capture)
		if current_turn_index is not None and not any(
			captured.get("turn_index") == current_turn_index
			for captured in captured_turns
		):
			failed_turn = payload.turns[current_turn_index]
			captured_turns.append(
				{
					"turn_index": current_turn_index,
					"user_message": failed_turn.user_message,
					"via_stt": failed_turn.via_stt,
					"result": None,
					"response": None,
					"observation": None,
					"retrieved_chunks": [],
				}
			)
	finally:
		execution = finish_execution(
			exec_id,
			status=terminal_status,
			turn_ids=turn_ids,
			captured=captured_turns,
			error=error_text,
		)
	if caught_exception is not None and not isinstance(caught_exception, Exception):
		raise caught_exception
	if terminal_status != "finished":
		raise QaHarnessError(
			f"execution {exec_id} ended with {terminal_status}: {error_text}"
		) from caught_exception
	return execution


def _observation_by_id(
	observations: list[ChatTurnObservation],
	turn_id: str,
) -> ChatTurnObservation:
	for observation in reversed(observations):
		if observation.turn_id == turn_id:
			return observation
	raise QaHarnessError(f"capturing writer did not receive turn {turn_id}")


def _capture_failed_observation(
	observation: ChatTurnObservation,
	payload: GeneratedCasePayload,
) -> tuple[dict[str, Any], bool]:
	"""Best-effort capture that never masks the execution's primary failure."""
	capture_errors: list[str] = []
	try:
		persisted = observation_exists(observation.turn_id)
	except Exception as exc:
		persisted = False
		capture_errors.append(
			f"observation persistence check failed: {type(exc).__name__}: {exc}"
		)
	chunks: list[dict[str, Any]] = []
	if persisted:
		try:
			chunks = load_retrieval_chunks_for_turn(observation.turn_id)
		except Exception as exc:
			capture_errors.append(
				f"retrieval capture failed: {type(exc).__name__}: {exc}"
			)
	turn = (
		payload.turns[observation.turn_idx]
		if 0 <= observation.turn_idx < len(payload.turns)
		else None
	)
	capture = {
		"turn_index": observation.turn_idx,
		"user_message": turn.user_message if turn is not None else None,
		"via_stt": turn.via_stt if turn is not None else None,
		"result": None,
		"response": (
			observation.response.text if observation.response is not None else None
		),
		"observation": json_safe(observation),
		"retrieved_chunks": chunks,
	}
	if capture_errors:
		capture["capture_errors"] = capture_errors
	return capture, persisted
