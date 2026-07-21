"""Seed generated synthetic account state through CARIS' real store paths."""

from __future__ import annotations

from dataclasses import dataclass
import secrets
import time
from typing import Any, Mapping

from backend.auth import User, create_user
from backend.memory import (
	GlobalMemoryUpdate,
	PostgresGlobalMemoryStore,
	PostgresPersonalMemoryStore,
)
from backend.onboarding import parse_onboarding_answers, save_onboarding_answers
from backend.simple_chat import PostgresSimpleChatStore
from qa.db import QA_OBSERVABILITY_TABLES
from qa.models import GeneratedEngineState


class QaSeedingError(RuntimeError):
	"""Raised when generated engine state cannot be seeded faithfully."""


@dataclass(frozen=True)
class SeededState:
	user_id: str
	username: str
	past_chat_ids: tuple[str, ...]


def seed_engine_state(
	engine_state: Mapping[str, Any],
	*,
	user: User | None = None,
	chat_store: PostgresSimpleChatStore | None = None,
	global_memory_store: PostgresGlobalMemoryStore | None = None,
	personal_memory_store: PostgresPersonalMemoryStore | None = None,
) -> SeededState:
	"""Apply generated state to a supplied or newly created synthetic user."""
	state = GeneratedEngineState.model_validate(engine_state)
	tables = QA_OBSERVABILITY_TABLES
	chat_store = chat_store or PostgresSimpleChatStore(tables=tables)
	global_memory_store = global_memory_store or PostgresGlobalMemoryStore(
		tables=tables
	)
	personal_memory_store = personal_memory_store or PostgresPersonalMemoryStore(
		tables=tables
	)
	user = user or create_synthetic_user()

	onboarding = state.onboarding
	answers = parse_onboarding_answers(
		{
			"role": onboarding.role,
			"patient_name": onboarding.patient_name,
			"caregiver_name": onboarding.caregiver_name,
			"surgery_joint": onboarding.surgery.joint,
			"surgery_side": onboarding.surgery.side,
			"surgery_date": onboarding.surgery_date,
			"languages": onboarding.languages,
			"other_language": onboarding.other_language,
			"education_level": onboarding.education_level,
			"housing_situation": onboarding.housing_situation,
			"other_housing": onboarding.other_housing,
			"living_with": onboarding.living_with,
			"other_living_with": onboarding.other_living_with,
			"confide_support": onboarding.confide_support,
			"help_support": onboarding.help_support,
		}
	)
	save_onboarding_answers(
		user.user_id,
		answers,
		tables=tables,
		memory_store=global_memory_store,
	)
	_seed_memory_items(
		user.user_id,
		[item.content for item in state.global_memory],
		global_memory_store,
	)
	_seed_memory_items(
		user.user_id,
		[item.content for item in state.personal_memory],
		personal_memory_store,
	)
	past_chat_ids = _seed_past_chats(
		user.user_id,
		state,
		chat_store,
	)
	return SeededState(
		user_id=user.user_id,
		username=user.username,
		past_chat_ids=tuple(past_chat_ids),
	)


def create_synthetic_user() -> User:
	"""Create one isolated fictional account through the product auth path."""
	username = f"qa_{secrets.token_hex(10)}"
	password = f"{secrets.token_urlsafe(32)}!Aa1"
	return create_user(
		username,
		password,
		role="user",
		tables=QA_OBSERVABILITY_TABLES,
	)


def _seed_memory_items(
	user_id: str,
	contents: list[str],
	store: PostgresGlobalMemoryStore,
) -> None:
	existing = {" ".join(item.content.split()) for item in store.load(user_id)}
	updates: list[GlobalMemoryUpdate] = []
	for content in contents:
		clean = " ".join(content.split())
		if not clean or clean in existing:
			continue
		existing.add(clean)
		updates.append(
			GlobalMemoryUpdate(
				memory_id=secrets.token_hex(4),
				operation="new",
				content=clean,
			)
		)
	if updates:
		store.apply_updates(user_id, updates)


def _seed_past_chats(
	user_id: str,
	state: GeneratedEngineState,
	store: PostgresSimpleChatStore,
) -> list[str]:
	chat_ids: list[str] = []
	for generated_chat in state.past_chats:
		chat_id = secrets.token_hex(32)
		chat = store.get_or_create(chat_id, user_id=user_id)
		with chat.lock:
			chat.visible_messages = [
				{
					"role": message.role,
					"content": message.content,
				}
				for message in generated_chat.messages
			]
			chat.updated_at = time.time()
		store.save(chat)
		if store.update_auto_title(
			chat_id,
			generated_chat.title,
			user_id=user_id,
		) is None:
			raise QaSeedingError("failed to persist generated past-chat title")
		if store.update_summary(
			chat_id,
			generated_chat.summary,
			user_id=user_id,
		) is None:
			raise QaSeedingError("failed to persist generated past-chat summary")
		chat_ids.append(chat_id)
	return chat_ids
