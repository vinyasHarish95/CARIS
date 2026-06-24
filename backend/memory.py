"""Per-user global memory storage and update validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
import json
import re
import secrets
import threading
from typing import Any, Literal, cast
from zoneinfo import ZoneInfo

from psycopg import sql

from backend.rag import (
	DEFAULT_OBSERVABILITY_TABLES,
	ObservabilityTableNames,
	run_rag_transaction,
)
from backend.text_safety import replace_nul_chars, sanitize_nul_chars
from version import CARIS_VERSION


GLOBAL_MEMORY_UPDATE_KEY_RE = re.compile(r"^([0-9a-f]{8})__(new|upd|del)$")
GLOBAL_MEMORY_TIME_ZONE = ZoneInfo("America/Toronto")
GlobalMemoryOperation = Literal["new", "upd", "del"]


class GlobalMemoryError(Exception):
	"""Raised when global memory cannot be loaded or updated."""


@dataclass(frozen=True)
class GlobalMemoryItem:
	memory_id: str
	content: str
	updated_at: datetime
	# Anchored items (deletable=False) are redacted in place rather than removed on a
	# delete, so their memory_id stays a durable handle (see ANCHORED_MEMORY_TOMBSTONE
	# and backend/onboarding.py). Default True preserves ordinary CARIS memory behavior.
	deletable: bool = True

	def as_prompt_item(self) -> dict[str, str]:
		return {
			"id": self.memory_id,
			"content": self.content,
			"timestamp": self.updated_at.astimezone(
				GLOBAL_MEMORY_TIME_ZONE
			).isoformat(timespec="seconds"),
		}


# Content an anchored (deletable=False) memory row is set to when a delete is
# requested, instead of removing the row, so its memory_id remains a durable handle.
# Non-empty (the DB CHECK requires it) and reads as inert to CARIS.
ANCHORED_MEMORY_TOMBSTONE = "(This detail was removed at the user's request.)"


@dataclass(frozen=True)
class GlobalMemoryUpdate:
	memory_id: str
	operation: GlobalMemoryOperation
	content: str
	# Meaningful for "new" and "upd": when False the row becomes anchored
	# (redacted, never hard-deleted by CARIS). Default True preserves ordinary
	# CARIS memory behavior and does not make an existing anchored row deletable.
	deletable: bool = True


class GlobalMemoryStore:
	"""Thread-safe in-memory global memory store for tests and narrow injection."""

	def __init__(self) -> None:
		self._lock = threading.Lock()
		self._items_by_user: dict[str, dict[str, GlobalMemoryItem]] = {}

	def load(self, user_id: str | None) -> list[GlobalMemoryItem]:
		clean_user_id = _clean_user_id(user_id)
		if clean_user_id is None:
			return []
		with self._lock:
			items = list(self._items_by_user.get(clean_user_id, {}).values())
		return sorted(items, key=lambda item: (item.updated_at, item.memory_id))

	def apply_updates(
		self,
		user_id: str | None,
		updates: Sequence[GlobalMemoryUpdate],
	) -> list[GlobalMemoryItem]:
		clean_user_id = _clean_user_id(user_id)
		if clean_user_id is None or not updates:
			return self.load(clean_user_id)
		now = datetime.now(tz=GLOBAL_MEMORY_TIME_ZONE)
		with self._lock:
			user_items = self._items_by_user.setdefault(clean_user_id, {})
			for update in updates:
				if update.operation == "new":
					memory_id = update.memory_id
					while memory_id in user_items:
						memory_id = _new_global_memory_id()
					user_items[memory_id] = GlobalMemoryItem(
						memory_id=memory_id,
						content=replace_nul_chars(update.content),
						updated_at=now,
						deletable=update.deletable,
					)
				elif update.operation == "upd":
					existing = user_items.get(update.memory_id)
					if existing is None:
						raise GlobalMemoryError(
							f"global memory update references missing ID: {update.memory_id}"
						)
					user_items[update.memory_id] = GlobalMemoryItem(
						memory_id=update.memory_id,
						content=replace_nul_chars(update.content),
						updated_at=now,
						deletable=existing.deletable and update.deletable,
					)
				elif update.operation == "del":
					existing = user_items.get(update.memory_id)
					if existing is None:
						raise GlobalMemoryError(
							f"global memory delete references missing ID: {update.memory_id}"
						)
					if existing.deletable:
						del user_items[update.memory_id]
					else:
						user_items[update.memory_id] = GlobalMemoryItem(
							memory_id=update.memory_id,
							content=ANCHORED_MEMORY_TOMBSTONE,
							updated_at=now,
							deletable=False,
						)
				else:
					raise GlobalMemoryError(
						f"unknown global memory operation: {update.operation}"
					)
			items = list(user_items.values())
		return sorted(items, key=lambda item: (item.updated_at, item.memory_id))


class PostgresGlobalMemoryStore(GlobalMemoryStore):
	"""Postgres-backed global memory store used by production SimpleChat."""

	def __init__(
		self,
		tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
		memory_table: str | None = None,
	) -> None:
		self.tables = tables
		self.tables.validate()
		self.memory_table = memory_table or self.tables.user_global_memories
		if not isinstance(self.memory_table, str) or not re.fullmatch(
			r"[a-z_][a-z0-9_]*",
			self.memory_table,
		):
			raise GlobalMemoryError(f"invalid memory table name: {self.memory_table!r}")

	def load(self, user_id: str | None) -> list[GlobalMemoryItem]:
		clean_user_id = _clean_user_id(user_id)
		if clean_user_id is None:
			return []

		def _load(conn):
			return self.load_in_transaction(conn, clean_user_id)

		rows = run_rag_transaction(_load)
		return [
			GlobalMemoryItem(
				memory_id=row[0],
				content=row[1],
				updated_at=row[2],
				deletable=row[3],
			)
			for row in rows
		]

	def apply_updates(
		self,
		user_id: str | None,
		updates: Sequence[GlobalMemoryUpdate],
	) -> list[GlobalMemoryItem]:
		clean_user_id = _clean_user_id(user_id)
		if clean_user_id is None or not updates:
			return self.load(clean_user_id)

		def _apply(conn):
			return self.apply_updates_in_transaction(conn, clean_user_id, updates)

		rows = run_rag_transaction(_apply)
		return [
			GlobalMemoryItem(
				memory_id=row[0],
				content=row[1],
				updated_at=row[2],
				deletable=row[3],
			)
			for row in rows
		]

	def load_in_transaction(self, conn, user_id: str) -> list[Any]:
		return conn.execute(
			sql.SQL(
				"""
				SELECT memory_id, content, updated_at, deletable
				FROM {}
				WHERE user_id = %s
				ORDER BY updated_at, memory_id
				"""
			).format(sql.Identifier(self.memory_table)),
			(user_id,),
		).fetchall()

	def apply_updates_in_transaction(
		self,
		conn,
		user_id: str,
		updates: Sequence[GlobalMemoryUpdate],
	) -> list[Any]:
		for update in updates:
			if update.operation == "new":
				self._insert_new_memory_in_transaction(conn, user_id, update)
				continue
			if update.operation == "upd":
				row = conn.execute(
					sql.SQL(
						"""
						UPDATE {}
						SET content = %s,
							updated_at = now(),
							caris_version = %s,
							deletable = deletable AND %s
						WHERE user_id = %s
						AND memory_id = %s
						RETURNING memory_id
						"""
					).format(sql.Identifier(self.memory_table)),
					(
						replace_nul_chars(update.content),
						CARIS_VERSION,
						update.deletable,
						user_id,
						update.memory_id,
					),
				).fetchone()
				if row is None:
					raise GlobalMemoryError(
						f"global memory update references missing ID: {update.memory_id}"
					)
				continue
			if update.operation == "del":
				existing = conn.execute(
					sql.SQL(
						"SELECT deletable FROM {} WHERE user_id = %s AND memory_id = %s"
					).format(sql.Identifier(self.memory_table)),
					(user_id, update.memory_id),
				).fetchone()
				if existing is None:
					raise GlobalMemoryError(
						f"global memory delete references missing ID: {update.memory_id}"
					)
				if existing[0] is False:
					# Anchored row: redact in place so its memory_id stays a durable
					# handle (e.g. onboarding-seeded facts). See backend/onboarding.py.
					params = (
						ANCHORED_MEMORY_TOMBSTONE,
						CARIS_VERSION,
						user_id,
						update.memory_id,
					)
					conn.execute(
						sql.SQL(
							"""
							UPDATE {}
							SET content = %s,
								updated_at = now(),
								caris_version = %s
							WHERE user_id = %s
							AND memory_id = %s
							"""
						).format(sql.Identifier(self.memory_table)),
						params,
					)
				else:
					conn.execute(
						sql.SQL(
							"DELETE FROM {} WHERE user_id = %s AND memory_id = %s"
						).format(sql.Identifier(self.memory_table)),
						(user_id, update.memory_id),
					)
				continue
			raise GlobalMemoryError(
				f"unknown global memory operation: {update.operation}"
			)
		return self.load_in_transaction(conn, user_id)

	def _insert_new_memory_in_transaction(
		self,
		conn,
		user_id: str,
		update: GlobalMemoryUpdate,
	) -> None:
		memory_id = update.memory_id
		while True:
			row = conn.execute(
				sql.SQL(
					"""
					INSERT INTO {} (
						user_id,
						memory_id,
						content,
						caris_version,
						deletable
					)
					VALUES (%s, %s, %s, %s, %s)
					ON CONFLICT (user_id, memory_id) DO NOTHING
					RETURNING memory_id
					"""
				).format(sql.Identifier(self.memory_table)),
				(
					user_id,
					memory_id,
					replace_nul_chars(update.content),
					CARIS_VERSION,
					update.deletable,
				),
			).fetchone()
			if row is not None:
				return
			memory_id = _new_global_memory_id()


class PersonalMemoryStore(GlobalMemoryStore):
	"""Thread-safe in-memory low-stakes personal-context store."""


class PostgresPersonalMemoryStore(PostgresGlobalMemoryStore):
	"""Postgres-backed low-stakes personal-context memory store."""

	def __init__(
		self,
		tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
	) -> None:
		super().__init__(tables, memory_table=tables.user_personal_memories)


def parse_global_memory_updates(value: Any) -> tuple[GlobalMemoryUpdate, ...]:
	return _parse_memory_updates(
		value,
		field_name="global_memory_updates",
		memory_label="global memory",
	)


def parse_personal_memory_updates(value: Any) -> tuple[GlobalMemoryUpdate, ...]:
	return _parse_memory_updates(
		value,
		field_name="personal_memory_updates",
		memory_label="personal memory",
	)


def _parse_memory_updates(
	value: Any,
	*,
	field_name: str,
	memory_label: str,
) -> tuple[GlobalMemoryUpdate, ...]:
	if value is None:
		raise GlobalMemoryError(f"{field_name} must be an object")
	if not isinstance(value, Mapping):
		raise GlobalMemoryError(f"{field_name} must be an object")
	updates: list[GlobalMemoryUpdate] = []
	seen_ids: set[str] = set()
	for raw_key, raw_content in value.items():
		if not isinstance(raw_key, str):
			raise GlobalMemoryError(f"{field_name} keys must be strings")
		match = GLOBAL_MEMORY_UPDATE_KEY_RE.fullmatch(raw_key)
		if match is None:
			raise GlobalMemoryError(
				f"{field_name} keys must look like 8hex__(new|upd|del)"
			)
		memory_id, operation = match.groups()
		if memory_id in seen_ids:
			raise GlobalMemoryError(
				f"{field_name} contains multiple operations for {memory_id}"
			)
		seen_ids.add(memory_id)
		content = "" if operation == "del" else _clean_memory_content(raw_content)
		if operation != "del" and content is None:
			raise GlobalMemoryError(
				f"{memory_label} {operation} content must be a non-empty string"
			)
		updates.append(
			GlobalMemoryUpdate(
				memory_id=memory_id,
				operation=cast(GlobalMemoryOperation, operation),
				content=content,
			)
		)
	return tuple(updates)


def validate_global_memory_updates_against_items(
	updates: Sequence[GlobalMemoryUpdate],
	items: Sequence[GlobalMemoryItem],
) -> None:
	validate_memory_updates_against_items(
		updates,
		items,
		memory_label="global memory",
	)


def validate_personal_memory_updates_against_items(
	updates: Sequence[GlobalMemoryUpdate],
	items: Sequence[GlobalMemoryItem],
) -> None:
	validate_memory_updates_against_items(
		updates,
		items,
		memory_label="personal memory",
	)


def validate_memory_updates_against_items(
	updates: Sequence[GlobalMemoryUpdate],
	items: Sequence[GlobalMemoryItem],
	*,
	memory_label: str,
) -> None:
	existing_ids = {item.memory_id for item in items}
	for update in updates:
		if update.operation == "new" and update.memory_id in existing_ids:
			raise GlobalMemoryError(
				f"{memory_label} new operation reuses existing ID: {update.memory_id}"
			)
		if update.operation in {"upd", "del"} and update.memory_id not in existing_ids:
			raise GlobalMemoryError(
				f"{memory_label} {update.operation} operation references missing ID: {update.memory_id}"
			)


def format_global_memory_for_prompt(items: Sequence[GlobalMemoryItem]) -> str:
	prompt_items = [item.as_prompt_item() for item in items]
	return _json_text(prompt_items)


def _new_global_memory_id() -> str:
	return secrets.token_hex(4)


def _clean_memory_content(value: Any) -> str | None:
	if not isinstance(value, str):
		return None
	content = " ".join(replace_nul_chars(value).split()).strip()
	return content or None


def _clean_user_id(user_id: str | None) -> str | None:
	if isinstance(user_id, str) and re.fullmatch(r"[0-9a-f]{64}", user_id):
		return user_id
	return None


def _json_text(data: Any) -> str:
	return json.dumps(
		sanitize_nul_chars(data),
		ensure_ascii=True,
		separators=(",", ":"),
	)
