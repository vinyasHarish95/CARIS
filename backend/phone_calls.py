"""ACS phone-call integration for CARIS.

This module owns account phone-number linking, ACS call-control webhooks, and
the reusable media-gateway helpers. ACS is transport/control only; OpenAI-backed
CARIS STT, LLM gating/adaptation, SimpleChat, and TTS remain canonical.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Callable, Iterable, Mapping
import contextlib
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
import hashlib
import hmac
import inspect
import io
import json
import logging
import math
import os
from pathlib import Path
import queue
import re
import secrets
import threading
import time
from typing import Any, Literal
from urllib.parse import parse_qs, urlencode, unquote, urlparse, urlunparse
import wave

import jwt
from jwt import PyJWKClient
import numpy as np
import phonenumbers
from phonenumbers import PhoneNumberFormat, NumberParseException
from psycopg import Connection, sql
from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb
from websockets.exceptions import ConnectionClosed

from backend.auth import get_user_profile, has_user_data_consent
from backend.llm import (
	LLMStructuredResponse,
	VOICE_GATE_MAX_OUTPUT_TOKENS,
	VOICE_RESPONSE_MAX_OUTPUT_TOKENS,
	generate_structured_llm_response,
	hashed_safety_identifier,
	parse_strict_json_output,
)
from backend.rag import (
	DEFAULT_OBSERVABILITY_TABLES,
	ObservabilityTableNames,
	new_rag_id,
	run_rag_transaction,
	try_write_rag_log,
	user_input_log_details,
)
from backend.realtime_transcription import (
	OpenAIRealtimeTranscriptionSession,
	RealtimeTranscriptionError,
)
from backend.simple_chat import PostgresSimpleChatStore, SimpleChatService
from backend.transcription import (
	EmptyTranscriptError,
	TranscriptionError,
	transcribe_audio,
)
from backend.tts import stream_speech_pcm_chunks
from config import (
	ACS_CALLBACK_URL_ENV,
	ACS_CONNECTION_TIMEOUT_SECONDS_DEFAULT,
	ACS_CONNECTION_TIMEOUT_SECONDS_ENV,
	ACS_CONNECTION_STRING_ENV,
	ACS_MEDIA_TOKEN_SECRET_ENV,
	ACS_MEDIA_TOKEN_MAX_AGE_SECONDS,
	ACS_MEDIA_WS_URL_ENV,
	ACS_RESOURCE_ID_ENV,
	ACS_READ_TIMEOUT_SECONDS_DEFAULT,
	ACS_READ_TIMEOUT_SECONDS_ENV,
	ACS_RETRY_TOTAL_DEFAULT,
	ACS_RETRY_TOTAL_ENV,
	REALTIME_TRANSCRIPTION_MODEL,
	ACS_WEBHOOK_AUTH_REQUIRED_DEFAULT,
	ACS_WEBHOOK_AUTH_REQUIRED_ENV,
	ACS_WEBSOCKET_AUTH_REQUIRED_DEFAULT,
	ACS_WEBSOCKET_AUTH_REQUIRED_ENV,
	PHONE_LINK_VERIFICATION_MINUTES,
	PUBLIC_BASE_URL_ENV,
	TRANSCRIPTION_MODEL,
	TTS_INSTRUCTIONS,
	TTS_MODEL,
	TTS_SPEED,
	TTS_VOICE,
	VOICE_CALL_TTS_AUDIO_FORMAT,
	VOICE_CALL_TTS_CHANNELS,
	VOICE_CALL_TTS_SAMPLE_RATE_HZ,
	VOICE_CALL_TTS_SAMPLE_WIDTH_BYTES,
	VOICE_CALL_WAITING_SOUND_RELATIVE_PATH,
	VOICE_ENABLED_DEFAULT,
	VOICE_ENABLED_ENV,
	VOICE_SIMPLE_CHAT_TIMEOUT_SECONDS_DEFAULT,
	VOICE_SIMPLE_CHAT_TIMEOUT_SECONDS_ENV,
)
from version import CARIS_VERSION

logger = logging.getLogger(__name__)

# Console logs are operator-facing and may be shipped outside Postgres. Keep
# their ACS summaries useful for live diagnosis without copying caller content,
# phone-number identifiers, provider tokens, or arbitrary nested event details.
_PHONE_CONSOLE_DETAIL_KEYS = frozenset(
	{
		"chat_id",
		"consent_status",
		"decision",
		"direction",
		"error_type",
		"link_status",
		"state",
		"status",
		"timeout_seconds",
		"turn_id",
		"turn_idx",
		"voice_call_id",
	}
)

DEFAULT_PHONE_REGION = "CA"
PHONE_CODE_DIGITS = 6
ACS_OIDC_ISSUER = "https://acscallautomation.communication.azure.com"
ACS_OIDC_JWKS_URL = "https://acscallautomation.communication.azure.com/calling/keys"
# Microsoft documents the Call Automation JWT audience as the ACS resource ID,
# but live callback and WebSocket tokens can use this Call Automation service
# audience instead. Keep accepting the documented resource-specific audiences
# below, and include this fixed audience only with issuer and signature checks.
# Accepted residual risk: a token bearing this fixed audience is not bound to
# CARIS' ACS resource, so a valid token minted for another ACS tenant's
# callbacks would also pass validation here. Exploiting that still requires
# knowing CARIS-side call/session identifiers, and the webhook only updates
# call-status metadata, so the exposure is deliberately accepted.
ACS_CALL_AUTOMATION_SERVICE_AUDIENCE = "fbf2f6a9-1add-4b24-8d84-aff115e05d0d"
ACS_INCOMING_CALL_EVENT_TYPE = "Microsoft.Communication.IncomingCall"
EVENT_GRID_VALIDATION_EVENT_TYPE = "Microsoft.EventGrid.SubscriptionValidationEvent"
CALL_AUDIO_FRAME_DURATION_MS = 20
CALL_AUDIO_FRAME_BYTES = (
	VOICE_CALL_TTS_SAMPLE_RATE_HZ
	* VOICE_CALL_TTS_SAMPLE_WIDTH_BYTES
	* VOICE_CALL_TTS_CHANNELS
	* CALL_AUDIO_FRAME_DURATION_MS
	// 1000
)
# Local energy is only a coarse speech/no-speech hint; semantic completion still
# goes through the LLM gate. RMS values are normalized to full-scale 16-bit PCM.
# A higher speech threshold avoids treating common steady room noise, such as a
# fan, as caller speech. Once an utterance has started, CARIS still buffers all
# frames for final STT, but only start-level energy resets the quiet-timeout
# clock or marks an in-flight LLM/STT decision stale. That favors an occasional
# extra semantic-gate check over a worse failure mode where appliance noise keeps
# the call open indefinitely. Start/barge-in confirmation uses several 20 ms
# frames so isolated clicks and breaths do not trigger the state machine.
CALLER_SPEECH_START_ENERGY_THRESHOLD = 0.028
CALLER_SPEECH_CONTINUE_ENERGY_THRESHOLD = CALLER_SPEECH_START_ENERGY_THRESHOLD
# Speculative work is invalidated more readily than normal turn timing. This
# lower threshold can sacrifice the latency win in noisy audio, but it avoids
# reusing a three-second transcript when quieter possible speech arrived before
# the authoritative boundary. The detector is sustained and edge-triggered:
# telephony line noise may remain above this lower threshold for many frames,
# and counting every one would keep authoritative turn work perpetually stale.
CALLER_SPECULATION_INVALIDATION_ENERGY_THRESHOLD = (
	CALLER_SPEECH_START_ENERGY_THRESHOLD / 2
)
CALLER_BARGE_IN_ENERGY_THRESHOLD = 0.04
CALLER_SPEECH_START_FRAME_COUNT = 6
CALLER_POSSIBLE_SPEECH_FRAME_COUNT = CALLER_SPEECH_START_FRAME_COUNT
CALLER_BARGE_IN_FRAME_COUNT = 4
MIN_UTTERANCE_AUDIO_SECONDS = 0.35
# Three seconds starts discardable gate/final-STT work only. CARIS does not
# clear, persist, or answer the utterance until the existing five-second
# patient-friendly boundary is reached.
SEMANTIC_GATE_SPECULATION_PAUSE_SECONDS = 3.0
SEMANTIC_GATE_PAUSE_SECONDS = 5.0
# Gate checks run on a quiet-timeout loop rather than ACS silence alone. The
# recheck and prompt intervals keep slow callers from being cut off while also
# avoiding repeated spoken prompts during a thoughtful pause.
SEMANTIC_GATE_RECHECK_SECONDS = 5.0
# If the LLM gate still treats a quiet fragment as incomplete after a much
# longer silent pause, CARIS finalizes instead of leaving the caller in dead air.
# Twenty seconds is intentionally far above the normal five-second semantic
# gate pause so slow speakers can think mid-turn, while still giving the system
# a deterministic recovery path.
SEMANTIC_GATE_FORCE_FINALIZE_PAUSE_SECONDS = 20.0
CLARIFYING_PROMPT_MIN_INTERVAL_SECONDS = 12.0
UTTERANCE_MONITOR_INTERVAL_SECONDS = 0.5
MAX_UTTERANCE_SECONDS = 90.0
# ACS streams caller-side audio continuously, silence included, so the absence
# of inbound media frames means the transport is dead, not that the caller is
# quiet. WebSocket keepalive pings are disabled by design (ACS may not answer
# them mid-call), so this timeout is what reclaims sessions whose peer vanished
# without a close frame.
VOICE_CALL_INACTIVITY_TIMEOUT_SECONDS = 60.0
# Spoken responses are synthesized in sentence-aligned groups: one TTS request
# per group keeps delivered-prefix tracking aligned to sentence boundaries while
# avoiding a per-sentence request gap of dead air. ~250 characters is a few
# sentences (~15 seconds of audio), so barge-in offsets stay usefully granular.
SPOKEN_PHRASE_GROUP_MAX_CHARS = 250
_DTMF_DIGITS = set("0123456789*#")
PHONE_USER_MESSAGE_CAVEAT = (
	"[The user is speaking by phone; this text was transcribed from call audio "
	"and may contain transcription errors, pauses, restarts, homophones, or "
	"missing punctuation. If a clinically important detail seems garbled, ask "
	"the user to confirm. This is a voice-only phone conversation: the caller "
	"cannot see images, formatting, or anything on a screen, so do not show or "
	"offer images, diagrams, or rendered pages, and do not refer to on-screen "
	"elements or anything clickable or readable; describe visual content "
	"briefly in words when it matters. You may still inspect rendered pages "
	"and images yourself to verify sources. The response will be heard aloud, "
	"not read: extra brevity helps, and any question must be a single question "
	"at the very end.]"
)
_JWT_CLIENT_LOCK = threading.Lock()
_JWT_CLIENT: PyJWKClient | None = None


class PhoneCallError(Exception):
	"""Base exception for phone-call integration failures."""


class PhoneInputError(PhoneCallError):
	"""Raised when a user-supplied phone input is invalid."""


class PhoneConfigurationError(PhoneCallError):
	"""Raised when phone-call runtime configuration is incomplete."""


class PhoneSecurityError(PhoneCallError):
	"""Raised when an ACS webhook or WebSocket security check fails."""


class PhoneCallDisconnected(PhoneCallError):
	"""Raised when ACS closes the media WebSocket during call handling."""


@dataclass(frozen=True)
class PhoneLinkAttempt:
	attempt_id: str
	phone_number_mask: str
	verification_code: str
	expires_at: datetime


@dataclass(frozen=True)
class LinkedPhoneNumber:
	phone_id: str
	user_id: str
	phone_number_digest: str
	phone_number_mask: str
	verified_at: datetime
	created_at: datetime
	updated_at: datetime


@dataclass(frozen=True)
class _PhoneLinkVerifyOutcome:
	linked: LinkedPhoneNumber | None
	conflict: LinkedPhoneNumber | None = None


@dataclass(frozen=True)
class VoiceCallSession:
	voice_call_id: str
	user_id: str | None
	chat_id: str | None
	phone_id: str | None
	caller_phone_digest: str | None
	caller_phone_mask: str | None
	status: str
	link_status: Literal["linked", "unlinked"]
	consent_status: Literal["account", "spoken", "declined", "pending"]
	details: dict[str, Any]


@dataclass(frozen=True)
class VoiceTurnCompletionDecision:
	state: Literal["complete", "incomplete", "unclear"]
	clarifying_prompt: str
	usage: dict[str, Any] | None = None


@dataclass(frozen=True)
class VoiceTurnSpeculation:
	"""Discardable gate/STT results produced before the five-second boundary."""

	speech_sequence: int
	possible_speech_sequence: int
	audio_byte_count: int
	transcript_for_gate: str
	decision: VoiceTurnCompletionDecision | None
	gate_latency_ms: float | None
	final_transcript: str | None
	final_transcription_ms: float | None
	utterance_generation: int = 0


VoiceConsentDecision = Literal["accept", "decline", "unknown"]


@dataclass(frozen=True)
class SpokenResponseAdaptation:
	spoken_text: str
	preserved_safety_warning: bool
	omitted_details: tuple[str, ...]
	needs_followup_prompt: bool
	usage: dict[str, Any] | None = None


@dataclass(frozen=True)
class AcsMediaMessage:
	kind: str
	audio: bytes = b""
	silent: bool = False
	dtmf_tone: str | None = None
	received_speech_sequence: int | None = None
	received_possible_speech_sequence: int | None = None


@dataclass(frozen=True)
class PlaybackResult:
	delivered_chars: int
	interrupted: bool
	delivered_text: str
	pcm_bytes_sent: int = 0
	audio_seconds_sent: float = 0.0
	first_audio_latency_ms: float | None = None


def normalize_phone_number(raw_phone_number: str, *, region: str = DEFAULT_PHONE_REGION) -> str:
	"""Normalize a Canadian phone number to E.164."""
	if not isinstance(raw_phone_number, str) or not raw_phone_number.strip():
		raise PhoneInputError("Phone number is required.")
	try:
		parsed = phonenumbers.parse(raw_phone_number, region)
	except NumberParseException as exc:
		raise PhoneInputError("Enter a valid Canadian phone number.") from exc
	if not phonenumbers.is_valid_number(parsed):
		raise PhoneInputError("Enter a valid Canadian phone number.")
	if phonenumbers.region_code_for_number(parsed) != DEFAULT_PHONE_REGION:
		raise PhoneInputError("Enter a Canadian phone number.")
	return phonenumbers.format_number(parsed, PhoneNumberFormat.E164)


def phone_number_digest(normalized_e164_phone_number: str) -> str:
	"""Deterministic unkeyed phone lookup digest.

	The digest deliberately does not depend on Flask's secret key, so routine
	session-key rotation cannot break phone-call personalization.
	"""
	if not isinstance(normalized_e164_phone_number, str) or not normalized_e164_phone_number:
		raise PhoneInputError("Phone number is required.")
	return hashlib.sha3_256(normalized_e164_phone_number.encode("utf-8")).hexdigest()


def acs_incoming_call_context_digest(incoming_call_context: str) -> str:
	"""Fixed-width idempotency key for ACS' opaque incoming call context.

	ACS incomingCallContext values can be large enough to exceed PostgreSQL's
	btree index-entry limit. CARIS stores the raw value for diagnostics but uses
	this digest for unique lookup.
	"""
	if not isinstance(incoming_call_context, str) or not incoming_call_context:
		raise PhoneCallError("Incoming call context is required.")
	return hashlib.sha3_256(incoming_call_context.encode("utf-8")).hexdigest()


def mask_phone_number(normalized_e164_phone_number: str) -> str:
	digits = "".join(ch for ch in normalized_e164_phone_number if ch.isdigit())
	if len(digits) >= 4:
		return f"***-***-{digits[-4:]}"
	return "***"


def code_hash(verification_code: str) -> str:
	clean_code = _clean_verification_code(verification_code)
	return hashlib.sha3_256(clean_code.encode("utf-8")).hexdigest()


def start_phone_number_link(
	user_id: str,
	raw_phone_number: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> PhoneLinkAttempt:
	tables.validate()
	normalized = normalize_phone_number(raw_phone_number)
	digest = phone_number_digest(normalized)
	mask = mask_phone_number(normalized)
	code = "".join(secrets.choice("0123456789") for _ in range(PHONE_CODE_DIGITS))
	expires_at = datetime.now(UTC) + timedelta(minutes=PHONE_LINK_VERIFICATION_MINUTES)
	attempt_id = new_rag_id()

	def _insert(conn: Connection) -> None:
		conn.execute(
			sql.SQL(
				"""
				INSERT INTO {} (
					attempt_id,
					user_id,
					phone_number_digest,
					phone_number_mask,
					code_hash,
					expires_at,
					caris_version
				)
				VALUES (%s, %s, %s, %s, %s, %s, %s)
				"""
			).format(sql.Identifier(tables.phone_number_link_attempts)),
			(attempt_id, user_id, digest, mask, code_hash(code), expires_at, CARIS_VERSION),
		)

	run_rag_transaction(_insert)
	_log_phone_event(
		"INFO",
		"phone.link_attempt.started",
		{"user_id": user_id, "phone_number_digest": digest, "phone_number_mask": mask},
	)
	return PhoneLinkAttempt(
		attempt_id=attempt_id,
		phone_number_mask=mask,
		verification_code=code,
		expires_at=expires_at,
	)


def list_user_phone_numbers(
	user_id: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> tuple[LinkedPhoneNumber, ...]:
	tables.validate()

	def _load(conn: Connection) -> tuple[LinkedPhoneNumber, ...]:
		rows = conn.execute(
			sql.SQL(
				"""
				SELECT phone_id, user_id, phone_number_digest, phone_number_mask,
					verified_at, created_at, updated_at
				FROM {}
				WHERE user_id = %s
				ORDER BY verified_at DESC, created_at DESC
				"""
			).format(sql.Identifier(tables.user_phone_numbers)),
			(user_id,),
		).fetchall()
		return tuple(_linked_phone_from_row(row) for row in rows)

	return run_rag_transaction(_load)


def delete_user_phone_number(
	user_id: str,
	phone_id: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> bool:
	tables.validate()
	if not _is_hex_id(phone_id):
		raise PhoneInputError("Invalid phone record.")

	def _delete(conn: Connection) -> bool:
		row = conn.execute(
			sql.SQL(
				"""
				DELETE FROM {}
				WHERE user_id = %s
				AND phone_id = %s
				RETURNING phone_number_digest
				"""
			).format(sql.Identifier(tables.user_phone_numbers)),
			(user_id, phone_id),
		).fetchone()
		return row is not None

	deleted = run_rag_transaction(_delete)
	if deleted:
		_log_phone_event(
			"INFO",
			"phone.number.deleted",
			{"user_id": user_id, "phone_id": phone_id},
		)
	return deleted


def find_linked_phone_number(
	normalized_e164_phone_number: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> LinkedPhoneNumber | None:
	tables.validate()
	digest = phone_number_digest(normalize_phone_number(normalized_e164_phone_number))

	def _load(conn: Connection) -> LinkedPhoneNumber | None:
		row = conn.execute(
			sql.SQL(
				"""
				SELECT phone_id, user_id, phone_number_digest, phone_number_mask,
					verified_at, created_at, updated_at
				FROM {}
				WHERE phone_number_digest = %s
				"""
			).format(sql.Identifier(tables.user_phone_numbers)),
			(digest,),
		).fetchone()
		return _linked_phone_from_row(row) if row is not None else None

	return run_rag_transaction(_load)


def linked_phone_has_current_consent(
	linked: LinkedPhoneNumber,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> bool:
	"""Return whether a linked phone can currently personalize calls."""
	return has_user_data_consent(linked.user_id, tables)


def verify_phone_link_code(
	normalized_e164_phone_number: str,
	verification_code: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> LinkedPhoneNumber | None:
	normalized = normalize_phone_number(normalized_e164_phone_number)
	digest = phone_number_digest(normalized)
	mask = mask_phone_number(normalized)
	return verify_phone_link_code_by_digest(
		digest,
		verification_code,
		phone_number_mask=mask,
		tables=tables,
	)


def verify_phone_link_code_by_digest(
	phone_digest: str,
	verification_code: str,
	*,
	phone_number_mask: str | None = None,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> LinkedPhoneNumber | None:
	tables.validate()
	if not re.fullmatch(r"[0-9a-f]{64}", phone_digest):
		raise PhoneInputError("Invalid phone number digest.")
	mask = phone_number_mask or "***"
	clean_code_hash = code_hash(verification_code)

	def _verify(conn: Connection) -> _PhoneLinkVerifyOutcome:
		attempt = conn.execute(
			sql.SQL(
				"""
				SELECT attempt_id, user_id
				FROM {}
				WHERE phone_number_digest = %s
				AND code_hash = %s
				AND verified_at IS NULL
				AND expires_at > now()
				ORDER BY created_at DESC
				LIMIT 1
				"""
			).format(sql.Identifier(tables.phone_number_link_attempts)),
			(phone_digest, clean_code_hash),
		).fetchone()
		if attempt is None:
			return _PhoneLinkVerifyOutcome(linked=None)
		attempt_id, user_id = attempt
		phone_id = new_rag_id()
		row = conn.execute(
			sql.SQL(
				"""
				INSERT INTO {} (
					phone_id,
					user_id,
					phone_number_digest,
					phone_number_mask,
					verified_at,
					caris_version
				)
				VALUES (%s, %s, %s, %s, now(), %s)
				ON CONFLICT (phone_number_digest)
				DO UPDATE SET
					phone_number_mask = excluded.phone_number_mask,
					verified_at = now(),
					updated_at = now(),
					caris_version = excluded.caris_version
				WHERE {}.user_id = excluded.user_id
				RETURNING phone_id, user_id, phone_number_digest, phone_number_mask,
					verified_at, created_at, updated_at
				"""
			).format(
				sql.Identifier(tables.user_phone_numbers),
				sql.Identifier(tables.user_phone_numbers),
			),
			(phone_id, user_id, phone_digest, mask, CARIS_VERSION),
		).fetchone()
		if row is None:
			conflict = conn.execute(
				sql.SQL(
					"""
					SELECT phone_id, user_id, phone_number_digest, phone_number_mask,
						verified_at, created_at, updated_at
					FROM {}
					WHERE phone_number_digest = %s
					"""
				).format(sql.Identifier(tables.user_phone_numbers)),
				(phone_digest,),
			).fetchone()
			return _PhoneLinkVerifyOutcome(
				linked=None,
				conflict=_linked_phone_from_row(conflict) if conflict is not None else None,
			)
		conn.execute(
			sql.SQL(
				"""
				UPDATE {}
				SET verified_at = now()
				WHERE attempt_id = %s
				"""
			).format(sql.Identifier(tables.phone_number_link_attempts)),
			(attempt_id,),
		)
		return _PhoneLinkVerifyOutcome(linked=_linked_phone_from_row(row))

	outcome = run_rag_transaction(_verify)
	linked = outcome.linked
	if linked is not None:
		_log_phone_event(
			"INFO",
			"phone.link_attempt.verified",
			{
				"user_id": linked.user_id,
				"phone_id": linked.phone_id,
				"phone_number_digest": phone_digest,
				"phone_number_mask": mask,
			},
		)
	elif outcome.conflict is not None:
		_log_phone_event(
			"WARNING",
			"phone.link_attempt.conflict",
			{
				"attempt_phone_number_digest": phone_digest,
				"existing_phone_id": outcome.conflict.phone_id,
				"existing_user_id": outcome.conflict.user_id,
			},
		)
	return linked


def has_pending_link_attempt(
	normalized_e164_phone_number: str,
	tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
) -> bool:
	tables.validate()
	digest = phone_number_digest(normalize_phone_number(normalized_e164_phone_number))

	def _exists(conn: Connection) -> bool:
		row = conn.execute(
			sql.SQL(
				"""
				SELECT 1
				FROM {}
				WHERE phone_number_digest = %s
				AND verified_at IS NULL
				AND expires_at > now()
				LIMIT 1
				"""
			).format(sql.Identifier(tables.phone_number_link_attempts)),
			(digest,),
		).fetchone()
		return row is not None

	return run_rag_transaction(_exists)


def judge_voice_turn_completion(
	*,
	partial_transcript: str,
	pause_duration_seconds: float,
	utterance_duration_seconds: float,
	safety_identifier: str | None = None,
) -> VoiceTurnCompletionDecision:
	# A caller pressing `#` forces completion without consulting this gate, so
	# the gate input only ever describes an open-ended pause.
	response = generate_structured_llm_response(
		tier="voice_control",
		instructions=_VOICE_GATE_INSTRUCTIONS,
		input=json.dumps(
			{
				"partial_transcript": partial_transcript,
				"pause_duration_seconds": round(max(0.0, pause_duration_seconds), 2),
				"utterance_duration_seconds": round(
					max(0.0, utterance_duration_seconds),
					2,
				),
			},
			ensure_ascii=False,
		),
		schema=_VOICE_GATE_SCHEMA,
		schema_name="voice_turn_completion_gate",
		max_output_tokens=VOICE_GATE_MAX_OUTPUT_TOKENS,
		safety_identifier=safety_identifier,
	)
	payload = parse_strict_json_output(response.output_text, context="voice gate")
	state = payload.get("state")
	if state not in {"complete", "incomplete", "unclear"}:
		raise PhoneCallError("voice gate returned invalid state")
	return VoiceTurnCompletionDecision(
		state=state,
		clarifying_prompt=str(payload.get("clarifying_prompt") or ""),
		usage=_usage_details(response),
	)


def classify_unlinked_consent(
	transcript: str,
	*,
	safety_identifier: str | None = None,
) -> VoiceConsentDecision:
	if not isinstance(transcript, str) or not transcript.strip():
		return "unknown"
	response = generate_structured_llm_response(
		tier="voice_control",
		instructions=_VOICE_CONSENT_INSTRUCTIONS,
		input=json.dumps(
			{
				"prompt_context": (
					"The caller was told this phone call will not be personalized "
					"and that CARIS will process call audio to transcribe and "
					"answer them and may store the transcript. They were asked "
					"whether they consent to continue a non-personalized phone "
					"call."
				),
				"caller_transcript": transcript,
			},
			ensure_ascii=False,
		),
		schema=_VOICE_CONSENT_SCHEMA,
		schema_name="voice_unlinked_consent_gate",
		max_output_tokens=VOICE_GATE_MAX_OUTPUT_TOKENS,
		safety_identifier=safety_identifier,
	)
	payload = parse_strict_json_output(response.output_text, context="voice consent")
	decision = payload.get("decision")
	if decision not in {"accept", "decline", "unknown"}:
		raise PhoneCallError("voice consent gate returned invalid decision")
	return decision


def adapt_spoken_response(
	*,
	canonical_response: str,
	final_user_transcript: str,
	escalation_count: int = 0,
	citation_count: int = 0,
	safety_identifier: str | None = None,
) -> SpokenResponseAdaptation:
	response = generate_structured_llm_response(
		tier="voice_response",
		instructions=_VOICE_RESPONSE_INSTRUCTIONS,
		input=json.dumps(
			{
				"canonical_response": canonical_response,
				"final_user_transcript": final_user_transcript,
				"escalation_count": escalation_count,
				"citation_count": citation_count,
			},
			ensure_ascii=False,
		),
		schema=_VOICE_RESPONSE_SCHEMA,
		schema_name="voice_spoken_response_adapter",
		max_output_tokens=VOICE_RESPONSE_MAX_OUTPUT_TOKENS,
		safety_identifier=safety_identifier,
	)
	payload = parse_strict_json_output(response.output_text, context="voice response")
	spoken_text = str(payload.get("spoken_text") or "").strip()
	if not spoken_text:
		raise PhoneCallError("spoken response adapter returned empty text")
	omitted = payload.get("omitted_details")
	if not isinstance(omitted, list):
		omitted = []
	return SpokenResponseAdaptation(
		spoken_text=spoken_text,
		preserved_safety_warning=bool(payload.get("preserved_safety_warning")),
		omitted_details=tuple(str(item) for item in omitted if isinstance(item, str)),
		needs_followup_prompt=bool(payload.get("needs_followup_prompt")),
		usage=_usage_details(response),
	)


def _call_with_optional_safety_identifier(
	callback: Callable[..., Any],
	*args: Any,
	safety_identifier: str,
	**kwargs: Any,
) -> Any:
	"""Pass identity to callbacks that accept it, including injected test doubles."""
	try:
		parameters = inspect.signature(callback).parameters
	except (TypeError, ValueError):
		parameters = {}
	if "safety_identifier" in parameters or any(
		parameter.kind == inspect.Parameter.VAR_KEYWORD
		for parameter in parameters.values()
	):
		kwargs["safety_identifier"] = safety_identifier
	return callback(*args, **kwargs)


class PhoneCallService:
	def __init__(
		self,
		*,
		tables: ObservabilityTableNames = DEFAULT_OBSERVABILITY_TABLES,
		simple_chat_service: SimpleChatService | None = None,
		voice_enabled: bool | None = None,
		media_token_secret: str | None = None,
		call_automation_client_factory: Callable[[], Any] | None = None,
	) -> None:
		self.tables = tables
		self.tables.validate()
		self.simple_chat_service = simple_chat_service
		self.voice_enabled = (
			_read_bool_env(VOICE_ENABLED_ENV, VOICE_ENABLED_DEFAULT)
			if voice_enabled is None
			else voice_enabled
		)
		self.media_token_secret = media_token_secret or os.environ.get(
			ACS_MEDIA_TOKEN_SECRET_ENV,
			"",
		)
		self.call_automation_client_factory = (
			call_automation_client_factory or self._default_call_automation_client
		)

	def handle_event_grid_request(self, payload: Any) -> tuple[dict[str, Any], int]:
		events = _coerce_event_list(payload)
		for event in events:
			event_type = _event_type(event)
			if event_type == EVENT_GRID_VALIDATION_EVENT_TYPE:
				code = _event_data(event).get("validationCode")
				return {"validationResponse": code}, 200
		results: list[dict[str, Any]] = []
		for event in events:
			if _event_type(event) != ACS_INCOMING_CALL_EVENT_TYPE:
				results.append({"status": "ignored", "event_type": _event_type(event)})
				continue
			results.append(self.answer_incoming_call(event))
		return {"status": "ok", "events": results}, 200

	def handle_acs_callback_request(
		self,
		payload: Any,
		*,
		headers: Mapping[str, str] | None = None,
	) -> tuple[dict[str, Any], int]:
		if _read_bool_env(
			ACS_WEBHOOK_AUTH_REQUIRED_ENV,
			ACS_WEBHOOK_AUTH_REQUIRED_DEFAULT,
		):
			validate_acs_jwt_headers(headers or {})
		events = _coerce_event_list(payload)
		for event in events:
			self._handle_acs_callback_event(event)
		return {"status": "ok"}, 200

	def answer_incoming_call(self, event: Mapping[str, Any]) -> dict[str, Any]:
		if not self.voice_enabled:
			return {"status": "voice_disabled"}
		data = _event_data(event)
		incoming_call_context = data.get("incomingCallContext")
		if not isinstance(incoming_call_context, str) or not incoming_call_context:
			raise PhoneCallError("IncomingCall event is missing incomingCallContext")
		existing_session = self._load_voice_call_session_by_incoming_event(
			event_id=_event_id(event),
			incoming_call_context=incoming_call_context,
		)
		retry_failed_session = (
			existing_session is not None and existing_session.status == "failed"
		)
		if existing_session is not None and not retry_failed_session:
			_log_phone_event(
				"INFO",
				"voice_call.incoming_duplicate",
				{
					"voice_call_id": existing_session.voice_call_id,
					"chat_id": existing_session.chat_id,
					"event_id": _event_id(event),
				},
			)
			return {
				"status": existing_session.status,
				"voice_call_id": existing_session.voice_call_id,
				"chat_id": existing_session.chat_id,
				"duplicate": True,
			}
		caller_e164 = _extract_phone_number(data.get("from") or data.get("caller"))
		caller_digest = phone_number_digest(caller_e164) if caller_e164 else None
		caller_mask = mask_phone_number(caller_e164) if caller_e164 else None
		if retry_failed_session:
			assert existing_session is not None
			voice_call_id = existing_session.voice_call_id
			chat_id = existing_session.chat_id
			if chat_id is None:
				raise PhoneCallError("Failed voice call session is missing chat_id.")
			session = existing_session
		else:
			linked = find_linked_phone_number(caller_e164, self.tables) if caller_e164 else None
			session_details: dict[str, Any] = {}
			if linked is not None and not linked_phone_has_current_consent(
				linked,
				self.tables,
			):
				session_details["linked_account_requires_current_consent"] = True
				session_details["linked_phone_id_digest"] = hashlib.sha3_256(
					linked.phone_id.encode("utf-8")
				).hexdigest()
				linked = None
			chat_id = new_rag_id()
			voice_call_id = new_rag_id()
			self._ensure_voice_chat(chat_id, user_id=linked.user_id if linked else None)
			try:
				session = self._create_voice_call_session(
					voice_call_id=voice_call_id,
					chat_id=chat_id,
					linked=linked,
					caller_digest=caller_digest,
					caller_mask=caller_mask,
					event=event,
					details=session_details,
				)
			except UniqueViolation:
				existing_after_conflict = self._load_voice_call_session_by_incoming_event(
					event_id=_event_id(event),
					incoming_call_context=incoming_call_context,
				)
				if existing_after_conflict is None:
					raise
				return {
					"status": existing_after_conflict.status,
					"voice_call_id": existing_after_conflict.voice_call_id,
					"chat_id": existing_after_conflict.chat_id,
					"duplicate": True,
				}
		try:
			callback_url = _acs_callback_url()
			media_url = self._media_transport_url(voice_call_id)
			client = self.call_automation_client_factory()
			media_options = _build_media_streaming_options(media_url)
			result = client.answer_call(
				incoming_call_context,
				callback_url,
				operation_context=voice_call_id,
				media_streaming=media_options,
			)
		except Exception as exc:
			is_stale_context = _is_invalid_incoming_call_context_error(exc)
			self.update_voice_call_session(
				voice_call_id,
				status="failed",
				ended=True,
				details={
					"acs_answer_failed": True,
					"acs_answer_error_type": type(exc).__name__,
					"acs_answer_stale_incoming_context": is_stale_context,
				},
			)
			_log_phone_event(
				"WARNING" if is_stale_context else "ERROR",
				(
					"voice_call.answer_stale_incoming_context"
					if is_stale_context
					else "voice_call.answer_failed"
				),
				{
					"voice_call_id": voice_call_id,
					"chat_id": chat_id,
					"error_type": type(exc).__name__,
				},
			)
			if is_stale_context:
				return {
					"status": "stale_incoming_call_context",
					"voice_call_id": voice_call_id,
					"chat_id": chat_id,
					"stale": True,
				}
			raise
		acs_ids = _call_connection_ids(result)
		self.update_voice_call_session(
			voice_call_id,
			status="answered",
			answered=True,
			clear_ended=True,
			acs_server_call_id=acs_ids.get("server_call_id") or data.get("serverCallId"),
			acs_call_connection_id=acs_ids.get("call_connection_id")
			or data.get("callConnectionId"),
			# No Event Grid subject fallback here: the subject embeds raw phone
			# numbers, and it could never match a callback's correlationId anyway.
			acs_correlation_id=data.get("correlationId"),
			details={
				"callback_url": callback_url,
				"media_url_configured": bool(media_url),
				"acs_answer_result": acs_ids,
				"acs_answer_retry": retry_failed_session,
			},
		)
		_log_phone_event(
			"INFO",
			"voice_call.answered",
			{
				"voice_call_id": voice_call_id,
				"chat_id": chat_id,
				"link_status": session.link_status,
				"caller_phone_digest": caller_digest,
				"caller_phone_mask": caller_mask,
			},
		)
		return {"status": "answered", "voice_call_id": voice_call_id, "chat_id": chat_id}

	def _ensure_voice_chat(self, chat_id: str, *, user_id: str | None) -> None:
		if self.simple_chat_service is not None:
			self.simple_chat_service.get_or_create_chat(chat_id, user_id=user_id)
			return
		PostgresSimpleChatStore(self.tables).get_or_create(chat_id, user_id=user_id)

	async def handle_media_websocket(
		self,
		websocket: Any,
		*,
		path: str = "",
		headers: Mapping[str, str] | None = None,
	) -> None:
		if _read_bool_env(
			ACS_WEBSOCKET_AUTH_REQUIRED_ENV,
			ACS_WEBSOCKET_AUTH_REQUIRED_DEFAULT,
		):
			validate_acs_jwt_headers(headers or {})
		voice_call_id = validate_media_token_from_path(
			path,
			secret=self._require_media_token_secret(),
		)
		if self.simple_chat_service is None:
			raise PhoneConfigurationError("Phone media gateway requires SimpleChatService")
		session = self.load_voice_call_session(voice_call_id)
		if session is None:
			raise PhoneCallError("Unknown voice call session.")
		media_session = VoiceMediaSession(self, websocket, session)
		await media_session.run()

	def load_voice_call_session(self, voice_call_id: str) -> VoiceCallSession | None:
		def _load(conn: Connection) -> VoiceCallSession | None:
			row = conn.execute(
				sql.SQL(
					"""
					SELECT voice_call_id, user_id, chat_id, phone_id,
						caller_phone_digest, caller_phone_mask, status, link_status,
						consent_status, details
					FROM {}
					WHERE voice_call_id = %s
					"""
				).format(sql.Identifier(self.tables.voice_call_sessions)),
				(voice_call_id,),
			).fetchone()
			return _voice_session_from_row(row) if row is not None else None

		return run_rag_transaction(_load)

	def _load_voice_call_session_by_incoming_event(
		self,
		*,
		event_id: str | None,
		incoming_call_context: str,
	) -> VoiceCallSession | None:
		if not event_id and not incoming_call_context:
			return None
		incoming_call_context_hash = (
			acs_incoming_call_context_digest(incoming_call_context)
			if incoming_call_context
			else None
		)

		def _load(conn: Connection) -> VoiceCallSession | None:
			row = conn.execute(
				sql.SQL(
					"""
					SELECT voice_call_id, user_id, chat_id, phone_id,
						caller_phone_digest, caller_phone_mask, status, link_status,
						consent_status, details
					FROM {}
					WHERE (%s::text IS NOT NULL AND acs_event_id = %s)
					OR (%s::text IS NOT NULL AND acs_incoming_call_context_hash = %s)
					OR (%s::text IS NOT NULL AND acs_incoming_call_context = %s)
					ORDER BY started_at ASC
					LIMIT 1
					"""
				).format(sql.Identifier(self.tables.voice_call_sessions)),
				(
					event_id,
					event_id,
					incoming_call_context_hash,
					incoming_call_context_hash,
					incoming_call_context,
					incoming_call_context,
				),
			).fetchone()
			return _voice_session_from_row(row) if row is not None else None

		return run_rag_transaction(_load)

	def update_voice_call_session(
		self,
		voice_call_id: str,
		*,
		status: str | None = None,
		user_id: str | None = None,
		phone_id: str | None = None,
		link_status: str | None = None,
		consent_status: str | None = None,
		answered: bool = False,
		ended: bool = False,
		clear_ended: bool = False,
		acs_server_call_id: str | None = None,
		acs_call_connection_id: str | None = None,
		acs_correlation_id: str | None = None,
		details: Mapping[str, Any] | None = None,
	) -> None:
		def _update(conn: Connection) -> None:
			conn.execute(
				sql.SQL(
					"""
					UPDATE {}
					SET status = COALESCE(%s, status),
						user_id = COALESCE(%s, user_id),
						phone_id = COALESCE(%s, phone_id),
						link_status = COALESCE(%s, link_status),
						consent_status = COALESCE(%s, consent_status),
						answered_at = CASE WHEN %s THEN COALESCE(answered_at, now()) ELSE answered_at END,
						ended_at = CASE
							WHEN %s THEN NULL
							WHEN %s THEN COALESCE(ended_at, now())
							ELSE ended_at
						END,
						acs_server_call_id = COALESCE(%s, acs_server_call_id),
						acs_call_connection_id = COALESCE(%s, acs_call_connection_id),
						acs_correlation_id = COALESCE(%s, acs_correlation_id),
						details = details || %s::jsonb,
						caris_version = %s
					WHERE voice_call_id = %s
					"""
				).format(sql.Identifier(self.tables.voice_call_sessions)),
				(
					status,
					user_id,
					phone_id,
					link_status,
					consent_status,
					answered,
					clear_ended,
					ended,
					acs_server_call_id,
					acs_call_connection_id,
					acs_correlation_id,
					Jsonb(dict(details or {})),
					CARIS_VERSION,
					voice_call_id,
				),
			)

		run_rag_transaction(_update)

	def insert_voice_call_turn(
		self,
		*,
		voice_call_id: str,
		turn_id: str | None,
		turn_idx: int,
		transcript: str,
		spoken_response: str | None,
		playback: PlaybackResult | None,
		started_at: datetime | None = None,
		details: Mapping[str, Any] | None = None,
	) -> str:
		voice_turn_id = new_rag_id()
		transcript_details = user_input_log_details(transcript)
		spoken_details = user_input_log_details(spoken_response or "")
		should_store_spoken = spoken_details.get("mode") == "plaintext"
		# The delivered text is a pure prefix of the spoken response, so it uses
		# the same plaintext gate; interruption markers live in the replay
		# context, not in this column.
		delivered_text = (
			playback.delivered_text if playback is not None else None
		) or None
		def _insert(conn: Connection) -> None:
			conn.execute(
				sql.SQL(
					"""
					INSERT INTO {} (
						voice_turn_id,
						voice_call_id,
						turn_id,
						turn_idx,
						transcript_hash,
						transcript_logging_mode,
						transcript_text,
						spoken_response_hash,
						spoken_response_logging_mode,
						spoken_response_text,
						spoken_response_interrupted,
						spoken_response_delivered_chars,
						spoken_response_delivered_text,
						started_at,
						completed_at,
						details,
						caris_version
					)
					VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
						COALESCE(%s, now()), now(), %s, %s)
					"""
				).format(sql.Identifier(self.tables.voice_call_turns)),
				(
					voice_turn_id,
					voice_call_id,
					turn_id,
					turn_idx,
					transcript_details["sha3_256"],
					transcript_details["mode"],
					transcript_details.get("text"),
					spoken_details["sha3_256"] if spoken_response else None,
					spoken_details["mode"] if spoken_response else None,
					spoken_response if should_store_spoken else None,
					bool(playback.interrupted) if playback is not None else False,
					playback.delivered_chars if playback is not None else None,
					delivered_text if should_store_spoken else None,
					started_at,
					Jsonb(dict(details or {})),
					CARIS_VERSION,
				),
			)

		run_rag_transaction(_insert)
		return voice_turn_id

	def next_voice_turn_idx(self, voice_call_id: str) -> int:
		"""Next free turn index for a call.

		ACS may re-establish the media WebSocket for a live call, and each media
		session starts a fresh handler; seeding from the persisted maximum keeps
		reconnects from colliding with UNIQUE (voice_call_id, turn_idx).
		"""

		def _load(conn: Connection) -> int:
			row = conn.execute(
				sql.SQL(
					"SELECT COALESCE(MAX(turn_idx) + 1, 0) FROM {} WHERE voice_call_id = %s"
				).format(sql.Identifier(self.tables.voice_call_turns)),
				(voice_call_id,),
			).fetchone()
			return int(row[0]) if row is not None else 0

		return run_rag_transaction(_load)

	def _create_voice_call_session(
		self,
		*,
		voice_call_id: str,
		chat_id: str,
		linked: LinkedPhoneNumber | None,
		caller_digest: str | None,
		caller_mask: str | None,
		event: Mapping[str, Any],
		details: Mapping[str, Any] | None = None,
	) -> VoiceCallSession:
		user_id = linked.user_id if linked is not None else None
		phone_id = linked.phone_id if linked is not None else None
		link_status = "linked" if linked is not None else "unlinked"
		consent_status = "account" if linked is not None else "pending"
		subject = _event_subject(event)
		details = {
			"event_id": _event_id(event),
			"event_type": _event_type(event),
			# Event Grid IncomingCall subjects embed raw caller/recipient phone
			# numbers ("/caller/4:+1.../recipient/4:+1..."), and phone numbers are
			# never persisted in plaintext, so only a digest is stored. Caller
			# identification already uses caller_phone_digest/caller_phone_mask.
			"subject_sha3_256": (
				hashlib.sha3_256(subject.encode("utf-8")).hexdigest()
				if subject
				else None
			),
			**dict(details or {}),
		}
		data = _event_data(event)
		incoming_call_context = data.get("incomingCallContext")
		incoming_call_context_hash = (
			acs_incoming_call_context_digest(incoming_call_context)
			if isinstance(incoming_call_context, str) and incoming_call_context
			else None
		)

		def _insert(conn: Connection) -> None:
			conn.execute(
				sql.SQL(
					"""
					INSERT INTO {} (
						voice_call_id,
						user_id,
						chat_id,
						phone_id,
						caller_phone_digest,
						caller_phone_mask,
						acs_event_id,
						acs_incoming_call_context,
						acs_incoming_call_context_hash,
						status,
						link_status,
						consent_status,
						details,
						caris_version
					)
					VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'incoming', %s, %s, %s, %s)
					"""
				).format(sql.Identifier(self.tables.voice_call_sessions)),
				(
					voice_call_id,
					user_id,
					chat_id,
					phone_id,
					caller_digest,
					caller_mask,
					_event_id(event),
					incoming_call_context,
					incoming_call_context_hash,
					link_status,
					consent_status,
					Jsonb(details),
					CARIS_VERSION,
				),
			)

		run_rag_transaction(_insert)
		return VoiceCallSession(
			voice_call_id=voice_call_id,
			user_id=user_id,
			chat_id=chat_id,
			phone_id=phone_id,
			caller_phone_digest=caller_digest,
			caller_phone_mask=caller_mask,
			status="incoming",
			link_status=link_status,
			consent_status=consent_status,
			details=details,
		)

	def _handle_acs_callback_event(self, event: Mapping[str, Any]) -> None:
		data = _event_data(event)
		call_connection_id = data.get("callConnectionId")
		server_call_id = data.get("serverCallId")
		correlation_id = data.get("correlationId")
		operation_context = data.get("operationContext") or data.get("operation_context")
		event_type = _event_type(event)
		status = _status_for_acs_callback_event(event_type)
		if status is None:
			return

		def _update(conn: Connection) -> None:
			conn.execute(
				sql.SQL(
					"""
					UPDATE {}
					SET status = %s,
						ended_at = CASE WHEN %s THEN COALESCE(ended_at, now()) ELSE ended_at END,
						details = details || %s::jsonb,
						caris_version = %s
					WHERE (%s::text IS NOT NULL AND acs_call_connection_id = %s)
					OR (%s::text IS NOT NULL AND acs_server_call_id = %s)
					OR (%s::text IS NOT NULL AND acs_correlation_id = %s)
					OR (%s::text IS NOT NULL AND voice_call_id = %s)
					"""
				).format(sql.Identifier(self.tables.voice_call_sessions)),
				(
					status,
					status == "ended",
					Jsonb({"last_callback_event_type": event_type, "last_callback_data": data}),
					CARIS_VERSION,
					call_connection_id,
					call_connection_id,
					server_call_id,
					server_call_id,
					correlation_id,
					correlation_id,
					operation_context if _is_hex_id(str(operation_context or "")) else None,
					operation_context if _is_hex_id(str(operation_context or "")) else None,
				),
			)

		run_rag_transaction(_update)

	def _media_transport_url(self, voice_call_id: str) -> str:
		media_url = os.environ.get(ACS_MEDIA_WS_URL_ENV, "").strip()
		if not media_url:
			raise PhoneConfigurationError(f"{ACS_MEDIA_WS_URL_ENV} is required.")
		token = sign_media_token(
			voice_call_id,
			secret=self._require_media_token_secret(),
		)
		return _url_with_query(media_url, {"voice_call_id": voice_call_id, "token": token})

	def _require_media_token_secret(self) -> str:
		if not self.media_token_secret:
			raise PhoneConfigurationError(f"{ACS_MEDIA_TOKEN_SECRET_ENV} is required.")
		return self.media_token_secret

	def _default_call_automation_client(self) -> Any:
		connection_string = os.environ.get(ACS_CONNECTION_STRING_ENV, "").strip()
		if not connection_string:
			raise PhoneConfigurationError("CARIS_ACS_CONNECTION_STRING is required.")
		from azure.communication.callautomation import CallAutomationClient

		return CallAutomationClient.from_connection_string(
			connection_string,
			connection_timeout=_read_positive_float_env(
				ACS_CONNECTION_TIMEOUT_SECONDS_ENV,
				ACS_CONNECTION_TIMEOUT_SECONDS_DEFAULT,
			),
			read_timeout=_read_positive_float_env(
				ACS_READ_TIMEOUT_SECONDS_ENV,
				ACS_READ_TIMEOUT_SECONDS_DEFAULT,
			),
			retry_total=_read_nonnegative_int_env(
				ACS_RETRY_TOTAL_ENV,
				ACS_RETRY_TOTAL_DEFAULT,
			),
		)


class VoiceMediaSession:
	def __init__(
		self,
		service: PhoneCallService,
		websocket: Any,
		session: VoiceCallSession,
	) -> None:
		self.service = service
		self.websocket = websocket
		self.session = session
		self.utterance_audio = bytearray()
		self.utterance_started_at: float | None = None
		self.last_audio_received_at: float | None = None
		self.next_gate_check_at: float = 0.0
		self.last_clarifying_prompt_at: float = 0.0
		self.latest_transcript = ""
		self.turn_idx = 0
		self.speaking = False
		# Every caller must receive the opening safety/consent disclosure before
		# queued speech is processed. Keep receiving audio during the greeting so
		# early caller speech is not lost, but do not let it stop mandatory playback.
		self.mandatory_prompt_in_progress = False
		self.interrupt_requested = asyncio.Event()
		self.websocket_send_lock = asyncio.Lock()
		self._last_outbound_audio_frame_sent_at: float | None = None
		self.dtmf_digits = ""
		self.last_interruption_context: str | None = None
		# Speech received before an accepted-consent acknowledgement finishes may
		# be the caller repeating consent. The sequence watermark lets the next
		# finalized utterance distinguish that control input from a later question.
		self.consent_repeat_ignore_through_speech_sequence: int | None = None
		self.realtime_transcription: OpenAIRealtimeTranscriptionSession | None = None
		self.realtime_uncommitted_audio_bytes = 0
		self.realtime_next_commit_sequence = 0
		self.realtime_commit_generations: dict[int, int] = {}
		self.realtime_commit_item_ids: dict[int, str] = {}
		self.realtime_item_commit_sequences: dict[str, int] = {}
		self.realtime_item_previous_ids: dict[str, str | None] = {}
		self.realtime_item_transcripts: dict[str, str] = {}
		self.realtime_completed_item_ids: set[str] = set()
		self.realtime_completed_commit_sequences: set[int] = set()
		self.realtime_active_item_ids: set[str] = set()
		self.realtime_stale_item_ids: set[str] = set()
		self.pending_speech_start_audio = bytearray()
		self.speech_start_candidate_frames = 0
		self.barge_in_candidate_frames = 0
		# The receiver task updates this monotonic counter before queuing audio.
		# Long-running STT/LLM decisions snapshot it so stale results cannot
		# finalize or play over speech that arrived while the await was pending.
		# Idle-state updates require sustained speech so one isolated click does
		# not make CARIS skip a completed answer and leave the caller in silence.
		self.received_speech_sequence = 0
		self.received_speech_candidate_frames = 0
		# Sustained lower-energy possible speech invalidates speculative STT. The
		# edge state is receiver-wide rather than utterance-local so a continuous
		# noise burst cannot be re-counted when an utterance is cleared.
		self.received_possible_speech_sequence = 0
		self.possible_speech_candidate_frames = 0
		self.possible_speech_active = False
		# The receiver can run ahead while the main task awaits OpenAI. Per-message
		# sequence snapshots let the main task distinguish speech already folded
		# into ``utterance_audio`` from speech still waiting in its local queue.
		self.processed_speech_sequence = 0
		self.processed_possible_speech_sequence = 0
		# Wall-clock (monotonic) time of the last inbound ACS message of any
		# kind; drives the dead-peer inactivity timeout.
		self.last_media_received_at = time.monotonic()
		# When realtime transcription is unavailable, the semantic gate falls
		# back to transcribing the buffered utterance. This timestamp marks when
		# that fallback last ran so later gate checks refresh it after new speech
		# instead of judging a stale fragment.
		self.fallback_transcript_taken_at = 0.0
		self.gate_check_count = 0
		self.gate_decision_counts: dict[str, int] = {}
		self.final_transcription_ms: float | None = None
		self.pending_turn_metrics: dict[str, Any] | None = None
		self.turn_speculation: VoiceTurnSpeculation | None = None
		self.utterance_generation = 0
		self.turn_speculation_task: asyncio.Task[None] | None = None
		# Keep detached tasks strongly referenced until their provider calls finish.
		# Superseded work must still record any usage already incurred, so cancelling
		# the asyncio wrapper (which cannot stop an active to_thread call) would be
		# both misleading and observability-lossy.
		self.background_turn_speculation_tasks: set[asyncio.Task[None]] = set()

	def _openai_safety_identifier(self) -> str:
		if self.session.user_id is not None:
			return hashed_safety_identifier("user", self.session.user_id)
		return hashed_safety_identifier("voice_call", self.session.voice_call_id)

	async def run(self) -> None:
		await asyncio.to_thread(
			self.service.update_voice_call_session,
			self.session.voice_call_id,
			status="media_connected",
		)
		self.turn_idx = await asyncio.to_thread(
			self.service.next_voice_turn_idx,
			self.session.voice_call_id,
		)
		# The queue is deliberately unbounded: inbound ACS media is ~50 small
		# messages per second and a backlog only accumulates while the main task
		# performs finite STT/LLM/TTS work. A bounded queue would block the receiver
		# task once full, silently disabling barge-in and new-speech detection
		# exactly during long turns. Parsed messages retain decoded PCM only, not
		# the duplicate base64/raw payload.
		message_queue: asyncio.Queue[AcsMediaMessage | None] = asyncio.Queue()
		receiver_task = asyncio.create_task(
			self._receive_media_messages(message_queue)
		)
		final_status = "ended"
		try:
			async with contextlib.AsyncExitStack() as stack:
				# OpenAI connection setup overlaps the greeting, but caller audio
				# remains only in the local ACS queue until the disclosure finishes.
				realtime_open_task = asyncio.create_task(
					self._open_realtime_transcription(stack)
				)
				try:
					greeting_playback = await self._speak_mandatory_prompt(
						await self._initial_greeting()
					)
					if greeting_playback is None:
						return
					self.realtime_transcription = await realtime_open_task
					while True:
						try:
							message = await asyncio.wait_for(
								message_queue.get(),
								timeout=UTTERANCE_MONITOR_INTERVAL_SECONDS,
							)
						except TimeoutError:
							if self._peer_inactive():
								_log_phone_event(
									"WARNING",
									"voice_call.media_inactive_timeout",
									{
										"voice_call_id": self.session.voice_call_id,
										"timeout_seconds": VOICE_CALL_INACTIVITY_TIMEOUT_SECONDS,
									},
								)
								await self._close_websocket()
								break
							await self._maybe_finalize_utterance(pressed_completion_key=False)
							continue
						if message is None:
							break
						await self._handle_media_message(message)
				finally:
					if not realtime_open_task.done():
						realtime_open_task.cancel()
					with contextlib.suppress(asyncio.CancelledError):
						await realtime_open_task
		except PhoneCallDisconnected as exc:
			_log_phone_event(
				"INFO",
				"voice_call.media_disconnected",
				{
					"voice_call_id": self.session.voice_call_id,
					"status": self.session.status,
					"direction": "send",
					"reason": str(exc),
				},
			)
		except PhoneCallError as exc:
			final_status = "failed"
			_log_phone_event(
				"ERROR",
				"voice_call.session_failed",
				{
					"voice_call_id": self.session.voice_call_id,
					"error_type": type(exc).__name__,
				},
			)
			await self._close_websocket()
		except Exception as exc:
			final_status = "failed"
			_log_phone_event(
				"ERROR",
				"voice_call.session_unhandled_error",
				{
					"voice_call_id": self.session.voice_call_id,
					"error_type": type(exc).__name__,
				},
			)
			await self._close_websocket()
		finally:
			self._discard_turn_speculation(stage="session_end")
			receiver_task.cancel()
			try:
				await receiver_task
			except asyncio.CancelledError:
				pass
			except Exception as exc:
				# The receiver must not be able to skip the final session
				# update; its own failure is diagnostic, not fatal here.
				_log_phone_event(
					"WARNING",
					"voice_call.receiver_task_failed",
					{
						"voice_call_id": self.session.voice_call_id,
						"error_type": type(exc).__name__,
					},
				)
			await asyncio.to_thread(
				self.service.update_voice_call_session,
				self.session.voice_call_id,
				status=final_status,
				ended=True,
			)

	async def _open_realtime_transcription(
		self,
		stack: contextlib.AsyncExitStack,
	) -> OpenAIRealtimeTranscriptionSession | None:
		try:
			session = await stack.enter_async_context(
				OpenAIRealtimeTranscriptionSession(
					safety_identifier=self._openai_safety_identifier()
				)
			)
		except RealtimeTranscriptionError as exc:
			_log_phone_event(
				"WARNING",
				"voice_call.realtime_transcription.unavailable",
				{
					"voice_call_id": self.session.voice_call_id,
					"error_type": type(exc).__name__,
				},
			)
			return None
		_log_phone_event(
			"INFO",
			"voice_call.realtime_transcription.opened",
			{
				"voice_call_id": self.session.voice_call_id,
				"model": REALTIME_TRANSCRIPTION_MODEL,
			},
		)
		return session

	def _peer_inactive(self) -> bool:
		return (
			time.monotonic() - self.last_media_received_at
			> VOICE_CALL_INACTIVITY_TIMEOUT_SECONDS
		)

	async def _receive_media_messages(
		self,
		message_queue: asyncio.Queue[AcsMediaMessage | None],
	) -> None:
		try:
			async for raw_message in self.websocket:
				self.last_media_received_at = time.monotonic()
				try:
					message = parse_acs_media_message(raw_message)
				except Exception as exc:
					# One malformed provider frame must not end the call.
					_log_phone_event(
						"WARNING",
						"voice_call.media_message_unparseable",
						{
							"voice_call_id": self.session.voice_call_id,
							"error_type": type(exc).__name__,
						},
					)
					continue
				energy = _pcm_energy(message.audio) if message.audio else None
				self._observe_received_audio_energy(energy)
				self._observe_possible_speculation_speech(message, energy=energy)
				message = replace(
					message,
					received_speech_sequence=self.received_speech_sequence,
					received_possible_speech_sequence=(
						self.received_possible_speech_sequence
					),
				)
				try:
					await self._maybe_interrupt_playback(message, energy=energy)
				except PhoneCallDisconnected as exc:
					_log_phone_event(
						"INFO",
						"voice_call.media_disconnected",
						{
							"voice_call_id": self.session.voice_call_id,
							"status": self.session.status,
							"direction": "send",
							"reason": str(exc),
						},
					)
					break
				await message_queue.put(message)
		except ConnectionClosed as exc:
			_log_phone_event(
				"INFO",
				"voice_call.media_disconnected",
				{
					"voice_call_id": self.session.voice_call_id,
					"status": self.session.status,
					"direction": "receive",
					"reason": str(exc),
				},
			)
		finally:
			message_queue.put_nowait(None)

	async def _handle_media_message(self, message: AcsMediaMessage) -> None:
		if message.received_speech_sequence is not None:
			self.processed_speech_sequence = message.received_speech_sequence
		if message.received_possible_speech_sequence is not None:
			self.processed_possible_speech_sequence = (
				message.received_possible_speech_sequence
			)
		if message.dtmf_tone:
			await self._handle_dtmf(message.dtmf_tone)
			return
		if message.audio:
			audio_for_stt = self._append_audio(
				message.audio,
				energy=_pcm_energy(message.audio),
			)
			if audio_for_stt:
				await self._feed_realtime_transcription(audio_for_stt)
				await self._maybe_finalize_utterance(pressed_completion_key=False)
		if message.silent:
			await self._maybe_finalize_utterance(pressed_completion_key=False)

	async def _maybe_interrupt_playback(
		self,
		message: AcsMediaMessage,
		*,
		energy: float | None = None,
	) -> None:
		if self.mandatory_prompt_in_progress:
			self.barge_in_candidate_frames = 0
			return
		if not message.audio or not self.speaking or self.interrupt_requested.is_set():
			self.barge_in_candidate_frames = 0
			return
		if energy is None:
			energy = _pcm_energy(message.audio)
		if energy > CALLER_BARGE_IN_ENERGY_THRESHOLD:
			self.barge_in_candidate_frames += 1
		else:
			self.barge_in_candidate_frames = 0
		if self.barge_in_candidate_frames >= CALLER_BARGE_IN_FRAME_COUNT:
			self.barge_in_candidate_frames = 0
			self.interrupt_requested.set()
			await self._send_stop_audio()

	async def _handle_dtmf(self, tone: str) -> None:
		if tone not in _DTMF_DIGITS:
			return
		if tone == "#":
			digits = self.dtmf_digits
			self.dtmf_digits = ""
			if (
				digits
				and self.session.link_status == "unlinked"
				and self.session.consent_status == "pending"
			):
				await self._try_verify_pending_link(digits)
				return
			await self._maybe_finalize_utterance(pressed_completion_key=True)
			return
		if (
			self.session.link_status == "unlinked"
			and self.session.consent_status == "pending"
		):
			self.dtmf_digits += tone

	async def _try_verify_pending_link(self, code: str) -> None:
		if not self.session.caller_phone_digest:
			await self._speak_with_tts_retry(
				"I could not read your caller number, so I cannot link this call."
			)
			return
		try:
			linked = await asyncio.to_thread(
				verify_phone_link_code_by_digest,
				self.session.caller_phone_digest,
				code,
				phone_number_mask=self.session.caller_phone_mask,
				tables=self.service.tables,
			)
		except PhoneInputError:
			linked = None
		if linked is None:
			# Deliberately the same message for a wrong/expired code and for a
			# number already linked to a different account: a distinct
			# conflict message would let any caller probe whether a phone
			# number is linked to some CARIS account.
			await self._speak_with_tts_retry(
				"That verification code did not match or has expired."
			)
			return
		if not await asyncio.to_thread(
			linked_phone_has_current_consent,
			linked,
			self.service.tables,
		):
			await asyncio.to_thread(
				self.service.update_voice_call_session,
				self.session.voice_call_id,
				details={
					"phone_link_verified_during_call": True,
					"linked_account_requires_current_consent": True,
					"linked_phone_id_digest": hashlib.sha3_256(
						linked.phone_id.encode("utf-8")
					).hexdigest(),
				},
			)
			await self._speak_with_tts_retry(
				"Your phone number is linked, but you need to accept the updated "
				"agreement on the website before personalized phone calls can "
				"continue. Until then, this call will not be personalized. To "
				"continue, please say yes, I consent."
			)
			return
		self.session = VoiceCallSession(
			voice_call_id=self.session.voice_call_id,
			user_id=linked.user_id,
			chat_id=self.session.chat_id,
			phone_id=linked.phone_id,
			caller_phone_digest=self.session.caller_phone_digest,
			caller_phone_mask=self.session.caller_phone_mask,
			status=self.session.status,
			link_status="linked",
			consent_status="account",
			details=self.session.details,
		)
		await asyncio.to_thread(
			self.service.update_voice_call_session,
			self.session.voice_call_id,
			user_id=linked.user_id,
			phone_id=linked.phone_id,
			link_status="linked",
			consent_status="account",
			details={"phone_link_verified_during_call": True},
		)
		await self._speak_with_tts_retry(
			"Your phone number is now linked. This call can use your CARIS account."
		)

	def _append_audio(self, audio: bytes, *, energy: float) -> bytes | None:
		if not self.utterance_audio:
			if energy <= CALLER_SPEECH_START_ENERGY_THRESHOLD:
				self.pending_speech_start_audio.clear()
				self.speech_start_candidate_frames = 0
				return None
			self.pending_speech_start_audio.extend(audio)
			self.speech_start_candidate_frames += 1
			if self.speech_start_candidate_frames < CALLER_SPEECH_START_FRAME_COUNT:
				return None
			audio_to_append = bytes(self.pending_speech_start_audio)
			self.pending_speech_start_audio.clear()
			self.speech_start_candidate_frames = 0
		else:
			audio_to_append = audio
		now = time.monotonic()
		if not self.utterance_audio:
			self.utterance_started_at = now - _pcm_duration_seconds(audio_to_append)
			self.next_gate_check_at = now + SEMANTIC_GATE_SPECULATION_PAUSE_SECONDS
		self.utterance_audio.extend(audio_to_append)
		if energy > CALLER_SPEECH_CONTINUE_ENERGY_THRESHOLD:
			self.last_audio_received_at = now
			self._discard_turn_speculation(stage="continued_speech")
		return audio_to_append

	def _reset_voice_activity_gate(self) -> None:
		self.pending_speech_start_audio.clear()
		self.speech_start_candidate_frames = 0
		self.barge_in_candidate_frames = 0
		self.received_speech_candidate_frames = 0

	def _observe_received_audio_energy(self, energy: float | None) -> None:
		if energy is None:
			self.received_speech_candidate_frames = 0
			return
		if self.utterance_audio:
			self.received_speech_candidate_frames = 0
			if energy > CALLER_SPEECH_CONTINUE_ENERGY_THRESHOLD:
				self.received_speech_sequence += 1
			return
		if energy <= CALLER_SPEECH_START_ENERGY_THRESHOLD:
			self.received_speech_candidate_frames = 0
			return
		self.received_speech_candidate_frames += 1
		if self.received_speech_candidate_frames >= CALLER_SPEECH_START_FRAME_COUNT:
			self.received_speech_sequence += 1

	def _observe_possible_speculation_speech(
		self,
		message: AcsMediaMessage,
		*,
		energy: float | None,
	) -> None:
		if not message.audio or energy is None:
			return
		# ACS' ``silent`` flag describes provider-side voice activity, not whether
		# the signal is caller speech. On real PSTN calls, steady line/room noise can
		# remain provider-marked non-silent. Local energy plus sustained frames keeps
		# that hint from turning every 20 ms noise frame into a new stale-work event.
		if energy <= CALLER_SPECULATION_INVALIDATION_ENERGY_THRESHOLD:
			self.possible_speech_candidate_frames = 0
			self.possible_speech_active = False
			return
		if self.possible_speech_active:
			return
		self.possible_speech_candidate_frames += 1
		if (
			self.possible_speech_candidate_frames
			< CALLER_POSSIBLE_SPEECH_FRAME_COUNT
		):
			return
		self.possible_speech_candidate_frames = 0
		self.possible_speech_active = True
		self.received_possible_speech_sequence += 1
		self._discard_turn_speculation(stage="possible_speech")

	def _clear_utterance_state(self) -> None:
		self._supersede_pending_turn_speculation(stage="utterance_reset")
		self.turn_speculation = None
		self.utterance_generation += 1
		self.realtime_stale_item_ids.update(self.realtime_active_item_ids)
		for item_id in self.realtime_active_item_ids:
			commit_sequence = self.realtime_item_commit_sequences.get(item_id)
			if commit_sequence is not None:
				self.realtime_completed_commit_sequences.discard(commit_sequence)
			self.realtime_item_transcripts.pop(item_id, None)
		self.realtime_active_item_ids.clear()
		self.realtime_uncommitted_audio_bytes = 0
		self.utterance_audio.clear()
		self.utterance_started_at = None
		self.last_audio_received_at = None
		self.next_gate_check_at = 0.0
		self.last_clarifying_prompt_at = 0.0
		self.latest_transcript = ""
		self.fallback_transcript_taken_at = 0.0
		self.gate_check_count = 0
		self.gate_decision_counts = {}
		self.final_transcription_ms = None
		self._reset_voice_activity_gate()

	async def _reset_utterance_state(self) -> None:
		"""Clear local utterance state and the provider-side realtime buffer.

		Audio appended but never committed (a ``#``-forced finalize skips the
		commit, and failure paths abandon the utterance) would otherwise remain
		in the OpenAI input buffer and be prepended into the next utterance's
		first commit, polluting that turn's partial transcript.
		"""
		self._clear_utterance_state()
		if self.realtime_transcription is None:
			return
		try:
			await self.realtime_transcription.clear_audio()
		except Exception as exc:
			self.realtime_transcription = None
			_log_phone_event(
				"WARNING",
				"voice_call.realtime_transcription.clear_failed",
				{
					"voice_call_id": self.session.voice_call_id,
					"error_type": type(exc).__name__,
				},
			)

	async def _feed_realtime_transcription(self, audio: bytes) -> None:
		if self.realtime_transcription is None:
			return
		try:
			await self.realtime_transcription.send_audio(audio)
			self.realtime_uncommitted_audio_bytes += len(audio)
			await self._drain_realtime_transcription(timeout=0.001)
		except Exception as exc:
			self.realtime_transcription = None
			self.realtime_uncommitted_audio_bytes = 0
			_log_phone_event(
				"WARNING",
				"voice_call.realtime_transcription.failed",
				{
					"voice_call_id": self.session.voice_call_id,
					"error_type": type(exc).__name__,
				},
			)

	async def _commit_realtime_transcription(self) -> None:
		if (
			self.realtime_transcription is None
			or self.realtime_uncommitted_audio_bytes <= 0
		):
			return
		try:
			# A caller may pause several times inside one unfinished utterance.
			# Drain already committed active items before committing the next
			# audio segment so late same-utterance transcript events remain
			# available to the semantic gate. Prior utterance items are fenced by
			# _clear_utterance_state marking their item IDs stale.
			await self._drain_realtime_transcription(timeout=0.001)
			commit_sequence = self.realtime_next_commit_sequence
			self.realtime_next_commit_sequence += 1
			self.realtime_commit_generations[commit_sequence] = (
				self.utterance_generation
			)
			await self.realtime_transcription.commit_audio()
			self.realtime_uncommitted_audio_bytes = 0
			await self._drain_realtime_transcription(
				timeout=0.4,
				until_commit_sequence=commit_sequence,
			)
		except Exception as exc:
			self.realtime_transcription = None
			self.realtime_uncommitted_audio_bytes = 0
			self.realtime_commit_generations.clear()
			self.realtime_commit_item_ids.clear()
			self.realtime_item_commit_sequences.clear()
			self.realtime_item_previous_ids.clear()
			self.realtime_completed_item_ids.clear()
			self.realtime_completed_commit_sequences.clear()
			_log_phone_event(
				"WARNING",
				"voice_call.realtime_transcription.commit_failed",
				{
					"voice_call_id": self.session.voice_call_id,
					"error_type": type(exc).__name__,
				},
			)

	async def _drain_realtime_transcription(
		self,
		*,
		timeout: float,
		until_commit_sequence: int | None = None,
	) -> bool:
		if self.realtime_transcription is None:
			return False
		deadline = time.monotonic() + timeout
		while True:
			if (
				until_commit_sequence is not None
				and self._realtime_commits_complete_through(until_commit_sequence)
			):
				return True
			remaining = deadline - time.monotonic()
			if remaining <= 0:
				break
			try:
				delta = await asyncio.wait_for(
					self.realtime_transcription.receive_delta(),
					timeout=remaining,
				)
			except TimeoutError:
				break
			if delta is None:
				continue
			# OpenAI may deliver events from different committed audio items out of
			# order. Reconstruct provider order from committed item links instead of
			# letting arrival order transpose segments or cross an utterance boundary.
			if delta.committed:
				if delta.item_id is None:
					continue
				self.realtime_item_previous_ids[delta.item_id] = (
					delta.previous_item_id
				)
				self.realtime_item_transcripts.setdefault(delta.item_id, "")
				self._resolve_realtime_item_order()
				continue
			if delta.item_id is not None:
				if delta.item_id in self.realtime_stale_item_ids:
					continue
				if (
					delta.item_id not in self.realtime_active_item_ids
					and delta.item_id not in self.realtime_item_previous_ids
				):
					continue
			elif self.realtime_active_item_ids or self.realtime_stale_item_ids:
				continue
			if delta.item_id is not None:
				if delta.final:
					# The completion payload is the provider's final transcript for
					# this item, not another incremental delta. An empty completion
					# must also clear provisional text produced for silent audio.
					self.realtime_item_transcripts[delta.item_id] = " ".join(
						delta.text.split()
					)
				else:
					self.realtime_item_transcripts[delta.item_id] = (
						_merge_partial_transcript(
							self.realtime_item_transcripts.get(delta.item_id, ""),
							delta.text,
						)
					)
				if delta.item_id in self.realtime_active_item_ids:
					self._refresh_realtime_transcript()
			else:
				self.latest_transcript = _merge_partial_transcript(
					self.latest_transcript,
					delta.text,
				)
			if delta.final and delta.item_id is not None:
				self.realtime_completed_item_ids.add(delta.item_id)
				commit_sequence = self.realtime_item_commit_sequences.get(delta.item_id)
				if (
					commit_sequence is not None
					and self.realtime_commit_generations.get(commit_sequence)
					== self.utterance_generation
				):
					self.realtime_completed_commit_sequences.add(commit_sequence)
		return (
			until_commit_sequence is not None
			and self._realtime_commits_complete_through(until_commit_sequence)
		)

	def _realtime_commits_complete_through(self, commit_sequence: int) -> bool:
		"""Return whether every current-utterance commit through the target is final."""
		current_generation = self.utterance_generation
		if self.realtime_commit_generations.get(commit_sequence) != current_generation:
			return False
		return all(
			candidate_sequence in self.realtime_completed_commit_sequences
			for candidate_sequence, generation in self.realtime_commit_generations.items()
			if generation == current_generation
			and candidate_sequence <= commit_sequence
		)

	def _resolve_realtime_item_order(self) -> None:
		"""Map provider items to local commits using the provider item chain.

		OpenAI does not guarantee cross-item event ordering. Each committed event
		provides ``previous_item_id`` specifically so clients can reconstruct the
		conversation order. Acknowledgements may therefore be received in any order;
		items remain provisional until the chain from its null head is known.
		"""
		children_by_previous_id: dict[str | None, list[str]] = {}
		for item_id, previous_item_id in self.realtime_item_previous_ids.items():
			children_by_previous_id.setdefault(previous_item_id, []).append(item_id)

		ordered_item_ids: list[str] = []
		previous_item_id: str | None = None
		visited: set[str] = set()
		while True:
			children = children_by_previous_id.get(previous_item_id, [])
			if len(children) != 1:
				break
			item_id = children[0]
			if item_id in visited:
				break
			visited.add(item_id)
			ordered_item_ids.append(item_id)
			previous_item_id = item_id

		for commit_sequence, item_id in enumerate(ordered_item_ids):
			if commit_sequence >= self.realtime_next_commit_sequence:
				self.realtime_stale_item_ids.add(item_id)
				continue
			existing_item_id = self.realtime_commit_item_ids.get(commit_sequence)
			if existing_item_id is not None and existing_item_id != item_id:
				continue
			self.realtime_commit_item_ids[commit_sequence] = item_id
			self.realtime_item_commit_sequences[item_id] = commit_sequence
			if (
				self.realtime_commit_generations.get(commit_sequence)
				== self.utterance_generation
			):
				self.realtime_active_item_ids.add(item_id)
				self.realtime_stale_item_ids.discard(item_id)
				if item_id in self.realtime_completed_item_ids:
					self.realtime_completed_commit_sequences.add(commit_sequence)
			else:
				self.realtime_active_item_ids.discard(item_id)
				self.realtime_stale_item_ids.add(item_id)
				self.realtime_completed_commit_sequences.discard(commit_sequence)
				self.realtime_item_transcripts.pop(item_id, None)
		self._refresh_realtime_transcript()

	def _refresh_realtime_transcript(self) -> None:
		"""Assemble committed realtime items in audio-commit order.

		OpenAI explicitly does not guarantee completion-event ordering across
		different committed speech items. Keeping each item's rolling text separate
		prevents a fast later completion from moving later speech ahead of an older
		item whose completion arrives afterward.
		"""
		ordered_item_ids = sorted(
			self.realtime_active_item_ids,
			key=self.realtime_item_commit_sequences.__getitem__,
		)
		self.latest_transcript = " ".join(
			transcript
			for item_id in ordered_item_ids
			if (transcript := self.realtime_item_transcripts.get(item_id, "").strip())
		)

	async def _maybe_finalize_utterance(self, *, pressed_completion_key: bool) -> None:
		if not self.utterance_audio:
			return
		duration = _pcm_byte_count_duration_seconds(len(self.utterance_audio))
		if duration < MIN_UTTERANCE_AUDIO_SECONDS:
			return
		now = time.monotonic()
		# Live audio arrives in real time, so buffered duration tracks wall
		# clock; after a long-turn queue drain, though, minutes of backlog are
		# appended in milliseconds and wall clock alone would let the utterance
		# grow far past the cap. Take the larger of the two so the maximum
		# utterance bound applies to buffered audio as well.
		utterance_elapsed = (
			max(now - self.utterance_started_at, duration)
			if self.utterance_started_at is not None
			else duration
		)
		pause_duration = (
			now - self.last_audio_received_at
			if self.last_audio_received_at is not None
			else utterance_elapsed
		)
		uses_semantic_gate = (
			not pressed_completion_key and utterance_elapsed < MAX_UTTERANCE_SECONDS
		)
		if self._receiver_has_queued_speech():
			# The main task must append receiver-observed speech before finalizing any
			# buffered utterance. This also protects pound-forced and duration-capped
			# turns from treating speech already waiting in the local queue as part of
			# the response-generation baseline and later playing over it.
			return
		if uses_semantic_gate and pause_duration < SEMANTIC_GATE_SPECULATION_PAUSE_SECONDS:
			return
		if uses_semantic_gate and now < self.next_gate_check_at:
			return
		if uses_semantic_gate and pause_duration < SEMANTIC_GATE_PAUSE_SECONDS:
			self._start_turn_speculation(
				pause_duration=pause_duration,
				utterance_elapsed=utterance_elapsed,
			)
			# Three-second analysis is only a background head start. Returning to
			# the media queue immediately is what lets resumed speech invalidate it
			# without waiting for either provider call.
			return
		if uses_semantic_gate:
			self._supersede_pending_turn_speculation(
				stage="authoritative_boundary_pending"
			)
		decision_speech_sequence = self.received_speech_sequence
		decision_possible_speech_sequence = self.received_possible_speech_sequence
		if uses_semantic_gate:
			await self._commit_realtime_transcription()
			if self._defer_turn_decision_if_new_speech(
				decision_speech_sequence,
				stage="realtime_commit",
				transcript_for_gate=self.latest_transcript.strip(),
				pause_duration=pause_duration,
				utterance_elapsed=utterance_elapsed,
			):
				return
			if self._defer_turn_decision_if_possible_speech(
				decision_possible_speech_sequence,
				stage="realtime_commit",
				pause_duration=pause_duration,
			):
				return
		transcript_for_gate = self.latest_transcript.strip()
		speculation = (
			self._current_turn_speculation(transcript_for_gate)
			if uses_semantic_gate
			else None
		)
		if (
			not transcript_for_gate
			and speculation is not None
			and speculation.transcript_for_gate.strip()
		):
			transcript_for_gate = speculation.transcript_for_gate.strip()
			self.latest_transcript = transcript_for_gate
		fallback_final_transcript: str | None = None
		fallback_final_transcript_audio_byte_count: int | None = None
		if uses_semantic_gate and (
			not transcript_for_gate or self._fallback_gate_transcript_stale()
		):
			if speculation is not None and speculation.final_transcript is not None:
				fallback_final_transcript = speculation.final_transcript
				fallback_final_transcript_audio_byte_count = (
					speculation.audio_byte_count
				)
				self.final_transcription_ms = speculation.final_transcription_ms
				transcript_for_gate = fallback_final_transcript
				self.latest_transcript = transcript_for_gate.strip()
			else:
				fallback_speech_sequence = self.received_speech_sequence
				fallback_possible_speech_sequence = (
					self.received_possible_speech_sequence
				)
				fallback_started = time.perf_counter()
				fallback_audio_snapshot = bytes(self.utterance_audio)
				fallback_final_transcript_audio_byte_count = len(
					fallback_audio_snapshot
				)
				try:
					fallback_final_transcript = await asyncio.to_thread(
						_transcribe_phone_pcm,
						fallback_audio_snapshot,
					)
				# Provider/network failures surface as raw SDK errors, not only
				# TranscriptionError; every authoritative transcription failure
				# takes the ask-to-repeat path instead of ending the live call.
				except Exception as exc:
					if self._defer_turn_decision_if_new_speech(
						fallback_speech_sequence,
						stage="fallback_transcription_error",
						transcript_for_gate="",
						pause_duration=pause_duration,
						utterance_elapsed=utterance_elapsed,
					):
						return
					if self._defer_turn_decision_if_possible_speech(
						fallback_possible_speech_sequence,
						stage="fallback_transcription_error",
						pause_duration=pause_duration,
					):
						return
					await self._handle_transcription_failure(
						exc,
						response_generation_speech_sequence=(
							fallback_speech_sequence
						),
					)
					return
				if self._defer_turn_decision_if_new_speech(
					fallback_speech_sequence,
					stage="fallback_transcription",
					transcript_for_gate=fallback_final_transcript,
					pause_duration=pause_duration,
					utterance_elapsed=utterance_elapsed,
				):
					return
				if self._defer_turn_decision_if_possible_speech(
					fallback_possible_speech_sequence,
					stage="fallback_transcription",
					pause_duration=pause_duration,
				):
					return
				self.fallback_transcript_taken_at = time.monotonic()
				self.final_transcription_ms = (
					time.perf_counter() - fallback_started
				) * 1000.0
				transcript_for_gate = fallback_final_transcript
				self.latest_transcript = transcript_for_gate.strip()
		if uses_semantic_gate:
			self.next_gate_check_at = now + SEMANTIC_GATE_RECHECK_SECONDS
			reused_speculative_gate = (
				speculation is not None
				and speculation.decision is not None
				and speculation.decision.state == "complete"
			)
			if reused_speculative_gate:
				assert speculation is not None and speculation.decision is not None
				decision = speculation.decision
				gate_latency_ms = speculation.gate_latency_ms or 0.0
			else:
				gate_speech_sequence = self.received_speech_sequence
				gate_possible_speech_sequence = (
					self.received_possible_speech_sequence
				)
				self.gate_check_count += 1
				gate_started = time.perf_counter()
				try:
					decision = await asyncio.to_thread(
						_call_with_optional_safety_identifier,
						judge_voice_turn_completion,
						partial_transcript=transcript_for_gate,
						pause_duration_seconds=pause_duration,
						utterance_duration_seconds=utterance_elapsed,
						safety_identifier=self._openai_safety_identifier(),
					)
				except Exception as exc:
					if self._defer_turn_decision_if_new_speech(
						gate_speech_sequence,
						stage="semantic_gate_error",
						transcript_for_gate=transcript_for_gate,
						pause_duration=pause_duration,
						utterance_elapsed=utterance_elapsed,
					):
						return
					if self._defer_turn_decision_if_possible_speech(
						gate_possible_speech_sequence,
						stage="semantic_gate_error",
						pause_duration=pause_duration,
					):
						return
					_log_phone_event(
						"WARNING",
						"voice_call.turn_gate_failed",
						{
							"voice_call_id": self.session.voice_call_id,
							"error_type": type(exc).__name__,
							"partial_transcript": user_input_log_details(
								transcript_for_gate
							),
						},
					)
					if (
						now - self.last_clarifying_prompt_at
						>= CLARIFYING_PROMPT_MIN_INTERVAL_SECONDS
					):
						self.last_clarifying_prompt_at = now
						await self._speak_with_tts_retry(
							"I'm sorry, I had trouble telling whether you were finished. "
							"Please keep speaking, or press pound when you are done.",
							response_generation_speech_sequence=gate_speech_sequence,
						)
					return
				gate_latency_ms = (time.perf_counter() - gate_started) * 1000.0
				self.gate_decision_counts[decision.state] = (
					self.gate_decision_counts.get(decision.state, 0) + 1
				)
				if self._defer_turn_decision_if_new_speech(
					gate_speech_sequence,
					stage="semantic_gate",
					transcript_for_gate=transcript_for_gate,
					pause_duration=pause_duration,
					utterance_elapsed=utterance_elapsed,
					decision_state=decision.state,
				):
					return
				if self._defer_turn_decision_if_possible_speech(
					gate_possible_speech_sequence,
					stage="semantic_gate",
					pause_duration=pause_duration,
				):
					return
			self._log_turn_gate_decision(
				decision,
				transcript_for_gate=transcript_for_gate,
				pause_duration=pause_duration,
				utterance_elapsed=utterance_elapsed,
				gate_latency_ms=gate_latency_ms,
				speculative_result_reused=reused_speculative_gate,
			)
			if decision.state == "incomplete":
				if pause_duration < SEMANTIC_GATE_FORCE_FINALIZE_PAUSE_SECONDS:
					return
				_log_phone_event(
					"INFO",
					"voice_call.turn_gate_force_finalized",
					{
						"voice_call_id": self.session.voice_call_id,
						"pause_duration_seconds": round(pause_duration, 2),
						"utterance_duration_seconds": round(utterance_elapsed, 2),
						"partial_transcript": user_input_log_details(transcript_for_gate),
					},
				)
			if decision.state == "unclear":
				if (
					now - self.last_clarifying_prompt_at
					>= CLARIFYING_PROMPT_MIN_INTERVAL_SECONDS
				):
					prompt = decision.clarifying_prompt.strip() or (
						"Take your time. You can keep speaking, or press pound when you are done."
					)
					self.last_clarifying_prompt_at = now
					await self._speak_with_tts_retry(
						prompt,
						response_generation_speech_sequence=decision_speech_sequence,
					)
				return
		self.interrupt_requested.clear()
		waiting_task = asyncio.create_task(self._play_waiting_sound())
		final_speech_sequence = self.received_speech_sequence
		final_possible_speech_sequence = self.received_possible_speech_sequence
		final_started = time.perf_counter()
		authoritative_audio_byte_count = len(self.utterance_audio)
		reusable_final_transcript: str | None = None
		if (
			fallback_final_transcript is not None
			and fallback_final_transcript_audio_byte_count
			== authoritative_audio_byte_count
		):
			reusable_final_transcript = fallback_final_transcript
		elif (
			speculation is not None
			and speculation.final_transcript is not None
			and speculation.audio_byte_count == authoritative_audio_byte_count
		):
			reusable_final_transcript = speculation.final_transcript
		try:
			# Speculative gate decisions remain reusable after silence-only buffer
			# growth, but the canonical transcript may be reused only when it was
			# produced from the exact authoritative audio buffer. This preserves the
			# latency head start without omitting quiet speech received after three
			# seconds.
			transcript = (
				reusable_final_transcript
				if reusable_final_transcript is not None
				else await asyncio.to_thread(
					_transcribe_phone_pcm,
					bytes(self.utterance_audio),
				)
			)
		# Provider/network failures surface as raw SDK errors, not only
		# TranscriptionError; every transcription failure takes the
		# ask-to-repeat path instead of tearing down the live call.
		except Exception as exc:
			if uses_semantic_gate and self._defer_turn_decision_if_new_speech(
				final_speech_sequence,
				stage="final_transcription_error",
				transcript_for_gate="",
				pause_duration=pause_duration,
				utterance_elapsed=utterance_elapsed,
			):
				await self._cancel_waiting_sound(waiting_task)
				return
			if uses_semantic_gate and self._defer_turn_decision_if_possible_speech(
				final_possible_speech_sequence,
				stage="final_transcription_error",
				pause_duration=pause_duration,
			):
				await self._cancel_waiting_sound(waiting_task)
				return
			await self._handle_transcription_failure(
				exc,
				waiting_task=waiting_task,
				response_generation_speech_sequence=final_speech_sequence,
			)
			return
		if reusable_final_transcript is None:
			self.final_transcription_ms = (time.perf_counter() - final_started) * 1000.0
		# Duration-capped and pound-forced turns must finalize the buffered
		# utterance they snapshotted instead of waiting for the caller to stop.
		# With continuous speech every deferral retries a full-buffer STT while
		# the buffer keeps growing, so the cap would otherwise never terminate.
		# New speech received during this decision stays queued for the next
		# utterance, and the existing stale-response suppression still governs
		# whether this turn's answer is spoken over it.
		if uses_semantic_gate and self._defer_turn_decision_if_new_speech(
			final_speech_sequence,
			stage="final_transcription",
			transcript_for_gate=transcript,
			pause_duration=pause_duration,
			utterance_elapsed=utterance_elapsed,
		):
			await self._cancel_waiting_sound(waiting_task)
			return
		if uses_semantic_gate and self._defer_turn_decision_if_possible_speech(
			final_possible_speech_sequence,
			stage="final_transcription",
			pause_duration=pause_duration,
		):
			await self._cancel_waiting_sound(waiting_task)
			return
		self.pending_turn_metrics = {
			"utterance_audio_seconds": round(duration, 2),
			"final_transcription_ms": (
				round(self.final_transcription_ms, 1)
				if self.final_transcription_ms is not None
				else None
			),
			"gate_check_count": self.gate_check_count,
			"gate_decision_counts": dict(self.gate_decision_counts),
			"speculative_turn_analysis_reused": (
				speculation is not None
				and (
					speculation.final_transcript is not None
					or (
						speculation.decision is not None
						and speculation.decision.state == "complete"
					)
				)
			),
		}
		await self._handle_final_transcript(
			transcript,
			waiting_task=waiting_task,
			response_generation_speech_sequence=final_speech_sequence,
		)

	def _start_turn_speculation(
		self,
		*,
		pause_duration: float,
		utterance_elapsed: float,
	) -> None:
		if self._receiver_has_queued_speech():
			self._discard_turn_speculation(stage="queued_speech")
			return
		if self.turn_speculation is not None:
			if (
				self.turn_speculation.utterance_generation
				== self.utterance_generation
				and self.turn_speculation.speech_sequence
				== self.received_speech_sequence
				and self.turn_speculation.possible_speech_sequence
				== self.received_possible_speech_sequence
			):
				return
			self._discard_turn_speculation(stage="preexisting_result")
		if self.turn_speculation_task is not None:
			return
		if self.background_turn_speculation_tasks:
			# A logically superseded to_thread call cannot be forcibly stopped. Do
			# not stack more speculative provider work behind it and risk starving
			# the same event loop's authoritative STT/gate executor work.
			return

		# The realtime WebSocket has a single receive stream. Committing and
		# draining it inside this detached task could race with media ingestion, so
		# speculation snapshots the rolling text already available and uses the
		# independent high-accuracy transcription request when that text is empty.
		speech_sequence = self.received_speech_sequence
		possible_speech_sequence = self.received_possible_speech_sequence
		utterance_generation = self.utterance_generation
		audio_snapshot = bytes(self.utterance_audio)
		transcript_for_gate = self.latest_transcript.strip()
		self.next_gate_check_at = (
			(self.last_audio_received_at or time.monotonic()) + SEMANTIC_GATE_PAUSE_SECONDS
		)
		task = asyncio.create_task(
			self._run_turn_speculation(
				pause_duration=pause_duration,
				utterance_elapsed=utterance_elapsed,
				speech_sequence=speech_sequence,
				possible_speech_sequence=possible_speech_sequence,
				utterance_generation=utterance_generation,
				audio_snapshot=audio_snapshot,
				transcript_for_gate=transcript_for_gate,
			)
		)
		self.turn_speculation_task = task
		self.background_turn_speculation_tasks.add(task)
		task.add_done_callback(self._finish_turn_speculation_task)

	def _finish_turn_speculation_task(self, task: asyncio.Task[None]) -> None:
		self.background_turn_speculation_tasks.discard(task)
		if self.turn_speculation_task is task:
			self.turn_speculation_task = None
		try:
			task.result()
		except asyncio.CancelledError:
			pass
		except Exception as exc:
			_log_phone_event(
				"WARNING",
				"voice_call.turn_analysis_speculation_task_failed",
				{
					"voice_call_id": self.session.voice_call_id,
					"error_type": type(exc).__name__,
				},
			)

	async def _run_turn_speculation(
		self,
		*,
		pause_duration: float,
		utterance_elapsed: float,
		speech_sequence: int,
		possible_speech_sequence: int,
		utterance_generation: int,
		audio_snapshot: bytes,
		transcript_for_gate: str,
	) -> None:
		current_task = asyncio.current_task()
		assert current_task is not None

		def is_current_candidate() -> bool:
			return (
				self.turn_speculation_task is current_task
				and self.utterance_generation == utterance_generation
				and self.received_speech_sequence == speech_sequence
				and self.received_possible_speech_sequence
				== possible_speech_sequence
				and not self._receiver_has_queued_speech()
			)

		async def run_final_stt() -> tuple[str | None, float | None, Exception | None]:
			started = time.perf_counter()
			try:
				transcript = await asyncio.to_thread(_transcribe_phone_pcm, audio_snapshot)
			except Exception as exc:
				return None, (time.perf_counter() - started) * 1000.0, exc
			return transcript, (time.perf_counter() - started) * 1000.0, None

		final_transcript: str | None
		final_transcription_ms: float | None
		final_error: Exception | None
		decision: VoiceTurnCompletionDecision | None = None
		gate_latency_ms: float | None = None
		gate_error: Exception | None = None
		gate_call_attempted = False

		async def run_gate() -> tuple[
			VoiceTurnCompletionDecision | None,
			float | None,
			Exception | None,
		]:
			started = time.perf_counter()
			try:
				gate_decision = await asyncio.to_thread(
					_call_with_optional_safety_identifier,
					judge_voice_turn_completion,
					partial_transcript=transcript_for_gate,
					pause_duration_seconds=pause_duration,
					utterance_duration_seconds=utterance_elapsed,
					safety_identifier=self._openai_safety_identifier(),
				)
			except Exception as exc:
				return None, (time.perf_counter() - started) * 1000.0, exc
			return gate_decision, (time.perf_counter() - started) * 1000.0, None

		if transcript_for_gate:
			gate_call_attempted = True
			self.gate_check_count += 1
			(
				(decision, gate_latency_ms, gate_error),
				(final_transcript, final_transcription_ms, final_error),
			) = await asyncio.gather(run_gate(), run_final_stt())
		else:
			final_transcript, final_transcription_ms, final_error = await run_final_stt()
			if final_transcript is not None and is_current_candidate():
				transcript_for_gate = final_transcript.strip()
				gate_started = time.perf_counter()
				gate_call_attempted = True
				self.gate_check_count += 1
				try:
					decision = await asyncio.to_thread(
						_call_with_optional_safety_identifier,
						judge_voice_turn_completion,
						partial_transcript=transcript_for_gate,
						pause_duration_seconds=pause_duration,
						utterance_duration_seconds=utterance_elapsed,
						safety_identifier=self._openai_safety_identifier(),
					)
				except Exception as exc:
					gate_error = exc
				gate_latency_ms = (time.perf_counter() - gate_started) * 1000.0
		if gate_error is not None:
			_log_phone_event(
				"WARNING",
				"voice_call.turn_gate_speculation_failed",
				{
					"voice_call_id": self.session.voice_call_id,
					"error_type": type(gate_error).__name__,
				},
			)
		if final_error is not None:
			_log_phone_event(
				"WARNING",
				"voice_call.final_transcription_speculation_failed",
				{
					"voice_call_id": self.session.voice_call_id,
					"error_type": type(final_error).__name__,
				},
			)
		if decision is not None and self.utterance_generation == utterance_generation:
			self.gate_decision_counts[decision.state] = (
				self.gate_decision_counts.get(decision.state, 0) + 1
			)
		discarded = not is_current_candidate()
		discarded_stage: str | None = None
		if discarded:
			if self.utterance_generation != utterance_generation:
				discarded_stage = "utterance_reset"
			elif self.turn_speculation_task is not current_task:
				discarded_stage = "superseded"
			else:
				discarded_stage = "analysis"
		self._log_turn_speculation_result(
			decision=decision,
			gate_call_attempted=gate_call_attempted,
			gate_latency_ms=gate_latency_ms,
			final_transcription_ms=final_transcription_ms,
			audio_byte_count=len(audio_snapshot),
			disposition="discarded" if discarded else "candidate",
			discarded_stage=discarded_stage,
		)
		if discarded:
			if self.turn_speculation_task is current_task:
				self.turn_speculation_task = None
			return
		self.turn_speculation = VoiceTurnSpeculation(
			speech_sequence=speech_sequence,
			possible_speech_sequence=possible_speech_sequence,
			audio_byte_count=len(audio_snapshot),
			transcript_for_gate=transcript_for_gate,
			decision=decision,
			gate_latency_ms=gate_latency_ms,
			final_transcript=final_transcript,
			final_transcription_ms=final_transcription_ms,
			utterance_generation=utterance_generation,
		)
		if self.turn_speculation_task is current_task:
			self.turn_speculation_task = None

	def _log_turn_speculation_result(
		self,
		*,
		decision: VoiceTurnCompletionDecision | None,
		gate_call_attempted: bool,
		gate_latency_ms: float | None,
		final_transcription_ms: float | None,
		audio_byte_count: int,
		disposition: Literal["candidate", "discarded"],
		discarded_stage: str | None,
	) -> None:
		"""Record each speculative analysis attempt, even when speech stales it."""
		_log_phone_event(
			"INFO",
			"voice_call.turn_analysis_speculated",
			{
				"voice_call_id": self.session.voice_call_id,
				"disposition": disposition,
				"discarded_stage": discarded_stage,
				"gate_call_attempted": gate_call_attempted,
				"decision_state": decision.state if decision is not None else None,
				"gate_latency_ms": (
					round(gate_latency_ms, 1) if gate_latency_ms is not None else None
				),
				"final_transcription_ms": (
					round(final_transcription_ms, 1)
					if final_transcription_ms is not None
					else None
				),
				"audio_bytes": audio_byte_count,
				"usage": decision.usage if decision is not None else None,
			},
		)

	def _current_turn_speculation(
		self,
		transcript_for_gate: str,
	) -> VoiceTurnSpeculation | None:
		speculation = self.turn_speculation
		if speculation is None:
			return None
		speculative_transcript = speculation.transcript_for_gate.strip()
		current_transcript = transcript_for_gate.strip()
		if (
			speculation.utterance_generation != self.utterance_generation
			or speculation.speech_sequence != self.received_speech_sequence
			or speculation.possible_speech_sequence
			!= self.received_possible_speech_sequence
			or speculation.audio_byte_count > len(self.utterance_audio)
			or (
				current_transcript
				and speculative_transcript
				and speculative_transcript != current_transcript
			)
		):
			self._discard_turn_speculation(stage="authoritative_boundary")
			return None
		return speculation

	def _supersede_pending_turn_speculation(self, *, stage: str) -> None:
		if self.turn_speculation_task is None:
			return
		self._log_speculation_discarded(stage=stage)
		# Do not cancel: asyncio cannot stop an already-running to_thread call, and
		# the wrapper must remain alive to persist completed gate usage exactly once.
		self.turn_speculation_task = None

	def _discard_turn_speculation(self, *, stage: str) -> None:
		if self.turn_speculation is None and self.turn_speculation_task is None:
			return
		self._log_speculation_discarded(stage=stage)
		self.turn_speculation = None
		# Logical invalidation is immediate even though provider work already in a
		# worker thread may finish later for usage accounting.
		self.turn_speculation_task = None

	def _log_speculation_discarded(self, *, stage: str) -> None:
		_log_phone_event(
			"INFO",
			"voice_call.turn_analysis_speculation_discarded",
			{
				"voice_call_id": self.session.voice_call_id,
				"stage": stage,
			},
		)

	def _receiver_has_queued_speech(self) -> bool:
		return (
			self.received_speech_sequence != self.processed_speech_sequence
			or self.received_possible_speech_sequence
			!= self.processed_possible_speech_sequence
		)

	def _defer_turn_decision_if_possible_speech(
		self,
		possible_speech_sequence: int,
		*,
		stage: str,
		pause_duration: float,
	) -> bool:
		if self.received_possible_speech_sequence == possible_speech_sequence:
			return False
		if pause_duration >= SEMANTIC_GATE_FORCE_FINALIZE_PAUSE_SECONDS:
			# Sub-threshold possible speech is a conservative hint, not confirmed
			# caller speech, so it may postpone a turn decision only up to the
			# same bound that force-finalizes an "incomplete" gate verdict.
			# Beyond it, oscillating line noise that keeps re-crossing the lower
			# energy threshold must not leave the caller waiting indefinitely.
			return False
		_log_phone_event(
			"INFO",
			"voice_call.turn_decision_deferred_for_possible_speech",
			{
				"voice_call_id": self.session.voice_call_id,
				"stage": stage,
				"possible_speech_sequence_before": possible_speech_sequence,
				"possible_speech_sequence_after": (
					self.received_possible_speech_sequence
				),
			},
		)
		return True

	def _fallback_gate_transcript_stale(self) -> bool:
		"""Whether new speech arrived since the last fallback gate transcript.

		Only meaningful when realtime transcription is unavailable: the rolling
		transcript then never updates on its own, so gate checks after further
		speech must re-transcribe the buffer instead of judging the earlier
		fragment. Silence-only rechecks do not re-transcribe.
		"""
		return (
			self.realtime_transcription is None
			and self.last_audio_received_at is not None
			and self.last_audio_received_at > self.fallback_transcript_taken_at
		)

	async def _handle_transcription_failure(
		self,
		exc: Exception,
		*,
		waiting_task: asyncio.Task[None] | None = None,
		response_generation_speech_sequence: int | None = None,
	) -> None:
		await self._reset_utterance_state()
		_log_phone_event(
			"WARNING",
			"voice_call.final_transcription_failed",
			{
				"voice_call_id": self.session.voice_call_id,
				"error_type": type(exc).__name__,
			},
		)
		await self._speak_with_tts_retry(
			"I'm sorry, I had trouble understanding that audio. Please say it again.",
			waiting_task=waiting_task,
			response_generation_speech_sequence=(
				response_generation_speech_sequence
			),
		)

	async def _handle_final_transcript(
		self,
		transcript: str,
		*,
		waiting_task: asyncio.Task[None] | None = None,
		response_generation_speech_sequence: int | None = None,
	) -> None:
		try:
			await self._handle_final_transcript_inner(
				transcript,
				waiting_task=waiting_task,
				response_generation_speech_sequence=(
					response_generation_speech_sequence
				),
			)
		finally:
			await self._cancel_waiting_sound(waiting_task)

	async def _handle_final_transcript_inner(
		self,
		transcript: str,
		*,
		waiting_task: asyncio.Task[None] | None,
		response_generation_speech_sequence: int | None,
	) -> None:
		clean_transcript = transcript.strip()
		turn_started_at = datetime.now(UTC)
		utterance_metrics = self.pending_turn_metrics or {}
		self.pending_turn_metrics = None
		await self._reset_utterance_state()
		if not clean_transcript:
			await self._speak_with_tts_retry(
				"I did not catch that. Please say it again, or press pound when you are done.",
				waiting_task=waiting_task,
				response_generation_speech_sequence=(
					response_generation_speech_sequence
				),
			)
			return
		if (
			self.session.link_status == "unlinked"
			and self.session.consent_status == "pending"
		):
			await self._handle_unlinked_consent_response(
				clean_transcript,
				waiting_task=waiting_task,
				response_generation_speech_sequence=(
					response_generation_speech_sequence
				),
			)
			return
		if self.session.consent_status == "declined":
			await self._speak_with_tts_retry(
				"This call is not set up to continue. You can link your phone number "
				"from your CARIS account settings and call again.",
				waiting_task=waiting_task,
				response_generation_speech_sequence=(
					response_generation_speech_sequence
				),
			)
			return
		if await self._ignore_queued_consent_repeat(
			clean_transcript,
			response_generation_speech_sequence=(
				response_generation_speech_sequence
			),
		):
			return
		if self.service.simple_chat_service is None or self.session.chat_id is None:
			await self._speak_with_tts_retry(
				"I'm sorry, the phone chat is not available right now.",
				waiting_task=waiting_task,
				response_generation_speech_sequence=(
					response_generation_speech_sequence
				),
			)
			return
		if response_generation_speech_sequence is None:
			response_generation_speech_sequence = self.received_speech_sequence
		simple_chat_error: Exception | None = None
		simple_chat_started = time.perf_counter()
		try:
			result = await asyncio.to_thread(
				_call_with_optional_safety_identifier,
				self.service.simple_chat_service.handle_user_message,
				self.session.chat_id,
				clean_transcript,
				safety_identifier=self._openai_safety_identifier(),
				user_id=self.session.user_id,
				via_stt=False,
				deadline_at=time.time() + _voice_simple_chat_timeout_seconds(),
				model_context_prefix=self._phone_model_context_prefix(),
			)
		except Exception as exc:
			simple_chat_error = exc
		simple_chat_ms = (time.perf_counter() - simple_chat_started) * 1000.0
		if simple_chat_error is not None:
			if self._skip_error_prompt_for_new_speech(
				response_generation_speech_sequence,
				clean_transcript=clean_transcript,
				error=simple_chat_error,
				stage="simple_chat",
			):
				return
			_log_phone_event(
				"ERROR",
				"voice_call.simple_chat_failed",
				{
					"voice_call_id": self.session.voice_call_id,
					"chat_id": self.session.chat_id,
					"error_type": type(simple_chat_error).__name__,
					"transcript": user_input_log_details(clean_transcript),
				},
			)
			await self._speak_with_tts_retry(
				"I'm sorry, CARIS could not complete that answer by phone right now. "
				"Please try again in a moment or use the web chat if you can.",
				waiting_task=waiting_task,
				response_generation_speech_sequence=(
					response_generation_speech_sequence
				),
			)
			return
		if await self._record_spoken_response_skipped_for_new_speech(
			response_generation_speech_sequence,
			clean_transcript=clean_transcript,
			result=result,
			spoken_text=None,
			adapter_failed=False,
			adapter_usage=None,
			turn_started_at=turn_started_at,
			utterance_metrics=utterance_metrics,
			simple_chat_ms=simple_chat_ms,
			adapter_ms=None,
		):
			return
		adapter_failed = False
		adapter_usage = None
		adapter_started = time.perf_counter()
		try:
			adapted = await asyncio.to_thread(
				_call_with_optional_safety_identifier,
				adapt_spoken_response,
				canonical_response=result.response,
				final_user_transcript=clean_transcript,
				escalation_count=result.escalation_count,
				citation_count=result.citation_count,
				safety_identifier=self._openai_safety_identifier(),
			)
			spoken_text = adapted.spoken_text
			adapter_usage = adapted.usage
		except Exception as exc:
			adapter_failed = True
			spoken_text = (
				"I'm sorry, I had trouble preparing that answer for phone playback. "
				"Please try asking again, or use the web chat if you can."
			)
			_log_phone_event(
				"ERROR",
				"voice_call.spoken_adapter_failed",
				{
					"voice_call_id": self.session.voice_call_id,
					"chat_id": self.session.chat_id,
					"turn_id": result.turn_id,
					"error_type": type(exc).__name__,
					"transcript": user_input_log_details(clean_transcript),
					"canonical_response_chars": len(result.response),
				},
			)
		adapter_ms = (time.perf_counter() - adapter_started) * 1000.0
		if await self._record_spoken_response_skipped_for_new_speech(
			response_generation_speech_sequence,
			clean_transcript=clean_transcript,
			result=result,
			spoken_text=spoken_text,
			adapter_failed=adapter_failed,
			adapter_usage=adapter_usage,
			turn_started_at=turn_started_at,
			utterance_metrics=utterance_metrics,
			simple_chat_ms=simple_chat_ms,
			adapter_ms=adapter_ms,
		):
			return
		spoken_playback = await self._speak_with_tts_retry(
			spoken_text,
			waiting_task=waiting_task,
			response_generation_speech_sequence=(
				response_generation_speech_sequence
			),
		)
		if spoken_playback is None:
			# Both TTS attempts failed and the session is already closing. The
			# canonical chat turn exists, so keep its voice record (never-raising)
			# instead of leaving a turn with no voice_call_turns row.
			await self._record_voice_call_turn(
				turn_id=result.turn_id,
				transcript=clean_transcript,
				spoken_response=spoken_text,
				playback=None,
				started_at=turn_started_at,
				details={
					"canonical_response_chars": len(result.response),
					"tool_iterations": result.tool_iterations,
					"spoken_adapter_failed": adapter_failed,
					"spoken_adapter_usage": adapter_usage,
					"spoken_playback_failed": True,
					"simple_chat_ms": round(simple_chat_ms, 1),
					"spoken_adapter_ms": round(adapter_ms, 1),
					**dict(utterance_metrics),
					"realtime_transcription_model": REALTIME_TRANSCRIPTION_MODEL,
					"transcription_model": TRANSCRIPTION_MODEL,
					"tts_model": TTS_MODEL,
					"tts_speed": TTS_SPEED,
					"tts_voice": TTS_VOICE,
					"tts_instructions_chars": len(TTS_INSTRUCTIONS),
					"tts_format": VOICE_CALL_TTS_AUDIO_FORMAT,
				},
			)
			return
		spoken_text, playback = spoken_playback
		if (
			playback.pcm_bytes_sent == 0
			and await self._record_spoken_response_skipped_for_new_speech(
				response_generation_speech_sequence,
				clean_transcript=clean_transcript,
				result=result,
				spoken_text=spoken_text,
				adapter_failed=adapter_failed,
				adapter_usage=adapter_usage,
				turn_started_at=turn_started_at,
				utterance_metrics=utterance_metrics,
				simple_chat_ms=simple_chat_ms,
				adapter_ms=adapter_ms,
			)
		):
			return
		if playback.interrupted:
			self.last_interruption_context = (
				"[Phone-call context: CARIS' previous spoken response was interrupted "
				f"by the caller after approximately this delivered prefix: "
				f"{playback.delivered_text!r}. Do not assume the caller heard the "
				"undelivered remainder.]"
			)
		await self._record_voice_call_turn(
			turn_id=result.turn_id,
			transcript=clean_transcript,
			spoken_response=spoken_text,
			playback=playback,
			started_at=turn_started_at,
			details={
				"canonical_response_chars": len(result.response),
				"tool_iterations": result.tool_iterations,
				"spoken_adapter_failed": adapter_failed,
				"spoken_adapter_usage": adapter_usage,
				"simple_chat_ms": round(simple_chat_ms, 1),
				"spoken_adapter_ms": round(adapter_ms, 1),
				"tts_first_audio_ms": (
					round(playback.first_audio_latency_ms, 1)
					if playback.first_audio_latency_ms is not None
					else None
				),
				"tts_pcm_bytes_sent": playback.pcm_bytes_sent,
				"tts_audio_seconds_sent": round(playback.audio_seconds_sent, 2),
				**utterance_metrics,
				"realtime_transcription_model": REALTIME_TRANSCRIPTION_MODEL,
				"transcription_model": TRANSCRIPTION_MODEL,
				"tts_model": TTS_MODEL,
				"tts_speed": TTS_SPEED,
				"tts_voice": TTS_VOICE,
				"tts_instructions_chars": len(TTS_INSTRUCTIONS),
				"tts_format": VOICE_CALL_TTS_AUDIO_FORMAT,
			},
		)

	async def _speak(
		self,
		text: str,
		*,
		waiting_task: asyncio.Task[None] | None = None,
		response_generation_speech_sequence: int | None = None,
	) -> PlaybackResult:
		if (
			response_generation_speech_sequence is not None
			and self.received_speech_sequence
			!= response_generation_speech_sequence
		):
			await self._cancel_waiting_sound(waiting_task)
			return PlaybackResult(0, True, "")
		if waiting_task is not None and self.interrupt_requested.is_set():
			# Barge-in may have already allowed the waiting task to finish before
			# response TTS reaches this method. Preserve that interruption instead
			# of treating the completed task as permission to clear it and speak.
			await self._cancel_waiting_sound(waiting_task)
			return PlaybackResult(0, True, "")
		waiting_active = waiting_task is not None and not waiting_task.done()
		response_owns_speaking = not waiting_active
		if response_owns_speaking:
			self.speaking = True
			self.interrupt_requested.clear()
		delivered_chars = 0
		pcm_bytes_sent = 0
		first_audio_latency_ms: float | None = None
		speak_started = time.perf_counter()
		phrase_groups = list(_iter_spoken_phrase_groups(text))
		current_prefetch: _TTSFramePrefetch | None = (
			_TTSFramePrefetch(phrase_groups[0][0]) if phrase_groups else None
		)
		next_prefetch: _TTSFramePrefetch | None = None
		next_frame_at: float | None = None
		try:
			for phrase_index, (_, phrase_end) in enumerate(phrase_groups):
				if self.interrupt_requested.is_set():
					break
				assert current_prefetch is not None
				first_frame = await current_prefetch.first_frame()
				if first_frame is None:
					raise PhoneCallError("phone TTS returned no PCM audio")
				if (
					response_generation_speech_sequence is not None
					and self.received_speech_sequence
					!= response_generation_speech_sequence
				):
					await self._cancel_waiting_sound(waiting_task)
					return PlaybackResult(0, True, "")
				if phrase_index + 1 < len(phrase_groups):
					next_prefetch = _TTSFramePrefetch(
						phrase_groups[phrase_index + 1][0]
					)
				if self.interrupt_requested.is_set():
					break
				if waiting_active:
					await self._cancel_waiting_sound(waiting_task)
					waiting_active = False
					if self.interrupt_requested.is_set():
						return PlaybackResult(0, True, "")
					self.speaking = True
					response_owns_speaking = True
					if (
						response_generation_speech_sequence is not None
						and self.received_speech_sequence
						!= response_generation_speech_sequence
					):
						return PlaybackResult(0, True, "")
				if first_audio_latency_ms is None:
					first_audio_latency_ms = (
						time.perf_counter() - speak_started
					) * 1000.0
					next_frame_at = time.monotonic()
				for chunk in (first_frame,):
					first_frame_kwargs: dict[str, Any] = {
						"abort_if_interrupted": True,
					}
					if response_generation_speech_sequence is not None:
						first_frame_kwargs["abort_if_speech_sequence_changed"] = (
							response_generation_speech_sequence
						)
					next_frame_at = await self._send_paced_audio_frame(
						chunk,
						next_frame_at=next_frame_at,
						**first_frame_kwargs,
					)
					if next_frame_at is None:
						return PlaybackResult(0, True, "")
					pcm_bytes_sent += len(chunk)
				async for chunk in current_prefetch.remaining_frames():
					if self.interrupt_requested.is_set():
						break
					assert next_frame_at is not None
					next_frame_at = await self._send_paced_audio_frame(
						chunk,
						next_frame_at=next_frame_at,
						abort_if_interrupted=True,
					)
					if next_frame_at is None:
						break
					pcm_bytes_sent += len(chunk)
				await current_prefetch.close()
				current_prefetch = next_prefetch
				next_prefetch = None
				if not self.interrupt_requested.is_set():
					delivered_chars = phrase_end
			return PlaybackResult(
				delivered_chars=delivered_chars,
				interrupted=self.interrupt_requested.is_set(),
				delivered_text=text[:delivered_chars],
				pcm_bytes_sent=pcm_bytes_sent,
				audio_seconds_sent=_pcm_byte_count_duration_seconds(pcm_bytes_sent),
				first_audio_latency_ms=first_audio_latency_ms,
			)
		finally:
			if current_prefetch is not None:
				await current_prefetch.close()
			if next_prefetch is not None:
				await next_prefetch.close()
			if response_owns_speaking:
				self.speaking = False

	async def _speak_with_tts_retry(
		self,
		text: str,
		*,
		waiting_task: asyncio.Task[None] | None = None,
		response_generation_speech_sequence: int | None = None,
		fallback_text: str = (
			"I'm sorry, the phone audio failed. Please try again later or use the web chat if you can."
		),
	) -> tuple[str, PlaybackResult] | None:
		async def speak_once(value: str) -> PlaybackResult:
			options: dict[str, Any] = {}
			if waiting_task is not None:
				options["waiting_task"] = waiting_task
			if response_generation_speech_sequence is not None:
				options["response_generation_speech_sequence"] = (
					response_generation_speech_sequence
				)
			return await self._speak(value, **options)

		try:
			return text, await speak_once(text)
		except PhoneCallDisconnected:
			raise
		except Exception as exc:
			_log_phone_event(
				"ERROR",
				"voice_call.tts_failed",
				{
					"voice_call_id": self.session.voice_call_id,
					"error_type": type(exc).__name__,
					"spoken_text_chars": len(text),
				},
			)
		clean_fallback = fallback_text.strip()
		if clean_fallback and clean_fallback != text.strip():
			try:
				return clean_fallback, await speak_once(clean_fallback)
			except PhoneCallDisconnected:
				raise
			except Exception as retry_exc:
				_log_phone_event(
					"ERROR",
					"voice_call.tts_retry_failed",
					{
						"voice_call_id": self.session.voice_call_id,
						"error_type": type(retry_exc).__name__,
						"spoken_text_chars": len(clean_fallback),
					},
				)
		await self._cancel_waiting_sound(waiting_task)
		await asyncio.to_thread(
			self.service.update_voice_call_session,
			self.session.voice_call_id,
			status="ending",
		)
		await self._close_websocket()
		return None

	async def _speak_mandatory_prompt(
		self,
		text: str,
		*,
		waiting_task: asyncio.Task[None] | None = None,
	) -> tuple[str, PlaybackResult] | None:
		# Control prompts that change what the caller is allowed to do must not be
		# skipped merely because newer caller audio arrived. Audio is still received
		# and queued during playback, but it cannot barge in over the control prompt.
		self.mandatory_prompt_in_progress = True
		self.interrupt_requested.clear()
		try:
			return await self._speak_with_tts_retry(
				text,
				waiting_task=waiting_task,
			)
		finally:
			self.mandatory_prompt_in_progress = False

	async def _send_stop_audio(self) -> None:
		await self._send_websocket_message(build_acs_stop_audio_message())

	async def _send_websocket_message(
		self,
		message: str,
		*,
		abort_if_interrupted: bool = False,
		abort_if_speech_sequence_changed: int | None = None,
	) -> bool:
		async with self.websocket_send_lock:
			if abort_if_interrupted and self.interrupt_requested.is_set():
				return False
			if (
				abort_if_speech_sequence_changed is not None
				and self.received_speech_sequence
				!= abort_if_speech_sequence_changed
			):
				return False
			try:
				await self.websocket.send(message)
			except ConnectionClosed as exc:
				raise PhoneCallDisconnected(str(exc)) from exc
		return True

	async def _send_paced_audio_frame(
		self,
		pcm_frame: bytes,
		*,
		next_frame_at: float,
		abort_if_speech_sequence_changed: int | None = None,
		abort_if_interrupted: bool = False,
	) -> float | None:
		frame_duration = _pcm_duration_seconds(pcm_frame)
		target_send_at = next_frame_at
		if self._last_outbound_audio_frame_sent_at is not None:
			target_send_at = max(
				target_send_at,
				self._last_outbound_audio_frame_sent_at + frame_duration
			)
		delay_before_send = target_send_at - time.monotonic()
		if delay_before_send > 0:
			# A waiting-sound task can be cancelled during its post-frame sleep.
			# Preserve the shared ACS cadence across that task handoff instead of
			# sending the first response frame in the same 20 ms window.
			await asyncio.sleep(delay_before_send)
		if abort_if_interrupted and self.interrupt_requested.is_set():
			return None
		if (
			abort_if_speech_sequence_changed is not None
			and self.received_speech_sequence
			!= abort_if_speech_sequence_changed
		):
			return None
		send_started_at = time.monotonic()
		sent = await self._send_websocket_message(
			build_acs_audio_message(pcm_frame),
			abort_if_interrupted=abort_if_interrupted,
			abort_if_speech_sequence_changed=(
				abort_if_speech_sequence_changed
			),
		)
		if not sent:
			return None
		send_completed_at = time.monotonic()
		self._last_outbound_audio_frame_sent_at = send_started_at
		next_frame_at = target_send_at + frame_duration
		if next_frame_at <= send_completed_at:
			# A genuine overrun rebases to a full future interval; ordinary socket
			# send time is absorbed by the absolute schedule instead of accumulating.
			next_frame_at = send_completed_at + frame_duration
		delay = next_frame_at - time.monotonic()
		if delay > 0:
			await asyncio.sleep(delay)
		return next_frame_at

	async def _handle_unlinked_consent_response(
		self,
		transcript: str,
		*,
		waiting_task: asyncio.Task[None] | None = None,
		response_generation_speech_sequence: int | None = None,
	) -> None:
		try:
			decision = await asyncio.to_thread(
				_call_with_optional_safety_identifier,
				classify_unlinked_consent,
				transcript,
				safety_identifier=self._openai_safety_identifier(),
			)
		except Exception as exc:
			_log_phone_event(
				"ERROR",
				"voice_call.consent_classification_failed",
				{
					"voice_call_id": self.session.voice_call_id,
					"error_type": type(exc).__name__,
					"transcript": user_input_log_details(transcript),
				},
			)
			decision = "unknown"
		_log_phone_event(
			"INFO",
			"voice_call.consent_classified",
			{
				"voice_call_id": self.session.voice_call_id,
				"decision": decision,
			},
		)
		if decision == "accept":
			await self._grant_unlinked_consent(
				{"consent_input": "spoken"},
				waiting_task=waiting_task,
			)
			return
		if (
			response_generation_speech_sequence is not None
			and self.received_speech_sequence
			!= response_generation_speech_sequence
		):
			# A clear acceptance remains safe to apply while the next utterance is
			# already arriving. Declines and ambiguous results may instead be
			# clarified by that new speech, so do not close or reprompt over it.
			await self._cancel_waiting_sound(waiting_task)
			return
		if decision == "decline":
			decline_playback = await self._speak_with_tts_retry(
				"Okay. I will not continue an unpersonalized call. You can link your "
				"phone number from your CARIS account settings and call again.",
				waiting_task=waiting_task,
				response_generation_speech_sequence=(
					response_generation_speech_sequence
				),
			)
			if decline_playback is None:
				return
			_, decline_playback_result = decline_playback
			if (
				decline_playback_result.interrupted
				or (
					response_generation_speech_sequence is not None
					and self.received_speech_sequence
					!= response_generation_speech_sequence
				)
			):
				# The caller corrected or continued the response while the decline
				# explanation was playing. Playback interruption is checked directly
				# because barge-in requires fewer frames than the normal speech marker.
				return
			await asyncio.to_thread(
				self.service.update_voice_call_session,
				self.session.voice_call_id,
				consent_status="declined",
				status="ending",
				details={"unlinked_consent": "declined"},
			)
			if (
				response_generation_speech_sequence is not None
				and self.received_speech_sequence
				!= response_generation_speech_sequence
			):
				# The database write runs off the event loop, so caller speech can
				# arrive while it is in flight. Compensate the transient decline
				# before returning to the queued correction instead of closing on it.
				await asyncio.to_thread(
					self.service.update_voice_call_session,
					self.session.voice_call_id,
					consent_status="pending",
					status="media_connected",
					details={
						"unlinked_consent": "pending",
						"decline_superseded_by_new_speech": True,
					},
				)
				return
			self.session = replace(self.session, consent_status="declined")
			await self._close_websocket()
			return
		await self._speak_with_tts_retry(
			"To continue, please say yes, I consent.",
			waiting_task=waiting_task,
			response_generation_speech_sequence=(
				response_generation_speech_sequence
			),
		)

	async def _ignore_queued_consent_repeat(
		self,
		transcript: str,
		*,
		response_generation_speech_sequence: int | None,
	) -> bool:
		watermark = self.consent_repeat_ignore_through_speech_sequence
		if (
			watermark is None
			or response_generation_speech_sequence is None
			or self.session.link_status != "unlinked"
			or self.session.consent_status != "spoken"
		):
			return False
		if response_generation_speech_sequence > watermark:
			self.consent_repeat_ignore_through_speech_sequence = None
			return False
		try:
			decision = await asyncio.to_thread(
				_call_with_optional_safety_identifier,
				classify_unlinked_consent,
				transcript,
				safety_identifier=self._openai_safety_identifier(),
			)
		except Exception as exc:
			_log_phone_event(
				"WARNING",
				"voice_call.consent_repeat_classification_failed",
				{
					"voice_call_id": self.session.voice_call_id,
					"error_type": type(exc).__name__,
					"transcript": user_input_log_details(transcript),
				},
			)
			decision = "unknown"
		if response_generation_speech_sequence >= watermark:
			self.consent_repeat_ignore_through_speech_sequence = None
		if decision != "accept":
			return False
		_log_phone_event(
			"INFO",
			"voice_call.consent_repeat_ignored",
			{
				"voice_call_id": self.session.voice_call_id,
				"decision": decision,
			},
		)
		return True

	async def _close_websocket(self) -> None:
		close = getattr(self.websocket, "close", None)
		if not callable(close):
			return
		result = close()
		if hasattr(result, "__await__"):
			await result

	async def _grant_unlinked_consent(
		self,
		details: Mapping[str, Any],
		*,
		waiting_task: asyncio.Task[None] | None = None,
	) -> None:
		self.session = replace(self.session, consent_status="spoken")
		await asyncio.to_thread(
			self.service.update_voice_call_session,
			self.session.voice_call_id,
			consent_status="spoken",
			details={"unlinked_consent": "spoken", **dict(details)},
		)
		_log_phone_event(
			"INFO",
			"voice_call.consent_accepted",
			{
				"voice_call_id": self.session.voice_call_id,
				"consent_status": "spoken",
			},
		)
		acknowledgement = await self._speak_mandatory_prompt(
			"Thank you. Feel free to speak in any language. How can CARIS help you?",
			waiting_task=waiting_task,
		)
		if acknowledgement is not None:
			# Include repeats that arrived during classification, persistence, or
			# acknowledgement playback; all of that audio was queued behind this turn.
			self.consent_repeat_ignore_through_speech_sequence = (
				self.received_speech_sequence
			)

	async def _play_waiting_sound(self) -> None:
		audio = load_waiting_sound_pcm()
		if not audio:
			return
		self.speaking = True
		next_frame_at = time.monotonic()
		try:
			while True:
				for offset in range(0, len(audio), CALL_AUDIO_FRAME_BYTES):
					if self.interrupt_requested.is_set():
						return
					frame = audio[offset : offset + CALL_AUDIO_FRAME_BYTES]
					if len(frame) < CALL_AUDIO_FRAME_BYTES:
						frame += b"\x00" * (CALL_AUDIO_FRAME_BYTES - len(frame))
					next_frame_at = await self._send_paced_audio_frame(
						frame,
						next_frame_at=next_frame_at,
						abort_if_interrupted=True,
					)
					if next_frame_at is None:
						return
		finally:
			self.speaking = False

	async def _cancel_waiting_sound(
		self,
		waiting_task: asyncio.Task[None] | None,
	) -> None:
		if waiting_task is None:
			return
		if not waiting_task.done():
			waiting_task.cancel()
		try:
			await waiting_task
		except asyncio.CancelledError:
			pass
		except Exception as exc:
			# Hold audio is perceptual only; failure must not replace the
			# canonical answer path or hide a later TTS/WebSocket outcome.
			_log_phone_event(
				"WARNING",
				"voice_call.waiting_sound_failed",
				{
					"voice_call_id": self.session.voice_call_id,
					"error_type": type(exc).__name__,
				},
			)

	async def _initial_greeting(self) -> str:
		if self.session.link_status == "linked":
			first_name = await self._linked_first_name()
			if first_name:
				return (
					f"Hello, {first_name}. Welcome back to CARIS. This is not an "
					"emergency line, so please call 911 instead if this is an "
					"emergency. Feel free to speak in any language. How can CARIS "
					"help you?"
				)
			return (
				"Hello, welcome to CARIS. This is not an emergency line, so please "
				"call 911 instead if this is an emergency. Feel free to speak in "
				"any language. How can CARIS help you?"
			)
		if self.session.details.get("linked_account_requires_current_consent"):
			return (
				"Hello. Your phone number is linked to a CARIS account, but you "
				"need to accept the updated agreement on the website before "
				"personalized phone calls can continue. Until then, this call will "
				"not be personalized. If you continue, CARIS will process this "
				"call audio to transcribe and answer you, and may store the "
				"transcript. This is not an emergency line, so please call 911 "
				"instead if this is an emergency. To continue, please say yes, "
				"I consent."
			)
		return (
			"Hello, welcome to CARIS. Your phone number is not linked to a CARIS "
			"account, so this call will not be personalized. If you continue, "
			"CARIS will process this call audio to transcribe and answer you, "
			"and may store the transcript. CARIS is not an emergency line, so "
			"please call 911 instead if this is an emergency. If you are linking "
			"this phone number, enter your verification code followed by pound. "
			"Otherwise, to continue to chat with CARIS, please say yes, I consent."
		)

	async def _linked_first_name(self) -> str | None:
		user_id = self.session.user_id
		if not user_id:
			return None
		try:
			profile = await asyncio.to_thread(
				get_user_profile,
				user_id,
				self.service.tables,
			)
		except Exception as exc:
			_log_phone_event(
				"WARNING",
				"voice_call.linked_profile_lookup_failed",
				{
					"voice_call_id": self.session.voice_call_id,
					"user_id_hash": hashlib.sha3_256(
						user_id.encode("utf-8")
					).hexdigest(),
					"error_type": type(exc).__name__,
				},
			)
			return None
		if profile is None:
			return None
		first_name = " ".join(profile.first_name.split())
		return first_name or None

	def _log_turn_gate_decision(
		self,
		decision: VoiceTurnCompletionDecision,
		*,
		transcript_for_gate: str,
		pause_duration: float,
		utterance_elapsed: float,
		gate_latency_ms: float,
		speculative_result_reused: bool = False,
	) -> None:
		_log_phone_event(
			"INFO",
			"voice_call.turn_gate_decision",
			{
				"voice_call_id": self.session.voice_call_id,
				"state": decision.state,
				"pause_duration_seconds": round(pause_duration, 2),
				"utterance_duration_seconds": round(utterance_elapsed, 2),
				"gate_latency_ms": round(gate_latency_ms, 1),
				"partial_transcript": user_input_log_details(transcript_for_gate),
				"clarifying_prompt_chars": len(decision.clarifying_prompt),
				# The speculative completion event owns provider usage. The
				# authoritative decision event records reuse without charging the same
				# successful request twice in downstream cost aggregation.
				"usage": None if speculative_result_reused else decision.usage,
				"speculative_result_reused": speculative_result_reused,
			},
		)

	def _defer_turn_decision_if_new_speech(
		self,
		speech_sequence: int,
		*,
		stage: str,
		transcript_for_gate: str,
		pause_duration: float,
		utterance_elapsed: float,
		decision_state: str | None = None,
	) -> bool:
		if self.received_speech_sequence == speech_sequence:
			return False
		details: dict[str, Any] = {
			"voice_call_id": self.session.voice_call_id,
			"stage": stage,
			"speech_sequence_before": speech_sequence,
			"speech_sequence_after": self.received_speech_sequence,
			"pause_duration_seconds": round(pause_duration, 2),
			"utterance_duration_seconds": round(utterance_elapsed, 2),
			"partial_transcript": user_input_log_details(transcript_for_gate),
		}
		if decision_state is not None:
			details["decision_state"] = decision_state
		_log_phone_event(
			"INFO",
			"voice_call.turn_decision_deferred_for_new_speech",
			details,
		)
		return True

	async def _record_spoken_response_skipped_for_new_speech(
		self,
		speech_sequence: int,
		*,
		clean_transcript: str,
		result: Any,
		spoken_text: str | None,
		adapter_failed: bool,
		adapter_usage: dict[str, Any] | None,
		turn_started_at: datetime,
		utterance_metrics: Mapping[str, Any],
		simple_chat_ms: float,
		adapter_ms: float | None,
	) -> bool:
		if self.received_speech_sequence == speech_sequence:
			return False
		playback = PlaybackResult(
			delivered_chars=0,
			interrupted=True,
			delivered_text="",
		)
		self.last_interruption_context = (
			"[Phone-call context: CARIS completed an answer to the previous caller "
			"turn, but the caller started speaking again before that answer was "
			"played. Do not assume the caller heard it.]"
		)
		_log_phone_event(
			"INFO",
			"voice_call.spoken_response_skipped_for_new_speech",
			{
				"voice_call_id": self.session.voice_call_id,
				"chat_id": self.session.chat_id,
				"turn_id": result.turn_id,
				"speech_sequence_before": speech_sequence,
				"speech_sequence_after": self.received_speech_sequence,
				"spoken_response_chars": len(spoken_text or ""),
				"transcript": user_input_log_details(clean_transcript),
			},
		)
		await self._record_voice_call_turn(
			turn_id=result.turn_id,
			transcript=clean_transcript,
			spoken_response=spoken_text,
			playback=playback,
			started_at=turn_started_at,
			details={
				"canonical_response_chars": len(result.response),
				"tool_iterations": result.tool_iterations,
				"spoken_adapter_failed": adapter_failed,
				"spoken_adapter_usage": adapter_usage,
				"spoken_playback_skipped_for_new_speech": True,
				"simple_chat_ms": round(simple_chat_ms, 1),
				"spoken_adapter_ms": (
					round(adapter_ms, 1) if adapter_ms is not None else None
				),
				**dict(utterance_metrics),
				"realtime_transcription_model": REALTIME_TRANSCRIPTION_MODEL,
				"transcription_model": TRANSCRIPTION_MODEL,
				"tts_model": TTS_MODEL,
				"tts_speed": TTS_SPEED,
				"tts_voice": TTS_VOICE,
				"tts_instructions_chars": len(TTS_INSTRUCTIONS),
				"tts_format": VOICE_CALL_TTS_AUDIO_FORMAT,
			},
		)
		return True

	async def _record_voice_call_turn(
		self,
		*,
		turn_id: str | None,
		transcript: str,
		spoken_response: str | None,
		playback: PlaybackResult | None,
		started_at: datetime,
		details: Mapping[str, Any],
	) -> None:
		"""Persist the voice turn record without letting it end the call.

		The row is observability metadata around an already-completed canonical
		chat turn; a write failure (for example a dangling ``turn_id`` after a
		swallowed observation-write error) is logged but must not tear down the
		live call. The local turn index advances either way so a later retry
		cannot collide with UNIQUE (voice_call_id, turn_idx).
		"""
		try:
			await asyncio.to_thread(
				self.service.insert_voice_call_turn,
				voice_call_id=self.session.voice_call_id,
				turn_id=turn_id,
				turn_idx=self.turn_idx,
				transcript=transcript,
				spoken_response=spoken_response,
				playback=playback,
				started_at=started_at,
				details=details,
			)
		except Exception as exc:
			_log_phone_event(
				"ERROR",
				"voice_call.turn_record_failed",
				{
					"voice_call_id": self.session.voice_call_id,
					"chat_id": self.session.chat_id,
					"turn_id": turn_id,
					"turn_idx": self.turn_idx,
					"error_type": type(exc).__name__,
				},
			)
		finally:
			self.turn_idx += 1

	def _skip_error_prompt_for_new_speech(
		self,
		speech_sequence: int,
		*,
		clean_transcript: str,
		error: Exception,
		stage: str,
	) -> bool:
		if self.received_speech_sequence == speech_sequence:
			return False
		_log_phone_event(
			"INFO",
			"voice_call.error_prompt_skipped_for_new_speech",
			{
				"voice_call_id": self.session.voice_call_id,
				"chat_id": self.session.chat_id,
				"stage": stage,
				"error_type": type(error).__name__,
				"speech_sequence_before": speech_sequence,
				"speech_sequence_after": self.received_speech_sequence,
				"transcript": user_input_log_details(clean_transcript),
			},
		)
		return True

	def _phone_model_context_prefix(self) -> str:
		context = self.last_interruption_context
		self.last_interruption_context = None
		if context:
			return f"{PHONE_USER_MESSAGE_CAVEAT}\n\n{context}"
		return PHONE_USER_MESSAGE_CAVEAT


def parse_acs_media_message(raw_message: str | bytes | Mapping[str, Any]) -> AcsMediaMessage:
	if isinstance(raw_message, Mapping):
		payload = dict(raw_message)
	else:
		text = raw_message.decode("utf-8") if isinstance(raw_message, bytes) else raw_message
		payload = json.loads(text)
	kind = str(_mapping_get(payload, "kind", "Kind", "type", "Type") or "")
	audio_payload = _mapping_get(payload, "audioData", "AudioData", "audio", "Audio") or {}
	audio_bytes = b""
	silent = False
	if isinstance(audio_payload, Mapping):
		data = _mapping_get(audio_payload, "data", "Data")
		if isinstance(data, str) and data:
			audio_bytes = base64.b64decode(data)
		silent = bool(_mapping_get(audio_payload, "silent", "Silent"))
	dtmf_payload = _mapping_get(payload, "dtmfData", "DtmfData", "dtmf", "Dtmf") or {}
	dtmf_tone = None
	if isinstance(dtmf_payload, Mapping):
		candidate = _mapping_get(
			dtmf_payload,
			"data",
			"Data",
			"tone",
			"Tone",
			"digit",
			"Digit",
		)
		dtmf_tone = str(candidate) if candidate is not None else None
	if dtmf_tone is None and "dtmf" in kind.lower():
		candidate = _mapping_get(
			payload,
			"data",
			"Data",
			"tone",
			"Tone",
			"digit",
			"Digit",
		)
		dtmf_tone = str(candidate) if candidate is not None else None
	return AcsMediaMessage(
		kind=kind,
		audio=audio_bytes,
		silent=silent,
		dtmf_tone=dtmf_tone,
	)


def build_acs_audio_message(pcm_audio: bytes) -> str:
	return json.dumps(
		{
			"Kind": "AudioData",
			"AudioData": {
				"Data": base64.b64encode(bytes(pcm_audio)).decode("ascii"),
			},
			"StopAudio": None,
		},
		separators=(",", ":"),
	)


def build_acs_stop_audio_message() -> str:
	return json.dumps(
		{
			"Kind": "StopAudio",
			"AudioData": None,
			"StopAudio": {},
		},
		separators=(",", ":"),
	)


def sign_media_token(
	voice_call_id: str,
	*,
	secret: str,
	issued_at: int | None = None,
) -> str:
	if not secret:
		raise PhoneConfigurationError("media token secret is required")
	issued = int(time.time() if issued_at is None else issued_at)
	payload = f"{voice_call_id}.{issued}"
	signature = hmac.new(
		secret.encode("utf-8"),
		payload.encode("utf-8"),
		hashlib.sha256,
	).hexdigest()
	return base64.urlsafe_b64encode(f"{payload}.{signature}".encode("utf-8")).decode("ascii")


def validate_media_token(
	token: str,
	*,
	secret: str,
	max_age_seconds: int = ACS_MEDIA_TOKEN_MAX_AGE_SECONDS,
) -> str:
	try:
		decoded = base64.urlsafe_b64decode(token.encode("ascii")).decode("utf-8")
		voice_call_id, issued_raw, signature = decoded.rsplit(".", 2)
		issued = int(issued_raw)
	except Exception as exc:
		raise PhoneSecurityError("Invalid media token.") from exc
	if time.time() - issued > max_age_seconds:
		raise PhoneSecurityError("Media token expired.")
	expected = hmac.new(
		secret.encode("utf-8"),
		f"{voice_call_id}.{issued}".encode("utf-8"),
		hashlib.sha256,
	).hexdigest()
	if not hmac.compare_digest(signature, expected):
		raise PhoneSecurityError("Invalid media token signature.")
	if not _is_hex_id(voice_call_id):
		raise PhoneSecurityError("Invalid voice call id.")
	return voice_call_id


def validate_media_token_from_path(path: str, *, secret: str) -> str:
	parsed = urlparse(path or "")
	query = parse_qs(parsed.query)
	voice_call_id = (query.get("voice_call_id") or [""])[0]
	token = (query.get("token") or [""])[0]
	if not voice_call_id or not token:
		raise PhoneSecurityError("Media token is required.")
	validated = validate_media_token(token, secret=secret)
	if not hmac.compare_digest(voice_call_id, validated):
		raise PhoneSecurityError("Media token does not match call id.")
	return validated


def validate_acs_jwt_headers(headers: Mapping[str, str]) -> dict[str, Any]:
	auth_header = _header_value(headers, "authorization") or _header_value(
		headers,
		"authentication",
	)
	if not auth_header.lower().startswith("bearer "):
		raise PhoneSecurityError("Missing ACS bearer token.")
	token = auth_header.split(" ", 1)[1].strip()
	expected_audiences = _expected_acs_audiences()
	if not expected_audiences:
		raise PhoneConfigurationError(
			"CARIS_ACS_RESOURCE_ID or CARIS_ACS_CONNECTION_STRING endpoint is "
			"required for ACS auth."
		)
	jwks_client = _acs_jwks_client()
	signing_key = jwks_client.get_signing_key_from_jwt(token)
	decoded = jwt.decode(
		token,
		signing_key.key,
		algorithms=["RS256"],
		issuer=ACS_OIDC_ISSUER,
		leeway=60,
		options={"verify_aud": False},
	)
	if not _acs_audience_matches(decoded.get("aud"), expected_audiences):
		logger.error(
			"ACS JWT audience mismatch: actual_audiences=%s expected_audiences=%s",
			_coerce_jwt_audiences(decoded.get("aud")),
			expected_audiences,
		)
		raise jwt.InvalidAudienceError("Audience doesn't match")
	return decoded


def load_waiting_sound_pcm(
	path: str | Path | None = None,
) -> bytes:
	wav_path = Path(path) if path is not None else Path(VOICE_CALL_WAITING_SOUND_RELATIVE_PATH)
	if not wav_path.is_absolute():
		wav_path = Path(__file__).resolve().parents[1] / wav_path
	with wave.open(str(wav_path), "rb") as audio:
		if audio.getnchannels() != VOICE_CALL_TTS_CHANNELS:
			raise PhoneConfigurationError("waiting sound must be mono")
		if audio.getframerate() != VOICE_CALL_TTS_SAMPLE_RATE_HZ:
			raise PhoneConfigurationError("waiting sound must be 24 kHz")
		if audio.getsampwidth() != VOICE_CALL_TTS_SAMPLE_WIDTH_BYTES:
			raise PhoneConfigurationError("waiting sound must be 16-bit PCM")
		return audio.readframes(audio.getnframes())


def register_phone_call_routes(app: Any, service: PhoneCallService) -> None:
	@app.post("/acs/events", endpoint="acs_events")
	def acs_events():
		from flask import jsonify, request

		payload = request.get_json(silent=True)
		body, status = service.handle_event_grid_request(payload)
		return jsonify(body), status

	@app.post("/acs/callback", endpoint="acs_callback")
	def acs_callback():
		from flask import jsonify, request

		payload = request.get_json(silent=True)
		try:
			body, status = service.handle_acs_callback_request(
				payload,
				headers=request.headers,
			)
		except (PhoneSecurityError, jwt.InvalidTokenError):
			# Invalid tokens are the caller's problem (401). JWKS fetch trouble
			# (PyJWKClientError is not an InvalidTokenError) stays a 500 so ACS
			# retries once CARIS can reach the signing keys again.
			return jsonify({"error": "Unauthorized."}), 401
		return jsonify(body), status


def _linked_phone_from_row(row: Any) -> LinkedPhoneNumber:
	return LinkedPhoneNumber(
		phone_id=row[0],
		user_id=row[1],
		phone_number_digest=row[2],
		phone_number_mask=row[3],
		verified_at=row[4],
		created_at=row[5],
		updated_at=row[6],
	)


def _voice_session_from_row(row: Any) -> VoiceCallSession:
	return VoiceCallSession(
		voice_call_id=row[0],
		user_id=row[1],
		chat_id=row[2],
		phone_id=row[3],
		caller_phone_digest=row[4],
		caller_phone_mask=row[5],
		status=row[6],
		link_status=row[7],
		consent_status=row[8],
		details=dict(row[9] or {}),
	)


def _clean_verification_code(verification_code: str) -> str:
	clean_code = "".join(ch for ch in str(verification_code) if ch.isdigit())
	if len(clean_code) != PHONE_CODE_DIGITS:
		raise PhoneInputError(f"Verification code must be {PHONE_CODE_DIGITS} digits.")
	return clean_code


def _coerce_event_list(payload: Any) -> list[Mapping[str, Any]]:
	if isinstance(payload, list):
		return [event for event in payload if isinstance(event, Mapping)]
	if isinstance(payload, Mapping):
		return [payload]
	return []


def _event_type(event: Mapping[str, Any]) -> str:
	value = event.get("eventType") or event.get("type")
	return value if isinstance(value, str) else ""


def _event_id(event: Mapping[str, Any]) -> str | None:
	value = event.get("id")
	return value if isinstance(value, str) else None


def _event_subject(event: Mapping[str, Any]) -> str | None:
	value = event.get("subject")
	return value if isinstance(value, str) else None


def _event_data(event: Mapping[str, Any]) -> Mapping[str, Any]:
	data = event.get("data")
	return data if isinstance(data, Mapping) else {}


def _extract_phone_number(identifier: Any) -> str | None:
	if isinstance(identifier, str):
		try:
			return normalize_phone_number(identifier)
		except PhoneInputError:
			return None
	if not isinstance(identifier, Mapping):
		return None
	for key in ("value", "rawId"):
		value = identifier.get(key)
		if isinstance(value, str):
			try:
				return normalize_phone_number(value)
			except PhoneInputError:
				pass
	phone = identifier.get("phoneNumber")
	if isinstance(phone, Mapping):
		return _extract_phone_number(phone)
	return None


def _build_media_streaming_options(transport_url: str) -> Any:
	from azure.communication.callautomation import (
		AudioFormat,
		MediaStreamingAudioChannelType,
		MediaStreamingContentType,
		MediaStreamingOptions,
		StreamingTransportType,
	)

	return MediaStreamingOptions(
		transport_url=transport_url,
		transport_type=StreamingTransportType.WEBSOCKET,
		content_type=MediaStreamingContentType.AUDIO,
		audio_channel_type=MediaStreamingAudioChannelType.MIXED,
		start_media_streaming=True,
		enable_bidirectional=True,
		audio_format=AudioFormat.PCM24_K_MONO,
		enable_dtmf_tones=True,
	)


def _call_connection_ids(result: Any) -> dict[str, str | None]:
	return {
		"call_connection_id": _object_value(result, "call_connection_id")
		or _object_value(result, "callConnectionId"),
		"server_call_id": _object_value(result, "server_call_id")
		or _object_value(result, "serverCallId"),
	}


def _is_invalid_incoming_call_context_error(exc: BaseException) -> bool:
	error = getattr(exc, "error", None)
	code = str(getattr(error, "code", "") or getattr(exc, "error_code", "") or "")
	message = str(
		getattr(error, "message", "")
		or getattr(exc, "message", "")
		or exc
	)
	return code == "8523" or "Incoming Call Context is invalid" in message


def _object_value(obj: Any, key: str) -> str | None:
	if isinstance(obj, Mapping):
		value = obj.get(key)
	else:
		value = getattr(obj, key, None)
	return value if isinstance(value, str) else None


def _acs_callback_url() -> str:
	override = os.environ.get(ACS_CALLBACK_URL_ENV, "").strip()
	if override:
		return override
	base_url = os.environ.get(PUBLIC_BASE_URL_ENV, "").strip().rstrip("/")
	if not base_url:
		raise PhoneConfigurationError(
			f"{PUBLIC_BASE_URL_ENV} or {ACS_CALLBACK_URL_ENV} is required."
		)
	return f"{base_url}/acs/callback"


def _status_for_acs_callback_event(event_type: str) -> str | None:
	normalized = event_type.lower()
	if "disconnected" in normalized:
		return "ended"
	if "connected" in normalized:
		return "active"
	if "mediastreamingstarted" in normalized or "media_streaming_started" in normalized:
		return "media_connected"
	if "failed" in normalized:
		return "failed"
	return None


def _url_with_query(url: str, values: Mapping[str, str]) -> str:
	parsed = urlparse(url)
	query = parse_qs(parsed.query)
	for key, value in values.items():
		query[key] = [value]
	return urlunparse(parsed._replace(query=urlencode(query, doseq=True)))


def _acs_jwks_client() -> PyJWKClient:
	global _JWT_CLIENT
	if _JWT_CLIENT is None:
		with _JWT_CLIENT_LOCK:
			if _JWT_CLIENT is None:
				_JWT_CLIENT = PyJWKClient(ACS_OIDC_JWKS_URL)
	return _JWT_CLIENT


def _expected_acs_audiences() -> tuple[str, ...]:
	audiences: list[str] = []
	raw_value = os.environ.get(ACS_RESOURCE_ID_ENV, "").strip()
	if raw_value:
		audiences.extend(part.strip() for part in re.split(r"[,;]", raw_value) if part.strip())
	endpoint = _acs_connection_string_endpoint()
	if endpoint:
		audiences.append(endpoint)
		audiences.append(endpoint.rstrip("/"))
	if audiences:
		audiences.append(ACS_CALL_AUTOMATION_SERVICE_AUDIENCE)
	return tuple(dict.fromkeys(audiences))


def _acs_audience_matches(aud_claim: Any, expected_audiences: tuple[str, ...]) -> bool:
	actual_audiences = _coerce_jwt_audiences(aud_claim)
	for actual in actual_audiences:
		for expected in expected_audiences:
			if hmac.compare_digest(actual, expected):
				return True
			# ACS uses the Azure resource ID as `aud`. Azure resource IDs are
			# semantically case-insensitive, but JWT libraries compare `aud`
			# byte-for-byte. Normalize only ARM-looking IDs so arbitrary audiences
			# still require exact matching.
			actual_resource_id = _normalized_azure_resource_id(actual)
			expected_resource_id = _normalized_azure_resource_id(expected)
			if (
				actual_resource_id is not None
				and expected_resource_id is not None
				and hmac.compare_digest(actual_resource_id, expected_resource_id)
			):
				return True
			actual_endpoint = _normalized_acs_endpoint_url(actual)
			expected_endpoint = _normalized_acs_endpoint_url(expected)
			if (
				actual_endpoint is not None
				and expected_endpoint is not None
				and hmac.compare_digest(actual_endpoint, expected_endpoint)
			):
				return True
	return False


def _coerce_jwt_audiences(aud_claim: Any) -> tuple[str, ...]:
	if isinstance(aud_claim, str):
		return (aud_claim,)
	if isinstance(aud_claim, list):
		return tuple(value for value in aud_claim if isinstance(value, str))
	return ()


def _acs_connection_string_endpoint() -> str | None:
	connection_string = os.environ.get(ACS_CONNECTION_STRING_ENV, "").strip()
	if not connection_string:
		return None
	for part in connection_string.split(";"):
		key, separator, value = part.partition("=")
		if separator and key.strip().lower() == "endpoint":
			endpoint = value.strip()
			return endpoint or None
	return None


def _normalized_acs_endpoint_url(value: str) -> str | None:
	parsed = urlparse(value.strip())
	if parsed.scheme.lower() != "https":
		return None
	netloc = parsed.netloc.lower()
	if not netloc.endswith(".communication.azure.com"):
		return None
	if parsed.path.rstrip("/") or parsed.params or parsed.query or parsed.fragment:
		return None
	return f"https://{netloc}"


def _normalized_azure_resource_id(value: str) -> str | None:
	clean_value = unquote(str(value).strip()).rstrip("/")
	lower_value = clean_value.lower()
	if not lower_value.startswith("/subscriptions/") or "/providers/" not in lower_value:
		return None
	return lower_value


def _header_value(headers: Mapping[str, str], name: str) -> str:
	for key, value in headers.items():
		if key.lower() == name.lower():
			return str(value)
	return ""


def _mapping_get(mapping: Mapping[str, Any], *keys: str) -> Any:
	for key in keys:
		if key in mapping:
			return mapping[key]
	for actual_key, value in mapping.items():
		actual_key_str = str(actual_key)
		if any(actual_key_str.lower() == key.lower() for key in keys):
			return value
	return None


def _merge_partial_transcript(current: str, delta: str) -> str:
	clean_current = " ".join(str(current or "").split())
	clean_delta = " ".join(str(delta or "").split())
	if not clean_delta:
		return clean_current
	if not clean_current:
		return clean_delta
	if clean_delta.startswith(clean_current):
		return clean_delta
	if clean_current.endswith(clean_delta):
		return clean_current
	return f"{clean_current} {clean_delta}".strip()


def _transcribe_phone_pcm(pcm_audio: bytes) -> str:
	try:
		return transcribe_audio(
			_wav_bytes_from_pcm(pcm_audio),
			filename="phone-call.wav",
			mime_type="audio/wav",
		)
	except EmptyTranscriptError:
		return ""
	except TranscriptionError:
		raise


def _wav_bytes_from_pcm(pcm_audio: bytes) -> bytes:
	buffer = io.BytesIO()
	with wave.open(buffer, "wb") as wav:
		wav.setnchannels(VOICE_CALL_TTS_CHANNELS)
		wav.setsampwidth(VOICE_CALL_TTS_SAMPLE_WIDTH_BYTES)
		wav.setframerate(VOICE_CALL_TTS_SAMPLE_RATE_HZ)
		wav.writeframes(pcm_audio)
	return buffer.getvalue()


def _pcm_duration_seconds(pcm_audio: bytes) -> float:
	return _pcm_byte_count_duration_seconds(len(pcm_audio))


def _pcm_byte_count_duration_seconds(byte_count: int) -> float:
	frame_bytes = VOICE_CALL_TTS_CHANNELS * VOICE_CALL_TTS_SAMPLE_WIDTH_BYTES
	if frame_bytes <= 0:
		return 0.0
	return byte_count / frame_bytes / VOICE_CALL_TTS_SAMPLE_RATE_HZ


def _pcm_energy(pcm_audio: bytes) -> float:
	# Runs twice per 20 ms frame (receiver observation plus utterance handling),
	# so it uses numpy rather than a per-sample Python loop.
	sample_count = len(pcm_audio) // 2
	if sample_count == 0:
		return 0.0
	samples = np.frombuffer(pcm_audio[: sample_count * 2], dtype="<i2")
	normalized = samples.astype(np.float64) / 32768.0
	return float(math.sqrt(float(np.mean(normalized * normalized))))


async def _iter_tts_pcm_chunks(text: str):
	chunk_queue: queue.Queue[bytes | BaseException | None] = queue.Queue(maxsize=32)
	cancel_event = threading.Event()

	def _produce() -> None:
		try:
			for chunk in stream_speech_pcm_chunks(text):
				if cancel_event.is_set():
					break
				_put_tts_queue_item(chunk_queue, chunk, cancel_event)
		except BaseException as exc:  # propagate to the async consumer
			_put_tts_queue_item(chunk_queue, exc, cancel_event)
		finally:
			_put_tts_queue_item(chunk_queue, None, cancel_event)

	threading.Thread(target=_produce, name="caris-phone-tts", daemon=True).start()
	try:
		while True:
			try:
				item = await asyncio.to_thread(chunk_queue.get, True, 0.1)
			except queue.Empty:
				if cancel_event.is_set():
					break
				continue
			if item is None:
				break
			if isinstance(item, BaseException):
				raise item
			yield item
	finally:
		_cancel_tts_queue_stream(chunk_queue, cancel_event)


async def _iter_tts_pcm_frames(text: str):
	buffer = bytearray()
	async for chunk in _iter_tts_pcm_chunks(text):
		buffer.extend(chunk)
		while len(buffer) >= CALL_AUDIO_FRAME_BYTES:
			frame = bytes(buffer[:CALL_AUDIO_FRAME_BYTES])
			del buffer[:CALL_AUDIO_FRAME_BYTES]
			yield frame
	if buffer:
		# ACS media streaming is frame-oriented. Pad the final partial frame with
		# silence so every outbound message uses the same 20 ms PCM cadence.
		buffer.extend(b"\x00" * (CALL_AUDIO_FRAME_BYTES - len(buffer)))
		yield bytes(buffer)


class _TTSFramePrefetch:
	"""Start one bounded phrase producer and expose its first ACS-sized frame."""

	def __init__(self, text: str) -> None:
		self._frames = _iter_tts_pcm_frames(text)
		self._first_task: asyncio.Task[bytes] = asyncio.create_task(anext(self._frames))
		self._first_taken = False

	async def first_frame(self) -> bytes | None:
		if self._first_taken:
			raise RuntimeError("prefetched TTS first frame was already consumed")
		self._first_taken = True
		try:
			return await self._first_task
		except StopAsyncIteration:
			return None

	async def remaining_frames(self):
		async for frame in self._frames:
			yield frame

	async def close(self) -> None:
		if not self._first_task.done():
			self._first_task.cancel()
		with contextlib.suppress(asyncio.CancelledError, StopAsyncIteration, Exception):
			await self._first_task
		with contextlib.suppress(Exception):
			await self._frames.aclose()


def _put_tts_queue_item(
	chunk_queue: queue.Queue[bytes | BaseException | None],
	item: bytes | BaseException | None,
	cancel_event: threading.Event,
) -> None:
	while not cancel_event.is_set():
		try:
			chunk_queue.put(item, timeout=0.1)
			return
		except queue.Full:
			continue


def _cancel_tts_queue_stream(
	chunk_queue: queue.Queue[bytes | BaseException | None],
	cancel_event: threading.Event,
) -> None:
	"""Cancel production and wake a worker blocked in the executor-side get."""
	cancel_event.set()
	# Cancelling ``asyncio.to_thread`` does not stop its underlying function.
	# The sentinel releases an empty-queue waiter immediately; the bounded get
	# timeout remains a backstop when a producer filled the queue concurrently.
	with contextlib.suppress(queue.Full):
		chunk_queue.put_nowait(None)


def _iter_spoken_phrase_groups(text: str) -> Iterable[tuple[str, int]]:
	"""Yield sentence-aligned TTS groups with their end offsets in ``text``.

	ASCII sentences split only at terminator runs followed by whitespace or the
	end of the text, so decimals such as "1.5" and dotted abbreviations inside a
	word run stay in one piece. Fullwidth CJK terminators split without a
	whitespace requirement because CJK writing puts no space after a sentence,
	so language-matched spoken responses keep sentence-aligned grouping and
	barge-in offsets. Consecutive sentences are packed up to
	SPOKEN_PHRASE_GROUP_MAX_CHARS per TTS request to limit inter-request silence
	while keeping delivered-prefix tracking sentence-aligned.
	"""
	boundaries: list[int] = []
	for match in re.finditer(r"[.!?;:]+(?=\s|$)|[。！？；：]+", text):
		end = match.end()
		while end < len(text) and text[end].isspace():
			end += 1
		boundaries.append(end)
	if not boundaries or boundaries[-1] < len(text):
		boundaries.append(len(text))
	group_start = 0
	previous_boundary = 0
	for boundary in boundaries:
		if (
			previous_boundary > group_start
			and boundary - group_start > SPOKEN_PHRASE_GROUP_MAX_CHARS
		):
			phrase = text[group_start:previous_boundary].strip()
			if phrase:
				yield phrase, previous_boundary
			group_start = previous_boundary
		previous_boundary = boundary
	phrase = text[group_start:previous_boundary].strip()
	if phrase:
		yield phrase, previous_boundary


def _usage_details(response: LLMStructuredResponse) -> dict[str, Any] | None:
	return response.usage.as_details() if response.usage is not None else None


def _log_phone_event(level: str, event: str, details: Mapping[str, Any]) -> None:
	try_write_rag_log(
		level,  # type: ignore[arg-type]
		event,
		details,
		source=__name__,
	)
	console_details: dict[str, Any] = {
		"event": event,
		"caris_version": CARIS_VERSION,
	}
	for key in sorted(_PHONE_CONSOLE_DETAIL_KEYS):
		value = details.get(key)
		if isinstance(value, float) and not math.isfinite(value):
			continue
		if isinstance(value, (str, int, float, bool)) or (
			value is None and key in details
		):
			console_details[key] = value
	try:
		logger.log(
			getattr(logging, level.upper(), logging.INFO),
			"ACS event %s",
			json.dumps(console_details, sort_keys=True, separators=(",", ":")),
		)
	except Exception:
		# Operational logging must never change a live call's control flow.
		pass


def _read_bool_env(env_var: str, default: bool) -> bool:
	raw_value = os.environ.get(env_var)
	if raw_value is None or not raw_value.strip():
		return default
	normalized = raw_value.strip().lower()
	if normalized in {"1", "true", "yes", "on"}:
		return True
	if normalized in {"0", "false", "no", "off"}:
		return False
	raise PhoneConfigurationError(f"{env_var} must be true or false")


def _read_positive_float_env(env_var: str, default: float) -> float:
	raw_value = os.environ.get(env_var)
	if raw_value is None or not raw_value.strip():
		return default
	try:
		value = float(raw_value)
	except ValueError as exc:
		raise PhoneConfigurationError(f"{env_var} must be a number") from exc
	if not math.isfinite(value) or value <= 0:
		raise PhoneConfigurationError(
			f"{env_var} must be a finite number greater than 0"
		)
	return value


def _read_nonnegative_int_env(env_var: str, default: int) -> int:
	raw_value = os.environ.get(env_var)
	if raw_value is None or not raw_value.strip():
		return default
	try:
		value = int(raw_value)
	except ValueError as exc:
		raise PhoneConfigurationError(f"{env_var} must be an integer") from exc
	if value < 0:
		raise PhoneConfigurationError(f"{env_var} must be at least 0")
	return value


def _voice_simple_chat_timeout_seconds() -> float:
	raw_value = os.environ.get(VOICE_SIMPLE_CHAT_TIMEOUT_SECONDS_ENV)
	if raw_value is None or not raw_value.strip():
		return VOICE_SIMPLE_CHAT_TIMEOUT_SECONDS_DEFAULT
	try:
		seconds = float(raw_value)
	except ValueError:
		return VOICE_SIMPLE_CHAT_TIMEOUT_SECONDS_DEFAULT
	return (
		seconds
		if math.isfinite(seconds) and seconds > 0
		else VOICE_SIMPLE_CHAT_TIMEOUT_SECONDS_DEFAULT
	)


def _is_hex_id(value: str | None) -> bool:
	return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


_VOICE_GATE_INSTRUCTIONS = (
	"Decide whether a phone caller has completed a formulated utterance. "
	"Use only the supplied transcript and durations; do not invent unheard "
	"words, acoustic cues, prior speech, or tool activity. Base the state and "
	"any clarifying prompt only on the evidence actually supplied. "
	"The transcript may be in any language; judge utterance completeness by "
	"meaning, the same way in any language. "
	"Be patient with pauses and slow speech. If the caller is clearly still "
	"forming the utterance, return incomplete with an empty clarifying_prompt so "
	"CARIS does not interrupt. Use unclear only when a brief prompt would help "
	"the caller know CARIS is still listening. Keep any clarifying_prompt to one "
	"short spoken sentence."
)

_VOICE_GATE_SCHEMA = {
	"type": "object",
	"additionalProperties": False,
	"properties": {
		"state": {"type": "string", "enum": ["complete", "incomplete", "unclear"]},
		"clarifying_prompt": {"type": "string"},
	},
	"required": ["state", "clarifying_prompt"],
}

_VOICE_CONSENT_INSTRUCTIONS = (
	"Classify a phone caller's response to CARIS asking for consent to continue "
	"a non-personalized call after being told that CARIS will process call audio "
	"to transcribe and answer them and may store the transcript. Return accept "
	"only when the caller clearly agrees to continue in context, including "
	"natural short affirmations such as sure, okay, or go ahead. Return decline "
	"only when the caller clearly refuses or asks to stop. Return unknown for "
	"medical questions, unrelated speech, or ambiguous responses that should be "
	"clarified. The supplied caller transcript is the sole evidence of consent; "
	"do not infer agreement from cooperation, continued speaking, the prompt "
	"context, or any words that are not present."
)

_VOICE_CONSENT_SCHEMA = {
	"type": "object",
	"additionalProperties": False,
	"properties": {
		"decision": {"type": "string", "enum": ["accept", "decline", "unknown"]},
	},
	"required": ["decision"],
}

_VOICE_RESPONSE_INSTRUCTIONS = (
	"Adapt CARIS' canonical Markdown response for phone delivery. The canonical "
	"response is the sole authority for facts, instructions, warnings, "
	"uncertainty, corrections, source or tool status, contact details, and "
	"questions; the transcript and metadata counts do not authorize additions. "
	"Rephrase and shorten only. Do not add medical facts, source claims, phone "
	"numbers, timelines, instructions, or claims about retrieval/tool activity "
	"that are not in the canonical response. "
	"Preserve urgent safety guidance and any statement that a concern was "
	"flagged for human review, as well as material uncertainty, source limits, "
	"and corrections. Remove Markdown, citations, image markers, "
	"reference lists, and UI-only text, and reword anything that depends on "
	"seeing something into plain spoken language. Prefer short sentences that "
	"are easy to follow by ear, and keep routine answers brief enough to hear "
	"without fatigue. Keep at most one question from the canonical response, "
	"placed at the very end of the spoken text; do not invent a new question. "
	"Write spoken_text in the same language as the canonical response; never "
	"translate the response into a different language. Set the monitoring fields "
	"from the spoken_text actually produced, not from what you intended to "
	"preserve or omit."
)

_VOICE_RESPONSE_SCHEMA = {
	"type": "object",
	"additionalProperties": False,
	"properties": {
		"spoken_text": {"type": "string"},
		"preserved_safety_warning": {"type": "boolean"},
		"omitted_details": {"type": "array", "items": {"type": "string"}},
		"needs_followup_prompt": {"type": "boolean"},
	},
	"required": [
		"spoken_text",
		"preserved_safety_warning",
		"omitted_details",
		"needs_followup_prompt",
	],
}
