import asyncio
import base64
import hashlib
import json
import threading
import time
from types import SimpleNamespace

import numpy as np

import backend.realtime_transcription as realtime_transcription
from psycopg import sql
import pytest
from websockets.exceptions import ConnectionClosedError

import backend.phone_calls as phone_calls
from backend.auth import create_user, record_user_data_consent
from backend.llm import LLMStructuredResponse
from backend.phone_calls import (
	PhoneCallService,
	VoiceCallSession,
	acs_incoming_call_context_digest,
	build_acs_audio_message,
	build_acs_stop_audio_message,
	delete_user_phone_number,
	list_user_phone_numbers,
	mask_phone_number,
	normalize_phone_number,
	parse_acs_media_message,
	phone_number_digest,
	sign_media_token,
	start_phone_number_link,
	validate_media_token,
	verify_phone_link_code,
)
from backend.rag import (
	ObservabilityTableNames,
	RagTableNames,
	connect_rag,
	drop_observability_schema,
	drop_rag_schema,
	initialize_observability_schema,
)
from backend.realtime_transcription import OpenAIRealtimeTranscriptionSession


TEST_TABLES = RagTableNames(
	documents="test_phone_rag_documents",
	document_chunks="test_phone_rag_document_chunks",
	document_chunk_embeddings="test_phone_rag_document_chunk_embeddings",
	pdf_visual_assets="test_phone_pdf_visual_assets",
	rag_logs="test_phone_rag_logs",
)
TEST_OBSERVABILITY_TABLES = ObservabilityTableNames(
	users="test_phone_users",
	user_profiles="test_phone_user_profiles",
	user_emails="test_phone_user_emails",
	user_onboarding="test_phone_user_onboarding",
	fast_track_users="test_phone_fast_track_users",
	user_data_consents="test_phone_user_data_consents",
	user_phone_numbers="test_phone_user_phone_numbers",
	phone_number_link_attempts="test_phone_number_link_attempts",
	user_global_memories="test_phone_user_global_memories",
	user_personal_memories="test_phone_user_personal_memories",
	simple_chats="test_phone_simple_chats",
	simple_chat_titles="test_phone_simple_chat_titles",
	simple_chat_summaries="test_phone_simple_chat_summaries",
	simple_chat_visible_messages="test_phone_simple_chat_visible_messages",
	chat_turn_observations="test_phone_chat_turn_observations",
	chat_tool_call_observations="test_phone_chat_tool_call_observations",
	chat_rag_retrieval_observations="test_phone_chat_rag_retrieval_observations",
	chat_rag_retrieval_chunks="test_phone_chat_rag_retrieval_chunks",
	chat_turn_citations="test_phone_chat_turn_citations",
	chat_response_claims="test_phone_chat_response_claims",
	chat_response_claim_citations="test_phone_chat_response_claim_citations",
	chat_turn_notes="test_phone_chat_turn_notes",
	chat_turn_evaluations="test_phone_chat_turn_evaluations",
	chat_turn_themes="test_phone_chat_turn_themes",
	chat_turn_escalations="test_phone_chat_turn_escalations",
	voice_call_sessions="test_phone_voice_call_sessions",
	voice_call_turns="test_phone_voice_call_turns",
	admin_dashboard_preferences="test_phone_admin_dashboard_preferences",
)


def test_default_call_automation_client_has_finite_transport_bounds(
	monkeypatch,
) -> None:
	import azure.communication.callautomation as callautomation

	calls = []
	for env_var in (
		"CARIS_ACS_CONNECTION_TIMEOUT_SECONDS",
		"CARIS_ACS_READ_TIMEOUT_SECONDS",
		"CARIS_ACS_RETRY_TOTAL",
	):
		monkeypatch.delenv(env_var, raising=False)

	class FakeCallAutomationClient:
		@classmethod
		def from_connection_string(cls, connection_string, **kwargs):
			calls.append((connection_string, kwargs))
			return cls()

	monkeypatch.setattr(
		callautomation,
		"CallAutomationClient",
		FakeCallAutomationClient,
	)
	monkeypatch.setenv(
		"CARIS_ACS_CONNECTION_STRING",
		"endpoint=https://example.invalid/;accesskey=test",
	)
	service = PhoneCallService(voice_enabled=False)

	client = service._default_call_automation_client()  # noqa: SLF001

	assert isinstance(client, FakeCallAutomationClient)
	assert calls == [
		(
			"endpoint=https://example.invalid/;accesskey=test",
			{
				"connection_timeout": 30.0,
				"read_timeout": 120.0,
				"retry_total": 3,
			},
		)
	]


def test_default_call_automation_client_rejects_nonfinite_timeout(
	monkeypatch,
) -> None:
	monkeypatch.setenv(
		"CARIS_ACS_CONNECTION_STRING",
		"endpoint=https://example.invalid/;accesskey=test",
	)
	monkeypatch.setenv("CARIS_ACS_READ_TIMEOUT_SECONDS", "inf")
	service = PhoneCallService(voice_enabled=False)

	with pytest.raises(phone_calls.PhoneConfigurationError, match="finite number"):
		service._default_call_automation_client()  # noqa: SLF001


def test_voice_simple_chat_timeout_is_generous_and_never_nonfinite(
	monkeypatch,
) -> None:
	monkeypatch.delenv("CARIS_VOICE_SIMPLE_CHAT_TIMEOUT_SECONDS", raising=False)
	assert phone_calls._voice_simple_chat_timeout_seconds() == 600.0  # noqa: SLF001

	monkeypatch.setenv("CARIS_VOICE_SIMPLE_CHAT_TIMEOUT_SECONDS", "inf")
	assert phone_calls._voice_simple_chat_timeout_seconds() == 600.0  # noqa: SLF001

	monkeypatch.setenv("CARIS_VOICE_SIMPLE_CHAT_TIMEOUT_SECONDS", "420")
	assert phone_calls._voice_simple_chat_timeout_seconds() == 420.0  # noqa: SLF001


def test_parsed_acs_audio_does_not_retain_duplicate_base64_payload() -> None:
	audio = b"\x01\x02" * 20
	message = parse_acs_media_message(build_acs_audio_message(audio))

	assert message.audio == audio
	assert not hasattr(message, "raw")


def _pcm_frame(amplitude: int, *, samples: int = 480) -> bytes:
	return amplitude.to_bytes(2, byteorder="little", signed=True) * samples


async def _async_noop() -> None:
	return None


async def _finalize_and_wait_for_speculation(
	media_session: phone_calls.VoiceMediaSession,
) -> None:
	await media_session._maybe_finalize_utterance(pressed_completion_key=False)
	tasks = tuple(media_session.background_turn_speculation_tasks)
	if tasks:
		await asyncio.gather(*tasks)


def _voice_session(
	*,
	link_status: str = "unlinked",
	consent_status: str = "pending",
	user_id: str | None = None,
	caller_phone_digest: str | None = None,
	details: dict | None = None,
) -> VoiceCallSession:
	return VoiceCallSession(
		voice_call_id="a" * 64,
		user_id=user_id,
		chat_id="b" * 64,
		phone_id=None,
		caller_phone_digest=caller_phone_digest,
		caller_phone_mask="***-***-1234" if caller_phone_digest else None,
		status="media_connected",
		link_status=link_status,
		consent_status=consent_status,
		details=details or {},
	)


def test_waiting_sound_asset_matches_phone_pcm_contract() -> None:
	audio = phone_calls.load_waiting_sound_pcm()

	assert audio
	assert len(audio) % phone_calls.CALL_AUDIO_FRAME_BYTES == 0
	assert phone_calls._pcm_byte_count_duration_seconds(len(audio)) == pytest.approx(
		70.84
	)


def test_phone_number_linking_stores_digest_and_mask_only() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		user = create_user(
			"phoneuser",
			"correct horse battery staple",
			"user",
			TEST_OBSERVABILITY_TABLES,
		)
		attempt = start_phone_number_link(
			user.user_id,
			"(416) 555-1234",
			TEST_OBSERVABILITY_TABLES,
		)
		assert len(attempt.verification_code) == 6
		assert attempt.phone_number_mask == "***-***-1234"

		with connect_rag() as conn, conn.transaction():
			row = conn.execute(
				sql.SQL(
					"""
					SELECT phone_number_digest, phone_number_mask, code_hash
					FROM {}
					"""
				).format(sql.Identifier(TEST_OBSERVABILITY_TABLES.phone_number_link_attempts))
			).fetchone()
		assert row is not None
		assert row[0] == phone_number_digest("+14165551234")
		assert row[1] == "***-***-1234"
		assert row[2] != attempt.verification_code

		linked = verify_phone_link_code(
			"+1 416 555 1234",
			attempt.verification_code,
			TEST_OBSERVABILITY_TABLES,
		)
		assert linked is not None
		assert linked.user_id == user.user_id
		assert linked.phone_number_mask == "***-***-1234"
		assert [phone.phone_id for phone in list_user_phone_numbers(user.user_id, TEST_OBSERVABILITY_TABLES)] == [linked.phone_id]
		assert delete_user_phone_number(user.user_id, linked.phone_id, TEST_OBSERVABILITY_TABLES)
		assert list_user_phone_numbers(user.user_id, TEST_OBSERVABILITY_TABLES) == ()
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_phone_number_linking_does_not_rebind_existing_number() -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		first_user = create_user(
			"phoneone",
			"correct horse battery staple",
			"user",
			TEST_OBSERVABILITY_TABLES,
		)
		second_user = create_user(
			"phonetwo",
			"correct horse battery staple",
			"user",
			TEST_OBSERVABILITY_TABLES,
		)

		first_attempt = start_phone_number_link(
			first_user.user_id,
			"(416) 555-1234",
			TEST_OBSERVABILITY_TABLES,
		)
		first_link = verify_phone_link_code(
			"+1 416 555 1234",
			first_attempt.verification_code,
			TEST_OBSERVABILITY_TABLES,
		)
		assert first_link is not None
		assert first_link.user_id == first_user.user_id

		second_attempt = start_phone_number_link(
			second_user.user_id,
			"(416) 555-1234",
			TEST_OBSERVABILITY_TABLES,
		)
		assert (
			verify_phone_link_code(
				"+1 416 555 1234",
				second_attempt.verification_code,
				TEST_OBSERVABILITY_TABLES,
			)
			is None
		)

		assert list_user_phone_numbers(second_user.user_id, TEST_OBSERVABILITY_TABLES) == ()
		remaining = list_user_phone_numbers(first_user.user_id, TEST_OBSERVABILITY_TABLES)
		assert len(remaining) == 1
		assert remaining[0].phone_id == first_link.phone_id
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_phone_number_normalization_masking_and_media_token() -> None:
	normalized = normalize_phone_number("416-555-1234")
	assert normalized == "+14165551234"
	assert mask_phone_number(normalized) == "***-***-1234"
	token = sign_media_token("a" * 64, secret="test-secret", issued_at=1_000)
	assert validate_media_token(
		token,
		secret="test-secret",
		max_age_seconds=10_000_000_000,
	) == "a" * 64


def test_acs_media_messages_round_trip_audio_and_dtmf() -> None:
	audio = b"\x01\x02\x03\x04"
	message = build_acs_audio_message(audio)
	decoded = json.loads(message)
	assert decoded["Kind"] == "AudioData"
	assert base64.b64decode(decoded["AudioData"]["Data"]) == audio
	assert decoded["StopAudio"] is None
	assert json.loads(build_acs_stop_audio_message()) == {
		"Kind": "StopAudio",
		"AudioData": None,
		"StopAudio": {},
	}

	parsed = parse_acs_media_message(
		{
			"kind": "AudioData",
			"audioData": {
				"data": base64.b64encode(audio).decode("ascii"),
				"silent": True,
			},
		}
	)
	assert parsed.audio == audio
	assert parsed.silent is True
	assert (
		parse_acs_media_message({"kind": "DtmfData", "dtmfData": {"data": "#"}}).dtmf_tone
		== "#"
	)
	assert (
		parse_acs_media_message({"Kind": "DtmfData", "DtmfData": {"Data": "1"}}).dtmf_tone
		== "1"
	)


def test_event_grid_validation_response() -> None:
	service = PhoneCallService(tables=TEST_OBSERVABILITY_TABLES, voice_enabled=False)
	body, status = service.handle_event_grid_request(
		[
			{
				"eventType": "Microsoft.EventGrid.SubscriptionValidationEvent",
				"data": {"validationCode": "abc123"},
			}
		]
	)
	assert status == 200
	assert body == {"validationResponse": "abc123"}


def test_incoming_call_answers_with_pcm24_media_options(monkeypatch) -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		create_user(
			"caller",
			"correct horse battery staple",
			"user",
			TEST_OBSERVABILITY_TABLES,
		)
		seen = {}

		class FakeCallClient:
			def answer_call(self, incoming_call_context, callback_url, **kwargs):
				seen["incoming_call_context"] = incoming_call_context
				seen["callback_url"] = callback_url
				seen["media_streaming"] = kwargs["media_streaming"]
				return SimpleNamespace(
					call_connection_id="conn-1",
					server_call_id="server-1",
				)

		monkeypatch.setenv("CARIS_ACS_CALLBACK_URL", "https://example.test/acs/callback")
		monkeypatch.setenv("CARIS_ACS_MEDIA_WS_URL", "wss://example.test/acs/media")
		service = PhoneCallService(
			tables=TEST_OBSERVABILITY_TABLES,
			voice_enabled=True,
			media_token_secret="secret",
			call_automation_client_factory=lambda: FakeCallClient(),
		)
		result = service.answer_incoming_call(
			{
				"eventType": "Microsoft.Communication.IncomingCall",
				"id": "event-1",
				"data": {
					"incomingCallContext": "ctx",
					"from": {"phoneNumber": {"value": "+14165551234"}},
					"correlationId": "corr-1",
				},
			}
		)
		assert result["status"] == "answered"
		assert seen["incoming_call_context"] == "ctx"
		assert seen["callback_url"] == "https://example.test/acs/callback"
		media = seen["media_streaming"]
		assert getattr(media.audio_format, "value", media.audio_format) == "pcm24KMono"
		assert media.enable_bidirectional is True
		assert media.enable_dtmf_tones is True
		assert media.transport_url.startswith("wss://example.test/acs/media?")
		with connect_rag() as conn, conn.transaction():
			session_row = conn.execute(
				sql.SQL(
					"""
					SELECT chat_id, consent_status, acs_event_id,
						acs_incoming_call_context, acs_incoming_call_context_hash
					FROM {}
					WHERE voice_call_id = %s
					"""
				).format(sql.Identifier(TEST_OBSERVABILITY_TABLES.voice_call_sessions)),
				(result["voice_call_id"],),
			).fetchone()
			assert session_row == (
				result["chat_id"],
				"pending",
				"event-1",
				"ctx",
				acs_incoming_call_context_digest("ctx"),
			)
			chat_row = conn.execute(
				sql.SQL("SELECT user_id FROM {} WHERE chat_id = %s").format(
					sql.Identifier(TEST_OBSERVABILITY_TABLES.simple_chats)
				),
				(result["chat_id"],),
			).fetchone()
			assert chat_row == (None,)
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_incoming_call_subject_with_raw_number_is_not_persisted(monkeypatch) -> None:
	# Event Grid IncomingCall subjects embed raw caller/recipient numbers.
	# Phone numbers must never be persisted in plaintext, so the session may
	# keep only a digest of the subject, and a missing correlationId must not
	# fall back to storing the subject in acs_correlation_id.
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)

		class FakeCallClient:
			def answer_call(self, incoming_call_context, callback_url, **kwargs):
				return SimpleNamespace(
					call_connection_id="conn-subject",
					server_call_id="server-subject",
				)

		monkeypatch.setenv("CARIS_ACS_CALLBACK_URL", "https://example.test/acs/callback")
		monkeypatch.setenv("CARIS_ACS_MEDIA_WS_URL", "wss://example.test/acs/media")
		service = PhoneCallService(
			tables=TEST_OBSERVABILITY_TABLES,
			voice_enabled=True,
			media_token_secret="secret",
			call_automation_client_factory=lambda: FakeCallClient(),
		)
		subject = "/caller/4:+14165551234/recipient/4:+14165556789"
		result = service.answer_incoming_call(
			{
				"eventType": "Microsoft.Communication.IncomingCall",
				"id": "event-subject",
				"subject": subject,
				"data": {
					"incomingCallContext": "ctx-subject",
					"from": {"phoneNumber": {"value": "+14165551234"}},
					# correlationId deliberately absent to exercise the fallback.
				},
			}
		)
		assert result["status"] == "answered"
		with connect_rag() as conn, conn.transaction():
			row = conn.execute(
				sql.SQL(
					"""
					SELECT acs_correlation_id, details
					FROM {}
					WHERE voice_call_id = %s
					"""
				).format(sql.Identifier(TEST_OBSERVABILITY_TABLES.voice_call_sessions)),
				(result["voice_call_id"],),
			).fetchone()
			assert row is not None
			acs_correlation_id, details = row
			assert acs_correlation_id is None
			assert details["subject_sha3_256"] == hashlib.sha3_256(
				subject.encode("utf-8")
			).hexdigest()
			assert "+14165551234" not in json.dumps(details)
			assert "+14165556789" not in json.dumps(details)
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_linked_call_requires_current_account_consent(monkeypatch) -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		user = create_user(
			"linkedcaller",
			"correct horse battery staple",
			"user",
			TEST_OBSERVABILITY_TABLES,
		)
		attempt = start_phone_number_link(
			user.user_id,
			"+1 416 555 1234",
			TEST_OBSERVABILITY_TABLES,
		)
		linked = verify_phone_link_code(
			"+1 416 555 1234",
			attempt.verification_code,
			TEST_OBSERVABILITY_TABLES,
		)
		assert linked is not None

		class FakeCallClient:
			def answer_call(self, incoming_call_context, callback_url, **kwargs):
				return SimpleNamespace(
					call_connection_id=f"conn-{incoming_call_context}",
					server_call_id=f"server-{incoming_call_context}",
				)

		monkeypatch.setenv("CARIS_ACS_CALLBACK_URL", "https://example.test/acs/callback")
		monkeypatch.setenv("CARIS_ACS_MEDIA_WS_URL", "wss://example.test/acs/media")
		service = PhoneCallService(
			tables=TEST_OBSERVABILITY_TABLES,
			voice_enabled=True,
			media_token_secret="secret",
			call_automation_client_factory=lambda: FakeCallClient(),
		)

		stale_consent_result = service.answer_incoming_call(
			{
				"eventType": "Microsoft.Communication.IncomingCall",
				"id": "event-stale-consent",
				"data": {
					"incomingCallContext": "ctx-stale-consent",
					"from": {"phoneNumber": {"value": "+14165551234"}},
				},
			}
		)
		with connect_rag() as conn, conn.transaction():
			stale_row = conn.execute(
				sql.SQL(
					"""
					SELECT user_id, phone_id, link_status, consent_status,
						details->>'linked_account_requires_current_consent'
					FROM {}
					WHERE voice_call_id = %s
					"""
				).format(sql.Identifier(TEST_OBSERVABILITY_TABLES.voice_call_sessions)),
				(stale_consent_result["voice_call_id"],),
			).fetchone()
			stale_chat_row = conn.execute(
				sql.SQL("SELECT user_id FROM {} WHERE chat_id = %s").format(
					sql.Identifier(TEST_OBSERVABILITY_TABLES.simple_chats)
				),
				(stale_consent_result["chat_id"],),
			).fetchone()
		assert stale_row == (None, None, "unlinked", "pending", "true")
		assert stale_chat_row == (None,)

		record_user_data_consent(user.user_id, TEST_OBSERVABILITY_TABLES)
		current_consent_result = service.answer_incoming_call(
			{
				"eventType": "Microsoft.Communication.IncomingCall",
				"id": "event-current-consent",
				"data": {
					"incomingCallContext": "ctx-current-consent",
					"from": {"phoneNumber": {"value": "+14165551234"}},
				},
			}
		)
		with connect_rag() as conn, conn.transaction():
			current_row = conn.execute(
				sql.SQL(
					"""
					SELECT user_id, phone_id, link_status, consent_status
					FROM {}
					WHERE voice_call_id = %s
					"""
				).format(sql.Identifier(TEST_OBSERVABILITY_TABLES.voice_call_sessions)),
				(current_consent_result["voice_call_id"],),
			).fetchone()
			current_chat_row = conn.execute(
				sql.SQL("SELECT user_id FROM {} WHERE chat_id = %s").format(
					sql.Identifier(TEST_OBSERVABILITY_TABLES.simple_chats)
				),
				(current_consent_result["chat_id"],),
			).fetchone()
		assert current_row == (user.user_id, linked.phone_id, "linked", "account")
		assert current_chat_row == (user.user_id,)
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_linked_initial_greeting_uses_first_name(monkeypatch) -> None:
	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("no playback expected")

	def fake_get_user_profile(user_id, tables):
		assert user_id == "c" * 64
		return SimpleNamespace(first_name=" Evan ", last_name="Example")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(tables=TEST_OBSERVABILITY_TABLES),
		FakeWebSocket(),
		_voice_session(
			link_status="linked",
			consent_status="account",
			user_id="c" * 64,
		),
	)
	monkeypatch.setattr(phone_calls, "get_user_profile", fake_get_user_profile)

	greeting = asyncio.run(media_session._initial_greeting())

	assert greeting == (
		"Hello, Evan. Welcome back to CARIS. This is not an emergency line, so "
		"please call 911 instead if this is an emergency. Feel free to speak in "
		"any language. How can CARIS help you?"
	)


def test_unlinked_initial_greeting_discloses_consent_before_chat() -> None:
	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("no playback expected")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(tables=TEST_OBSERVABILITY_TABLES),
		FakeWebSocket(),
		_voice_session(),
	)

	greeting = asyncio.run(media_session._initial_greeting())

	assert greeting.startswith("Hello, welcome to CARIS.")
	assert "not linked to a CARIS account" in greeting
	assert "process this call audio to transcribe and answer you" in greeting
	assert "may store the transcript" in greeting
	assert "enter your verification code followed by pound" in greeting
	assert "Otherwise, to continue to chat with CARIS" in greeting
	assert "Feel free to speak in any language." not in greeting
	assert greeting.index("enter your verification code") < greeting.index("Otherwise")
	assert "1 then pound" not in greeting


def test_incoming_call_duplicate_event_reuses_existing_session(monkeypatch) -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		seen = {"answer_count": 0}

		class FakeCallClient:
			def answer_call(self, incoming_call_context, callback_url, **kwargs):
				seen["answer_count"] += 1
				return SimpleNamespace(
					call_connection_id="conn-1",
					server_call_id="server-1",
				)

		monkeypatch.setenv("CARIS_ACS_CALLBACK_URL", "https://example.test/acs/callback")
		monkeypatch.setenv("CARIS_ACS_MEDIA_WS_URL", "wss://example.test/acs/media")
		service = PhoneCallService(
			tables=TEST_OBSERVABILITY_TABLES,
			voice_enabled=True,
			media_token_secret="secret",
			call_automation_client_factory=lambda: FakeCallClient(),
		)
		event = {
			"eventType": "Microsoft.Communication.IncomingCall",
			"id": "event-duplicate",
			"data": {
				"incomingCallContext": "ctx-duplicate",
				"from": {"phoneNumber": {"value": "+14165551234"}},
				"correlationId": "corr-duplicate",
			},
		}

		first = service.answer_incoming_call(event)
		second = service.answer_incoming_call(event)

		assert seen["answer_count"] == 1
		assert second["duplicate"] is True
		assert second["voice_call_id"] == first["voice_call_id"]
		assert second["chat_id"] == first["chat_id"]
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_incoming_call_duplicate_large_context_uses_hash_idempotency(monkeypatch) -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		seen = {"answer_count": 0}

		class FakeCallClient:
			def answer_call(self, incoming_call_context, callback_url, **kwargs):
				seen["answer_count"] += 1
				return SimpleNamespace(
					call_connection_id="conn-large-context",
					server_call_id="server-large-context",
				)

		monkeypatch.setenv("CARIS_ACS_CALLBACK_URL", "https://example.test/acs/callback")
		monkeypatch.setenv("CARIS_ACS_MEDIA_WS_URL", "wss://example.test/acs/media")
		service = PhoneCallService(
			tables=TEST_OBSERVABILITY_TABLES,
			voice_enabled=True,
			media_token_secret="secret",
			call_automation_client_factory=lambda: FakeCallClient(),
		)
		large_context = "ctx-" + ("x" * 12_000)
		first = service.answer_incoming_call(
			{
				"eventType": "Microsoft.Communication.IncomingCall",
				"id": "event-large-context-1",
				"data": {
					"incomingCallContext": large_context,
					"from": {"phoneNumber": {"value": "+14165551234"}},
					"correlationId": "corr-large-context",
				},
			}
		)
		second = service.answer_incoming_call(
			{
				"eventType": "Microsoft.Communication.IncomingCall",
				"id": "event-large-context-2",
				"data": {
					"incomingCallContext": large_context,
					"from": {"phoneNumber": {"value": "+14165551234"}},
					"correlationId": "corr-large-context",
				},
			}
		)

		assert seen["answer_count"] == 1
		assert second["duplicate"] is True
		assert second["voice_call_id"] == first["voice_call_id"]
		with connect_rag() as conn, conn.transaction():
			row = conn.execute(
				sql.SQL(
					"""
					SELECT length(acs_incoming_call_context),
						acs_incoming_call_context_hash
					FROM {}
					WHERE voice_call_id = %s
					"""
				).format(sql.Identifier(TEST_OBSERVABILITY_TABLES.voice_call_sessions)),
				(first["voice_call_id"],),
			).fetchone()
		assert row == (
			len(large_context),
			acs_incoming_call_context_digest(large_context),
		)
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_incoming_call_failed_answer_retries_existing_session(monkeypatch) -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		seen = {"answer_count": 0}

		class FakeCallClient:
			def answer_call(self, incoming_call_context, callback_url, **kwargs):
				seen["answer_count"] += 1
				if seen["answer_count"] == 1:
					raise RuntimeError("temporary ACS failure")
				return SimpleNamespace(
					call_connection_id="conn-retry",
					server_call_id="server-retry",
				)

		monkeypatch.setenv("CARIS_ACS_CALLBACK_URL", "https://example.test/acs/callback")
		monkeypatch.setenv("CARIS_ACS_MEDIA_WS_URL", "wss://example.test/acs/media")
		service = PhoneCallService(
			tables=TEST_OBSERVABILITY_TABLES,
			voice_enabled=True,
			media_token_secret="secret",
			call_automation_client_factory=lambda: FakeCallClient(),
		)
		event = {
			"eventType": "Microsoft.Communication.IncomingCall",
			"id": "event-retry-after-failure",
			"data": {
				"incomingCallContext": "ctx-retry-after-failure",
				"from": {"phoneNumber": {"value": "+14165551234"}},
			},
		}

		with pytest.raises(RuntimeError, match="temporary ACS failure"):
			service.answer_incoming_call(event)
		with connect_rag() as conn, conn.transaction():
			failed_row = conn.execute(
				sql.SQL("SELECT voice_call_id, chat_id, status FROM {}").format(
					sql.Identifier(TEST_OBSERVABILITY_TABLES.voice_call_sessions)
				)
			).fetchone()

		second = service.answer_incoming_call(event)

		assert seen["answer_count"] == 2
		assert second["status"] == "answered"
		assert second["voice_call_id"] == failed_row[0]
		assert second["chat_id"] == failed_row[1]
		assert failed_row[2] == "failed"
		with connect_rag() as conn, conn.transaction():
			row = conn.execute(
				sql.SQL(
					"""
					SELECT status, ended_at, details->>'acs_answer_retry'
					FROM {}
					WHERE voice_call_id = %s
					"""
				).format(sql.Identifier(TEST_OBSERVABILITY_TABLES.voice_call_sessions)),
				(second["voice_call_id"],),
			).fetchone()
		assert row == ("answered", None, "true")
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_incoming_call_pre_answer_setup_failure_can_retry(monkeypatch) -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		seen = {"answer_count": 0}

		class FakeCallClient:
			def answer_call(self, incoming_call_context, callback_url, **kwargs):
				seen["answer_count"] += 1
				return SimpleNamespace(
					call_connection_id="conn-after-config-fix",
					server_call_id="server-after-config-fix",
				)

		monkeypatch.setenv("CARIS_ACS_CALLBACK_URL", "https://example.test/acs/callback")
		monkeypatch.delenv("CARIS_ACS_MEDIA_WS_URL", raising=False)
		service = PhoneCallService(
			tables=TEST_OBSERVABILITY_TABLES,
			voice_enabled=True,
			media_token_secret="secret",
			call_automation_client_factory=lambda: FakeCallClient(),
		)
		event = {
			"eventType": "Microsoft.Communication.IncomingCall",
			"id": "event-pre-answer-config",
			"data": {
				"incomingCallContext": "ctx-pre-answer-config",
				"from": {"phoneNumber": {"value": "+14165551234"}},
			},
		}

		with pytest.raises(phone_calls.PhoneConfigurationError):
			service.answer_incoming_call(event)
		assert seen["answer_count"] == 0
		with connect_rag() as conn, conn.transaction():
			failed_row = conn.execute(
				sql.SQL(
					"""
					SELECT voice_call_id, chat_id, status, ended_at IS NOT NULL
					FROM {}
					"""
				).format(
					sql.Identifier(TEST_OBSERVABILITY_TABLES.voice_call_sessions)
				)
			).fetchone()
		assert failed_row is not None
		assert failed_row[2:] == ("failed", True)

		monkeypatch.setenv("CARIS_ACS_MEDIA_WS_URL", "wss://example.test/acs/media")
		retry_result = service.answer_incoming_call(event)

		assert seen["answer_count"] == 1
		assert retry_result["status"] == "answered"
		assert retry_result["voice_call_id"] == failed_row[0]
		assert retry_result["chat_id"] == failed_row[1]
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_acs_callback_can_match_operation_context(monkeypatch) -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)

		class FakeCallClient:
			def answer_call(self, incoming_call_context, callback_url, **kwargs):
				return SimpleNamespace()

		monkeypatch.setenv("CARIS_ACS_CALLBACK_URL", "https://example.test/acs/callback")
		monkeypatch.setenv("CARIS_ACS_MEDIA_WS_URL", "wss://example.test/acs/media")
		monkeypatch.setenv("CARIS_ACS_WEBHOOK_AUTH_REQUIRED", "false")
		service = PhoneCallService(
			tables=TEST_OBSERVABILITY_TABLES,
			voice_enabled=True,
			media_token_secret="secret",
			call_automation_client_factory=lambda: FakeCallClient(),
		)
		result = service.answer_incoming_call(
			{
				"eventType": "Microsoft.Communication.IncomingCall",
				"id": "event-operation-context",
				"data": {
					"incomingCallContext": "ctx-operation-context",
					"from": {"phoneNumber": {"value": "+14165551234"}},
				},
			}
		)

		body, status = service.handle_acs_callback_request(
			{
				"type": "Microsoft.Communication.CallConnected",
				"data": {"operationContext": result["voice_call_id"]},
			}
		)

		assert (body, status) == ({"status": "ok"}, 200)
		with connect_rag() as conn, conn.transaction():
			row = conn.execute(
				sql.SQL("SELECT status FROM {} WHERE voice_call_id = %s").format(
					sql.Identifier(TEST_OBSERVABILITY_TABLES.voice_call_sessions)
				),
				(result["voice_call_id"],),
			).fetchone()
		assert row == ("active",)
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_acs_audience_match_accepts_azure_resource_id_casing() -> None:
	expected = (
		"/subscriptions/sub/resourceGroups/caris-rg/providers/"
		"Microsoft.Communication/communicationServices/caris-acs"
	)
	actual = (
		"/subscriptions/sub/resourcegroups/caris-rg/providers/"
		"microsoft.communication/communicationservices/caris-acs"
	)

	assert phone_calls._acs_audience_matches(actual, (expected,))
	assert not phone_calls._acs_audience_matches("https://example.test", (expected,))


def test_acs_audience_match_accepts_communication_endpoint_url() -> None:
	expected = "https://caris-acs.canada.communication.azure.com/"
	actual = "https://CARIS-ACS.canada.communication.azure.com"

	assert phone_calls._acs_audience_matches(actual, (expected,))
	assert not phone_calls._acs_audience_matches("https://example.test", (expected,))
	assert not phone_calls._acs_audience_matches(
		"https://caris-acs.canada.communication.azure.com/extra",
		(expected,),
	)


def test_expected_acs_audiences_include_call_automation_service_audience(
	monkeypatch,
) -> None:
	monkeypatch.setenv(
		"CARIS_ACS_RESOURCE_ID",
		(
			"/subscriptions/sub/resourceGroups/caris-rg/providers/"
			"Microsoft.Communication/communicationServices/caris-acs"
		),
	)
	monkeypatch.delenv("CARIS_ACS_CONNECTION_STRING", raising=False)

	assert phone_calls.ACS_CALL_AUTOMATION_SERVICE_AUDIENCE in (
		phone_calls._expected_acs_audiences()
	)


def test_acs_jwt_validation_accepts_authentication_header(monkeypatch) -> None:
	expected_audience = (
		"/subscriptions/sub/resourceGroups/caris-rg/providers/"
		"Microsoft.Communication/communicationServices/caris-acs"
	)
	seen = {}

	class FakeJwksClient:
		def get_signing_key_from_jwt(self, token):
			seen["token"] = token
			return SimpleNamespace(key="fake-key")

	def fake_decode(token, key, *, algorithms, issuer, leeway, options):
		seen.update(
			{
				"decode_token": token,
				"key": key,
				"algorithms": algorithms,
				"issuer": issuer,
				"leeway": leeway,
				"options": options,
			}
		)
		return {"aud": expected_audience.lower()}

	monkeypatch.setenv("CARIS_ACS_RESOURCE_ID", expected_audience)
	monkeypatch.setattr(phone_calls, "_acs_jwks_client", lambda: FakeJwksClient())
	monkeypatch.setattr(phone_calls.jwt, "decode", fake_decode)

	decoded = phone_calls.validate_acs_jwt_headers(
		{"Authentication": "Bearer header-token"}
	)

	assert decoded == {"aud": expected_audience.lower()}
	assert seen["token"] == "header-token"
	assert seen["decode_token"] == "header-token"
	assert seen["key"] == "fake-key"
	assert seen["options"] == {"verify_aud": False}


def test_acs_jwt_validation_accepts_connection_string_endpoint_audience(monkeypatch) -> None:
	expected_endpoint = "https://caris-acs.canada.communication.azure.com/"
	seen = {}

	class FakeJwksClient:
		def get_signing_key_from_jwt(self, token):
			seen["token"] = token
			return SimpleNamespace(key="fake-key")

	def fake_decode(token, key, *, algorithms, issuer, leeway, options):
		seen["decode_token"] = token
		return {"aud": expected_endpoint.rstrip("/")}

	monkeypatch.delenv("CARIS_ACS_RESOURCE_ID", raising=False)
	monkeypatch.setenv(
		"CARIS_ACS_CONNECTION_STRING",
		f"endpoint={expected_endpoint};accesskey=fake",
	)
	monkeypatch.setattr(phone_calls, "_acs_jwks_client", lambda: FakeJwksClient())
	monkeypatch.setattr(phone_calls.jwt, "decode", fake_decode)

	decoded = phone_calls.validate_acs_jwt_headers(
		{"Authorization": "Bearer endpoint-token"}
	)

	assert decoded == {"aud": expected_endpoint.rstrip("/")}
	assert seen["token"] == "endpoint-token"
	assert seen["decode_token"] == "endpoint-token"


def test_incoming_call_answer_failure_marks_session_failed(monkeypatch) -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)

		class FailingCallClient:
			def answer_call(self, incoming_call_context, callback_url, **kwargs):
				raise RuntimeError("provider unavailable")

		monkeypatch.setenv("CARIS_ACS_CALLBACK_URL", "https://example.test/acs/callback")
		monkeypatch.setenv("CARIS_ACS_MEDIA_WS_URL", "wss://example.test/acs/media")
		service = PhoneCallService(
			tables=TEST_OBSERVABILITY_TABLES,
			voice_enabled=True,
			media_token_secret="secret",
			call_automation_client_factory=lambda: FailingCallClient(),
		)
		with pytest.raises(RuntimeError):
			service.answer_incoming_call(
				{
					"eventType": "Microsoft.Communication.IncomingCall",
					"id": "event-1",
					"data": {
						"incomingCallContext": "ctx",
						"from": {"phoneNumber": {"value": "+14165551234"}},
					},
				}
			)
		with connect_rag() as conn, conn.transaction():
			row = conn.execute(
				sql.SQL("SELECT status, ended_at IS NOT NULL, details FROM {}").format(
					sql.Identifier(TEST_OBSERVABILITY_TABLES.voice_call_sessions)
				)
			).fetchone()
		assert row is not None
		assert row[0] == "failed"
		assert row[1] is True
		assert row[2]["acs_answer_failed"] is True
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_stale_incoming_call_context_is_handled_without_raising(monkeypatch) -> None:
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)

		class StaleContextError(Exception):
			error = SimpleNamespace(
				code="8523",
				message="Incoming Call Context is invalid.",
			)

		class StaleContextCallClient:
			def answer_call(self, incoming_call_context, callback_url, **kwargs):
				raise StaleContextError()

		monkeypatch.setenv("CARIS_ACS_CALLBACK_URL", "https://example.test/acs/callback")
		monkeypatch.setenv("CARIS_ACS_MEDIA_WS_URL", "wss://example.test/acs/media")
		service = PhoneCallService(
			tables=TEST_OBSERVABILITY_TABLES,
			voice_enabled=True,
			media_token_secret="secret",
			call_automation_client_factory=lambda: StaleContextCallClient(),
		)
		result = service.answer_incoming_call(
			{
				"eventType": "Microsoft.Communication.IncomingCall",
				"id": "event-stale",
				"data": {
					"incomingCallContext": "ctx-stale",
					"from": {"phoneNumber": {"value": "+14165551234"}},
				},
			}
		)

		assert result["status"] == "stale_incoming_call_context"
		assert result["stale"] is True
		with connect_rag() as conn, conn.transaction():
			row = conn.execute(
				sql.SQL("SELECT status, ended_at IS NOT NULL, details FROM {}").format(
					sql.Identifier(TEST_OBSERVABILITY_TABLES.voice_call_sessions)
				)
			).fetchone()
		assert row is not None
		assert row[0] == "failed"
		assert row[1] is True
		assert row[2]["acs_answer_failed"] is True
		assert row[2]["acs_answer_stale_incoming_context"] is True
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_unlinked_consent_classifier_uses_voice_llm_gate(monkeypatch) -> None:
	calls = []

	def fake_generate(**kwargs):
		calls.append(kwargs)
		return LLMStructuredResponse(output_text='{"decision":"accept"}')

	monkeypatch.setattr(phone_calls, "generate_structured_llm_response", fake_generate)

	safety_identifier = "safety-id"
	assert (
		phone_calls.classify_unlinked_consent(
			"no problem, go ahead",
			safety_identifier=safety_identifier,
		)
		== "accept"
	)
	assert calls[0]["tier"] == "voice_control"
	assert calls[0]["schema_name"] == "voice_unlinked_consent_gate"
	assert calls[0]["safety_identifier"] == safety_identifier
	assert json.loads(calls[0]["input"])["caller_transcript"] == "no problem, go ahead"


def test_voice_media_session_uses_account_or_call_safety_identifier() -> None:
	service = SimpleNamespace()
	websocket = SimpleNamespace()
	unlinked = phone_calls.VoiceMediaSession(service, websocket, _voice_session())
	linked = phone_calls.VoiceMediaSession(
		service,
		websocket,
		_voice_session(
			link_status="linked",
			consent_status="account",
			user_id="u" * 64,
		),
	)

	assert unlinked._openai_safety_identifier() == (  # noqa: SLF001
		phone_calls.hashed_safety_identifier("voice_call", "a" * 64)
	)
	assert linked._openai_safety_identifier() == (  # noqa: SLF001
		phone_calls.hashed_safety_identifier("user", "u" * 64)
	)


def test_phone_event_console_summary_excludes_sensitive_details(
	monkeypatch,
	caplog,
) -> None:
	persisted = []

	def fake_write(level, event, details, *, source):
		persisted.append((level, event, details, source))

	monkeypatch.setattr(phone_calls, "try_write_rag_log", fake_write)
	caplog.set_level("INFO", logger=phone_calls.__name__)
	details = {
		"voice_call_id": "a" * 64,
		"status": "active",
		"decision": "accept",
		"transcript": {"mode": "plaintext", "text": "I consent"},
		"caller_phone_mask": "***-***-1234",
		"acs_incoming_call_context": "provider-secret-context",
	}

	phone_calls._log_phone_event(  # noqa: SLF001
		"INFO",
		"voice_call.test_event",
		details,
	)

	assert persisted == [
		("INFO", "voice_call.test_event", details, phone_calls.__name__)
	]
	message = caplog.records[-1].getMessage()
	assert message.startswith("ACS event ")
	assert '"event":"voice_call.test_event"' in message
	assert '"status":"active"' in message
	assert '"decision":"accept"' in message
	assert '"voice_call_id":"' + "a" * 64 + '"' in message
	assert "I consent" not in message
	assert "***-***-1234" not in message
	assert "provider-secret-context" not in message


def test_repeated_acceptance_still_gets_audible_consent_confirmation(
	monkeypatch,
) -> None:
	updates = []
	events = []
	spoken = []

	def fake_update(voice_call_id, **kwargs):
		updates.append((voice_call_id, kwargs))

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(update_voice_call_session=fake_update),
		SimpleNamespace(),
		_voice_session(consent_status="pending"),
	)
	media_session.interrupt_requested.set()

	def fake_classify(_transcript):
		# Model the caller repeating "I consent" while classification is pending.
		media_session.received_speech_sequence += 1
		return "accept"

	async def fake_speak(text, **kwargs):
		assert media_session.mandatory_prompt_in_progress is True
		assert media_session.interrupt_requested.is_set() is False
		# Model another repeat while the acknowledgement itself is playing.
		media_session.received_speech_sequence += 1
		spoken.append((text, kwargs))
		return text, phone_calls.PlaybackResult(
			delivered_chars=len(text),
			interrupted=False,
			delivered_text=text,
		)

	media_session._speak_with_tts_retry = fake_speak
	monkeypatch.setattr(phone_calls, "classify_unlinked_consent", fake_classify)
	monkeypatch.setattr(
		phone_calls,
		"_log_phone_event",
		lambda level, event, details: events.append((level, event, details)),
	)

	asyncio.run(
		media_session._handle_unlinked_consent_response(
			"I consent",
			response_generation_speech_sequence=0,
		)
	)

	assert media_session.session.consent_status == "spoken"
	assert media_session.mandatory_prompt_in_progress is False
	assert media_session.consent_repeat_ignore_through_speech_sequence == 2
	assert updates == [
		(
			"a" * 64,
			{
				"consent_status": "spoken",
				"details": {
					"unlinked_consent": "spoken",
					"consent_input": "spoken",
				},
			},
		)
	]
	assert spoken == [
		(
			"Thank you. Feel free to speak in any language. How can CARIS help you?",
			{"waiting_task": None},
		)
	]
	assert events == [
		(
			"INFO",
			"voice_call.consent_classified",
			{"voice_call_id": "a" * 64, "decision": "accept"},
		),
		(
			"INFO",
			"voice_call.consent_accepted",
			{"voice_call_id": "a" * 64, "consent_status": "spoken"},
		)
	]


def test_queued_consent_repeat_is_not_submitted_as_a_chat_turn(monkeypatch) -> None:
	events = []
	classify_calls = []

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		SimpleNamespace(),
		_voice_session(consent_status="spoken"),
	)
	media_session.consent_repeat_ignore_through_speech_sequence = 2

	def fake_classify(transcript):
		classify_calls.append(transcript)
		return "accept"

	monkeypatch.setattr(phone_calls, "classify_unlinked_consent", fake_classify)
	monkeypatch.setattr(
		phone_calls,
		"_log_phone_event",
		lambda level, event, details: events.append((level, event, details)),
	)

	async def check_repeat_and_later_question():
		await media_session._handle_final_transcript_inner(  # noqa: SLF001
			"I consent",
			waiting_task=None,
			response_generation_speech_sequence=2,
		)
		media_session.consent_repeat_ignore_through_speech_sequence = 2
		assert not await media_session._ignore_queued_consent_repeat(  # noqa: SLF001
			"What should I do today?",
			response_generation_speech_sequence=3,
		)

	asyncio.run(check_repeat_and_later_question())

	assert classify_calls == ["I consent"]
	assert media_session.consent_repeat_ignore_through_speech_sequence is None
	assert events == [
		(
			"INFO",
			"voice_call.consent_repeat_ignored",
			{"voice_call_id": "a" * 64, "decision": "accept"},
		)
	]


def test_new_speech_during_consent_decline_keeps_call_pending(monkeypatch) -> None:
	def fail_update(*args, **kwargs):
		raise AssertionError("a stale decline must not update the call session")

	class FakeWebSocket:
		async def close(self):
			raise AssertionError("a stale decline must not close the call")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(update_voice_call_session=fail_update),
		FakeWebSocket(),
		_voice_session(consent_status="pending"),
	)

	def fake_classify(transcript):
		media_session.received_speech_sequence += 1
		return "decline"

	async def fail_speak(*args, **kwargs):
		raise AssertionError("a stale decline must not speak over resumed speech")

	media_session._speak_with_tts_retry = fail_speak
	monkeypatch.setattr(phone_calls, "classify_unlinked_consent", fake_classify)
	monkeypatch.setattr(phone_calls, "_log_phone_event", lambda *args: None)

	asyncio.run(
		media_session._handle_unlinked_consent_response(
			"No",
			response_generation_speech_sequence=0,
		)
	)

	assert media_session.session.consent_status == "pending"


def test_new_speech_during_consent_decline_persistence_restores_pending(
	monkeypatch,
) -> None:
	updates = []

	class FakeWebSocket:
		async def close(self):
			raise AssertionError("a superseded decline must not close the call")

	media_session = None

	def fake_update(voice_call_id, **kwargs):
		updates.append((voice_call_id, kwargs))
		if kwargs.get("consent_status") == "declined":
			assert media_session is not None
			media_session.received_speech_sequence += 1

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(update_voice_call_session=fake_update),
		FakeWebSocket(),
		_voice_session(consent_status="pending"),
	)

	async def fake_speak(text, **kwargs):
		return text, phone_calls.PlaybackResult(
			delivered_chars=len(text),
			interrupted=False,
			delivered_text=text,
			pcm_bytes_sent=phone_calls.CALL_AUDIO_FRAME_BYTES,
		)

	media_session._speak_with_tts_retry = fake_speak
	monkeypatch.setattr(phone_calls, "classify_unlinked_consent", lambda _: "decline")
	monkeypatch.setattr(phone_calls, "_log_phone_event", lambda *args: None)

	asyncio.run(
		media_session._handle_unlinked_consent_response(
			"No",
			response_generation_speech_sequence=0,
		)
	)

	assert media_session.session.consent_status == "pending"
	assert updates == [
		(
			"a" * 64,
			{
				"consent_status": "declined",
				"status": "ending",
				"details": {"unlinked_consent": "declined"},
			},
		),
		(
			"a" * 64,
			{
				"consent_status": "pending",
				"status": "media_connected",
				"details": {
					"unlinked_consent": "pending",
					"decline_superseded_by_new_speech": True,
				},
			},
		),
	]


def test_barge_in_during_consent_decline_prompt_keeps_call_pending(
	monkeypatch,
) -> None:
	def fail_update(*args, **kwargs):
		raise AssertionError("an interrupted decline must not be persisted")

	class FakeWebSocket:
		async def close(self):
			raise AssertionError("an interrupted decline must not close the call")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(update_voice_call_session=fail_update),
		FakeWebSocket(),
		_voice_session(consent_status="pending"),
	)

	async def fake_speak(text, **kwargs):
		return text, phone_calls.PlaybackResult(
			delivered_chars=0,
			interrupted=True,
			delivered_text="",
		)

	media_session._speak_with_tts_retry = fake_speak
	monkeypatch.setattr(phone_calls, "classify_unlinked_consent", lambda _: "decline")
	monkeypatch.setattr(phone_calls, "_log_phone_event", lambda *args: None)

	asyncio.run(
		media_session._handle_unlinked_consent_response(
			"No",
			response_generation_speech_sequence=0,
		)
	)

	assert media_session.session.consent_status == "pending"


def test_pending_unlinked_bad_dtmf_code_speaks_mismatch() -> None:
	spoken = []

	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("fake _speak should handle playback")

	async def fake_speak(text):
		spoken.append(text)
		return phone_calls.PlaybackResult(
			delivered_chars=len(text),
			interrupted=False,
			delivered_text=text,
		)

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(
			tables=phone_calls.DEFAULT_OBSERVABILITY_TABLES,
			update_voice_call_session=lambda *args, **kwargs: None,
		),
		FakeWebSocket(),
		_voice_session(caller_phone_digest="a" * 64),
	)
	media_session._speak = fake_speak

	async def run_digits():
		await media_session._handle_dtmf("1")
		await media_session._handle_dtmf("2")
		await media_session._handle_dtmf("#")

	asyncio.run(run_digits())

	assert media_session.dtmf_digits == ""
	assert spoken == ["That verification code did not match or has expired."]


def test_pending_unlinked_one_pound_is_not_consent() -> None:
	verification_codes = []

	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("no playback expected")

	async def fake_verify(code):
		verification_codes.append(code)

	async def fail_grant(details):
		raise AssertionError("1# must not grant spoken consent")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(),
	)
	media_session._try_verify_pending_link = fake_verify
	media_session._grant_unlinked_consent = fail_grant

	async def run_digits():
		await media_session._handle_dtmf("1")
		await media_session._handle_dtmf("#")

	asyncio.run(run_digits())

	assert media_session.dtmf_digits == ""
	assert verification_codes == ["1"]


def test_unlinked_post_consent_pound_finalizes_instead_of_verifying(monkeypatch) -> None:
	finalize_calls = []

	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("no playback expected")

	async def fake_finalize(*, pressed_completion_key):
		finalize_calls.append(pressed_completion_key)

	async def fail_verify(code):
		raise AssertionError("post-consent DTMF must not trigger link verification")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(consent_status="spoken"),
	)
	media_session._maybe_finalize_utterance = fake_finalize
	media_session._try_verify_pending_link = fail_verify

	async def run_digits():
		await media_session._handle_dtmf("5")
		await media_session._handle_dtmf("#")

	asyncio.run(run_digits())

	assert media_session.dtmf_digits == ""
	assert finalize_calls == [True]


def test_speak_with_tts_retry_uses_short_fallback() -> None:
	speak_calls = []

	class FakeWebSocket:
		async def close(self):
			raise AssertionError("fallback succeeds, so the socket should stay open")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(
			update_voice_call_session=lambda *args, **kwargs: None,
		),
		FakeWebSocket(),
		_voice_session(consent_status="spoken"),
	)

	async def fake_speak(text):
		speak_calls.append(text)
		if len(speak_calls) == 1:
			raise RuntimeError("tts failed")
		return phone_calls.PlaybackResult(
			delivered_chars=len(text),
			interrupted=False,
			delivered_text=text,
		)

	media_session._speak = fake_speak

	result = asyncio.run(
		media_session._speak_with_tts_retry("full answer", fallback_text="short apology")
	)

	assert result is not None
	spoken_text, playback = result
	assert spoken_text == "short apology"
	assert playback.delivered_text == "short apology"
	assert speak_calls == ["full answer", "short apology"]


def test_final_transcript_adapter_failure_persists_spoken_fallback(monkeypatch) -> None:
	inserted = {}
	spoken = []
	simple_chat_call = {}

	class FakeSimpleChat:
		def handle_user_message(self, *args, **kwargs):
			simple_chat_call["args"] = args
			simple_chat_call["kwargs"] = kwargs
			return SimpleNamespace(
				response="Canonical response with $cite{c1}.",
				tool_iterations=2,
				turn_id="c" * 64,
				escalation_count=0,
				citation_count=1,
			)

	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("fake _speak_with_tts_retry should handle playback")

	def fake_insert_voice_call_turn(**kwargs):
		inserted.update(kwargs)

	async def fake_play_waiting_sound():
		return None

	async def fake_speak_with_tts_retry(text, **kwargs):
		spoken.append(text)
		return text, phone_calls.PlaybackResult(
			delivered_chars=len(text),
			interrupted=False,
			delivered_text=text,
		)

	def fail_adapter(**kwargs):
		raise RuntimeError("adapter failed")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(
			simple_chat_service=FakeSimpleChat(),
			insert_voice_call_turn=fake_insert_voice_call_turn,
		),
		FakeWebSocket(),
		_voice_session(consent_status="spoken"),
	)
	media_session._play_waiting_sound = fake_play_waiting_sound
	media_session._speak_with_tts_retry = fake_speak_with_tts_retry
	monkeypatch.setattr(phone_calls, "adapt_spoken_response", fail_adapter)

	asyncio.run(media_session._handle_final_transcript("What soap should I use?"))

	assert simple_chat_call["kwargs"]["via_stt"] is False
	assert simple_chat_call["kwargs"]["deadline_at"] > time.time()
	assert simple_chat_call["kwargs"]["safety_identifier"] == (
		phone_calls.hashed_safety_identifier("voice_call", "a" * 64)
	)
	assert (
		phone_calls.PHONE_USER_MESSAGE_CAVEAT
		in simple_chat_call["kwargs"]["model_context_prefix"]
	)
	assert "trouble preparing that answer for phone playback" in spoken[0]
	assert inserted["spoken_response"] == spoken[0]
	assert inserted["details"]["spoken_adapter_failed"] is True
	assert inserted["turn_id"] == "c" * 64


def test_final_transcript_simple_chat_failure_speaks_apology(monkeypatch) -> None:
	events = []
	spoken = []
	spoken_kwargs = []

	class FailingSimpleChat:
		def handle_user_message(self, *args, **kwargs):
			raise RuntimeError("chat failed")

	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("fake _speak_with_tts_retry should handle playback")

	async def fake_play_waiting_sound():
		return None

	async def fake_speak_with_tts_retry(text, **kwargs):
		spoken.append(text)
		spoken_kwargs.append(kwargs)
		return text, phone_calls.PlaybackResult(
			delivered_chars=len(text),
			interrupted=False,
			delivered_text=text,
		)

	def fake_log(level, event, details):
		events.append((level, event, details))

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(simple_chat_service=FailingSimpleChat()),
		FakeWebSocket(),
		_voice_session(consent_status="spoken"),
	)
	media_session._play_waiting_sound = fake_play_waiting_sound
	media_session._speak_with_tts_retry = fake_speak_with_tts_retry
	monkeypatch.setattr(phone_calls, "_log_phone_event", fake_log)

	asyncio.run(media_session._handle_final_transcript("What soap should I use?"))

	assert "could not complete that answer by phone" in spoken[0]
	assert spoken_kwargs[0]["response_generation_speech_sequence"] == 0
	assert events[0][1] == "voice_call.simple_chat_failed"
	assert events[0][2]["transcript"]["sha3_256"]


def test_spoken_response_adapter_uses_voice_response_tier(monkeypatch) -> None:
	calls = []

	def fake_generate(**kwargs):
		calls.append(kwargs)
		return LLMStructuredResponse(
			output_text=json.dumps(
				{
					"spoken_text": "Call your care team if symptoms worsen.",
					"preserved_safety_warning": True,
					"omitted_details": ["references"],
					"needs_followup_prompt": False,
				}
			)
		)

	monkeypatch.setattr(phone_calls, "generate_structured_llm_response", fake_generate)
	adapted = phone_calls.adapt_spoken_response(
		canonical_response="**Call your care team** if symptoms worsen. $cite{c1}",
		final_user_transcript="My knee is red.",
		citation_count=1,
	)
	assert adapted.spoken_text == "Call your care team if symptoms worsen."
	assert adapted.preserved_safety_warning is True
	assert calls[0]["tier"] == "voice_response"


def test_phone_prompts_cover_voice_only_modality() -> None:
	# The per-turn caveat is the only channel that tells the canonical
	# SimpleChat turn it is speaking to a voice-only caller, so it must carry
	# the no-visuals contract while still allowing grounding-side inspection.
	caveat = phone_calls.PHONE_USER_MESSAGE_CAVEAT
	assert "voice-only phone conversation" in caveat
	assert "do not show or offer images" in caveat
	assert "inspect rendered pages and images yourself" in caveat
	assert "single question at the very end" in caveat

	adapter_instructions = phone_calls._VOICE_RESPONSE_INSTRUCTIONS  # noqa: SLF001
	assert "sole authority" in adapter_instructions
	assert "metadata counts do not authorize additions" in adapter_instructions
	assert "Rephrase and shorten only" in adapter_instructions
	# Escalations are internal, so the adapter has nothing to preserve about them;
	# what a caller must still hear intact is the contact point they were given.
	assert "contact details the caller is told to use" in adapter_instructions
	assert "flagged" not in adapter_instructions
	assert "material uncertainty" in adapter_instructions
	assert "source limits" in adapter_instructions
	assert "from the spoken_text actually produced" in adapter_instructions
	assert "short sentences" in adapter_instructions
	assert "at most one question" in adapter_instructions
	assert "very end" in adapter_instructions
	assert "do not invent a new question" in adapter_instructions
	assert (
		"Write spoken_text in the same language as the canonical response"
		in adapter_instructions
	)

	gate_instructions = phone_calls._VOICE_GATE_INSTRUCTIONS  # noqa: SLF001
	assert "Use only the supplied transcript and durations" in gate_instructions
	assert "do not invent unheard words" in gate_instructions
	assert "only on the evidence actually supplied" in gate_instructions
	assert "The transcript may be in any language" in gate_instructions
	assert "judge utterance completeness by meaning" in gate_instructions

	consent_instructions = phone_calls._VOICE_CONSENT_INSTRUCTIONS  # noqa: SLF001
	assert "sole evidence of consent" in consent_instructions
	assert "do not infer agreement from cooperation" in consent_instructions


def test_realtime_transcription_session_configures_phone_pcm(monkeypatch) -> None:
	sent_payloads = []

	class FakeConnection:
		async def send(self, payload):
			sent_payloads.append(payload)

		async def recv(self):
			return {
				"type": "conversation.item.input_audio_transcription.delta",
				"delta": "hello",
				"item_id": "item_current",
			}

	class FakeManager:
		def __init__(self):
			self.connection = FakeConnection()

		async def __aenter__(self):
			return self.connection

		async def __aexit__(self, exc_type, exc, tb):
			return None

	class FakeRealtime:
		def __init__(self):
			self.connect_kwargs = None

		def connect(self, **kwargs):
			self.connect_kwargs = kwargs
			return FakeManager()

	fake_realtime = FakeRealtime()
	fake_client = SimpleNamespace(realtime=fake_realtime)
	monkeypatch.setattr(
		realtime_transcription,
		"get_async_openai_client",
		lambda: fake_client,
	)

	async def run_session():
		async with OpenAIRealtimeTranscriptionSession(
			safety_identifier="hashed-safety-id"
		) as session:
			await session.send_audio(b"\x01\x02")
			await session.commit_audio()
			delta = await session.receive_delta()
			await session.clear_audio()
			return delta

	delta = asyncio.run(run_session())

	assert fake_realtime.connect_kwargs == {
		"extra_query": {"intent": "transcription"},
		"extra_headers": {"OpenAI-Safety-Identifier": "hashed-safety-id"},
	}
	assert sent_payloads[0] == {
		"type": "session.update",
		"session": {
			"type": "transcription",
			"audio": {
				"input": {
					"format": {"type": "audio/pcm", "rate": 24000},
					"transcription": {"model": "gpt-realtime-whisper"},
					"turn_detection": None,
				},
			},
		},
	}
	assert sent_payloads[1]["type"] == "input_audio_buffer.append"
	assert sent_payloads[1]["audio"] == "AQI="
	assert sent_payloads[2] == {"type": "input_audio_buffer.commit"}
	assert sent_payloads[3] == {"type": "input_audio_buffer.clear"}
	assert delta is not None
	assert delta.text == "hello"
	assert delta.item_id == "item_current"


def test_realtime_parser_preserves_empty_completion_event() -> None:
	delta = realtime_transcription._parse_realtime_transcript_event(
		{
			"type": "conversation.item.input_audio_transcription.completed",
			"item_id": "item_silent",
			"transcript": "",
		}
	)

	assert delta is not None
	assert delta.text == ""
	assert delta.item_id == "item_silent"
	assert delta.final is True


def test_realtime_parser_preserves_committed_item_order() -> None:
	delta = realtime_transcription._parse_realtime_transcript_event(
		{
			"type": "input_audio_buffer.committed",
			"item_id": "item_two",
			"previous_item_id": "item_one",
		}
	)

	assert delta is not None
	assert delta.item_id == "item_two"
	assert delta.previous_item_id == "item_one"
	assert delta.committed is True


def test_realtime_connection_open_overlaps_initial_greeting(monkeypatch) -> None:
	events = []
	safety_identifiers = []
	open_started = asyncio.Event()
	allow_open_to_finish = asyncio.Event()

	class FakeRealtimeSession:
		def __init__(self, *, safety_identifier):
			safety_identifiers.append(safety_identifier)

		async def __aenter__(self):
			events.append("realtime_open_started")
			open_started.set()
			await allow_open_to_finish.wait()
			events.append("realtime_open_finished")
			return self

		async def __aexit__(self, exc_type, exc, traceback):
			events.append("realtime_closed")

	class FakeWebSocket:
		def __aiter__(self):
			return self

		async def __anext__(self):
			raise StopAsyncIteration

	service = SimpleNamespace(
		update_voice_call_session=lambda *args, **kwargs: None,
		next_voice_turn_idx=lambda *args, **kwargs: 0,
	)
	media_session = phone_calls.VoiceMediaSession(
		service,
		FakeWebSocket(),
		_voice_session(consent_status="account"),
	)

	async def fake_speak_with_tts_retry(text, **kwargs):
		assert media_session.mandatory_prompt_in_progress is True
		events.append("greeting_started")
		await open_started.wait()
		events.append("greeting_finished")
		allow_open_to_finish.set()
		return text, phone_calls.PlaybackResult(
			delivered_chars=len(text),
			interrupted=False,
			delivered_text=text,
		)

	media_session._speak_with_tts_retry = fake_speak_with_tts_retry
	monkeypatch.setattr(
		phone_calls,
		"OpenAIRealtimeTranscriptionSession",
		FakeRealtimeSession,
	)
	monkeypatch.setattr(phone_calls, "_log_phone_event", lambda *args: None)

	asyncio.run(media_session.run())

	assert events == [
		"greeting_started",
		"realtime_open_started",
		"greeting_finished",
		"realtime_open_finished",
		"realtime_closed",
	]
	assert safety_identifiers == [
		phone_calls.hashed_safety_identifier("voice_call", "a" * 64)
	]
	assert media_session.mandatory_prompt_in_progress is False


def test_mandatory_prompt_ignores_barge_in_audio() -> None:
	sent = []

	class FakeWebSocket:
		async def send(self, message):
			sent.append(message)

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(consent_status="pending"),
	)
	media_session.speaking = True
	media_session.mandatory_prompt_in_progress = True
	message = phone_calls.AcsMediaMessage(
		kind="audio",
		audio=b"\x01\x00" * (phone_calls.CALL_AUDIO_FRAME_BYTES // 2),
	)

	async def observe_barge_in_audio():
		for _ in range(phone_calls.CALLER_BARGE_IN_FRAME_COUNT + 1):
			await media_session._maybe_interrupt_playback(
				message,
				energy=phone_calls.CALLER_BARGE_IN_ENERGY_THRESHOLD + 0.01,
			)

	asyncio.run(observe_barge_in_audio())

	assert media_session.interrupt_requested.is_set() is False
	assert media_session.barge_in_candidate_frames == 0
	assert sent == []


def test_realtime_connection_manager_requires_async_client() -> None:
	# Regression guard for the client wiring: the sync client's realtime
	# connection manager cannot be entered from async code, so the session must
	# come from get_async_openai_client. connect() is lazy, so no network I/O.
	from openai import AsyncOpenAI, OpenAI

	sync_manager = OpenAI(api_key="test-key-not-used").realtime.connect(model="m")
	async_manager = AsyncOpenAI(api_key="test-key-not-used").realtime.connect(model="m")

	assert not hasattr(sync_manager, "__aenter__")
	assert hasattr(async_manager, "__aenter__")


def test_realtime_transcription_live_session_opens_and_commits() -> None:
	"""Live smoke test: the realtime transcription session must actually open.

	This exercises the real AsyncOpenAI realtime WebSocket (consistent with the
	repository's live-by-default OpenAI coverage) so a client/API contract
	mismatch cannot silently degrade every phone call to fallback-only STT.
	"""
	rng = np.random.default_rng(seed=7)
	noise = (rng.standard_normal(int(24_000 * 0.6)) * 500.0).astype("<i2")

	async def run_live() -> bool:
		async with OpenAIRealtimeTranscriptionSession() as session:
			await session.send_audio(noise.tobytes())
			await session.commit_audio()
			deadline = time.monotonic() + 20.0
			while time.monotonic() < deadline:
				try:
					delta = await asyncio.wait_for(
						session.receive_delta(),
						timeout=max(0.1, deadline - time.monotonic()),
					)
				except TimeoutError:
					break
				if delta is not None and delta.committed:
					return True
		return False

	assert asyncio.run(run_live()) is True


def test_realtime_transcript_drain_ignores_stale_item_ids() -> None:
	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("no playback expected")

	class FakeRealtime:
		def __init__(self, events):
			self.events = list(events)

		async def receive_delta(self):
			if self.events:
				return self.events.pop(0)
			await asyncio.sleep(1)

	voice_session = _voice_session(consent_status="account")
	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		voice_session,
	)
	media_session.realtime_next_commit_sequence = 1
	media_session.realtime_commit_generations[0] = 0
	media_session._clear_utterance_state()
	media_session.realtime_next_commit_sequence = 2
	media_session.realtime_commit_generations[1] = 1
	fake_realtime = FakeRealtime(
		[
			realtime_transcription.RealtimeTranscriptDelta(
				text="",
				item_id="old_item",
				previous_item_id=None,
				committed=True,
			),
			realtime_transcription.RealtimeTranscriptDelta(
				text="old words",
				item_id="old_item",
				final=True,
			),
			realtime_transcription.RealtimeTranscriptDelta(
				text="",
				item_id="new_item",
				previous_item_id="old_item",
				committed=True,
			),
			realtime_transcription.RealtimeTranscriptDelta(
				text="new words",
				item_id="new_item",
			),
		]
	)
	media_session.realtime_transcription = fake_realtime

	asyncio.run(media_session._drain_realtime_transcription(timeout=0.05))

	assert media_session.latest_transcript == "new words"
	assert media_session.realtime_active_item_ids == {"new_item"}
	assert "old_item" in media_session.realtime_stale_item_ids


def test_realtime_commit_drain_stops_at_matching_completion() -> None:
	class FakeRealtime:
		def __init__(self):
			self.events = []
			self.receive_calls = 0
			self.commit_called = False

		async def commit_audio(self):
			self.commit_called = True
			self.events.extend(
				[
					realtime_transcription.RealtimeTranscriptDelta(
						text="",
						item_id="item_complete",
						previous_item_id=None,
						committed=True,
					),
					realtime_transcription.RealtimeTranscriptDelta(
						text="finished thought",
						item_id="item_complete",
						final=True,
					),
				]
			)

		async def receive_delta(self):
			self.receive_calls += 1
			if not self.events:
				if not self.commit_called:
					await asyncio.sleep(1)
				raise AssertionError("drain continued after the matching completion")
			return self.events.pop(0)

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		SimpleNamespace(),
		_voice_session(consent_status="account"),
	)
	fake_realtime = FakeRealtime()
	media_session.realtime_transcription = fake_realtime
	media_session.realtime_uncommitted_audio_bytes = 100

	asyncio.run(media_session._commit_realtime_transcription())

	assert fake_realtime.receive_calls == 3
	assert media_session.latest_transcript == "finished thought"
	assert media_session.realtime_completed_commit_sequences == {0}


def test_realtime_commit_preserves_late_current_utterance_item() -> None:
	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("no playback expected")

	class FakeRealtime:
		def __init__(self):
			self.events = []
			self.commit_batches = [
				[
					realtime_transcription.RealtimeTranscriptDelta(
						text="",
						item_id="item_one",
						previous_item_id=None,
						committed=True,
					),
					realtime_transcription.RealtimeTranscriptDelta(
						text="first thought",
						item_id="item_one",
						final=True,
					),
				],
				[
					realtime_transcription.RealtimeTranscriptDelta(
						text="",
						item_id="item_two",
						previous_item_id="item_one",
						committed=True,
					),
					realtime_transcription.RealtimeTranscriptDelta(
						text="second thought",
						item_id="item_two",
						final=True,
					),
				],
			]

		async def commit_audio(self):
			self.events.extend(self.commit_batches.pop(0))

		async def receive_delta(self):
			if self.events:
				return self.events.pop(0)
			await asyncio.sleep(1)

	voice_session = _voice_session(consent_status="account")
	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		voice_session,
	)
	fake_realtime = FakeRealtime()
	media_session.realtime_transcription = fake_realtime

	async def run_commits():
		media_session.realtime_uncommitted_audio_bytes = 100
		await media_session._commit_realtime_transcription()
		fake_realtime.events.append(
			realtime_transcription.RealtimeTranscriptDelta(
				text="late detail",
				item_id="item_one",
			)
		)
		media_session.realtime_uncommitted_audio_bytes = 100
		await media_session._commit_realtime_transcription()

	asyncio.run(run_commits())

	assert media_session.latest_transcript == "first thought late detail second thought"
	assert media_session.realtime_active_item_ids == {"item_one", "item_two"}


def test_realtime_transcript_uses_provider_chain_and_waits_for_prior_completion() -> None:
	class FakeRealtime:
		def __init__(self):
			self.events = [
				realtime_transcription.RealtimeTranscriptDelta(
					text="",
					item_id="item_two",
					previous_item_id="item_one",
					committed=True,
				),
				realtime_transcription.RealtimeTranscriptDelta(
					text="second thought",
					item_id="item_two",
					final=True,
				),
				realtime_transcription.RealtimeTranscriptDelta(
					text="",
					item_id="item_one",
					previous_item_id=None,
					committed=True,
				),
				realtime_transcription.RealtimeTranscriptDelta(
					text="first thought",
					item_id="item_one",
					final=True,
				),
			]

		async def receive_delta(self):
			if self.events:
				return self.events.pop(0)
			await asyncio.sleep(1)

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		SimpleNamespace(),
		_voice_session(consent_status="account"),
	)
	media_session.realtime_transcription = FakeRealtime()
	media_session.realtime_next_commit_sequence = 2
	media_session.realtime_commit_generations.update({0: 0, 1: 0})

	completed = asyncio.run(
		media_session._drain_realtime_transcription(
			timeout=0.05,
			until_commit_sequence=1,
		)
	)

	assert completed is True
	assert media_session.latest_transcript == "first thought second thought"
	assert media_session.realtime_item_transcripts == {
		"item_one": "first thought",
		"item_two": "second thought",
	}
	assert media_session.realtime_completed_commit_sequences == {0, 1}


def test_realtime_empty_completion_replaces_provisional_item_text() -> None:
	class FakeRealtime:
		def __init__(self):
			self.events = [
				realtime_transcription.RealtimeTranscriptDelta(
					text="",
					item_id="silent_item",
					previous_item_id=None,
					committed=True,
				),
				realtime_transcription.RealtimeTranscriptDelta(
					text="provisional words",
					item_id="silent_item",
				),
				realtime_transcription.RealtimeTranscriptDelta(
					text="",
					item_id="silent_item",
					final=True,
				),
			]

		async def receive_delta(self):
			if self.events:
				return self.events.pop(0)
			await asyncio.sleep(1)

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		SimpleNamespace(),
		_voice_session(consent_status="account"),
	)
	media_session.realtime_transcription = FakeRealtime()
	media_session.realtime_next_commit_sequence = 1
	media_session.realtime_commit_generations[0] = 0

	asyncio.run(media_session._drain_realtime_transcription(timeout=0.05))

	assert media_session.latest_transcript == ""
	assert media_session.realtime_item_transcripts == {"silent_item": ""}
	assert media_session.realtime_completed_commit_sequences == {0}


def test_fallback_gate_transcript_is_kept_for_slow_utterance(monkeypatch) -> None:
	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("no playback expected")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(consent_status="account"),
	)
	media_session.utterance_audio.extend(_pcm_frame(1800) * 20)
	now = time.monotonic()
	media_session.utterance_started_at = now - 6.0
	media_session.last_audio_received_at = now - 5.5
	media_session.next_gate_check_at = 0.0
	media_session.realtime_transcription = None

	monkeypatch.setattr(
		phone_calls,
		"_transcribe_phone_pcm",
		lambda audio: "first part of a slow question",
	)
	monkeypatch.setattr(
		phone_calls,
		"judge_voice_turn_completion",
		lambda **kwargs: phone_calls.VoiceTurnCompletionDecision(
			state="incomplete",
			clarifying_prompt="",
		),
	)

	asyncio.run(media_session._maybe_finalize_utterance(pressed_completion_key=False))

	assert media_session.latest_transcript == "first part of a slow question"
	assert media_session.utterance_audio


def test_media_receiver_interrupts_playback_while_speaking() -> None:
	audio = _pcm_frame(1800)

	class FakeWebSocket:
		def __init__(self):
			self._messages = iter(
				[
					build_acs_audio_message(audio)
					for _ in range(phone_calls.CALLER_BARGE_IN_FRAME_COUNT)
				]
			)
			self.sent = []

		def __aiter__(self):
			return self

		async def __anext__(self):
			try:
				return next(self._messages)
			except StopIteration as exc:
				raise StopAsyncIteration from exc

		async def send(self, message):
			self.sent.append(json.loads(message))

	voice_session = VoiceCallSession(
		voice_call_id="a" * 64,
		user_id=None,
		chat_id="b" * 64,
		phone_id=None,
		caller_phone_digest=None,
		caller_phone_mask=None,
		status="media_connected",
		link_status="unlinked",
		consent_status="pending",
		details={},
	)
	websocket = FakeWebSocket()
	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		websocket,
		voice_session,
	)
	media_session.speaking = True
	message_queue = asyncio.Queue(maxsize=10)

	asyncio.run(media_session._receive_media_messages(message_queue))

	queued_messages = [
		message_queue.get_nowait()
		for _ in range(phone_calls.CALLER_BARGE_IN_FRAME_COUNT)
	]
	assert all(message is not None for message in queued_messages)
	assert all(message.audio == audio for message in queued_messages if message is not None)
	assert message_queue.get_nowait() is None
	assert media_session.interrupt_requested.is_set()
	assert websocket.sent == [{"Kind": "StopAudio", "AudioData": None, "StopAudio": {}}]


def test_media_receiver_treats_websocket_close_as_disconnect(monkeypatch) -> None:
	events = []

	def fake_log(level, event, details):
		events.append((level, event, details))

	class ClosedWebSocket:
		def __aiter__(self):
			return self

		async def __anext__(self):
			raise ConnectionClosedError(None, None)

	voice_session = VoiceCallSession(
		voice_call_id="a" * 64,
		user_id=None,
		chat_id="b" * 64,
		phone_id=None,
		caller_phone_digest=None,
		caller_phone_mask=None,
		status="media_connected",
		link_status="unlinked",
		consent_status="pending",
		details={},
	)
	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		ClosedWebSocket(),
		voice_session,
	)
	message_queue = asyncio.Queue(maxsize=2)
	monkeypatch.setattr(phone_calls, "_log_phone_event", fake_log)

	asyncio.run(media_session._receive_media_messages(message_queue))

	assert message_queue.get_nowait() is None
	assert events == [
		(
			"INFO",
			"voice_call.media_disconnected",
			{
				"voice_call_id": "a" * 64,
				"status": "media_connected",
				"direction": "receive",
				"reason": "no close frame received or sent",
			},
		)
	]


def test_low_energy_audio_does_not_start_or_reset_utterance_pause() -> None:
	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("no playback expected")

	voice_session = VoiceCallSession(
		voice_call_id="a" * 64,
		user_id=None,
		chat_id="b" * 64,
		phone_id=None,
		caller_phone_digest=None,
		caller_phone_mask=None,
		status="media_connected",
		link_status="unlinked",
		consent_status="pending",
		details={},
	)
	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		voice_session,
	)
	fan_like_audio = _pcm_frame(600)
	speech_audio = _pcm_frame(1200)

	for _ in range(20):
		assert media_session._append_audio(fan_like_audio, energy=0.018) is None
	assert not media_session.utterance_audio

	for _ in range(phone_calls.CALLER_SPEECH_START_FRAME_COUNT - 1):
		assert media_session._append_audio(speech_audio, energy=0.037) is None
	assert not media_session.utterance_audio

	buffered_start = media_session._append_audio(speech_audio, energy=0.037)
	assert buffered_start == speech_audio * phone_calls.CALLER_SPEECH_START_FRAME_COUNT
	assert media_session.utterance_audio == bytearray(buffered_start)
	last_audio_received_at = media_session.last_audio_received_at
	assert media_session._append_audio(fan_like_audio, energy=0.018) == fan_like_audio
	assert media_session.last_audio_received_at == last_audio_received_at
	assert media_session._append_audio(b"\x00\x00" * 100, energy=0.0) == b"\x00\x00" * 100
	assert media_session.last_audio_received_at == last_audio_received_at


def test_received_speech_sequence_requires_sustained_idle_speech() -> None:
	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("no playback expected")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(consent_status="account"),
	)

	for _ in range(phone_calls.CALLER_SPEECH_START_FRAME_COUNT - 1):
		media_session._observe_received_audio_energy(0.04)
	assert media_session.received_speech_sequence == 0

	media_session._observe_received_audio_energy(0.0)
	for _ in range(phone_calls.CALLER_SPEECH_START_FRAME_COUNT):
		media_session._observe_received_audio_energy(0.04)
	assert media_session.received_speech_sequence == 1

	media_session.utterance_audio.extend(_pcm_frame(1200))
	media_session._observe_received_audio_energy(
		phone_calls.CALLER_SPEECH_CONTINUE_ENERGY_THRESHOLD + 0.001
	)
	assert media_session.received_speech_sequence == 2


def test_quiet_possible_speech_invalidates_speculation_conservatively(monkeypatch) -> None:
	monkeypatch.setattr(phone_calls, "_log_phone_event", lambda *args: None)
	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		SimpleNamespace(),
		_voice_session(consent_status="account"),
	)
	media_session.turn_speculation = phone_calls.VoiceTurnSpeculation(
		speech_sequence=0,
		possible_speech_sequence=0,
		audio_byte_count=100,
		transcript_for_gate="old thought",
		decision=None,
		gate_latency_ms=None,
		final_transcript="old thought",
		final_transcription_ms=10.0,
	)
	quiet_possible_speech = phone_calls.AcsMediaMessage(
		kind="audio",
		audio=_pcm_frame(500),
		silent=True,
	)

	for _ in range(phone_calls.CALLER_POSSIBLE_SPEECH_FRAME_COUNT - 1):
		media_session._observe_possible_speculation_speech(
			quiet_possible_speech,
			energy=500 / 32768,
		)
	assert media_session.received_possible_speech_sequence == 0
	assert media_session.turn_speculation is not None

	media_session._observe_possible_speculation_speech(
		quiet_possible_speech,
		energy=500 / 32768,
	)

	assert media_session.received_possible_speech_sequence == 1
	assert media_session.received_speech_sequence == 0
	assert media_session.turn_speculation is None


def test_provider_nonsilent_low_energy_frames_are_not_possible_speech() -> None:
	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		SimpleNamespace(),
		_voice_session(consent_status="account"),
	)
	line_noise = phone_calls.AcsMediaMessage(
		kind="audio",
		audio=_pcm_frame(100),
		silent=False,
	)

	for _ in range(phone_calls.CALLER_POSSIBLE_SPEECH_FRAME_COUNT * 3):
		media_session._observe_possible_speculation_speech(
			line_noise,
			energy=100 / 32768,
		)

	assert media_session.received_possible_speech_sequence == 0
	assert media_session.possible_speech_active is False


def test_continuous_possible_speech_is_counted_once_per_signal_burst(
	monkeypatch,
) -> None:
	monkeypatch.setattr(phone_calls, "_log_phone_event", lambda *args: None)
	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		SimpleNamespace(),
		_voice_session(consent_status="account"),
	)
	possible_speech = phone_calls.AcsMediaMessage(
		kind="audio",
		audio=_pcm_frame(600),
		silent=False,
	)
	possible_energy = 600 / 32768

	for _ in range(phone_calls.CALLER_POSSIBLE_SPEECH_FRAME_COUNT * 4):
		media_session._observe_possible_speculation_speech(
			possible_speech,
			energy=possible_energy,
		)

	assert media_session.received_possible_speech_sequence == 1
	assert media_session.possible_speech_active is True

	media_session._observe_possible_speculation_speech(
		possible_speech,
		energy=0.0,
	)
	for _ in range(phone_calls.CALLER_POSSIBLE_SPEECH_FRAME_COUNT):
		media_session._observe_possible_speculation_speech(
			possible_speech,
			energy=possible_energy,
		)

	assert media_session.received_possible_speech_sequence == 2


def test_utterance_monitor_can_finalize_after_pause_without_silent_flag(monkeypatch) -> None:
	audio = b"\x01\x00" * int(24000 * 0.5)
	handled = {}

	def fake_gate(**kwargs):
		handled["gate_kwargs"] = kwargs
		return phone_calls.VoiceTurnCompletionDecision(
			state="complete",
			clarifying_prompt="",
		)

	def fake_transcribe(pcm_audio):
		handled["audio_len"] = len(pcm_audio)
		return "My knee is sore."

	async def fake_handle_final_transcript(transcript, **kwargs):
		await media_session._cancel_waiting_sound(kwargs.get("waiting_task"))
		handled["transcript"] = transcript

	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("no playback expected")

	voice_session = VoiceCallSession(
		voice_call_id="a" * 64,
		user_id=None,
		chat_id="b" * 64,
		phone_id=None,
		caller_phone_digest=None,
		caller_phone_mask=None,
		status="media_connected",
		link_status="unlinked",
		consent_status="pending",
		details={},
	)
	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		voice_session,
	)
	now = time.monotonic()
	media_session.utterance_audio.extend(audio)
	media_session.utterance_started_at = now - 6.0
	media_session.last_audio_received_at = now - 5.5
	media_session.next_gate_check_at = 0.0
	media_session.latest_transcript = "My knee is sore."
	media_session.fallback_transcript_taken_at = time.monotonic()
	media_session._handle_final_transcript = fake_handle_final_transcript

	async def fake_play_waiting_sound():
		await asyncio.Event().wait()

	media_session._play_waiting_sound = fake_play_waiting_sound
	monkeypatch.setattr(phone_calls, "judge_voice_turn_completion", fake_gate)
	monkeypatch.setattr(phone_calls, "_transcribe_phone_pcm", fake_transcribe)

	asyncio.run(media_session._maybe_finalize_utterance(pressed_completion_key=False))

	assert handled["gate_kwargs"]["pause_duration_seconds"] >= 5.0
	assert handled["audio_len"] == len(audio)
	assert handled["transcript"] == "My knee is sore."


def test_three_second_analysis_is_discardable_until_five_second_boundary(
	monkeypatch,
) -> None:
	audio = b"\x01\x00" * int(24000 * 0.5)
	gate_calls = []
	transcription_calls = []
	handled = {}
	events = []

	def fake_gate(**kwargs):
		gate_calls.append(kwargs)
		return phone_calls.VoiceTurnCompletionDecision(
			state="complete",
			clarifying_prompt="",
			usage={"total_tokens": 11},
		)

	def fake_transcribe(pcm_audio):
		transcription_calls.append(pcm_audio)
		return "My knee is sore."

	async def fake_handle_final_transcript(transcript, **kwargs):
		handled["transcript"] = transcript
		handled["waiting_task"] = kwargs.get("waiting_task")
		handled["metrics"] = dict(media_session.pending_turn_metrics or {})
		await media_session._cancel_waiting_sound(kwargs.get("waiting_task"))

	async def fake_play_waiting_sound():
		await asyncio.Event().wait()

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		SimpleNamespace(),
		_voice_session(consent_status="account"),
	)
	now = time.monotonic()
	media_session.utterance_audio.extend(audio)
	media_session.utterance_started_at = now - 4.0
	media_session.last_audio_received_at = now - 3.5
	media_session.next_gate_check_at = 0.0
	media_session.latest_transcript = "My knee is sore."
	media_session.fallback_transcript_taken_at = now
	media_session._handle_final_transcript = fake_handle_final_transcript
	media_session._play_waiting_sound = fake_play_waiting_sound
	monkeypatch.setattr(phone_calls, "judge_voice_turn_completion", fake_gate)
	monkeypatch.setattr(phone_calls, "_transcribe_phone_pcm", fake_transcribe)
	monkeypatch.setattr(
		phone_calls,
		"_log_phone_event",
		lambda level, event, details: events.append((event, details)),
	)

	asyncio.run(_finalize_and_wait_for_speculation(media_session))

	assert handled == {}
	assert media_session.utterance_audio == bytearray(audio)
	assert media_session.turn_speculation is not None
	assert len(gate_calls) == 1
	assert len(transcription_calls) == 1
	speculation_events = [
		details
		for event, details in events
		if event == "voice_call.turn_analysis_speculated"
	]
	assert len(speculation_events) == 1
	speculation_event = speculation_events[0]
	assert speculation_event["voice_call_id"] == "a" * 64
	assert speculation_event["disposition"] == "candidate"
	assert speculation_event["discarded_stage"] is None
	assert speculation_event["gate_call_attempted"] is True
	assert speculation_event["decision_state"] == "complete"
	assert speculation_event["gate_latency_ms"] is not None
	assert speculation_event["final_transcription_ms"] is not None
	assert speculation_event["audio_bytes"] == len(audio)
	assert speculation_event["usage"] == {"total_tokens": 11}

	media_session.last_audio_received_at = time.monotonic() - 5.5
	media_session.next_gate_check_at = 0.0
	asyncio.run(media_session._maybe_finalize_utterance(pressed_completion_key=False))

	assert handled["transcript"] == "My knee is sore."
	assert handled["waiting_task"] is not None
	assert handled["metrics"]["speculative_turn_analysis_reused"] is True
	assert len(gate_calls) == 1
	assert len(transcription_calls) == 1
	decision_events = [
		details
		for event, details in events
		if event == "voice_call.turn_gate_decision"
	]
	assert len(decision_events) == 1
	assert decision_events[0]["speculative_result_reused"] is True
	assert decision_events[0]["usage"] is None
	assert sum(
		1
		for _, details in events
		if details.get("usage") == {"total_tokens": 11}
	) == 1


def test_authoritative_transcription_includes_quiet_audio_after_speculation(
	monkeypatch,
) -> None:
	audio = b"\x01\x00" * int(24000 * 0.5)
	late_quiet_audio = _pcm_frame(100)
	gate_calls = []
	transcription_calls = []
	handled = {}

	def fake_gate(**kwargs):
		gate_calls.append(kwargs)
		return phone_calls.VoiceTurnCompletionDecision(
			state="complete",
			clarifying_prompt="",
		)

	def fake_transcribe(pcm_audio):
		transcription_calls.append(pcm_audio)
		return (
			"My knee is still sore."
			if pcm_audio == audio + late_quiet_audio
			else "My knee is sore."
		)

	async def fake_handle_final_transcript(transcript, **kwargs):
		handled["transcript"] = transcript
		handled["metrics"] = dict(media_session.pending_turn_metrics or {})
		await media_session._cancel_waiting_sound(kwargs.get("waiting_task"))

	async def fake_play_waiting_sound():
		await asyncio.Event().wait()

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		SimpleNamespace(),
		_voice_session(consent_status="account"),
	)
	now = time.monotonic()
	media_session.utterance_audio.extend(audio)
	media_session.utterance_started_at = now - 4.0
	media_session.last_audio_received_at = now - 3.5
	media_session.next_gate_check_at = 0.0
	media_session.latest_transcript = "My knee is sore."
	media_session.fallback_transcript_taken_at = now
	media_session._handle_final_transcript = fake_handle_final_transcript
	media_session._play_waiting_sound = fake_play_waiting_sound
	monkeypatch.setattr(phone_calls, "judge_voice_turn_completion", fake_gate)
	monkeypatch.setattr(phone_calls, "_transcribe_phone_pcm", fake_transcribe)
	monkeypatch.setattr(phone_calls, "_log_phone_event", lambda *args: None)

	asyncio.run(_finalize_and_wait_for_speculation(media_session))
	assert media_session.turn_speculation is not None

	quiet_message = phone_calls.AcsMediaMessage(
		kind="audio",
		audio=late_quiet_audio,
		silent=True,
	)
	quiet_energy = 100 / 32768
	media_session._observe_possible_speculation_speech(
		quiet_message,
		energy=quiet_energy,
	)
	media_session._append_audio(late_quiet_audio, energy=quiet_energy)
	assert media_session.received_possible_speech_sequence == 0
	assert media_session.turn_speculation is not None

	media_session.last_audio_received_at = time.monotonic() - 5.5
	media_session.next_gate_check_at = 0.0
	asyncio.run(media_session._maybe_finalize_utterance(pressed_completion_key=False))

	assert handled["transcript"] == "My knee is still sore."
	assert handled["metrics"]["speculative_turn_analysis_reused"] is True
	assert len(gate_calls) == 1
	assert transcription_calls == [audio, audio + late_quiet_audio]


def test_failed_three_second_analysis_is_not_reported_as_reused(monkeypatch) -> None:
	audio = b"\x01\x00" * int(24000 * 0.5)
	gate_calls = []
	transcription_calls = []
	handled = {}

	def fake_gate(**kwargs):
		gate_calls.append(kwargs)
		if len(gate_calls) == 1:
			raise RuntimeError("speculative gate failed")
		return phone_calls.VoiceTurnCompletionDecision(
			state="complete",
			clarifying_prompt="",
		)

	def fake_transcribe(pcm_audio):
		transcription_calls.append(pcm_audio)
		if len(transcription_calls) == 1:
			raise RuntimeError("speculative transcription failed")
		return "My knee is sore."

	async def fake_handle_final_transcript(transcript, **kwargs):
		handled["transcript"] = transcript
		handled["metrics"] = dict(media_session.pending_turn_metrics or {})
		await media_session._cancel_waiting_sound(kwargs.get("waiting_task"))

	async def fake_play_waiting_sound():
		await asyncio.Event().wait()

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		SimpleNamespace(),
		_voice_session(consent_status="account"),
	)
	now = time.monotonic()
	media_session.utterance_audio.extend(audio)
	media_session.utterance_started_at = now - 4.0
	media_session.last_audio_received_at = now - 3.5
	media_session.next_gate_check_at = 0.0
	media_session.latest_transcript = "My knee is sore."
	media_session.fallback_transcript_taken_at = now
	media_session._handle_final_transcript = fake_handle_final_transcript
	media_session._play_waiting_sound = fake_play_waiting_sound
	monkeypatch.setattr(phone_calls, "judge_voice_turn_completion", fake_gate)
	monkeypatch.setattr(phone_calls, "_transcribe_phone_pcm", fake_transcribe)
	monkeypatch.setattr(phone_calls, "_log_phone_event", lambda *args: None)

	asyncio.run(_finalize_and_wait_for_speculation(media_session))

	assert handled == {}
	assert media_session.turn_speculation is not None
	assert media_session.turn_speculation.decision is None
	assert media_session.turn_speculation.final_transcript is None

	media_session.last_audio_received_at = time.monotonic() - 5.5
	media_session.next_gate_check_at = 0.0
	asyncio.run(media_session._maybe_finalize_utterance(pressed_completion_key=False))

	assert handled["transcript"] == "My knee is sore."
	assert handled["metrics"]["speculative_turn_analysis_reused"] is False
	assert len(gate_calls) == 2
	assert len(transcription_calls) == 2


def test_possible_speech_prevents_reuse_of_three_second_analysis(monkeypatch) -> None:
	audio = b"\x01\x00" * int(24000 * 0.5)
	gate_calls = []
	transcription_calls = []
	handled = {}

	def fake_gate(**kwargs):
		gate_calls.append(kwargs)
		return phone_calls.VoiceTurnCompletionDecision(
			state="complete",
			clarifying_prompt="",
		)

	def fake_transcribe(pcm_audio):
		transcription_calls.append(pcm_audio)
		return "My knee is sore."

	async def fake_handle_final_transcript(transcript, **kwargs):
		handled["transcript"] = transcript
		handled["metrics"] = dict(media_session.pending_turn_metrics or {})
		await media_session._cancel_waiting_sound(kwargs.get("waiting_task"))

	async def fake_play_waiting_sound():
		await asyncio.Event().wait()

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		SimpleNamespace(),
		_voice_session(consent_status="account"),
	)
	now = time.monotonic()
	media_session.utterance_audio.extend(audio)
	media_session.utterance_started_at = now - 4.0
	media_session.last_audio_received_at = now - 3.5
	media_session.next_gate_check_at = 0.0
	media_session.latest_transcript = "My knee is sore."
	media_session.fallback_transcript_taken_at = now
	media_session._handle_final_transcript = fake_handle_final_transcript
	media_session._play_waiting_sound = fake_play_waiting_sound
	monkeypatch.setattr(phone_calls, "judge_voice_turn_completion", fake_gate)
	monkeypatch.setattr(phone_calls, "_transcribe_phone_pcm", fake_transcribe)
	monkeypatch.setattr(phone_calls, "_log_phone_event", lambda *args: None)

	asyncio.run(_finalize_and_wait_for_speculation(media_session))
	assert media_session.turn_speculation is not None

	media_session.received_possible_speech_sequence += 1
	# This test models possible speech that the main task has already drained;
	# only the prior speculation should be invalidated before a fresh decision.
	media_session.processed_possible_speech_sequence = (
		media_session.received_possible_speech_sequence
	)
	media_session.last_audio_received_at = time.monotonic() - 5.5
	media_session.next_gate_check_at = 0.0
	asyncio.run(media_session._maybe_finalize_utterance(pressed_completion_key=False))

	assert handled["transcript"] == "My knee is sore."
	assert handled["metrics"]["speculative_turn_analysis_reused"] is False
	assert len(gate_calls) == 2
	assert len(transcription_calls) == 2


def test_three_second_analysis_does_not_block_resumed_speech(monkeypatch) -> None:
	audio = b"\x01\x00" * int(24000 * 0.5)
	resumed_audio = _pcm_frame(1800)
	gate_started = threading.Event()
	transcription_started = threading.Event()
	release_provider_calls = threading.Event()
	events = []

	def fake_gate(**kwargs):
		gate_started.set()
		assert release_provider_calls.wait(timeout=2.0)
		return phone_calls.VoiceTurnCompletionDecision(
			state="complete",
			clarifying_prompt="",
			usage={"total_tokens": 17},
		)

	def fake_transcribe(pcm_audio):
		transcription_started.set()
		assert release_provider_calls.wait(timeout=2.0)
		return "old fragment"

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		SimpleNamespace(),
		_voice_session(consent_status="account"),
	)
	now = time.monotonic()
	media_session.utterance_audio.extend(audio)
	media_session.utterance_started_at = now - 4.0
	media_session.last_audio_received_at = now - 3.5
	media_session.next_gate_check_at = 0.0
	media_session.latest_transcript = "old fragment"
	media_session.fallback_transcript_taken_at = now
	monkeypatch.setattr(phone_calls, "judge_voice_turn_completion", fake_gate)
	monkeypatch.setattr(phone_calls, "_transcribe_phone_pcm", fake_transcribe)
	monkeypatch.setattr(
		phone_calls,
		"_log_phone_event",
		lambda level, event, details: events.append((event, details)),
	)

	async def exercise_nonblocking_speculation() -> None:
		await asyncio.wait_for(
			media_session._maybe_finalize_utterance(pressed_completion_key=False),
			timeout=0.25,
		)
		for _ in range(100):
			if gate_started.is_set() and transcription_started.is_set():
				break
			await asyncio.sleep(0.01)
		assert gate_started.is_set()
		assert transcription_started.is_set()

		# The provider calls are still blocked, but the event loop can immediately
		# invalidate their result and append resumed caller audio.
		media_session._observe_possible_speculation_speech(
			phone_calls.AcsMediaMessage(
				kind="audio",
				audio=resumed_audio,
				silent=False,
			),
			energy=1800 / 32768,
		)
		assert media_session._append_audio(
			resumed_audio,
			energy=1800 / 32768,
		) == resumed_audio
		assert media_session.turn_speculation_task is None
		assert media_session.utterance_audio == bytearray(audio + resumed_audio)

		tasks = tuple(media_session.background_turn_speculation_tasks)
		release_provider_calls.set()
		await asyncio.gather(*tasks)

	asyncio.run(exercise_nonblocking_speculation())

	assert media_session.turn_speculation is None
	assert media_session.gate_check_count == 1
	assert media_session.gate_decision_counts == {"complete": 1}
	speculation_events = [
		details
		for event, details in events
		if event == "voice_call.turn_analysis_speculated"
	]
	assert len(speculation_events) == 1
	assert speculation_events[0]["disposition"] == "discarded"
	assert speculation_events[0]["discarded_stage"] == "superseded"
	assert speculation_events[0]["usage"] == {"total_tokens": 17}
	assert sum(
		1
		for _, details in events
		if details.get("usage") == {"total_tokens": 17}
	) == 1


def test_turn_gate_defers_complete_decision_when_new_speech_arrives(monkeypatch) -> None:
	audio = b"\x01\x00" * int(24000 * 0.5)
	events = []
	handled = {}

	def fake_gate(**kwargs):
		handled["gate_kwargs"] = kwargs
		return phone_calls.VoiceTurnCompletionDecision(
			state="complete",
			clarifying_prompt="",
		)

	async def fake_handle_final_transcript(transcript, **kwargs):
		raise AssertionError("stale gate decision must not finalize the utterance")

	async def fake_to_thread(func, *args, **kwargs):
		result = func(*args, **kwargs)
		# The gate is dispatched through the safety-identifier wrapper, so it
		# arrives as the wrapped callback rather than as `func`. Match either
		# shape so this simulation keeps firing if that dispatch changes.
		if func is fake_gate or fake_gate in args:
			media_session.received_speech_sequence += 1
		return result

	def fake_log(level, event, details):
		events.append((level, event, details))

	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("no playback expected")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(consent_status="account"),
	)
	now = time.monotonic()
	media_session.utterance_audio.extend(audio)
	media_session.utterance_started_at = now - 6.0
	media_session.last_audio_received_at = now - 5.5
	media_session.next_gate_check_at = 0.0
	media_session.latest_transcript = "I started asking something"
	media_session.fallback_transcript_taken_at = time.monotonic()
	media_session._handle_final_transcript = fake_handle_final_transcript
	monkeypatch.setattr(phone_calls, "judge_voice_turn_completion", fake_gate)
	monkeypatch.setattr(phone_calls.asyncio, "to_thread", fake_to_thread)
	monkeypatch.setattr(phone_calls, "_log_phone_event", fake_log)

	asyncio.run(media_session._maybe_finalize_utterance(pressed_completion_key=False))

	assert handled["gate_kwargs"]["partial_transcript"] == "I started asking something"
	assert media_session.utterance_audio == bytearray(audio)
	assert events[0][1] == "voice_call.turn_decision_deferred_for_new_speech"
	assert events[0][2]["stage"] == "semantic_gate"
	assert events[0][2]["decision_state"] == "complete"


def test_final_transcription_defers_when_new_speech_arrives(monkeypatch) -> None:
	audio = b"\x01\x00" * int(24000 * 0.5)
	events = []

	def fake_gate(**kwargs):
		return phone_calls.VoiceTurnCompletionDecision(
			state="complete",
			clarifying_prompt="",
		)

	def fake_transcribe(pcm_audio):
		return "old fragment"

	async def fake_handle_final_transcript(transcript, **kwargs):
		raise AssertionError("stale final transcription must not enter SimpleChat")

	async def fake_to_thread(func, *args, **kwargs):
		result = func(*args, **kwargs)
		if func is fake_transcribe:
			media_session.received_speech_sequence += 1
		return result

	def fake_log(level, event, details):
		events.append((level, event, details))

	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("no playback expected")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(consent_status="account"),
	)
	now = time.monotonic()
	media_session.utterance_audio.extend(audio)
	media_session.utterance_started_at = now - 6.0
	media_session.last_audio_received_at = now - 5.5
	media_session.next_gate_check_at = 0.0
	media_session.latest_transcript = "old fragment"
	media_session.fallback_transcript_taken_at = time.monotonic()
	media_session._handle_final_transcript = fake_handle_final_transcript
	monkeypatch.setattr(phone_calls, "judge_voice_turn_completion", fake_gate)
	monkeypatch.setattr(phone_calls, "_transcribe_phone_pcm", fake_transcribe)
	monkeypatch.setattr(phone_calls.asyncio, "to_thread", fake_to_thread)
	monkeypatch.setattr(phone_calls, "_log_phone_event", fake_log)

	asyncio.run(media_session._maybe_finalize_utterance(pressed_completion_key=False))

	assert media_session.utterance_audio == bytearray(audio)
	assert events[-1][1] == "voice_call.turn_decision_deferred_for_new_speech"
	assert events[-1][2]["stage"] == "final_transcription"


def test_fallback_transcription_defers_when_possible_speech_arrives(
	monkeypatch,
) -> None:
	audio = b"\x01\x00" * int(24000 * 0.5)
	events = []

	def fake_transcribe(pcm_audio):
		return "old fragment"

	async def fake_to_thread(func, *args, **kwargs):
		result = func(*args, **kwargs)
		if func is fake_transcribe:
			media_session.received_possible_speech_sequence += 1
		return result

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		SimpleNamespace(),
		_voice_session(consent_status="account"),
	)
	now = time.monotonic()
	media_session.utterance_audio.extend(audio)
	media_session.utterance_started_at = now - 6.0
	media_session.last_audio_received_at = now - 5.5
	media_session.next_gate_check_at = 0.0
	media_session.realtime_transcription = None
	monkeypatch.setattr(phone_calls, "_transcribe_phone_pcm", fake_transcribe)
	monkeypatch.setattr(phone_calls.asyncio, "to_thread", fake_to_thread)
	monkeypatch.setattr(
		phone_calls,
		"_log_phone_event",
		lambda level, event, details: events.append((event, details)),
	)

	asyncio.run(media_session._maybe_finalize_utterance(pressed_completion_key=False))

	assert media_session.utterance_audio == bytearray(audio)
	assert events[-1][0] == "voice_call.turn_decision_deferred_for_possible_speech"
	assert events[-1][1]["stage"] == "fallback_transcription"


def test_continuous_possible_speech_does_not_starve_authoritative_turn(
	monkeypatch,
) -> None:
	audio = b"\x01\x00" * int(24000 * 0.5)
	events = []
	handled = {}
	possible_message = phone_calls.AcsMediaMessage(
		kind="audio",
		audio=_pcm_frame(600),
		silent=False,
	)
	possible_energy = 600 / 32768

	def fake_gate(**kwargs):
		return phone_calls.VoiceTurnCompletionDecision(
			state="complete",
			clarifying_prompt="",
		)

	def fake_transcribe(pcm_audio):
		return "I consent."

	async def fake_to_thread(func, *args, **kwargs):
		# Model a continuous provider-marked non-silent noise floor arriving while
		# each authoritative provider call is in flight. It is one signal burst,
		# not new caller speech on every 20 ms frame.
		for _ in range(phone_calls.CALLER_POSSIBLE_SPEECH_FRAME_COUNT * 3):
			media_session._observe_possible_speculation_speech(
				possible_message,
				energy=possible_energy,
			)
		return func(*args, **kwargs)

	async def fake_handle_final_transcript(transcript, **kwargs):
		handled["transcript"] = transcript
		await media_session._cancel_waiting_sound(kwargs.get("waiting_task"))

	async def fake_play_waiting_sound():
		await asyncio.Event().wait()

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		SimpleNamespace(),
		_voice_session(consent_status="pending"),
	)
	for _ in range(phone_calls.CALLER_POSSIBLE_SPEECH_FRAME_COUNT):
		media_session._observe_possible_speculation_speech(
			possible_message,
			energy=possible_energy,
		)
	media_session.processed_possible_speech_sequence = (
		media_session.received_possible_speech_sequence
	)
	now = time.monotonic()
	media_session.utterance_audio.extend(audio)
	media_session.utterance_started_at = now - 6.0
	media_session.last_audio_received_at = now - 5.5
	media_session.next_gate_check_at = 0.0
	media_session.latest_transcript = "I consent."
	media_session._handle_final_transcript = fake_handle_final_transcript
	media_session._play_waiting_sound = fake_play_waiting_sound
	monkeypatch.setattr(phone_calls, "judge_voice_turn_completion", fake_gate)
	monkeypatch.setattr(phone_calls, "_transcribe_phone_pcm", fake_transcribe)
	monkeypatch.setattr(phone_calls.asyncio, "to_thread", fake_to_thread)
	monkeypatch.setattr(
		phone_calls,
		"_log_phone_event",
		lambda level, event, details: events.append((event, details)),
	)

	asyncio.run(media_session._maybe_finalize_utterance(pressed_completion_key=False))

	assert handled["transcript"] == "I consent."
	assert media_session.received_possible_speech_sequence == 1
	assert all(
		event != "voice_call.turn_decision_deferred_for_possible_speech"
		for event, _ in events
	)


@pytest.mark.parametrize(
	("pressed_completion_key", "utterance_age_seconds"),
	[
		(False, phone_calls.MAX_UTTERANCE_SECONDS + 1.0),
		(True, 2.0),
	],
	ids=["duration_capped", "pound_forced"],
)
def test_forced_finalization_ignores_new_speech_during_transcription(
	monkeypatch,
	pressed_completion_key: bool,
	utterance_age_seconds: float,
) -> None:
	# Once the turn boundary is fixed (90-second cap or `#`), continuous caller
	# speech must not defer finalization: every deferral re-runs a full-buffer
	# transcription while the buffer keeps growing, so a nonstop talker or loud
	# background would otherwise never get an answer and burn unbounded STT cost.
	audio = b"\x01\x00" * int(24000 * 0.5)
	events = []
	handled = {}
	transcription_calls = []

	def fake_gate(**kwargs):
		raise AssertionError("forced finalization must not consult the semantic gate")

	def fake_transcribe(pcm_audio):
		transcription_calls.append(len(pcm_audio))
		return "I have been talking this whole time."

	async def fake_to_thread(func, *args, **kwargs):
		# Model loud caller speech arriving while the authoritative provider
		# call is in flight: both sequence counters advance mid-decision.
		media_session.received_speech_sequence += 1
		media_session.received_possible_speech_sequence += 1
		return func(*args, **kwargs)

	async def fake_handle_final_transcript(transcript, **kwargs):
		handled["transcript"] = transcript
		await media_session._cancel_waiting_sound(kwargs.get("waiting_task"))

	async def fake_play_waiting_sound():
		await asyncio.Event().wait()

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		SimpleNamespace(),
		_voice_session(consent_status="account"),
	)
	now = time.monotonic()
	media_session.utterance_audio.extend(audio)
	media_session.utterance_started_at = now - utterance_age_seconds
	media_session.last_audio_received_at = now - 0.1
	media_session.next_gate_check_at = 0.0
	media_session.latest_transcript = "I have been talking this whole time."
	media_session.fallback_transcript_taken_at = time.monotonic()
	media_session._handle_final_transcript = fake_handle_final_transcript
	media_session._play_waiting_sound = fake_play_waiting_sound
	monkeypatch.setattr(phone_calls, "judge_voice_turn_completion", fake_gate)
	monkeypatch.setattr(phone_calls, "_transcribe_phone_pcm", fake_transcribe)
	monkeypatch.setattr(phone_calls.asyncio, "to_thread", fake_to_thread)
	monkeypatch.setattr(
		phone_calls,
		"_log_phone_event",
		lambda level, event, details: events.append((event, details)),
	)

	asyncio.run(
		media_session._maybe_finalize_utterance(
			pressed_completion_key=pressed_completion_key
		)
	)

	assert handled["transcript"] == "I have been talking this whole time."
	assert transcription_calls == [len(audio)]
	assert media_session.received_speech_sequence >= 1
	assert all(
		event
		not in {
			"voice_call.turn_decision_deferred_for_new_speech",
			"voice_call.turn_decision_deferred_for_possible_speech",
		}
		for event, _ in events
	)


def test_recurring_possible_speech_bursts_stop_deferring_after_long_pause(
	monkeypatch,
) -> None:
	# Distinct possible-speech bursts recurring faster than each authoritative
	# provider call could otherwise defer a gate-path decision forever. After the
	# same long-pause bound that force-finalizes an "incomplete" gate verdict,
	# they stop deferring.
	audio = b"\x01\x00" * int(24000 * 0.5)
	events = []
	handled = {}

	def fake_gate(**kwargs):
		return phone_calls.VoiceTurnCompletionDecision(
			state="complete",
			clarifying_prompt="",
		)

	def fake_transcribe(pcm_audio):
		return "My knee is sore."

	async def fake_to_thread(func, *args, **kwargs):
		media_session.received_possible_speech_sequence += 1
		return func(*args, **kwargs)

	async def fake_handle_final_transcript(transcript, **kwargs):
		handled["transcript"] = transcript
		await media_session._cancel_waiting_sound(kwargs.get("waiting_task"))

	async def fake_play_waiting_sound():
		await asyncio.Event().wait()

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		SimpleNamespace(),
		_voice_session(consent_status="account"),
	)
	now = time.monotonic()
	media_session.utterance_audio.extend(audio)
	media_session.utterance_started_at = now - (
		phone_calls.SEMANTIC_GATE_FORCE_FINALIZE_PAUSE_SECONDS + 6.0
	)
	media_session.last_audio_received_at = now - (
		phone_calls.SEMANTIC_GATE_FORCE_FINALIZE_PAUSE_SECONDS + 1.0
	)
	media_session.next_gate_check_at = 0.0
	media_session.latest_transcript = "My knee is sore."
	media_session.fallback_transcript_taken_at = time.monotonic()
	media_session._handle_final_transcript = fake_handle_final_transcript
	media_session._play_waiting_sound = fake_play_waiting_sound
	monkeypatch.setattr(phone_calls, "judge_voice_turn_completion", fake_gate)
	monkeypatch.setattr(phone_calls, "_transcribe_phone_pcm", fake_transcribe)
	monkeypatch.setattr(phone_calls.asyncio, "to_thread", fake_to_thread)
	monkeypatch.setattr(
		phone_calls,
		"_log_phone_event",
		lambda level, event, details: events.append((event, details)),
	)

	asyncio.run(media_session._maybe_finalize_utterance(pressed_completion_key=False))

	assert handled["transcript"] == "My knee is sore."
	assert media_session.received_possible_speech_sequence >= 2
	assert all(
		event != "voice_call.turn_decision_deferred_for_possible_speech"
		for event, _ in events
	)


def test_turn_gate_failure_defers_prompt_when_new_speech_arrives(monkeypatch) -> None:
	audio = b"\x01\x00" * int(24000 * 0.5)
	events = []
	spoken = []

	def fail_gate(**kwargs):
		raise RuntimeError("gate failed")

	async def fake_speak_with_tts_retry(text, **kwargs):
		spoken.append(text)
		return text, phone_calls.PlaybackResult(
			delivered_chars=len(text),
			interrupted=False,
			delivered_text=text,
		)

	async def fake_to_thread(func, *args, **kwargs):
		# The gate is dispatched through the safety-identifier wrapper, so it
		# arrives as the wrapped callback rather than as `func`. Match either
		# shape so this simulation keeps firing if that dispatch changes.
		if func is fail_gate or fail_gate in args:
			media_session.received_speech_sequence += 1
		return func(*args, **kwargs)

	def fake_log(level, event, details):
		events.append((level, event, details))

	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("fake _speak_with_tts_retry should handle playback")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(),
	)
	now = time.monotonic()
	media_session.utterance_audio.extend(audio)
	media_session.utterance_started_at = now - 6.0
	media_session.last_audio_received_at = now - 5.5
	media_session.next_gate_check_at = 0.0
	media_session.latest_transcript = "I am still talking"
	media_session.fallback_transcript_taken_at = time.monotonic()
	media_session._speak_with_tts_retry = fake_speak_with_tts_retry
	monkeypatch.setattr(phone_calls, "judge_voice_turn_completion", fail_gate)
	monkeypatch.setattr(phone_calls.asyncio, "to_thread", fake_to_thread)
	monkeypatch.setattr(phone_calls, "_log_phone_event", fake_log)

	asyncio.run(media_session._maybe_finalize_utterance(pressed_completion_key=False))

	assert spoken == []
	assert media_session.utterance_audio == bytearray(audio)
	assert events[0][1] == "voice_call.turn_decision_deferred_for_new_speech"
	assert events[0][2]["stage"] == "semantic_gate_error"


def test_final_transcription_failure_defers_when_new_speech_arrives(monkeypatch) -> None:
	audio = b"\x01\x00" * int(24000 * 0.5)
	events = []

	def fake_gate(**kwargs):
		return phone_calls.VoiceTurnCompletionDecision(
			state="complete",
			clarifying_prompt="",
		)

	def fail_transcribe(pcm_audio):
		raise phone_calls.TranscriptionError("transcription failed")

	async def fake_handle_transcription_failure(exc):
		raise AssertionError("stale transcription failure must not clear utterance")

	async def fake_to_thread(func, *args, **kwargs):
		if func is fail_transcribe:
			media_session.received_speech_sequence += 1
		return func(*args, **kwargs)

	def fake_log(level, event, details):
		events.append((level, event, details))

	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("no playback expected")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(consent_status="account"),
	)
	now = time.monotonic()
	media_session.utterance_audio.extend(audio)
	media_session.utterance_started_at = now - 6.0
	media_session.last_audio_received_at = now - 5.5
	media_session.next_gate_check_at = 0.0
	media_session.latest_transcript = "old fragment"
	media_session.fallback_transcript_taken_at = time.monotonic()
	media_session._handle_transcription_failure = fake_handle_transcription_failure
	monkeypatch.setattr(phone_calls, "judge_voice_turn_completion", fake_gate)
	monkeypatch.setattr(phone_calls, "_transcribe_phone_pcm", fail_transcribe)
	monkeypatch.setattr(phone_calls.asyncio, "to_thread", fake_to_thread)
	monkeypatch.setattr(phone_calls, "_log_phone_event", fake_log)

	asyncio.run(media_session._maybe_finalize_utterance(pressed_completion_key=False))

	assert media_session.utterance_audio == bytearray(audio)
	assert events[-1][1] == "voice_call.turn_decision_deferred_for_new_speech"
	assert events[-1][2]["stage"] == "final_transcription_error"


def test_final_transcription_sdk_error_prompts_repeat_without_ending_call(
	monkeypatch,
) -> None:
	# Raw provider/network errors are not TranscriptionError subclasses; they
	# must still take the ask-to-repeat path instead of tearing down the call.
	audio = b"\x01\x00" * int(24000 * 0.5)
	events = []
	prompts = []
	prompt_kwargs = []

	def fake_gate(**kwargs):
		return phone_calls.VoiceTurnCompletionDecision(
			state="complete",
			clarifying_prompt="",
		)

	def fail_transcribe(pcm_audio):
		raise RuntimeError("provider connection dropped")

	async def fake_to_thread(func, *args, **kwargs):
		return func(*args, **kwargs)

	async def fake_speak_with_tts_retry(text, **kwargs):
		prompts.append(text)
		prompt_kwargs.append(kwargs)
		return text, phone_calls.PlaybackResult(
			delivered_chars=len(text),
			interrupted=False,
			delivered_text=text,
		)

	def fake_log(level, event, details):
		events.append((level, event, details))

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		SimpleNamespace(),
		_voice_session(consent_status="account"),
	)
	now = time.monotonic()
	media_session.utterance_audio.extend(audio)
	media_session.utterance_started_at = now - 6.0
	media_session.last_audio_received_at = now - 5.5
	media_session.next_gate_check_at = 0.0
	media_session.latest_transcript = "old fragment"
	media_session.fallback_transcript_taken_at = time.monotonic()
	media_session._speak_with_tts_retry = fake_speak_with_tts_retry
	monkeypatch.setattr(phone_calls, "judge_voice_turn_completion", fake_gate)
	monkeypatch.setattr(phone_calls, "_transcribe_phone_pcm", fail_transcribe)
	monkeypatch.setattr(phone_calls.asyncio, "to_thread", fake_to_thread)
	monkeypatch.setattr(phone_calls, "_log_phone_event", fake_log)

	asyncio.run(media_session._maybe_finalize_utterance(pressed_completion_key=False))

	assert not media_session.utterance_audio
	assert prompts and "say it again" in prompts[0].lower()
	assert prompt_kwargs[0]["response_generation_speech_sequence"] == 0
	assert any(
		event[1] == "voice_call.final_transcription_failed" for event in events
	)


def test_incomplete_turn_gate_keeps_listening_silently(monkeypatch) -> None:
	audio = b"\x01\x00" * int(24000 * 0.5)
	spoken = []

	def fake_gate(**kwargs):
		return phone_calls.VoiceTurnCompletionDecision(
			state="incomplete",
			clarifying_prompt="Please keep speaking.",
		)

	async def fake_speak_with_tts_retry(text, **kwargs):
		spoken.append(text)
		return text, phone_calls.PlaybackResult(
			delivered_chars=len(text),
			interrupted=False,
			delivered_text=text,
		)

	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("no playback expected")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(),
	)
	now = time.monotonic()
	media_session.utterance_audio.extend(audio)
	media_session.utterance_started_at = now - 6.0
	media_session.last_audio_received_at = now - 5.5
	media_session.next_gate_check_at = 0.0
	media_session.latest_transcript = "I am trying to remember"
	media_session.fallback_transcript_taken_at = time.monotonic()
	media_session._speak_with_tts_retry = fake_speak_with_tts_retry
	monkeypatch.setattr(phone_calls, "judge_voice_turn_completion", fake_gate)

	asyncio.run(media_session._maybe_finalize_utterance(pressed_completion_key=False))

	assert spoken == []
	assert media_session.utterance_audio == bytearray(audio)


def test_long_incomplete_turn_gate_pause_finalizes_fragment(monkeypatch) -> None:
	audio = b"\x01\x00" * int(24000 * 0.5)
	handled = {}
	events = []

	def fake_gate(**kwargs):
		handled["gate_kwargs"] = kwargs
		return phone_calls.VoiceTurnCompletionDecision(
			state="incomplete",
			clarifying_prompt="",
			usage={"total_tokens": 11},
		)

	def fake_transcribe(pcm_audio):
		handled["audio_len"] = len(pcm_audio)
		return "I want to ask about walking"

	async def fake_handle_final_transcript(transcript, **kwargs):
		await media_session._cancel_waiting_sound(kwargs.get("waiting_task"))
		handled["transcript"] = transcript

	def fake_log(level, event, details):
		events.append((level, event, details))

	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("no playback expected")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(),
	)
	now = time.monotonic()
	media_session.utterance_audio.extend(audio)
	media_session.utterance_started_at = now - (
		phone_calls.SEMANTIC_GATE_FORCE_FINALIZE_PAUSE_SECONDS + 2.0
	)
	media_session.last_audio_received_at = now - (
		phone_calls.SEMANTIC_GATE_FORCE_FINALIZE_PAUSE_SECONDS + 1.0
	)
	media_session.next_gate_check_at = 0.0
	media_session.latest_transcript = "I want to ask about walking"
	media_session.fallback_transcript_taken_at = time.monotonic()
	media_session._handle_final_transcript = fake_handle_final_transcript

	async def fake_play_waiting_sound():
		await asyncio.Event().wait()

	media_session._play_waiting_sound = fake_play_waiting_sound
	monkeypatch.setattr(phone_calls, "judge_voice_turn_completion", fake_gate)
	monkeypatch.setattr(phone_calls, "_transcribe_phone_pcm", fake_transcribe)
	monkeypatch.setattr(phone_calls, "_log_phone_event", fake_log)

	asyncio.run(media_session._maybe_finalize_utterance(pressed_completion_key=False))

	assert handled["gate_kwargs"]["pause_duration_seconds"] >= (
		phone_calls.SEMANTIC_GATE_FORCE_FINALIZE_PAUSE_SECONDS
	)
	assert handled["audio_len"] == len(audio)
	assert handled["transcript"] == "I want to ask about walking"
	assert [event for _, event, _ in events] == [
		"voice_call.turn_gate_decision",
		"voice_call.turn_gate_force_finalized",
	]
	assert events[0][2]["state"] == "incomplete"
	assert events[0][2]["usage"] == {"total_tokens": 11}


def test_speak_frames_tts_pcm_into_acs_20ms_messages(monkeypatch) -> None:
	frame_bytes = phone_calls.CALL_AUDIO_FRAME_BYTES
	raw_audio = (b"\x01\x00" * (frame_bytes // 2)) + b"\x02\x00"

	async def fake_iter_tts_pcm_chunks(text):
		yield raw_audio[:7]
		yield raw_audio[7:]

	class FakeWebSocket:
		def __init__(self):
			self.sent = []

		async def send(self, message):
			self.sent.append(json.loads(message))

	websocket = FakeWebSocket()
	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		websocket,
		_voice_session(),
	)
	monkeypatch.setattr(phone_calls, "_iter_tts_pcm_chunks", fake_iter_tts_pcm_chunks)
	monkeypatch.setattr(phone_calls.asyncio, "sleep", lambda seconds: _async_noop())

	result = asyncio.run(media_session._speak("Hello."))

	sent_audio = [
		base64.b64decode(message["AudioData"]["Data"])
		for message in websocket.sent
	]
	assert [len(chunk) for chunk in sent_audio] == [frame_bytes, frame_bytes]
	assert sent_audio[0] == raw_audio[:frame_bytes]
	assert sent_audio[1].startswith(raw_audio[frame_bytes:])
	assert sent_audio[1].endswith(b"\x00" * (frame_bytes - 2))
	assert result.interrupted is False
	assert result.delivered_text == "Hello."


def test_waiting_sound_handoff_occurs_only_after_first_tts_frame(monkeypatch) -> None:
	events = []
	first_frame_ready = asyncio.Event()

	class FakeWebSocket:
		async def send(self, message):
			events.append("response_audio_sent")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(consent_status="account"),
	)

	async def fake_waiting_sound():
		events.append("waiting_started")
		try:
			await asyncio.Event().wait()
		finally:
			events.append("waiting_stopped")

	async def fake_iter_tts_pcm_chunks(text):
		events.append("tts_requested")
		await first_frame_ready.wait()
		events.append("tts_first_frame_ready")
		yield b"\x01\x00" * (phone_calls.CALL_AUDIO_FRAME_BYTES // 2)

	monkeypatch.setattr(phone_calls, "_iter_tts_pcm_chunks", fake_iter_tts_pcm_chunks)
	monkeypatch.setattr(phone_calls.asyncio, "sleep", lambda seconds: _async_noop())

	async def run_handoff():
		waiting_task = asyncio.create_task(fake_waiting_sound())
		await asyncio.sleep(0)
		speak_task = asyncio.create_task(
			media_session._speak("Hello.", waiting_task=waiting_task)
		)
		await asyncio.sleep(0)
		assert not waiting_task.done()
		assert "response_audio_sent" not in events
		first_frame_ready.set()
		return await speak_task

	result = asyncio.run(run_handoff())

	assert result.delivered_text == "Hello."
	assert events.index("tts_first_frame_ready") < events.index("waiting_stopped")
	assert events.index("waiting_stopped") < events.index("response_audio_sent")


def test_new_speech_during_first_tts_frame_prevents_playback(monkeypatch) -> None:
	waiting_stopped = asyncio.Event()

	class FakeWebSocket:
		def __init__(self):
			self.sent = []

		async def send(self, message):
			self.sent.append(message)

	websocket = FakeWebSocket()
	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		websocket,
		_voice_session(consent_status="account"),
	)

	async def fake_waiting_sound():
		try:
			await asyncio.Event().wait()
		finally:
			waiting_stopped.set()

	async def fake_iter_tts_pcm_chunks(text):
		# Sustained caller speech above the ordinary start threshold but below
		# the higher barge-in threshold must still stale an answer that has not
		# emitted any audio yet.
		for _ in range(phone_calls.CALLER_SPEECH_START_FRAME_COUNT):
			media_session._observe_received_audio_energy(
				phone_calls.CALLER_SPEECH_START_ENERGY_THRESHOLD + 0.001
			)
		yield b"\x01\x00" * (phone_calls.CALL_AUDIO_FRAME_BYTES // 2)

	monkeypatch.setattr(phone_calls, "_iter_tts_pcm_chunks", fake_iter_tts_pcm_chunks)

	async def run_handoff():
		waiting_task = asyncio.create_task(fake_waiting_sound())
		await asyncio.sleep(0)
		result = await media_session._speak(
			"Hello.",
			waiting_task=waiting_task,
			response_generation_speech_sequence=0,
		)
		return result, waiting_task

	result, waiting_task = asyncio.run(run_handoff())

	assert result == phone_calls.PlaybackResult(0, True, "")
	assert websocket.sent == []
	assert media_session.interrupt_requested.is_set() is False
	assert media_session.received_speech_sequence > 0
	assert waiting_task.done()
	assert waiting_stopped.is_set()


def test_barge_in_is_preserved_after_waiting_task_has_finished(monkeypatch) -> None:
	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("barge-in must suppress response audio")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(consent_status="account"),
	)

	async def fail_if_tts_starts(text):
		raise AssertionError("barge-in must suppress response TTS")
		yield b""

	monkeypatch.setattr(phone_calls, "_iter_tts_pcm_chunks", fail_if_tts_starts)

	async def run_after_barge_in():
		waiting_task = asyncio.create_task(_async_noop())
		await waiting_task
		media_session.interrupt_requested.set()
		return await media_session._speak("Hello.", waiting_task=waiting_task)

	result = asyncio.run(run_after_barge_in())

	assert result == phone_calls.PlaybackResult(0, True, "")
	assert media_session.interrupt_requested.is_set()


def test_barge_in_during_waiting_sound_handoff_prevents_response_audio(
	monkeypatch,
) -> None:
	class FakeWebSocket:
		def __init__(self):
			self.sent = []

		async def send(self, message):
			self.sent.append(message)

	websocket = FakeWebSocket()
	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		websocket,
		_voice_session(consent_status="account"),
	)

	async def fake_waiting_sound():
		try:
			await asyncio.Event().wait()
		finally:
			# Simulate barge-in landing while _speak awaits waiting-task cleanup.
			media_session.interrupt_requested.set()

	async def fake_iter_tts_pcm_chunks(text):
		yield b"\x01\x00" * (phone_calls.CALL_AUDIO_FRAME_BYTES // 2)

	monkeypatch.setattr(phone_calls, "_iter_tts_pcm_chunks", fake_iter_tts_pcm_chunks)

	async def run_handoff():
		waiting_task = asyncio.create_task(fake_waiting_sound())
		await asyncio.sleep(0)
		return await media_session._speak("Hello.", waiting_task=waiting_task)

	result = asyncio.run(run_handoff())

	assert result == phone_calls.PlaybackResult(0, True, "")
	assert websocket.sent == []
	assert media_session.interrupt_requested.is_set()


def test_barge_in_during_first_response_frame_pacing_prevents_send(
	monkeypatch,
) -> None:
	clock = [1.005]

	class FakeWebSocket:
		def __init__(self):
			self.sent = []

		async def send(self, message):
			self.sent.append(message)

	websocket = FakeWebSocket()
	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		websocket,
		_voice_session(consent_status="account"),
	)
	media_session._last_outbound_audio_frame_sent_at = 1.0

	async def fake_iter_tts_pcm_chunks(text):
		yield b"\x01\x00" * (phone_calls.CALL_AUDIO_FRAME_BYTES // 2)

	async def fake_sleep(seconds):
		clock[0] += seconds
		media_session.interrupt_requested.set()

	monkeypatch.setattr(phone_calls.time, "monotonic", lambda: clock[0])
	monkeypatch.setattr(phone_calls.asyncio, "sleep", fake_sleep)
	monkeypatch.setattr(phone_calls, "_iter_tts_pcm_chunks", fake_iter_tts_pcm_chunks)

	result = asyncio.run(media_session._speak("Hello."))

	assert result == phone_calls.PlaybackResult(0, True, "")
	assert websocket.sent == []
	assert media_session.interrupt_requested.is_set()


def test_barge_in_while_response_frame_waits_for_send_lock_prevents_send() -> None:
	class FakeWebSocket:
		def __init__(self):
			self.sent = []

		async def send(self, message):
			self.sent.append(message)

	websocket = FakeWebSocket()
	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		websocket,
		_voice_session(consent_status="account"),
	)
	frame = b"\x01\x00" * (phone_calls.CALL_AUDIO_FRAME_BYTES // 2)

	async def run_contention():
		await media_session.websocket_send_lock.acquire()
		try:
			send_task = asyncio.create_task(
				media_session._send_paced_audio_frame(
					frame,
					next_frame_at=time.monotonic(),
					abort_if_interrupted=True,
				)
			)
			await asyncio.sleep(0)
			media_session.interrupt_requested.set()
		finally:
			media_session.websocket_send_lock.release()
		return await send_task

	next_frame_at = asyncio.run(run_contention())

	assert next_frame_at is None
	assert websocket.sent == []


def test_new_speech_while_first_frame_waits_for_send_lock_prevents_send() -> None:
	class FakeWebSocket:
		def __init__(self):
			self.sent = []

		async def send(self, message):
			self.sent.append(message)

	websocket = FakeWebSocket()
	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		websocket,
		_voice_session(consent_status="account"),
	)
	frame = b"\x01\x00" * (phone_calls.CALL_AUDIO_FRAME_BYTES // 2)

	async def run_contention():
		await media_session.websocket_send_lock.acquire()
		try:
			send_task = asyncio.create_task(
				media_session._send_paced_audio_frame(
					frame,
					next_frame_at=time.monotonic(),
					abort_if_speech_sequence_changed=0,
				)
			)
			await asyncio.sleep(0)
			media_session.received_speech_sequence = 1
		finally:
			media_session.websocket_send_lock.release()
		return await send_task

	next_frame_at = asyncio.run(run_contention())

	assert next_frame_at is None
	assert websocket.sent == []


def test_next_tts_phrase_prefetches_while_current_phrase_plays(monkeypatch) -> None:
	events = []
	second_phrase_started = asyncio.Event()
	frame = b"\x01\x00" * (phone_calls.CALL_AUDIO_FRAME_BYTES // 2)

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		SimpleNamespace(),
		_voice_session(consent_status="account"),
	)

	async def fake_iter_tts_pcm_chunks(group_text):
		events.append(f"{group_text}_started")
		if group_text == "Two.":
			second_phrase_started.set()
		yield frame
		if group_text == "One.":
			await second_phrase_started.wait()
			events.append("One._finished")
			yield frame

	async def fake_send_paced_audio_frame(pcm_frame, *, next_frame_at, **kwargs):
		events.append("frame_sent")
		await asyncio.sleep(0)
		return next_frame_at + 0.02

	media_session._send_paced_audio_frame = fake_send_paced_audio_frame
	monkeypatch.setattr(phone_calls, "SPOKEN_PHRASE_GROUP_MAX_CHARS", 5)
	monkeypatch.setattr(phone_calls, "_iter_tts_pcm_chunks", fake_iter_tts_pcm_chunks)

	result = asyncio.run(asyncio.wait_for(media_session._speak("One. Two."), 1.0))

	assert result.delivered_text == "One. Two."
	assert events.index("Two._started") < events.index("One._finished")


def test_paced_audio_rebases_without_catch_up_burst(monkeypatch) -> None:
	clock = [0.0]
	sleep_calls = []

	class FakeWebSocket:
		async def send(self, message):
			# Simulate a socket send that took longer than one 20 ms audio frame.
			clock[0] += 0.03

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(consent_status="account"),
	)

	async def fake_sleep(seconds):
		sleep_calls.append(seconds)
		clock[0] += seconds

	monkeypatch.setattr(phone_calls.time, "monotonic", lambda: clock[0])
	monkeypatch.setattr(phone_calls.asyncio, "sleep", fake_sleep)
	frame = b"\x01\x00" * (phone_calls.CALL_AUDIO_FRAME_BYTES // 2)

	next_frame_at = asyncio.run(
		media_session._send_paced_audio_frame(frame, next_frame_at=0.0)
	)

	assert sleep_calls == [pytest.approx(0.02)]
	assert next_frame_at == pytest.approx(0.05)
	assert clock[0] == pytest.approx(0.05)


def test_paced_audio_absorbs_normal_send_time_without_drift(monkeypatch) -> None:
	clock = [0.0]
	send_times = []
	sleep_calls = []

	class FakeWebSocket:
		async def send(self, message):
			send_times.append(clock[0])
			clock[0] += 0.001

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(consent_status="account"),
	)

	async def fake_sleep(seconds):
		sleep_calls.append(seconds)
		clock[0] += seconds

	monkeypatch.setattr(phone_calls.time, "monotonic", lambda: clock[0])
	monkeypatch.setattr(phone_calls.asyncio, "sleep", fake_sleep)
	frame = b"\x01\x00" * (phone_calls.CALL_AUDIO_FRAME_BYTES // 2)

	async def send_two_frames():
		next_frame_at = await media_session._send_paced_audio_frame(
			frame,
			next_frame_at=0.0,
		)
		assert next_frame_at is not None
		return await media_session._send_paced_audio_frame(
			frame,
			next_frame_at=next_frame_at,
		)

	next_frame_at = asyncio.run(send_two_frames())

	assert send_times == [pytest.approx(0.0), pytest.approx(0.02)]
	assert sleep_calls == [pytest.approx(0.019), pytest.approx(0.019)]
	assert next_frame_at == pytest.approx(0.04)
	assert clock[0] == pytest.approx(0.04)


def test_paced_audio_preserves_cadence_across_waiting_sound_handoff(
	monkeypatch,
) -> None:
	clock = [1.005]
	send_times = []
	sleep_calls = []

	class FakeWebSocket:
		async def send(self, message):
			send_times.append(clock[0])

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(consent_status="account"),
	)
	# The waiting loop sent at t=1.000 and was cancelled during its post-frame
	# sleep when the first response frame became ready five milliseconds later.
	media_session._last_outbound_audio_frame_sent_at = 1.0

	async def fake_sleep(seconds):
		sleep_calls.append(seconds)
		clock[0] += seconds

	monkeypatch.setattr(phone_calls.time, "monotonic", lambda: clock[0])
	monkeypatch.setattr(phone_calls.asyncio, "sleep", fake_sleep)
	frame = b"\x01\x00" * (phone_calls.CALL_AUDIO_FRAME_BYTES // 2)

	next_frame_at = asyncio.run(
		media_session._send_paced_audio_frame(frame, next_frame_at=clock[0])
	)

	assert send_times == [pytest.approx(1.02)]
	assert sleep_calls == [pytest.approx(0.015), pytest.approx(0.02)]
	assert next_frame_at == pytest.approx(1.04)
	assert clock[0] == pytest.approx(1.04)


def test_tts_queue_cancellation_wakes_executor_side_get() -> None:
	chunk_queue = phone_calls.queue.Queue(maxsize=1)
	cancel_event = phone_calls.threading.Event()

	phone_calls._cancel_tts_queue_stream(chunk_queue, cancel_event)

	assert cancel_event.is_set()
	assert chunk_queue.get_nowait() is None


def test_turn_gate_failure_prompts_without_clearing_utterance(monkeypatch) -> None:
	audio = b"\x01\x00" * int(24000 * 0.5)
	events = []
	spoken = []

	def fail_gate(**kwargs):
		raise RuntimeError("gate failed")

	async def fake_speak_with_tts_retry(text, **kwargs):
		spoken.append(text)
		return text, phone_calls.PlaybackResult(
			delivered_chars=len(text),
			interrupted=False,
			delivered_text=text,
		)

	def fake_log(level, event, details):
		events.append((level, event, details))

	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("fake _speak_with_tts_retry should handle playback")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(),
	)
	now = time.monotonic()
	media_session.utterance_audio.extend(audio)
	media_session.utterance_started_at = now - 6.0
	media_session.last_audio_received_at = now - 5.5
	media_session.next_gate_check_at = 0.0
	media_session.latest_transcript = "I am not done yet"
	media_session.fallback_transcript_taken_at = time.monotonic()
	media_session._speak_with_tts_retry = fake_speak_with_tts_retry
	monkeypatch.setattr(phone_calls, "judge_voice_turn_completion", fail_gate)
	monkeypatch.setattr(phone_calls, "_log_phone_event", fake_log)

	asyncio.run(media_session._maybe_finalize_utterance(pressed_completion_key=False))

	assert media_session.utterance_audio == bytearray(audio)
	assert "press pound when you are done" in spoken[0]
	assert events[0][1] == "voice_call.turn_gate_failed"
	assert events[0][2]["partial_transcript"]["sha3_256"]


def test_response_playback_skips_when_caller_speaks_during_generation(monkeypatch) -> None:
	inserted_turns = []
	events = []

	class FakeSimpleChatService:
		def handle_user_message(self, *args, **kwargs):
			return SimpleNamespace(
				response="Use the special soap as instructed in your package.",
				turn_id="c" * 64,
				escalation_count=0,
				citation_count=0,
				tool_iterations=2,
			)

	async def fake_play_waiting_sound():
		return None

	async def fake_speak_with_tts_retry(text, **kwargs):
		raise AssertionError("stale answer must not be spoken after caller resumes")

	async def fake_to_thread(func, *args, **kwargs):
		result = func(*args, **kwargs)
		target = (
			args[0]
			if func is phone_calls._call_with_optional_safety_identifier and args
			else func
		)
		if getattr(target, "__name__", "") == "handle_user_message":
			media_session.received_speech_sequence += 1
		return result

	def fake_insert_voice_call_turn(**kwargs):
		inserted_turns.append(kwargs)

	def fake_log(level, event, details):
		events.append((level, event, details))

	service = SimpleNamespace(
		tables=TEST_OBSERVABILITY_TABLES,
		simple_chat_service=FakeSimpleChatService(),
		insert_voice_call_turn=fake_insert_voice_call_turn,
		update_voice_call_session=lambda *args, **kwargs: None,
	)

	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("no playback expected")

	media_session = phone_calls.VoiceMediaSession(
		service,
		FakeWebSocket(),
		_voice_session(consent_status="account"),
	)
	media_session._play_waiting_sound = fake_play_waiting_sound
	media_session._speak_with_tts_retry = fake_speak_with_tts_retry
	monkeypatch.setattr(phone_calls.asyncio, "to_thread", fake_to_thread)
	monkeypatch.setattr(phone_calls, "adapt_spoken_response", lambda **kwargs: None)
	monkeypatch.setattr(phone_calls, "_log_phone_event", fake_log)

	asyncio.run(media_session._handle_final_transcript("What soap should I use?"))

	assert len(inserted_turns) == 1
	assert inserted_turns[0]["spoken_response"] is None
	assert inserted_turns[0]["playback"].interrupted is True
	assert inserted_turns[0]["details"]["spoken_playback_skipped_for_new_speech"] is True
	assert media_session.turn_idx == 1
	assert "before that answer was played" in media_session.last_interruption_context
	assert events[0][1] == "voice_call.spoken_response_skipped_for_new_speech"


def test_total_tts_failure_still_records_the_voice_turn(monkeypatch) -> None:
	# When both TTS attempts fail, _speak_with_tts_retry closes the session and
	# returns None. The canonical chat turn already exists, so the voice-turn
	# record must still be written with an explicit playback-failed marker.
	inserted_turns = []

	class FakeSimpleChatService:
		def handle_user_message(self, *args, **kwargs):
			return SimpleNamespace(
				response="Use the special soap as instructed in your package.",
				turn_id="c" * 64,
				escalation_count=0,
				citation_count=0,
				tool_iterations=2,
			)

	async def fake_play_waiting_sound():
		return None

	async def fake_speak_with_tts_retry(text, **kwargs):
		return None

	async def fake_to_thread(func, *args, **kwargs):
		return func(*args, **kwargs)

	def fake_insert_voice_call_turn(**kwargs):
		inserted_turns.append(kwargs)

	service = SimpleNamespace(
		tables=TEST_OBSERVABILITY_TABLES,
		simple_chat_service=FakeSimpleChatService(),
		insert_voice_call_turn=fake_insert_voice_call_turn,
		update_voice_call_session=lambda *args, **kwargs: None,
	)
	media_session = phone_calls.VoiceMediaSession(
		service,
		SimpleNamespace(),
		_voice_session(consent_status="account"),
	)
	media_session._play_waiting_sound = fake_play_waiting_sound
	media_session._speak_with_tts_retry = fake_speak_with_tts_retry
	monkeypatch.setattr(phone_calls.asyncio, "to_thread", fake_to_thread)
	monkeypatch.setattr(
		phone_calls,
		"adapt_spoken_response",
		lambda **kwargs: SimpleNamespace(
			spoken_text="Use the special soap from your package.",
			usage={"total_tokens": 5},
		),
	)
	monkeypatch.setattr(phone_calls, "_log_phone_event", lambda *args: None)

	asyncio.run(media_session._handle_final_transcript("What soap should I use?"))

	assert len(inserted_turns) == 1
	assert inserted_turns[0]["turn_id"] == "c" * 64
	assert inserted_turns[0]["spoken_response"] == (
		"Use the special soap from your package."
	)
	assert inserted_turns[0]["playback"] is None
	assert inserted_turns[0]["details"]["spoken_playback_failed"] is True
	assert media_session.turn_idx == 1


def test_insert_voice_call_turn_allows_skipped_playback_without_spoken_response(
	monkeypatch,
) -> None:
	monkeypatch.setenv("CARIS_RAG_LOG_USER_INPUTS_PLAINTEXT", "true")
	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		voice_call_id = "d" * 64
		with connect_rag() as conn, conn.transaction():
			conn.execute(
				sql.SQL(
					"""
					INSERT INTO {} (
						voice_call_id,
						status,
						link_status,
						consent_status,
						details,
						caris_version
					)
					VALUES (%s, 'active', 'unlinked', 'spoken', '{{}}'::jsonb, %s)
					"""
				).format(sql.Identifier(TEST_OBSERVABILITY_TABLES.voice_call_sessions)),
				(voice_call_id, phone_calls.CARIS_VERSION),
			)

		service = PhoneCallService(tables=TEST_OBSERVABILITY_TABLES)
		assert service.next_voice_turn_idx(voice_call_id) == 0
		service.insert_voice_call_turn(
			voice_call_id=voice_call_id,
			turn_id=None,
			turn_idx=0,
			transcript="What soap should I use?",
			spoken_response=None,
			playback=phone_calls.PlaybackResult(
				delivered_chars=0,
				interrupted=True,
				delivered_text="",
			),
			details={"spoken_playback_skipped_for_new_speech": True},
		)

		with connect_rag() as conn, conn.transaction():
			row = conn.execute(
				sql.SQL(
					"""
					SELECT
						spoken_response_hash,
						spoken_response_logging_mode,
						spoken_response_text,
						spoken_response_interrupted,
						spoken_response_delivered_chars,
						spoken_response_delivered_text
					FROM {}
					WHERE voice_call_id = %s
					"""
				).format(sql.Identifier(TEST_OBSERVABILITY_TABLES.voice_call_turns)),
				(voice_call_id,),
			).fetchone()
		assert row == (
			None,
			None,
			None,
			True,
			0,
			None,
		)
		# A reconnected media session must resume after the persisted maximum.
		assert service.next_voice_turn_idx(voice_call_id) == 1
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)


def test_turn_gate_uses_voice_control_tier(monkeypatch) -> None:
	calls = []

	def fake_generate(**kwargs):
		calls.append(kwargs)
		return LLMStructuredResponse(
			output_text='{"state":"incomplete","clarifying_prompt":""}'
		)

	monkeypatch.setattr(phone_calls, "generate_structured_llm_response", fake_generate)

	decision = phone_calls.judge_voice_turn_completion(
		partial_transcript="my knee has been",
		pause_duration_seconds=5.5,
		utterance_duration_seconds=9.0,
	)

	assert decision.state == "incomplete"
	assert calls[0]["tier"] == "voice_control"
	assert calls[0]["schema_name"] == "voice_turn_completion_gate"
	gate_input = json.loads(calls[0]["input"])
	assert gate_input["partial_transcript"] == "my knee has been"
	assert "pressed_completion_key" not in gate_input


def test_media_token_rejects_expiry_and_tampering() -> None:
	expired = sign_media_token("a" * 64, secret="s", issued_at=1_000)
	with pytest.raises(phone_calls.PhoneSecurityError):
		validate_media_token(expired, secret="s", max_age_seconds=60)
	fresh = sign_media_token("a" * 64, secret="s")
	with pytest.raises(phone_calls.PhoneSecurityError):
		validate_media_token(fresh, secret="wrong-secret")
	with pytest.raises(phone_calls.PhoneSecurityError):
		validate_media_token("not-a-token", secret="s")


def test_handle_media_websocket_rejects_missing_or_invalid_tokens(monkeypatch) -> None:
	monkeypatch.setenv("CARIS_ACS_WEBSOCKET_AUTH_REQUIRED", "false")
	service = PhoneCallService(
		tables=TEST_OBSERVABILITY_TABLES,
		voice_enabled=True,
		media_token_secret="secret",
	)
	with pytest.raises(phone_calls.PhoneSecurityError):
		asyncio.run(service.handle_media_websocket(object(), path="/acs/media"))
	token = sign_media_token("a" * 64, secret="secret")
	mismatched = f"/acs/media?voice_call_id={'b' * 64}&token={token}"
	with pytest.raises(phone_calls.PhoneSecurityError):
		asyncio.run(service.handle_media_websocket(object(), path=mismatched))
	tampered = (
		f"/acs/media?voice_call_id={'a' * 64}"
		f"&token={sign_media_token('a' * 64, secret='other')}"
	)
	with pytest.raises(phone_calls.PhoneSecurityError):
		asyncio.run(service.handle_media_websocket(object(), path=tampered))
	monkeypatch.setenv("CARIS_ACS_WEBSOCKET_AUTH_REQUIRED", "true")
	valid_path = f"/acs/media?voice_call_id={'a' * 64}&token={token}"
	with pytest.raises(phone_calls.PhoneSecurityError):
		asyncio.run(
			service.handle_media_websocket(object(), path=valid_path, headers={})
		)


def test_spoken_phrase_groups_preserve_decimals_and_pack_sentences(monkeypatch) -> None:
	decimal_text = "Take 1.5 tablets."
	assert list(phone_calls._iter_spoken_phrase_groups(decimal_text)) == [
		(decimal_text, len(decimal_text))
	]
	text = "One. Two. Three."
	assert list(phone_calls._iter_spoken_phrase_groups(text)) == [(text, len(text))]
	monkeypatch.setattr(phone_calls, "SPOKEN_PHRASE_GROUP_MAX_CHARS", 5)
	assert list(phone_calls._iter_spoken_phrase_groups(text)) == [
		("One.", 5),
		("Two.", 10),
		("Three.", 16),
	]
	no_terminators = "no terminators at all"
	assert list(phone_calls._iter_spoken_phrase_groups(no_terminators)) == [
		(no_terminators, len(no_terminators))
	]


def test_spoken_phrase_groups_split_cjk_sentences_without_whitespace(
	monkeypatch,
) -> None:
	# CJK writing puts no space after a sentence terminator, so fullwidth
	# terminators must split on their own or a language-matched spoken response
	# would become one unsplittable TTS group with all-or-nothing barge-in.
	cjk_text = "请按时服药。饭后休息一下。有问题请联系护士。"
	assert list(phone_calls._iter_spoken_phrase_groups(cjk_text)) == [
		(cjk_text, len(cjk_text))
	]
	monkeypatch.setattr(phone_calls, "SPOKEN_PHRASE_GROUP_MAX_CHARS", 10)
	assert list(phone_calls._iter_spoken_phrase_groups(cjk_text)) == [
		("请按时服药。", 6),
		("饭后休息一下。", 13),
		("有问题请联系护士。", 22),
	]
	mixed_text = "Take 1.5 tablets. 每天两次。Then rest."
	monkeypatch.setattr(phone_calls, "SPOKEN_PHRASE_GROUP_MAX_CHARS", 20)
	assert list(phone_calls._iter_spoken_phrase_groups(mixed_text)) == [
		("Take 1.5 tablets.", 18),
		("每天两次。Then rest.", len(mixed_text)),
	]


def test_speak_interruption_reports_pure_delivered_prefix(monkeypatch) -> None:
	class FakeWebSocket:
		def __init__(self):
			self.sent = []

		async def send(self, message):
			self.sent.append(message)

	websocket = FakeWebSocket()
	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		websocket,
		_voice_session(),
	)

	async def fake_iter_tts_pcm_chunks(group_text):
		if group_text == "Two.":
			media_session.interrupt_requested.set()
		yield b"\x01\x00" * (phone_calls.CALL_AUDIO_FRAME_BYTES // 2)

	monkeypatch.setattr(phone_calls, "SPOKEN_PHRASE_GROUP_MAX_CHARS", 5)
	monkeypatch.setattr(phone_calls, "_iter_tts_pcm_chunks", fake_iter_tts_pcm_chunks)
	monkeypatch.setattr(phone_calls.asyncio, "sleep", lambda seconds: _async_noop())

	result = asyncio.run(media_session._speak("One. Two."))

	assert result.interrupted is True
	assert result.delivered_chars == 5
	assert result.delivered_text == "One. "
	assert "[interrupted by caller]" not in result.delivered_text
	assert result.pcm_bytes_sent == phone_calls.CALL_AUDIO_FRAME_BYTES
	assert result.audio_seconds_sent == pytest.approx(0.02)
	assert result.first_audio_latency_ms is not None


def test_max_utterance_duration_forces_finalization(monkeypatch) -> None:
	audio = b"\x01\x00" * int(24000 * 0.5)
	handled = {}

	def fail_gate(**kwargs):
		raise AssertionError("gate must not run at the max utterance cap")

	def fake_transcribe(pcm_audio):
		handled["audio_len"] = len(pcm_audio)
		return "capped utterance"

	async def fake_handle_final_transcript(transcript, **kwargs):
		await media_session._cancel_waiting_sound(kwargs.get("waiting_task"))
		handled["transcript"] = transcript

	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("no playback expected")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(consent_status="account"),
	)
	now = time.monotonic()
	media_session.utterance_audio.extend(audio)
	media_session.utterance_started_at = now - (phone_calls.MAX_UTTERANCE_SECONDS + 1.0)
	media_session.last_audio_received_at = now - 0.2
	media_session.next_gate_check_at = now + 60.0
	media_session._handle_final_transcript = fake_handle_final_transcript
	monkeypatch.setattr(phone_calls, "judge_voice_turn_completion", fail_gate)
	monkeypatch.setattr(phone_calls, "_transcribe_phone_pcm", fake_transcribe)

	asyncio.run(media_session._maybe_finalize_utterance(pressed_completion_key=False))

	assert handled["transcript"] == "capped utterance"
	assert handled["audio_len"] == len(audio)


def test_pound_press_finalizes_without_semantic_gate(monkeypatch) -> None:
	audio = b"\x01\x00" * int(24000 * 0.5)
	handled = {}

	def fail_gate(**kwargs):
		raise AssertionError("pound-forced completion must skip the semantic gate")

	def fake_transcribe(pcm_audio):
		handled["audio_len"] = len(pcm_audio)
		return "I am done now"

	async def fake_handle_final_transcript(transcript, **kwargs):
		await media_session._cancel_waiting_sound(kwargs.get("waiting_task"))
		handled["transcript"] = transcript

	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("no playback expected")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(consent_status="account"),
	)
	now = time.monotonic()
	media_session.utterance_audio.extend(audio)
	media_session.utterance_started_at = now - 2.0
	media_session.last_audio_received_at = now - 0.3
	media_session._handle_final_transcript = fake_handle_final_transcript
	monkeypatch.setattr(phone_calls, "judge_voice_turn_completion", fail_gate)
	monkeypatch.setattr(phone_calls, "_transcribe_phone_pcm", fake_transcribe)

	asyncio.run(media_session._maybe_finalize_utterance(pressed_completion_key=True))

	assert handled["transcript"] == "I am done now"
	assert handled["audio_len"] == len(audio)


def test_pound_press_defers_until_receiver_queued_speech_is_drained(
	monkeypatch,
) -> None:
	audio = b"\x01\x00" * int(24000 * 0.5)

	def fail_gate(**kwargs):
		raise AssertionError("pound-forced completion must skip the semantic gate")

	def fail_transcription(pcm_audio):
		raise AssertionError("queued speech must be drained before transcription")

	async def fail_if_finalized(transcript, **kwargs):
		raise AssertionError("queued speech must be drained before finalization")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		SimpleNamespace(),
		_voice_session(consent_status="account"),
	)
	now = time.monotonic()
	media_session.utterance_audio.extend(audio)
	media_session.utterance_started_at = now - 2.0
	media_session.last_audio_received_at = now - 0.3
	# The main loop has handled the pound message, while the receiver has already
	# observed and queued a subsequent caller-speech frame behind it.
	media_session.received_speech_sequence = 1
	media_session.received_possible_speech_sequence = 1
	media_session._handle_final_transcript = fail_if_finalized
	monkeypatch.setattr(phone_calls, "judge_voice_turn_completion", fail_gate)
	monkeypatch.setattr(phone_calls, "_transcribe_phone_pcm", fail_transcription)

	asyncio.run(media_session._maybe_finalize_utterance(pressed_completion_key=True))

	assert media_session.utterance_audio == bytearray(audio)
	assert media_session._receiver_has_queued_speech() is True


def test_reset_utterance_state_clears_provider_audio_buffer() -> None:
	cleared = []

	class FakeRealtime:
		async def clear_audio(self):
			cleared.append(True)

	class FailingRealtime:
		async def clear_audio(self):
			raise RuntimeError("clear failed")

	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("no playback expected")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(),
	)
	media_session.realtime_transcription = FakeRealtime()
	media_session.realtime_uncommitted_audio_bytes = 4_800
	media_session.utterance_audio.extend(b"\x01\x00" * 240)
	media_session.gate_check_count = 3
	media_session.gate_decision_counts = {"incomplete": 2}

	asyncio.run(media_session._reset_utterance_state())

	assert cleared == [True]
	assert media_session.realtime_uncommitted_audio_bytes == 0
	assert not media_session.utterance_audio
	assert media_session.gate_check_count == 0
	assert media_session.gate_decision_counts == {}
	assert media_session.realtime_transcription is not None

	media_session.realtime_transcription = FailingRealtime()
	asyncio.run(media_session._reset_utterance_state())
	assert media_session.realtime_transcription is None


def test_peer_inactivity_detection() -> None:
	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("no playback expected")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(),
	)

	assert media_session._peer_inactive() is False
	media_session.last_media_received_at = time.monotonic() - (
		phone_calls.VOICE_CALL_INACTIVITY_TIMEOUT_SECONDS + 1.0
	)
	assert media_session._peer_inactive() is True


def test_media_receiver_skips_unparseable_frames(monkeypatch) -> None:
	events = []
	audio = _pcm_frame(1800)

	class FakeWebSocket:
		def __init__(self):
			self._messages = iter(["{not-json", build_acs_audio_message(audio)])

		def __aiter__(self):
			return self

		async def __anext__(self):
			try:
				return next(self._messages)
			except StopIteration as exc:
				raise StopAsyncIteration from exc

		async def send(self, message):
			raise AssertionError("no send expected")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(),
	)
	message_queue = asyncio.Queue()
	monkeypatch.setattr(
		phone_calls,
		"_log_phone_event",
		lambda level, event, details: events.append(event),
	)

	asyncio.run(media_session._receive_media_messages(message_queue))

	assert "voice_call.media_message_unparseable" in events
	first = message_queue.get_nowait()
	assert first is not None
	assert first.audio == audio
	assert message_queue.get_nowait() is None


def test_drained_backlog_counts_toward_utterance_cap(monkeypatch) -> None:
	# After a long turn, minutes of queued frames drain into the buffer in
	# milliseconds; the utterance cap must apply to buffered audio duration,
	# not just wall-clock time since the utterance started.
	audio_seconds = phone_calls.MAX_UTTERANCE_SECONDS + 1.0
	audio = b"\x01\x00" * int(24000 * audio_seconds)
	handled = {}

	def fail_gate(**kwargs):
		raise AssertionError("gate must not run past the utterance cap")

	def fake_transcribe(pcm_audio):
		handled["audio_len"] = len(pcm_audio)
		return "drained backlog speech"

	async def fake_handle_final_transcript(transcript, **kwargs):
		await media_session._cancel_waiting_sound(kwargs.get("waiting_task"))
		handled["transcript"] = transcript

	class FakeWebSocket:
		async def send(self, message):
			raise AssertionError("no playback expected")

	media_session = phone_calls.VoiceMediaSession(
		SimpleNamespace(),
		FakeWebSocket(),
		_voice_session(consent_status="account"),
	)
	now = time.monotonic()
	media_session.utterance_audio.extend(audio)
	media_session.utterance_started_at = now - 0.5
	media_session.last_audio_received_at = now - 0.1
	media_session.next_gate_check_at = now + 60.0
	media_session._handle_final_transcript = fake_handle_final_transcript
	monkeypatch.setattr(phone_calls, "judge_voice_turn_completion", fail_gate)
	monkeypatch.setattr(phone_calls, "_transcribe_phone_pcm", fake_transcribe)

	asyncio.run(media_session._maybe_finalize_utterance(pressed_completion_key=False))

	assert handled["transcript"] == "drained backlog speech"
	assert handled["audio_len"] == len(audio)


def test_realtime_session_open_failure_closes_connection(monkeypatch) -> None:
	closed = []

	class FakeConnection:
		async def send(self, payload):
			raise RuntimeError("session.update rejected")

	class FakeManager:
		async def __aenter__(self):
			return FakeConnection()

		async def __aexit__(self, exc_type, exc, tb):
			closed.append(True)

	fake_client = SimpleNamespace(
		realtime=SimpleNamespace(connect=lambda **kwargs: FakeManager())
	)
	monkeypatch.setattr(
		realtime_transcription,
		"get_async_openai_client",
		lambda: fake_client,
	)

	with pytest.raises(realtime_transcription.RealtimeTranscriptionError):
		asyncio.run(OpenAIRealtimeTranscriptionSession().__aenter__())

	assert closed == [True]


def test_realtime_session_cancelled_during_configuration_closes_connection(
	monkeypatch,
) -> None:
	closed = []
	configuration_started = asyncio.Event()

	class FakeConnection:
		async def send(self, payload):
			configuration_started.set()
			await asyncio.Event().wait()

	class FakeManager:
		async def __aenter__(self):
			return FakeConnection()

		async def __aexit__(self, exc_type, exc, tb):
			closed.append(True)

	fake_client = SimpleNamespace(
		realtime=SimpleNamespace(connect=lambda **kwargs: FakeManager())
	)
	monkeypatch.setattr(
		realtime_transcription,
		"get_async_openai_client",
		lambda: fake_client,
	)

	async def cancel_during_configuration():
		session = OpenAIRealtimeTranscriptionSession()
		open_task = asyncio.create_task(session.__aenter__())
		await configuration_started.wait()
		open_task.cancel()
		with pytest.raises(asyncio.CancelledError):
			await open_task
		return session

	session = asyncio.run(cancel_during_configuration())

	assert closed == [True]
	assert session._manager is None
	assert session._connection is None


def test_acs_routes_bypass_csrf_and_return_401_for_missing_bearer(monkeypatch) -> None:
	from backend.entrypoint import create_app

	drop_observability_schema(TEST_OBSERVABILITY_TABLES)
	drop_rag_schema(TEST_TABLES)
	try:
		initialize_observability_schema(TEST_OBSERVABILITY_TABLES, TEST_TABLES)
		monkeypatch.setenv("CARIS_VOICE_ENABLED", "false")
		monkeypatch.setenv("CARIS_ACS_WEBHOOK_AUTH_REQUIRED", "true")
		app = create_app(
			observability_tables=TEST_OBSERVABILITY_TABLES,
			rag_tables=TEST_TABLES,
		)

		with app.test_client() as client:
			# No session and no CSRF token: the ACS endpoints must be exempt
			# from the browser CSRF hook or ACS could never deliver events.
			validation = client.post(
				"/acs/events",
				json=[
					{
						"eventType": "Microsoft.EventGrid.SubscriptionValidationEvent",
						"data": {"validationCode": "abc123"},
					}
				],
			)
			callback = client.post(
				"/acs/callback",
				json={"type": "Microsoft.Communication.CallConnected", "data": {}},
			)

		assert validation.status_code == 200
		assert validation.get_json() == {"validationResponse": "abc123"}
		assert callback.status_code == 401
		assert callback.get_json() == {"error": "Unauthorized."}
	finally:
		drop_observability_schema(TEST_OBSERVABILITY_TABLES)
		drop_rag_schema(TEST_TABLES)
