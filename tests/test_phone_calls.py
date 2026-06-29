import asyncio
import base64
import json
from types import SimpleNamespace

import backend.realtime_transcription as realtime_transcription
from psycopg import sql
import pytest

import backend.phone_calls as phone_calls
from backend.auth import create_user
from backend.llm import LLMStructuredResponse
from backend.phone_calls import (
	PhoneCallService,
	VoiceCallSession,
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
	assert decoded["kind"] == "AudioData"
	assert base64.b64decode(decoded["audioData"]["data"]) == audio
	assert json.loads(build_acs_stop_audio_message()) == {"kind": "StopAudio"}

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
	assert parse_acs_media_message({"kind": "DtmfData", "tone": "#"}).dtmf_tone == "#"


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
		with connect_rag() as conn:
			session_row = conn.execute(
				sql.SQL(
					"""
					SELECT chat_id, consent_status
					FROM {}
					WHERE voice_call_id = %s
					"""
				).format(sql.Identifier(TEST_OBSERVABILITY_TABLES.voice_call_sessions)),
				(result["voice_call_id"],),
			).fetchone()
			assert session_row == (result["chat_id"], "pending")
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
		with connect_rag() as conn:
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


def test_unlinked_consent_classifier_requires_clear_consent() -> None:
	assert phone_calls._classify_unlinked_consent("yes, I consent") == "accept"
	assert phone_calls._classify_unlinked_consent("no, do not continue") == "decline"
	assert phone_calls._classify_unlinked_consent("I have knee pain") == "unknown"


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


def test_realtime_transcription_session_configures_phone_pcm(monkeypatch) -> None:
	sent_payloads = []

	class FakeConnection:
		async def send(self, payload):
			sent_payloads.append(payload)

		async def recv(self):
			return {
				"type": "conversation.item.input_audio_transcription.delta",
				"delta": "hello",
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
		"get_openai_client",
		lambda: fake_client,
	)

	async def run_session():
		async with OpenAIRealtimeTranscriptionSession() as session:
			await session.send_audio(b"\x01\x02")
			await session.commit_audio()
			return await session.receive_delta()

	delta = asyncio.run(run_session())

	assert fake_realtime.connect_kwargs == {"model": "gpt-realtime-whisper"}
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
	assert delta is not None
	assert delta.text == "hello"


def test_media_receiver_interrupts_playback_while_speaking() -> None:
	audio = b"\xff\x7f" * 100

	class FakeWebSocket:
		def __init__(self):
			self._messages = iter([build_acs_audio_message(audio)])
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
	message_queue = asyncio.Queue(maxsize=2)

	asyncio.run(media_session._receive_media_messages(message_queue))

	queued_message = message_queue.get_nowait()
	assert queued_message is not None
	assert queued_message.audio == audio
	assert message_queue.get_nowait() is None
	assert media_session.interrupt_requested.is_set()
	assert websocket.sent == [{"kind": "StopAudio"}]
