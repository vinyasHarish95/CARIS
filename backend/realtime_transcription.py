"""Canonical realtime transcription helper for phone-call partial STT.

Phone calls are the approved streaming-audio exception in ``policies/llm.md``:
the media gateway may use realtime partial transcription to make turn-taking
patient-friendly, while final stored transcripts still go through
``backend.transcription.transcribe_audio``.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import logging
from typing import Any

from backend.openai_client import get_openai_client
from config import REALTIME_TRANSCRIPTION_MODEL, VOICE_CALL_TTS_SAMPLE_RATE_HZ

logger = logging.getLogger(__name__)


class RealtimeTranscriptionError(Exception):
	"""Base exception for realtime phone-call transcription failures."""


@dataclass
class RealtimeTranscriptDelta:
	text: str
	item_id: str | None = None
	final: bool = False
	committed: bool = False


class OpenAIRealtimeTranscriptionSession:
	"""Thin async wrapper over the OpenAI realtime transcription WebSocket.

	The OpenAI SDK's realtime surface is intentionally kept behind this class so
	the ACS gateway does not make direct OpenAI API calls. The wrapper is best
	effort: if a provider-side event shape changes, the final high-accuracy STT
	path remains the source of truth and the gateway can keep listening without
	treating partial transcript loss as a persisted-data failure.
	"""

	def __init__(self, *, model: str = REALTIME_TRANSCRIPTION_MODEL) -> None:
		self.model = model
		self._manager: Any = None
		self._connection: Any = None

	async def __aenter__(self) -> "OpenAIRealtimeTranscriptionSession":
		client = get_openai_client()
		try:
			self._manager = client.realtime.connect(model=self.model)
			self._connection = await self._manager.__aenter__()
			await self._configure_transcription_session()
		except Exception as exc:
			raise RealtimeTranscriptionError(
				"failed to open OpenAI realtime transcription session"
			) from exc
		logger.info("Opened realtime transcription session: model=%s", self.model)
		return self

	async def __aexit__(self, exc_type, exc, tb) -> None:
		if self._manager is not None:
			await self._manager.__aexit__(exc_type, exc, tb)
		self._manager = None
		self._connection = None

	async def send_audio(self, pcm_audio: bytes) -> None:
		if not isinstance(pcm_audio, (bytes, bytearray)) or not pcm_audio:
			return
		connection = self._require_connection()
		send = getattr(connection, "send", None)
		if not callable(send):
			raise RealtimeTranscriptionError(
				"OpenAI realtime connection has no send method"
			)
		await send(
			{
				"type": "input_audio_buffer.append",
				"audio": base64.b64encode(bytes(pcm_audio)).decode("ascii"),
			}
		)

	async def commit_audio(self) -> None:
		connection = self._require_connection()
		send = getattr(connection, "send", None)
		if not callable(send):
			raise RealtimeTranscriptionError(
				"OpenAI realtime connection has no send method"
			)
		await send({"type": "input_audio_buffer.commit"})

	async def receive_delta(self) -> RealtimeTranscriptDelta | None:
		connection = self._require_connection()
		recv = getattr(connection, "recv", None)
		if not callable(recv):
			raise RealtimeTranscriptionError(
				"OpenAI realtime connection has no recv method"
			)
		event = await recv()
		return _parse_realtime_transcript_event(event)

	def _require_connection(self) -> Any:
		if self._connection is None:
			raise RealtimeTranscriptionError("realtime session is not open")
		return self._connection

	async def _configure_transcription_session(self) -> None:
		connection = self._require_connection()
		send = getattr(connection, "send", None)
		if not callable(send):
			raise RealtimeTranscriptionError(
				"OpenAI realtime connection has no send method"
			)
		await send(
			{
				"type": "session.update",
				"session": {
					"type": "transcription",
					"audio": {
						"input": {
							"format": {
								"type": "audio/pcm",
								"rate": VOICE_CALL_TTS_SAMPLE_RATE_HZ,
							},
							"transcription": {
								"model": self.model,
							},
							# CARIS owns phone turn-taking semantically so slow
							# callers are not cut off by provider VAD.
							"turn_detection": None,
						},
					},
				},
			}
		)


def _parse_realtime_transcript_event(event: Any) -> RealtimeTranscriptDelta | None:
	"""Extract a transcript delta from tolerant OpenAI realtime event shapes."""
	event_type = _event_value(event, "type")
	if not isinstance(event_type, str):
		return None
	item_id = _coerce_string(_event_value(event, "item_id"))
	if event_type == "input_audio_buffer.committed":
		return RealtimeTranscriptDelta(
			text="",
			item_id=item_id,
			committed=True,
		)
	text = _event_value(event, "delta")
	if not isinstance(text, str):
		text = _event_value(event, "text")
	if not isinstance(text, str):
		transcript = _event_value(event, "transcript")
		text = transcript if isinstance(transcript, str) else ""
	if not text:
		return None
	final = event_type.endswith(".completed") or event_type.endswith(".done")
	return RealtimeTranscriptDelta(text=text, item_id=item_id, final=final)


def _event_value(event: Any, key: str) -> Any:
	if isinstance(event, dict):
		return event.get(key)
	return getattr(event, key, None)


def _coerce_string(value: Any) -> str | None:
	return value if isinstance(value, str) and value else None
