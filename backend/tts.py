"""Canonical text-to-speech synthesis entry point.

Synthesis is NOT a generative completion call, so it deliberately does not go
through ``backend.llm.generate_structured_llm_response`` (see
``policies/llm.md``). Like embeddings (``backend.rag.embeddings.embed_texts``)
and transcription (``backend.transcription.transcribe_audio``), it has its own
canonical entry point. Do not call ``client.audio.speech...`` directly from any
other module.

See ``design_docs/tts.md`` for the product/UX design.
"""

from __future__ import annotations

import logging

from backend.openai_client import get_openai_client
from config import TTS_AUDIO_FORMAT, TTS_MODEL, TTS_VOICE

logger = logging.getLogger(__name__)


class TTSError(Exception):
	"""Base exception for text-to-speech synthesis failures."""


class EmptyTTSTextError(TTSError):
	"""Raised when there is no text to synthesize."""


def synthesize_speech(
	text: str,
	*,
	voice: str = TTS_VOICE,
	response_format: str = TTS_AUDIO_FORMAT,
) -> bytes:
	"""Synthesize ``text`` to speech audio bytes via the OpenAI speech endpoint.

	Returns the encoded audio bytes (``response_format``, default ``mp3``). Raises
	``EmptyTTSTextError`` for empty input; other failures propagate as
	``TTSError`` (or the underlying SDK error).
	"""
	if not isinstance(text, str) or not text.strip():
		raise EmptyTTSTextError("text must be a non-empty string")

	clean_voice = voice or TTS_VOICE
	logger.info(
		"Synthesizing speech: chars=%s model=%s voice=%s format=%s",
		len(text),
		TTS_MODEL,
		clean_voice,
		response_format,
	)

	client = get_openai_client()
	response = client.audio.speech.create(
		model=TTS_MODEL,
		voice=clean_voice,
		input=text,
		response_format=response_format,
	)

	audio = _audio_bytes(response)
	if not audio:
		raise TTSError("speech synthesis returned no audio")

	logger.info("Synthesized speech: bytes=%s", len(audio))
	return audio


def _audio_bytes(response: object) -> bytes:
	"""Read audio bytes from a speech response.

	The OpenAI SDK returns a binary response object exposing ``content`` and/or
	``read()``; handle both, and a bare bytes response, defensively.
	"""
	if isinstance(response, (bytes, bytearray)):
		return bytes(response)
	content = getattr(response, "content", None)
	if isinstance(content, (bytes, bytearray)):
		return bytes(content)
	read = getattr(response, "read", None)
	if callable(read):
		data = read()
		if isinstance(data, (bytes, bytearray)):
			return bytes(data)
	raise TTSError("unexpected speech response shape")
