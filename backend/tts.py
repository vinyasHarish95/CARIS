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
from collections.abc import Iterator

from backend.openai_client import get_openai_client
from config import (
	TTS_AUDIO_FORMAT,
	TTS_INSTRUCTIONS,
	TTS_MODEL,
	TTS_SPEED,
	TTS_VOICE,
	VOICE_CALL_TTS_AUDIO_FORMAT,
)

logger = logging.getLogger(__name__)


class TTSError(Exception):
	"""Base exception for text-to-speech synthesis failures."""


class EmptyTTSTextError(TTSError):
	"""Raised when there is no text to synthesize."""


def synthesize_speech(
	text: str,
	*,
	voice: str = TTS_VOICE,
	speed: float = TTS_SPEED,
	instructions: str = TTS_INSTRUCTIONS,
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
	clean_speed = _validate_tts_speed(speed)
	clean_instructions = _clean_tts_instructions(instructions)
	logger.info(
		"Synthesizing speech: chars=%s model=%s voice=%s speed=%s format=%s instructions_chars=%s",
		len(text),
		TTS_MODEL,
		clean_voice,
		clean_speed,
		response_format,
		len(clean_instructions),
	)

	client = get_openai_client()
	response = client.audio.speech.create(
		model=TTS_MODEL,
		voice=clean_voice,
		input=text,
		speed=clean_speed,
		response_format=response_format,
		**_instructions_kwargs(clean_instructions),
	)

	audio = _audio_bytes(response)
	if not audio:
		raise TTSError("speech synthesis returned no audio")

	logger.info("Synthesized speech: bytes=%s", len(audio))
	return audio


def stream_speech_pcm_chunks(
	text: str,
	*,
	voice: str = TTS_VOICE,
	speed: float = TTS_SPEED,
	instructions: str = TTS_INSTRUCTIONS,
	chunk_size: int = 4096,
) -> Iterator[bytes]:
	"""Yield OpenAI TTS chunks as raw PCM for ACS phone-call playback.

	OpenAI's ``pcm`` speech output is 24 kHz signed 16-bit little-endian mono,
	which matches CARIS' ACS media-streaming format. The media gateway consumes
	this generator in a worker thread so browser-facing request/response TTS
	remains unchanged.
	"""
	if not isinstance(text, str) or not text.strip():
		raise EmptyTTSTextError("text must be a non-empty string")
	if not isinstance(chunk_size, int) or chunk_size <= 0:
		raise TTSError("chunk_size must be a positive integer")

	clean_voice = voice or TTS_VOICE
	clean_speed = _validate_tts_speed(speed)
	clean_instructions = _clean_tts_instructions(instructions)
	logger.info(
		"Streaming phone speech: chars=%s model=%s voice=%s speed=%s format=%s instructions_chars=%s",
		len(text),
		TTS_MODEL,
		clean_voice,
		clean_speed,
		VOICE_CALL_TTS_AUDIO_FORMAT,
		len(clean_instructions),
	)
	client = get_openai_client()
	streaming = getattr(client.audio.speech, "with_streaming_response", None)
	if streaming is not None:
		with streaming.create(
			model=TTS_MODEL,
			voice=clean_voice,
			input=text,
			speed=clean_speed,
			response_format=VOICE_CALL_TTS_AUDIO_FORMAT,
			**_instructions_kwargs(clean_instructions),
		) as response:
			for chunk in response.iter_bytes(chunk_size=chunk_size):
				if chunk:
					yield bytes(chunk)
		return

	response = client.audio.speech.create(
		model=TTS_MODEL,
		voice=clean_voice,
		input=text,
		speed=clean_speed,
		response_format=VOICE_CALL_TTS_AUDIO_FORMAT,
		**_instructions_kwargs(clean_instructions),
	)
	audio = _audio_bytes(response)
	if not audio:
		raise TTSError("speech synthesis returned no audio")
	for offset in range(0, len(audio), chunk_size):
		yield audio[offset : offset + chunk_size]


def _clean_tts_instructions(instructions: object) -> str:
	"""Normalize the delivery-steering instructions to a stripped string."""
	return instructions.strip() if isinstance(instructions, str) else ""


def _instructions_kwargs(clean_instructions: str) -> dict[str, str]:
	"""Request kwargs for delivery steering; empty instructions omit the field."""
	return {"instructions": clean_instructions} if clean_instructions else {}


def _validate_tts_speed(speed: float) -> float:
	"""Return a valid OpenAI speech speed value.

	The public speech API accepts values from 0.25 to 4.0 inclusive. Enforcing the
	range locally keeps misconfiguration from reaching both browser and phone TTS
	paths as a provider-side request failure.
	"""
	try:
		clean_speed = float(speed)
	except (TypeError, ValueError) as exc:
		raise TTSError("speed must be a number") from exc
	if not 0.25 <= clean_speed <= 4.0:
		raise TTSError("speed must be between 0.25 and 4.0")
	return clean_speed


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
