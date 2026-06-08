"""Canonical speech-to-text transcription entry point.

Transcription is NOT a generative completion call, so it deliberately does not
go through ``backend.llm.generate_structured_llm_response`` (see
``policies/llm.md``). Like embeddings (``backend.rag.embeddings.embed_texts``),
it has its own canonical entry point. Do not call ``client.audio...`` directly
from any other module.

See ``design_docs/stt.md`` for the product/UX design.
"""

from __future__ import annotations

import logging

from backend.openai_client import get_openai_client
from config import TRANSCRIPTION_MODEL

logger = logging.getLogger(__name__)


class TranscriptionError(Exception):
	"""Base exception for speech-to-text transcription failures."""


class EmptyAudioError(TranscriptionError):
	"""Raised when there is no audio to transcribe."""


class EmptyTranscriptError(TranscriptionError):
	"""Raised when transcription produced no usable text."""


def transcribe_audio(
	audio: bytes,
	*,
	filename: str = "audio",
	mime_type: str | None = None,
) -> str:
	"""Transcribe recorded audio to text via the OpenAI transcription endpoint.

	``audio`` is the raw uploaded audio bytes (e.g. a browser MediaRecorder
	``webm``/``mp4`` clip). ``filename`` and ``mime_type`` are forwarded so the
	multipart upload carries a usable extension/content type.

	Returns the stripped transcript. Raises ``EmptyAudioError`` for empty input
	and ``EmptyTranscriptError`` when the model returns no usable text. Other
	failures propagate as ``TranscriptionError`` (or the underlying SDK error).
	"""
	if not isinstance(audio, (bytes, bytearray)) or len(audio) == 0:
		raise EmptyAudioError("audio must be non-empty bytes")

	clean_filename = filename.strip() if isinstance(filename, str) else ""
	if not clean_filename:
		clean_filename = "audio"

	logger.info(
		"Transcribing audio: bytes=%s model=%s mime=%s",
		len(audio),
		TRANSCRIPTION_MODEL,
		mime_type,
	)

	# The OpenAI SDK accepts a (filename, bytes, content_type) tuple for `file`.
	file_payload = (
		(clean_filename, bytes(audio), mime_type)
		if mime_type
		else (clean_filename, bytes(audio))
	)

	client = get_openai_client()
	response = client.audio.transcriptions.create(
		model=TRANSCRIPTION_MODEL,
		file=file_payload,
	)

	text = _extract_transcript_text(response)
	clean_text = text.strip()
	if not clean_text:
		raise EmptyTranscriptError("transcription produced no usable text")

	logger.info("Transcribed audio: chars=%s", len(clean_text))
	return clean_text


def _extract_transcript_text(response: object) -> str:
	"""Read the transcript text from a transcription response.

	The default (``json``) response format returns an object with a ``text``
	attribute; a plain ``text`` response format returns a bare string. Handle
	both defensively.
	"""
	if isinstance(response, str):
		return response
	text = getattr(response, "text", None)
	if isinstance(text, str):
		return text
	raise TranscriptionError("unexpected transcription response shape")
