"""Project configuration constants.

Two LLM models are used; see `policies/llm.md`:

- `RAG_INGESTION_LLM_MODEL` powers offline RAG augmentation (chunk QA and
  completion generation). Pinned to mini with reasoning effort `none`.
- `USER_FACING_LLM_MODEL` powers SimpleChat and any future user-facing /
  agentic flow. Reasoning effort `low`.

The GPT-5.4 pin is deliberate; see `policies/llm.md` before changing model
series.
"""

EMBEDDING_MODEL: str = "text-embedding-3-large"
EMBEDDING_MODEL_SLUG: str = f"openai/{EMBEDDING_MODEL}"

RAG_INGESTION_LLM_MODEL: str = "gpt-5.4-mini-2026-03-17"
USER_FACING_LLM_MODEL: str = "gpt-5.4-2026-03-05"

# Speech-to-text transcription model for chat voice input. Transcription is not
# a generative completion call; see policies/llm.md and design_docs/stt.md.
TRANSCRIPTION_MODEL: str = "gpt-4o-transcribe"

# Text-to-speech model/voice for reading CARIS responses aloud. TTS is not a
# generative completion call; see policies/llm.md and design_docs/tts.md. The
# pinned snapshot avoids the deprecated gpt-4o-mini-tts-2025-03-20 snapshot.
TTS_MODEL: str = "gpt-4o-mini-tts-2025-12-15"
TTS_VOICE: str = "alloy"
TTS_AUDIO_FORMAT: str = "mp3"
TTS_AUDIO_MIME: str = "audio/mpeg"
# Cap on spoken characters per request, comfortably under the model's ~2000-token
# input limit; longer responses are truncated at a sentence boundary.
TTS_MAX_INPUT_CHARS: int = 4_000

OPENAI_SERVICE_TIER_ENV: str = "CARIS_OPENAI_SERVICE_TIER"
OPENAI_SERVICE_TIER_DEFAULT: str = "default"
OPENAI_SERVICE_TIER_ALLOWED: tuple[str, ...] = ("default", "priority", "auto")
OPENAI_TIMEOUT_SECONDS_ENV: str = "CARIS_OPENAI_TIMEOUT_SECONDS"
OPENAI_TIMEOUT_SECONDS_DEFAULT: float = 120.0
OPENAI_MAX_RETRIES_ENV: str = "CARIS_OPENAI_MAX_RETRIES"
OPENAI_MAX_RETRIES_DEFAULT: int = 1

ADMIN_LOW_CONFIDENCE_THRESHOLD: int = 60
ADMIN_LOW_AGREEMENT_THRESHOLD: int = 60
# Retrieval similarity scores are embedding-model-local; current RAG results
# commonly cluster around .60-.70 even when useful, so "low" means a clearly weak
# top match rather than a merely ordinary score.
ADMIN_LOW_RETRIEVAL_SCORE_THRESHOLD: float = 0.50

WAITRESS_THREADS_ENV: str = "CARIS_WAITRESS_THREADS"
WAITRESS_THREADS_DEFAULT: int = 64
POSTGRES_POOL_MIN_SIZE_ENV: str = "CARIS_POSTGRES_POOL_MIN_SIZE"
POSTGRES_POOL_MIN_SIZE_DEFAULT: int = 8
POSTGRES_POOL_MAX_SIZE_ENV: str = "CARIS_POSTGRES_POOL_MAX_SIZE"
POSTGRES_POOL_MAX_SIZE_DEFAULT: int = 64

# 30 MiB. Raised from 1 MB to accommodate speech-to-text audio uploads (see
# design_docs/stt.md). Sits just above OpenAI's 25 MB transcription cap to leave
# room for multipart overhead. Applied process-wide as both the Flask
# MAX_CONTENT_LENGTH and the Waitress max_request_body_size in backend/entrypoint.py.
MAX_REQUEST_BODY_BYTES: int = 30 * 1024 * 1024
MAX_REQUEST_HEADER_BYTES: int = 32_768
SESSION_REFRESH_DAYS: int = 365
SESSION_COOKIE_SECURE_ENV: str = "CARIS_SESSION_COOKIE_SECURE"
# Secure by default (fail closed): if the env var is unset, session cookies are
# only sent over HTTPS. Direct local HTTP development must explicitly set
# CARIS_SESSION_COOKIE_SECURE=false (see README and design_docs/users.md).
SESSION_COOKIE_SECURE_DEFAULT: bool = True

SIMPLE_CHAT_JOB_WORKERS_ENV: str = "CARIS_SIMPLE_CHAT_JOB_WORKERS"
SIMPLE_CHAT_JOB_WORKERS_DEFAULT: int = 32
SIMPLE_CHAT_MAX_QUEUED_JOBS_ENV: str = "CARIS_SIMPLE_CHAT_MAX_QUEUED_JOBS"
SIMPLE_CHAT_MAX_QUEUED_JOBS_DEFAULT: int = 1024
SIMPLE_CHAT_TERMINAL_JOB_RETENTION_SECONDS_ENV: str = (
	"CARIS_SIMPLE_CHAT_TERMINAL_JOB_RETENTION_SECONDS"
)
SIMPLE_CHAT_TERMINAL_JOB_RETENTION_SECONDS_DEFAULT: float = 86_400.0
SIMPLE_CHAT_JOB_TIMEOUT_SECONDS_ENV: str = "CARIS_SIMPLE_CHAT_JOB_TIMEOUT_SECONDS"
SIMPLE_CHAT_JOB_TIMEOUT_SECONDS_DEFAULT: float = 1_200.0

# Text-to-speech runs on its own parallel background runner (not the per-chat
# turn queue), since reading a message changes no chat state and needs no
# per-chat ordering. Synthesized audio is transient and evicted after the
# retention window. See design_docs/tts.md.
TTS_JOB_WORKERS_ENV: str = "CARIS_TTS_JOB_WORKERS"
TTS_JOB_WORKERS_DEFAULT: int = 8
TTS_JOB_RETENTION_SECONDS_ENV: str = "CARIS_TTS_JOB_RETENTION_SECONDS"
TTS_JOB_RETENTION_SECONDS_DEFAULT: float = 600.0

FAST_TRACK_ENABLED_ENV: str = "CARIS_FAST_TRACK_ENABLED"
FAST_TRACK_ENABLED_DEFAULT: bool = True

USER_DATA_CONSENT_VERSION: str = "2026-05-25"
USER_DATA_CONSENT_TEXT: str = (
	"Your typed inputs (e.g. chat messages) will be stored and may be used for downstream research "
	"purposes. We will not sell your user data nor share it with third parties without your consent."
)
