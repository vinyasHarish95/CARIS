"""Project configuration constants.

Four generative LLM workload tiers are used; see `policies/llm.md`:

- `RAG_INGESTION_LLM_MODEL` powers offline multimodal PDF-page ingestion.
- `USER_FACING_LLM_MODEL` powers SimpleChat and future user-facing / agentic
  flows.
- `VOICE_CONTROL_LLM_MODEL` powers phone-call turn-boundary and consent
  decisions.
- `VOICE_RESPONSE_LLM_MODEL` powers phone-ready response adaptation.

All four use GPT-5.6 Sol so source conversion, patient-facing answers, and
phone-control transformations share the same instruction-following capability.
The workload-specific reasoning settings remain separate in `backend/llm.py`.
"""

EMBEDDING_MODEL: str = "text-embedding-3-large"
EMBEDDING_MODEL_SLUG: str = f"openai/{EMBEDDING_MODEL}"

RAG_INGESTION_LLM_MODEL: str = "gpt-5.6-sol"
RAG_INGESTION_SERVICE_TIER: str = "default"
USER_FACING_LLM_MODEL: str = "gpt-5.6-sol"
VOICE_CONTROL_LLM_MODEL: str = "gpt-5.6-sol"
VOICE_RESPONSE_LLM_MODEL: str = "gpt-5.6-sol"

# Speech-to-text transcription model for chat voice input. Transcription is not
# a generative completion call; see policies/llm.md and design_docs/stt.md.
TRANSCRIPTION_MODEL: str = "gpt-4o-transcribe"
REALTIME_TRANSCRIPTION_MODEL: str = "gpt-realtime-whisper"

# Text-to-speech model/voice for reading CARIS responses aloud. TTS is not a
# generative completion call; see policies/llm.md and design_docs/tts.md.
# The published alias avoids deprecation churn from short-lived dated
# identifiers; TTS rendering is also not correctness-load-bearing.
TTS_MODEL: str = "gpt-4o-mini-tts"
TTS_VOICE: str = "marin"
# OpenAI speech supports speed values from 0.25 to 4.0. CARIS uses a modest
# faster-than-default pace because marin remains clear at this speed while
# reducing phone-call dead air and browser read-aloud duration.
TTS_SPEED: float = 1.1
# Free-text delivery steering for gpt-4o-mini-tts (the `instructions` request
# field). It makes the supplied text authoritative while steering tone toward
# warmth, empathy, and clear enunciation for older adults. Deliberately contains
# no pacing directives ("slow", "unhurried", etc.) because the model can also
# steer speaking speed from instructions and TTS_SPEED must remain the single
# source of pace. Applies to browser read-aloud and phone playback alike; set to
# "" to omit the field entirely.
TTS_INSTRUCTIONS: str = (
	"Speak the supplied text faithfully; do not add, omit, or paraphrase its "
	"words. Speak warmly and clearly, like a friendly, caring companion talking "
	"with an older adult. Sound natural, kind, and reassuring, with clear "
	"enunciation. Do not sound robotic, syrupy, or theatrical."
)
TTS_AUDIO_FORMAT: str = "mp3"
TTS_AUDIO_MIME: str = "audio/mpeg"
VOICE_CALL_TTS_AUDIO_FORMAT: str = "pcm"
VOICE_CALL_TTS_SAMPLE_RATE_HZ: int = 24_000
VOICE_CALL_TTS_SAMPLE_WIDTH_BYTES: int = 2
VOICE_CALL_TTS_CHANNELS: int = 1
# Cap on spoken characters per request, comfortably under the model's ~2000-token
# input limit; longer responses are truncated at a sentence boundary.
TTS_MAX_INPUT_CHARS: int = 4_000

# All CARIS generative calls use standard processing. This is fixed rather than
# environment-overridable so a deployment cannot silently re-enable Priority
# pricing.
OPENAI_SERVICE_TIER_DEFAULT: str = "default"
OPENAI_TIMEOUT_SECONDS_ENV: str = "CARIS_OPENAI_TIMEOUT_SECONDS"
# Five minutes is generous for large reasoning/audio requests while remaining a
# finite network bound. The single configured retry means a repeatedly stalled
# provider call can occupy a worker for roughly ten minutes, plus backoff.
OPENAI_TIMEOUT_SECONDS_DEFAULT: float = 300.0
OPENAI_MAX_RETRIES_ENV: str = "CARIS_OPENAI_MAX_RETRIES"
OPENAI_MAX_RETRIES_DEFAULT: int = 1

ADMIN_LOW_CONFIDENCE_THRESHOLD: int = 60
ADMIN_LOW_AGREEMENT_THRESHOLD: int = 60
# Retrieval similarity scores are embedding-model-local; current RAG results
# commonly cluster around .60-.70 even when useful, so "low" means a clearly weak
# top match rather than a merely ordinary score.
ADMIN_LOW_RETRIEVAL_SCORE_THRESHOLD: float = 0.50

WAITRESS_THREADS_ENV: str = "CARIS_WAITRESS_THREADS"
# Defaults are sized for the current small single-VM deployment where Flask and
# the ACS media gateway are sibling processes sharing one local Postgres
# instance. Environment variables can raise these for a larger database.
WAITRESS_THREADS_DEFAULT: int = 16
POSTGRES_POOL_MIN_SIZE_ENV: str = "CARIS_POSTGRES_POOL_MIN_SIZE"
POSTGRES_POOL_MIN_SIZE_DEFAULT: int = 1
POSTGRES_POOL_MAX_SIZE_ENV: str = "CARIS_POSTGRES_POOL_MAX_SIZE"
POSTGRES_POOL_MAX_SIZE_DEFAULT: int = 8
POSTGRES_CONNECT_TIMEOUT_SECONDS_ENV: str = "CARIS_POSTGRES_CONNECT_TIMEOUT_SECONDS"
POSTGRES_CONNECT_TIMEOUT_SECONDS_DEFAULT: int = 30
POSTGRES_POOL_TIMEOUT_SECONDS_ENV: str = "CARIS_POSTGRES_POOL_TIMEOUT_SECONDS"
POSTGRES_POOL_TIMEOUT_SECONDS_DEFAULT: int = 60
POSTGRES_STATEMENT_TIMEOUT_SECONDS_ENV: str = "CARIS_POSTGRES_STATEMENT_TIMEOUT_SECONDS"
POSTGRES_STATEMENT_TIMEOUT_SECONDS_DEFAULT: int = 900
POSTGRES_LOCK_TIMEOUT_SECONDS_ENV: str = "CARIS_POSTGRES_LOCK_TIMEOUT_SECONDS"
POSTGRES_LOCK_TIMEOUT_SECONDS_DEFAULT: int = 120
POSTGRES_IDLE_TRANSACTION_TIMEOUT_SECONDS_ENV: str = (
	"CARIS_POSTGRES_IDLE_TRANSACTION_TIMEOUT_SECONDS"
)
POSTGRES_IDLE_TRANSACTION_TIMEOUT_SECONDS_DEFAULT: int = 300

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
SIMPLE_CHAT_JOB_WORKERS_DEFAULT: int = 4
SIMPLE_CHAT_MAX_QUEUED_JOBS_ENV: str = "CARIS_SIMPLE_CHAT_MAX_QUEUED_JOBS"
SIMPLE_CHAT_MAX_QUEUED_JOBS_DEFAULT: int = 8
SIMPLE_CHAT_MAX_QUEUE_WAIT_SECONDS_ENV: str = (
	"CARIS_SIMPLE_CHAT_MAX_QUEUE_WAIT_SECONDS"
)
SIMPLE_CHAT_MAX_QUEUE_WAIT_SECONDS_DEFAULT: float = 3_600.0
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
TTS_JOB_WORKERS_DEFAULT: int = 2
TTS_JOB_RETENTION_SECONDS_ENV: str = "CARIS_TTS_JOB_RETENTION_SECONDS"
TTS_JOB_RETENTION_SECONDS_DEFAULT: float = 600.0

FAST_TRACK_ENABLED_ENV: str = "CARIS_FAST_TRACK_ENABLED"
FAST_TRACK_ENABLED_DEFAULT: bool = True

VOICE_ENABLED_ENV: str = "CARIS_VOICE_ENABLED"
VOICE_ENABLED_DEFAULT: bool = False
ACS_CONNECTION_STRING_ENV: str = "CARIS_ACS_CONNECTION_STRING"
ACS_PHONE_NUMBER_ENV: str = "CARIS_ACS_PHONE_NUMBER"
PUBLIC_BASE_URL_ENV: str = "CARIS_PUBLIC_BASE_URL"
ACS_CALLBACK_URL_ENV: str = "CARIS_ACS_CALLBACK_URL"
ACS_MEDIA_WS_URL_ENV: str = "CARIS_ACS_MEDIA_WS_URL"
ACS_RESOURCE_ID_ENV: str = "CARIS_ACS_RESOURCE_ID"
ACS_WEBHOOK_AUTH_REQUIRED_ENV: str = "CARIS_ACS_WEBHOOK_AUTH_REQUIRED"
ACS_WEBHOOK_AUTH_REQUIRED_DEFAULT: bool = True
ACS_WEBSOCKET_AUTH_REQUIRED_ENV: str = "CARIS_ACS_WEBSOCKET_AUTH_REQUIRED"
ACS_WEBSOCKET_AUTH_REQUIRED_DEFAULT: bool = True
ACS_MEDIA_TOKEN_SECRET_ENV: str = "CARIS_ACS_MEDIA_TOKEN_SECRET"
ACS_MEDIA_TOKEN_MAX_AGE_SECONDS: int = 900
ACS_MEDIA_GATEWAY_HOST_ENV: str = "CARIS_ACS_MEDIA_GATEWAY_HOST"
ACS_MEDIA_GATEWAY_HOST_DEFAULT: str = "127.0.0.1"
ACS_MEDIA_GATEWAY_PORT_ENV: str = "CARIS_ACS_MEDIA_GATEWAY_PORT"
ACS_MEDIA_GATEWAY_PORT_DEFAULT: int = 8765
ACS_CONNECTION_TIMEOUT_SECONDS_ENV: str = "CARIS_ACS_CONNECTION_TIMEOUT_SECONDS"
ACS_CONNECTION_TIMEOUT_SECONDS_DEFAULT: float = 30.0
ACS_READ_TIMEOUT_SECONDS_ENV: str = "CARIS_ACS_READ_TIMEOUT_SECONDS"
ACS_READ_TIMEOUT_SECONDS_DEFAULT: float = 120.0
ACS_RETRY_TOTAL_ENV: str = "CARIS_ACS_RETRY_TOTAL"
ACS_RETRY_TOTAL_DEFAULT: int = 3
PHONE_LINK_VERIFICATION_MINUTES: int = 15
VOICE_CALL_WAITING_SOUND_RELATIVE_PATH: str = "backend/voice_assets/waiting_sound_24k_mono.wav"
VOICE_SIMPLE_CHAT_TIMEOUT_SECONDS_ENV: str = "CARIS_VOICE_SIMPLE_CHAT_TIMEOUT_SECONDS"
# Phone turns run the same SimpleChat path as the browser, but the caller waits
# live on hold audio, so the voice deadline is shorter than the 1,200-second
# browser job timeout. Ten minutes accommodates a slow OpenAI request plus its
# one retry without allowing a call turn to remain pending indefinitely.
VOICE_SIMPLE_CHAT_TIMEOUT_SECONDS_DEFAULT: float = 600.0

# Bumped from "2026-05-25" when the data-use consent was coupled with explicit
# acceptance of the Terms of Service and Privacy Policy. Bumping the version
# re-prompts existing `role = 'user'` accounts to accept the current agreement
# (see backend/auth.py has_user_data_consent / the /agree gate).
USER_DATA_CONSENT_VERSION: str = "2026-06-29"
# Plain-language TL;DR of the full Terms of Service (terms/ToS.md) and Privacy
# Policy (terms/PP.md), shown on /agree above links to both. It is stored
# verbatim as the agreement record in user_data_consents, so keep it a faithful
# summary of those documents; update it (and re-check the version) when they
# change materially. The first line is an intro; each "- " line is rendered as a
# real list item by /agree (see backend.auth._consent_text_sections and
# templates/agree.html).
USER_DATA_CONSENT_TEXT: str = (
	"In short:\n"
	"- Not a doctor and can be wrong -- not for medical decisions or emergencies.\n"
	"- Your messages are stored and may be used for downstream/future research.\n"
	"- Stored in Canada; sent to OpenAI (US-based) for replies, but not for training.\n"
	"- Phone calls also use Azure Communication Services for telephony transport.\n"
	"- Never sold and never shared without your consent (except providers or law).\n"
	"- You can delete your account and data anytime in the Account page."
)

# Terms of Service and Privacy Policy. The prose lives in `terms/*.md` so it is
# easy to edit, and is rendered client-side (marked + DOMPurify) by the /terms
# and /privacy routes. These constants are the canonical version/effective-date
# metadata and the public contact address shown alongside the documents. The
# {{CONTACT_EMAIL}} token in the Markdown is substituted with CONTACT_EMAIL at
# render time so the email stays single-sourced here.
TERMS_DIR: str = "terms"
TERMS_OF_SERVICE_FILENAME: str = "ToS.md"
PRIVACY_POLICY_FILENAME: str = "PP.md"
TERMS_OF_SERVICE_VERSION: str = "2026-06-29"
PRIVACY_POLICY_VERSION: str = "2026-06-29"
CONTACT_EMAIL: str = "placeholder@wchospital.ca"
CONTACT_EMAIL_TOKEN: str = "{{CONTACT_EMAIL}}"
