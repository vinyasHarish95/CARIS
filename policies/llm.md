# LLM Call Policy

This policy governs CARIS generative OpenAI calls. Embeddings are covered by
`backend.rag.embeddings.embed_texts`.

---

## Canonical Entry Points

All generative LLM calls must go through
`backend.llm.generate_structured_llm_response`. Do not call
`client.responses.create`, `client.chat...`, or another completion endpoint from
any other module. If a new use case needs a different shape, extend the helper
first.

All embedding calls must go through `backend.rag.embeddings.embed_texts`. Do not
call `client.embeddings.create` directly elsewhere.

All speech-to-text transcription calls must go through
`backend.transcription.transcribe_audio`. Transcription uses the OpenAI audio
transcriptions endpoint (`/v1/audio/transcriptions`) with the configured
`TRANSCRIPTION_MODEL` (`gpt-4o-transcribe`). It is **not** a generative
completion call, so it does not go through `generate_structured_llm_response`
and is not subject to the structured-output / Responses settings below. CARIS
uses a single non-streaming transcription request (`policies/concurrency.md`
Rule 5 forbids keep-alive transports for ordinary browser product flows). Do
not call `client.audio...` directly elsewhere. See `design_docs/stt.md` for the
product/UX design.

Phone-call realtime partial transcription is the approved exception described in
`design_docs/phone_calls.md` and `policies/concurrency.md`: the dedicated call
media gateway may use streaming audio with `REALTIME_TRANSCRIPTION_MODEL`
(`gpt-realtime-whisper`) so CARIS can own patient-friendly turn taking. The
final canonical utterance transcript for a phone turn still uses the
high-accuracy `backend.transcription.transcribe_audio` path before entering
SimpleChat. The media gateway uses `backend.realtime_transcription` as the
canonical realtime transcription entry point; do not call OpenAI audio/realtime
APIs ad hoc from call-control code.

Browser text-to-speech synthesis calls must go through
`backend.tts.synthesize_speech`. Browser synthesis uses the OpenAI speech
endpoint (`/v1/audio/speech`) with the configured `TTS_MODEL`
(`gpt-4o-mini-tts`). It is also **not** a generative completion call, so it does
not go through `generate_structured_llm_response`. CARIS requests the complete
audio file (non-streaming) and serves it through a background job, not a
held-open response (`policies/concurrency.md` Rule 5). Do not call
`client.audio.speech...` directly elsewhere. See `design_docs/tts.md` for the
product/UX design.

Phone-call playback is the approved streaming TTS exception described in
`design_docs/phone_calls.md`: the media gateway may request OpenAI TTS in a
streamable PCM format and forward chunks to ACS over the call media WebSocket.
That path uses the canonical `backend.tts.stream_speech_pcm_chunks` entry point;
browser TTS remains non-streaming and continues to use
`backend.tts.synthesize_speech`.

## Model Tiers

| Tier | Model | Reasoning effort | Used for |
| --- | --- | --- | --- |
| `rag_ingestion` | `gpt-5.4-mini-2026-03-17` | `"none"` | Offline chunk QA/completion generation. |
| `user_facing` | `gpt-5.4-2026-03-05` | `"low"` | SimpleChat and future user-facing or agentic flows. |
| `voice_control` | `gpt-5.4-mini-2026-03-17` | `"none"` | Phone-call turn-boundary and consent gating. |
| `voice_response` | `gpt-5.4-mini-2026-03-17` | `"none"` | Phone-ready response adaptation after canonical SimpleChat turns. |

RAG ingestion is fixed-input structured generation, so it uses the cheaper mini
model with no reasoning. User-facing chat uses GPT-5.4 with low reasoning to
reduce patient-visible turn latency while retaining reasoning support for
multi-step tool use.
Phone-call gating, consent classification, and response adaptation are
strict-schema, bounded transformations around the canonical SimpleChat turn, so
they use the cheaper mini model with no reasoning.

Model names live in `config.py`; tier behavior lives in `backend/llm.py`.
Changing either is a policy change and this file must be updated in the same
change.

Phone-call turn-boundary gating, unlinked-caller consent classification, and
spoken-response adaptation are generative LLM calls. They use the
voice-specific tiers above, are configured in
`config.py` / `backend/llm.py`, and must be routed through
`generate_structured_llm_response` with strict schemas.

CARIS intentionally remains pinned to the GPT-5.4 series even though OpenAI's
latest-model guidance highlights newer GPT-5.5 models because GPT-5.5 is built on a newer pretrained base model, so its behavior may not be as predictable as the GPT-5.x up to 5.4 series. Moving to GPT-5.5 is a task and test for another day.

All four production tiers set OpenAI `service_tier` from
`CARIS_OPENAI_SERVICE_TIER`. The default is `"priority"`; allowed runtime values
are `"default"`, `"priority"`, and `"auto"`. This applies to offline RAG
ingestion as well as browser chat and live phone-call generation so every
supported production Responses request receives Priority processing by default.
The separate non-user-facing `qa/` generator remains explicitly on the cheaper
`"default"` tier. Local cost accounting applies a 2x multiplier when the
reported or requested service tier is `"priority"`.

The shared OpenAI SDK client is configured with explicit network bounds:
`CARIS_OPENAI_TIMEOUT_SECONDS` defaults to 300 seconds and
`CARIS_OPENAI_MAX_RETRIES` defaults to 1. This avoids relying on SDK defaults
for patient-facing reliability while still allowing deployment-specific tuning.

## Required Responses Settings

`backend.llm` must set these on every generative call:

- Responses API, not Chat Completions.
- `store: false`.
- `text.format.type: "json_schema"` with `strict: true` and a call-site schema
  name.
- `text.verbosity: "medium"`.
- Explicit call-site `max_output_tokens`; recommended values stay in
  `backend/llm.py`.
- Explicit `service_tier`. Every production tier reads
  `CARIS_OPENAI_SERVICE_TIER` and defaults to `"priority"`. The isolated
  non-user-facing `qa/` generator remains on `"default"`.

For models that support `temperature`, `backend.llm` sets `temperature: 0.0`.
Current GPT-5.4 models accept it only when `reasoning.effort` is `"none"`;
with reasoning enabled (`"low"` or higher), the API rejects `temperature`, so
CARIS omits it for those requests.

Free-form text outputs are not allowed. If a caller needs prose, wrap it in a
strict schema field and unwrap after validation.

## Stateless Reasoning Replay

Because CARIS uses `store: false`, it does not use `previous_response_id`.
Conversation state is replayed manually through the next request's `input`.

For `user_facing` calls, `backend.llm` requests
`include=["reasoning.encrypted_content"]`. When building follow-up input,
`items_for_next_input` preserves replayable reasoning items with `type`, `id`,
`summary`, and `encrypted_content`. A reasoning item missing `id` or
`encrypted_content` is dropped rather than sent in a malformed follow-up.

Assistant messages are replayed as assistant messages with `phase` preserved
when present. Preserve `phase: "commentary"` and `phase: "final_answer"` exactly;
do not add `phase` to user messages.

Reasoning items are scoped to the current user turn. At the start of a new user
turn, SimpleChat removes prior-turn reasoning items and keeps normal user and
assistant messages.

`rag_ingestion` is single-shot with reasoning effort `none`; it should not
request encrypted reasoning.

## Output Parsing

CARIS parses the final assistant text from the Responses output. If the model
emits both commentary and final-answer assistant messages, `backend.llm` uses
the `final_answer` message text for internal JSON parsing while still replaying
all assistant messages needed for context.

The JSON parser strips accidental code fences and accepts byte-identical
duplicate JSON objects, but rejects distinct multiple objects or non-object
JSON. This is defensive compatibility, not permission to prompt for malformed
output.

## Usage And Cost Accounting

`backend.llm.generate_structured_llm_response` returns `LLMStructuredResponse`
with an optional `LLMUsage` object whenever the Responses API reports usage.
Callers that persist observability data should carry that usage through to the
turn record instead of recomputing it later.

Usage records include input tokens, cached input tokens when reported, output
tokens, total tokens, token-detail payloads, model name, response ID/status,
incomplete response details, requested/actual reasoning effort, requested/actual
`max_output_tokens`, requested/actual `temperature`, requested/actual `top_p`,
requested/actual text verbosity and format type, actual truncation strategy,
requested/actual `store`, and a local estimated USD cost. Usage records also
include the requested and actual OpenAI `service_tier` values when reported.
Pricing constants and service-tier multipliers live in `values.py`; update them
when model pricing or priority-processing pricing changes. The OpenAI
organization costs endpoint can be used for provider-side accounting, but CARIS
still keeps local per-turn estimates so the admin dashboard can attribute cost
by user, model, service tier, and turn without calling an external endpoint.

Images are accounted for through the same token usage fields when they are sent
to a generative model. CARIS also tracks response image count in observability
details so the dashboard can separate image-heavy turns from text-only turns.

---

## Sources

Official OpenAI documentation used for this policy:

- Reasoning models and encrypted reasoning:
  <https://developers.openai.com/api/docs/guides/reasoning>
- Responses conversation state:
  <https://developers.openai.com/api/docs/guides/conversation-state>
- Responses API create reference:
  <https://developers.openai.com/api/reference/resources/responses/methods/create>
- Structured Outputs:
  <https://developers.openai.com/api/docs/guides/structured-outputs>
- Latest model guide:
  <https://developers.openai.com/api/docs/guides/latest-model>
- GPT-5.5 model reference:
  <https://developers.openai.com/api/docs/models/gpt-5.5>
- Prompt guidance and `phase`:
  <https://developers.openai.com/api/docs/guides/prompt-guidance>
- Priority processing:
  <https://developers.openai.com/api/docs/guides/priority-processing>
- GPT-5.4 model reference:
  <https://developers.openai.com/api/docs/models/gpt-5.4>
- GPT-5.4 mini model reference:
  <https://developers.openai.com/api/docs/models/gpt-5.4-mini>
- gpt-4o-transcribe model reference:
  <https://developers.openai.com/api/docs/models/gpt-4o-transcribe>
- Speech-to-text guide (transcription endpoint, formats, size cap):
  <https://developers.openai.com/api/docs/guides/speech-to-text>
- Realtime transcription guide:
  <https://developers.openai.com/api/docs/guides/realtime-transcription>
- Text-to-speech guide:
  <https://developers.openai.com/api/docs/guides/text-to-speech>
- OpenAI Python SDK timeout and retry configuration:
  <https://github.com/openai/openai-python#timeouts>
