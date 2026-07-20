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

Offline RAG preparation may run up to 32 independent augmented-embedding
batches concurrently. Embedding calls use a dedicated five-retry SDK budget for
transient connection, 408, 409, 429, and 5xx failures; callers must not stack a
second production retry loop around that provider policy.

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
| `rag_ingestion` | `gpt-5.6-sol` | `"low"` | Offline multimodal PDF-page source conversion and retrieval augmentation. |
| `user_facing` | `gpt-5.6-sol` | `"low"` | SimpleChat and future user-facing or agentic flows. |
| `voice_control` | `gpt-5.6-sol` | `"none"` | Phone-call turn-boundary and consent gating. |
| `voice_response` | `gpt-5.6-sol` | `"none"` | Phone-ready response adaptation after canonical SimpleChat turns. |

RAG ingestion uses Sol with low reasoning to reconcile rendered page layout,
meaningful visual content, and an optional/possibly garbled PDF text layer while
producing faithful page-local source snippets. Every page call includes one
rendered PNG through `input_image` at explicit `detail = "high"` and any
extractable text as a separate `input_text` part. User-facing chat uses GPT-5.6
Sol with low reasoning for multi-step tool use.
Phone-call gating, consent classification, and response adaptation are
strict-schema, bounded transformations around the canonical SimpleChat turn, so
they use Sol with no reasoning.

Sol is the only configured model for CARIS generative Responses calls. Using
one instruction-following tier avoids assigning source conversion or
safety-adjacent phone control to a weaker capability tier solely to reduce
cost. Terra and Luna pricing remains in `values.py` only for historical
observability and rollback records. Embedding, transcription, realtime
transcription, and speech-synthesis models remain specialized endpoint models;
they are not generative Responses calls and Sol does not replace them.

Every configured CARIS and QA Responses call uses reasoning effort `"low"` or
`"none"`; `"medium"` and `"high"` are not permitted runtime settings.

Model names live in `config.py`; tier behavior lives in `backend/llm.py`.
Changing either is a policy change and this file must be updated in the same
change.

Phone-call turn-boundary gating, unlinked-caller consent classification, and
spoken-response adaptation are generative LLM calls. They use the
voice-specific tiers above, are configured in
`config.py` / `backend/llm.py`, and must be routed through
`generate_structured_llm_response` with strict schemas.

CARIS uses the published durable `gpt-5.6-sol` capability-tier alias for product
generation and isolated QA generation. GPT-5.6 names Sol, Terra, and Luna as
durable capability tiers that advance on their own cadence, and the model pages
publish the tier aliases without separate dated identifiers.

Every configured product tier requests OpenAI `service_tier = "default"`.
Service tier is fixed in code rather than environment-overridable so a
deployment cannot silently re-enable Priority pricing. The separate
non-user-facing `qa/` generator also requests `"default"`, and QA real-loop
replay inherits the product's fixed standard tier. Local cost accounting still
understands historical or diagnostic `"priority"` responses and applies the
configured multiplier when one is reported. The opt-in ad-hoc Priority latency
benchmark is not a CARIS runtime workload and deliberately varies the tier it
is measuring.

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
- Explicit `service_tier: "default"` for every configured product and QA call.
- A stable, privacy-preserving `prompt_cache_key` that identifies the
  tier/schema prompt family without user data. GPT-5.6 requires the key for its
  improved reliable prefix-cache matching. If observed traffic for one family
  approaches OpenAI's approximate 15-requests-per-minute-per-key guidance,
  partition that family into additional stable keys rather than adding
  per-request entropy.
- A stable, privacy-preserving `safety_identifier` on user-associated product
  calls: a SHA3-256 digest namespaced to the CARIS account, anonymous chat, or
  anonymous voice call. The Responses field accepts at most 64 characters, so
  CARIS' 64-character hexadecimal digest is also the complete transmitted
  value. Never send a username, email address, phone number, or other direct
  identifier in this field.

`backend.llm` sets `temperature: 0.0` only when `reasoning.effort` is `"none"`.
GPT-5.6 requests accept it at effort `"none"` and reject it when reasoning is
enabled, so CARIS keys this behavior to reasoning effort rather than model
family.

Reasoning tokens count against `max_output_tokens` and can exhaust the response
before visible structured JSON is produced. Reasoning-model workloads therefore
use 32,768-token ceilings, above OpenAI's recommended 25,000-token initial
headroom. This is a finite ceiling, not a requested generation length or token
reservation; shorter responses incur only their actual usage. The no-reasoning,
small-schema voice calls retain smaller limits sized to their bounded outputs.

Free-form text outputs are not allowed. If a caller needs prose, wrap it in a
strict schema field and unwrap after validation.

## Prompt Contracts

Model instructions should define the authoritative inputs, required observable
actions, outcome-based stopping conditions, and truthful fallback behavior for
the task. A model may claim that a tool, search, retry, or validation step
occurred only when the matching structured result exists in its input. An empty
result and an explicit tool error are different outcomes and must not be
conflated.

Strict JSON Schema is supplied separately from prose instructions. Prompts
describe field semantics but should not duplicate partial or competing object
shapes. Prefer concise, task-specific contracts over repeated generic
anti-cheating language or brittle string heuristics.

## Stateless Reasoning Replay

Because CARIS uses `store: false`, it does not use `previous_response_id`.
Conversation state is replayed manually through the next request's `input`.

For `user_facing` calls, `backend.llm` requests
`include=["reasoning.encrypted_content"]`. When building follow-up input,
`items_for_next_input` preserves replayable reasoning items with `type`, `id`,
`summary`, and `encrypted_content`. A reasoning item missing `id` or
`encrypted_content` is dropped rather than sent in a malformed follow-up.

`user_facing` calls explicitly set `reasoning.context: "all_turns"`. A
SimpleChat product turn is a tool loop whose later API calls replay reasoning
items produced earlier in that same turn; `all_turns` allows the model to reuse
that work instead of reconstructing it on each tool iteration. SimpleChat still
removes reasoning items at the start of every new user turn, so the reuse is
bounded to the current product turn. Cross-turn reasoning persistence is not
part of the design. Single-shot ingestion and voice tiers omit the context
field.

Assistant messages are replayed as assistant messages with `phase` preserved
when present. Preserve `phase: "commentary"` and `phase: "final_answer"` exactly;
do not add `phase` to user messages.

Reasoning items are scoped to the current user turn. At the start of a new user
turn, SimpleChat removes prior-turn reasoning items and keeps normal user and
assistant messages.

`rag_ingestion` is single-shot with reasoning effort `low`; it should not
request encrypted reasoning because no reasoning items are replayed into a
later call.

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

Usage records include input tokens, cache-read input tokens, cache-write input
tokens when reported, output tokens, total tokens, token-detail payloads, model
name, response ID/status, incomplete response details, requested/actual
reasoning effort, requested/actual `max_output_tokens`, requested/actual
`temperature`, requested/actual `top_p`, requested/actual text verbosity and
format type, actual truncation strategy, requested/actual `store`, and a local
estimated USD cost. GPT-5.6 cache writes are priced separately at 1.25 times
ordinary input while cache reads use the published discounted rate. Usage
records also include the requested and actual prompt-cache key and OpenAI
`service_tier` values when reported.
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
- Images and vision (`input_image`, data URLs, and image-detail settings):
  <https://developers.openai.com/api/docs/guides/images-vision>
- Structured Outputs:
  <https://developers.openai.com/api/docs/guides/structured-outputs>
- Latest model guide:
  <https://developers.openai.com/api/docs/guides/latest-model>
- Prompt caching:
  <https://developers.openai.com/api/docs/guides/prompt-caching>
- API safety best practices (`safety_identifier`):
  <https://developers.openai.com/api/docs/guides/safety-best-practices>
- Production deployment checklist:
  <https://developers.openai.com/api/docs/guides/deployment-checklist>
- GPT-5.6 launch and durable capability-tier design:
  <https://openai.com/index/gpt-5-6/>
- GPT-5.6 system card:
  <https://deploymentsafety.openai.com/gpt-5-6>
- Prompt guidance and `phase`:
  <https://developers.openai.com/api/docs/guides/prompt-guidance>
- Priority processing:
  <https://developers.openai.com/api/docs/guides/priority-processing>
- GPT-5.6 Sol model reference:
  <https://developers.openai.com/api/docs/models/gpt-5.6-sol>
- GPT-5.6 Terra model reference:
  <https://developers.openai.com/api/docs/models/gpt-5.6-terra>
- GPT-5.6 Luna model reference:
  <https://developers.openai.com/api/docs/models/gpt-5.6-luna>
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
