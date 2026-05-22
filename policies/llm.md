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

## Model Tiers

| Tier | Model | Reasoning effort | Used for |
| --- | --- | --- | --- |
| `rag_ingestion` | `gpt-5.4-nano-2026-03-17` | `"none"` | Offline chunk QA/completion generation. |
| `user_facing` | `gpt-5.4-2026-03-05` | `"medium"` | SimpleChat and future user-facing or agentic flows. |

RAG ingestion is fixed-input structured generation, so it uses the cheaper nano
model with no reasoning. User-facing chat uses GPT-5.4 with medium reasoning
because the flow is multi-step, tool-heavy, and benefits from stronger
instruction-following for exact tool argument handling.

Pinned model names live in `config.py`; tier behavior lives in `backend/llm.py`.
Changing either is a policy change and this file must be updated in the same
change.

## Required Responses Settings

`backend.llm` must set these on every generative call:

- Responses API, not Chat Completions.
- `store: false`.
- `text.format.type: "json_schema"` with `strict: true` and a call-site schema
  name.
- `text.verbosity: "medium"`.
- Explicit call-site `max_output_tokens`; recommended values stay in
  `backend/llm.py`.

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
tokens, total tokens, token-detail payloads, model name, and a local estimated
USD cost. Pricing constants live in `values.py`; update them when model pricing
changes. The OpenAI organization costs endpoint can be used for provider-side
accounting, but CARIS still keeps local per-turn estimates so the admin
dashboard can attribute cost by user, model, and turn without calling an
external endpoint.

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
- Prompt guidance and `phase`:
  <https://developers.openai.com/api/docs/guides/prompt-guidance>
- GPT-5.4 model reference:
  <https://developers.openai.com/api/docs/models/gpt-5.4>
- GPT-5.4 nano model reference:
  <https://developers.openai.com/api/docs/models/gpt-5.4-nano>
