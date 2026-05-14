# LLM Call Policy

This policy governs every generative LLM call CARIS makes to the OpenAI API
(the "Responses" / chat-style API). Embedding calls have their own canonical
helper, `backend.rag.embeddings.embed_texts`, and are out of scope for the
reasoning/verbosity rules below.

---

## Rule 1: All generative LLM calls must go through `backend.llm`

Every code path that invokes `client.responses.create`, `client.chat...`, or
any other OpenAI generative completion endpoint must call
`backend.llm.generate_structured_llm_response`. No other module may
instantiate or invoke the OpenAI client for generative output directly.

This includes new tools, new chat modes, new augmentation routines, future
agentic workflows, etc. If `generate_structured_llm_response` cannot express
your call, extend the helper first and update this policy; do not bypass it.

The single helper exists so that changes to defaults, observability,
schema-enforcement strategy, retry behavior, and similar cross-cutting
concerns happen in one place.

## Rule 2: Embedding calls must go through `backend.rag.embeddings.embed_texts`

Embedding calls are separate from generative calls but follow the same
"single canonical entry point" principle: every embedding call must go
through `embed_texts`. No other module may invoke `client.embeddings.create`
directly. Migrations between embedding models, batching changes, and similar
adjustments all happen in that one function.

## Rule 3: Two-tier model and reasoning-effort policy

Every generative call is one of two tiers, supplied to the helper via the
`tier` argument:

| Tier             | Model                          | Reasoning effort | Used for                                                         |
| ---------------- | ------------------------------ | ---------------- | ---------------------------------------------------------------- |
| `rag_ingestion`  | `gpt-5.4-nano-2026-03-17`      | `"none"`         | Offline RAG augmentation (chunk QA + completion generation).     |
| `user_facing`    | `gpt-5.4-2026-03-05`           | `"low"`          | SimpleChat and any future user-facing or agentic flow.           |

The split exists because:

- RAG ingestion is fixed-input structured generation. There is no benefit
  to chain-of-thought, and using the small nano model with effort `none`
  is the cheapest and fastest configuration that still produces good QA
  and completion strings.
- User-facing chat needs the larger non-nano model to pick the right tools
  and ground answers correctly, and benefits from `low` reasoning so the
  model can plan tool calls across iterations. Higher effort levels cost
  latency without a meaningful quality lift for our tool-routing
  workload.

Exact model strings and effort values are pinned as constants in
`config.py` and `backend/llm.py`. Treat changes as policy changes: update
this doc first.

## Rule 4: `verbosity: "medium"` and structured outputs always strict

`verbosity` is fixed at `"medium"` for every generative call. `"low"` makes
the model drop user-facing detail and friendliness that CARIS' audience
(older adults navigating outpatient TJR) actually needs in the
`response_to_user` content. `"high"` adds prose padding without quality
benefit on our tool-routing schema. Strict JSON-schema mode pins the
output *shape* either way; `verbosity` controls how string-typed schema
fields like `response_to_user.content` get filled.

Every generative call uses `text.format.type == "json_schema"` with
`"strict": true` and a callsite-provided schema name. Free-form text
outputs are not allowed; if you need prose, wrap it in a single-field
schema and unwrap on the caller side. This keeps every assistant message
machine-parseable and validation-ready, and lets the JSON-tool contract
in `design_docs/chat.md` work uniformly.

## Rule 5: `store=False` on every generative call

CARIS does not retain assistant outputs on OpenAI's servers. This is a
privacy default (user-derived content stays in our own database) and a
billing default (no surprise long-tail retention costs).

A consequence: `previous_response_id` is not available to us. Multi-turn
reasoning context preservation must be done by manually round-tripping
output items into the next call's `input` (see Rule 7).

## Rule 6: `max_output_tokens` is per call site, but documented in `backend.llm`

Different call sites have different output-size needs (a tool selection
message is small; a chunk-augmentation generation is large). Each call site
passes its own `max_output_tokens`, but the recommended values live as
module-level constants in `backend/llm.py` so the spread is reviewable at a
glance.

## Rule 7: Multi-iteration replay must preserve reasoning items and phase

For `user_facing` flows that loop the model over multiple tool-call
iterations, build each follow-up call's `input` by extending the prior
message history with `backend.llm.items_for_next_input(response)`. That
helper produces, per OpenAI's reasoning + prompt-guidance docs:

- **Reasoning items**, preserved with their full required input shape:
  `type` (`"reasoning"`), `id`, `summary`, `encrypted_content`. `id` is
  required on input reasoning items; stripping it produces a `400
  "Missing ..."` error. `encrypted_content` is only populated when the
  create call sets `include=["reasoning.encrypted_content"]`, which the
  `user_facing` tier config does automatically. Reasoning items must be
  followed by a non-reasoning item ("Item 'rs_...' was provided without
  its required following item.").

- **Assistant messages with `phase` preserved**. Each output assistant
  message (whether `phase: "commentary"` or `phase: "final_answer"`) is
  passed back as `{"role": "assistant", "phase": ..., "content": <text>}`,
  dropping API-side-only `id` / `status` fields but keeping `phase`. The
  docs state this is required on GPT-5.4 and later: "For models like
  `gpt-5.3-codex` and beyond, when sending follow-up requests, preserve
  and resend `phase` on all assistant messages - dropping it can degrade
  performance."

Do not append `response.output` wholesale - the unfiltered items include
output-only fields like `status` that the API rejects on input.

For internal parsing inside CARIS (the JSON tool request),
`generate_structured_llm_response` returns an `LLMStructuredResponse`
whose `output_text` is *phase-aware*: when the model emits both a
commentary and final_answer message, only the final_answer's text is
returned, avoiding the "duplicate JSON" pattern that otherwise lands in
the SDK's concatenated `output_text` property.

Reasoning items are scoped to the current user turn. The OpenAI guide is
explicit that only items "since the last user message" need to be retained;
earlier reasoning items waste context tokens. At the start of each new user
turn, prune all `type=reasoning` items from accumulated history before
appending the new user message (see
`backend.simple_chat._prune_prior_turn_reasoning_items`). Normal assistant
and user messages stay; only reasoning items are dropped.

This rule does not apply to `rag_ingestion`: it runs with reasoning
effort `none`, never emits reasoning items, and is single-shot per chunk.
The tier config skips the `include` parameter accordingly.

---

These rules are non-negotiable. Like the other policy docs in this folder,
they exist to keep the codebase consistent under independent agent edits.
Any exception must be approved in a design document before implementation.

---

## Sources

OpenAI documentation backing the rules above (verified against the live docs
when this policy was last updated):

- **Reasoning models, effort levels, encrypted reasoning round-trip**:
  <https://developers.openai.com/api/docs/guides/reasoning>
- **Better performance from reasoning models using the Responses API** (cookbook
  with concrete code for `include=["reasoning.encrypted_content"]` and the
  `context += response.output` pattern):
  <https://developers.openai.com/cookbook/examples/responses_api/reasoning_items>
- **Migrate to the Responses API** (default values for `store`, conversation
  state semantics):
  <https://developers.openai.com/api/docs/guides/migrate-to-responses>
- **Structured model outputs** (`text.format.type == "json_schema"`,
  `strict: true`):
  <https://developers.openai.com/api/docs/guides/structured-outputs>
- **Latest model guide** (`text.verbosity` defaults, GPT-5.5 specifics):
  <https://developers.openai.com/api/docs/guides/latest-model>
- **Prompt guidance** (`phase: "commentary"` vs `"final_answer"`, preservation
  requirement on follow-up requests):
  <https://developers.openai.com/api/docs/guides/prompt-guidance>
- **GPT-5.4 model reference** (snapshots, supported `reasoning.effort` values):
  <https://developers.openai.com/api/docs/models/gpt-5.4>
- **GPT-5.4 nano model reference**:
  <https://developers.openai.com/api/docs/models/gpt-5.4-nano>
- **Responses API reference** (full parameter list, including `include`):
  <https://developers.openai.com/api/reference/resources/responses/methods/create>
- **OpenAI Python SDK** (the installed `openai==2.36.0` exposes
  `ResponseOutputMessage.phase`, `ResponseReasoningItem.encrypted_content`,
  and the `reasoning.encrypted_content` value on `ResponseIncludable`):
  <https://github.com/openai/openai-python>
- **`how to use reasoning.encrypted_content with store=False` community
  thread** (concrete error messages observed when fields are missing or
  malformed on input reasoning items):
  <https://community.openai.com/t/how-to-use-reasoning-encrypted-content-with-store-false-stateless/1286934>
