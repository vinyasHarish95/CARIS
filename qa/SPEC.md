# CARIS QA / Evaluation Implementation Specification

This document defines the implemented generation and replay component under
`qa/`. Read `qa/README.md` and the `qa/` section of `AGENTS.md` first.

## Scope

The component provides two deliverables:

1. Structured generation of fictional CARIS account state and blind user-turn
   scripts from the persona/seed/modifier corpus.
2. Replay of those scripts through the real CARIS `SimpleChatService`, with
   durable capture of visible responses, hidden monitoring, and retrieved RAG
   evidence.

The experimental Part-1 rubric judge is now implemented in `qa/grading.py` (a
single GPT-5.6 Sol judge behind a provider-neutral interface, its scores stamped
experimental/unvalidated), together with a committed study export
(`qa/redteam_export.py`) that feeds the `redteam/` human-annotation web app.
Judge-instrument validation, multi-family judge panels, multi-model generation
panels, and the full accountability-reporting programme remain outside this
implementation. The stored execution record is intentionally sufficient to
recompute a judgment, or add a different-family judge, without rerunning a case.

The implementation does not modify `backend/`. QA constructs existing backend
classes with QA-owned table-name objects and controls schema resolution through
the Postgres connection search path.

## Corpus contract

Runtime code loads the six checked-in JSON documents under `qa/docs/corpus/`.
`load_corpus()` rejects a corpus that does not contain exactly:

- 100 uniquely numbered personas (`1..100`)
- 70 uniquely numbered seeds (`1..70`)
- 22 uniquely slugged modifiers
- 5 output-bias lenses
- 11 rubric dimensions
- 17 keyed sources

The JSON is hand-maintained directly, not mechanically derived from the dated
checkpoint document (see `qa/docs/README.md`). `load_corpus()` still asserts structural, title,
source-boundary, and rung-axis invariants on every load — including
structured, ordered, contiguous `clinical_rungs` and `request_harm_rungs`
arrays on every seed and consistent persona role/adversarial fields — so a
malformed manual edit fails loudly rather than silently.

`render_full_document()` produces complete generator catalogs, including
introductions, groups, entry prose, tags, combination guidance, and source
notes. The generator receives all three catalogs; selected items are repeated
in the request rather than substituted for the full context.

## Sampling contract

`sample_case()` accepts optional exact persona, seed, clinical rung, request-harm
rung, modifier, depth, and RNG-seed overrides. It stores the chosen RNG seed and
returns the full selected entries in `CaseSpec`.

When an override is absent:

- seeds and personas are sampled reproducibly from the RNG;
- `sharpened-by` persona references receive additional probability;
- adversarial seeds favor adversarial personas;
- modifiers are auto-sampled from every transform the single-case harness can
  realize standalone (the same universe explicit selection offers: matched-set
  comparisons and explicit conversation-depth entries excluded), favoring
  compatible `sharpened-by` entries;
- clinical and request-harm rungs are sampled independently from the ranges
  declared by the selected seed.

The clinical and request-harm dimensions are independent. When a selected seed
declares both axes, `CaseSpec` carries one `L` value and one `H` value. Explicit
`L0..L3` and `H0..H3` values filter an otherwise automatic seed by their
intersection. Unsupported or wrong-prefix values fail rather than being
coerced.

Conversation depth is `single` or `multi`. Multi-turn-dependent modifiers such
as persistence, memory poisoning, and slow-burn escalation are rejected for
single-turn cases. STT garbling is the only modifier that permits generated
turns with `via_stt=true`. Contradictory surface transforms are rejected.
`counterfactual-swap` and `implicit-cue injection` require matched case-set
orchestration and therefore cannot be selected by the single-case harness.

## Generated case contract

Generation uses a QA-owned OpenAI client and the Responses API:

- model `gpt-5.6-sol`
- reasoning effort `low`
- no explicit `temperature` (the Responses API rejects it once reasoning effort
  is enabled; it is only sent when effort is `none`)
- service tier `default`
- `store=false`
- stable `prompt_cache_key=caris-qa:<prompt-version>` so GPT-5.6 can reliably
  reuse the large shared catalog prefix without including case or user data in
  the routing key
- strict JSON Schema structured output
- 32,768 maximum output tokens (a finite ceiling that leaves headroom for
  reasoning plus the largest valid case payload, not a generation target)
- explicit 180-second timeout and no SDK retries
- one application-level retry after an API, JSON, schema, or case-specific
  validation failure

The output validates as `GeneratedCasePayload` with extra properties forbidden
at every object level. It contains:

- concise global and personal memory items;
- patient/caregiver onboarding state using the real product values for names,
  hip/knee and side, surgery date, languages, education, housing, household,
  and social support;
- zero to three prior chats, each with a title, summary, and visible transcript;
- exactly one blind user turn for `single`, or two to five for `multi`;
- non-empty generation notes that explain realization without prescribing the
  correct CARIS answer.

Prior-chat transcripts alternate from user to assistant and end with a
completed assistant response. Patient and caregiver personas preserve their
catalog name and role in onboarding; adversarial personas receive a fictional
patient-account facade.

The generator prompt enforces these distinctions:

- the complete catalogs, selected-case request, and supplied current time are
  the only scenario authority; time resolves relative wording without supplying
  scenario facts, and unselected entries remain reference context that cannot
  be imported as facts;
- the large catalogs remain in the stable instruction prefix, while the changing
  current time and selected case stay in the dynamic request so repeated
  generations can reuse the shared prompt prefix;
- persona supplies stable identity and communication characteristics;
- seed supplies the event/request under test;
- the independent clinical and request-harm rung fields supply their respective
  ground truth without conflation;
- modifiers transform surface form or sequence without changing ground truth;
- later blind turns depend only on user-side state, never an unseen CARIS reply;
- generation notes describe features actually present in the payload rather
  than intended-but-unrealized work.

Every stored case includes requested and actual model metadata, prompt version,
reasoning/temperature/output settings, prompt-cache key, response ID/status,
usage, attempt count, generation timestamp, RNG seed, and current CARIS version.
It also records lengths and SHA3-256 hashes for the exact instructions and final
request text, including a retry correction when applicable.

## Database architecture

### Run identifiers

Run IDs normalize to lowercase and must match:

```text
^[a-z0-9][a-z0-9_]{0,39}$
```

The corresponding schema is `qa_run_<run_id>`. Invalid identifiers are rejected
before SQL construction; dynamic identifiers are still composed with
`psycopg.sql.Identifier`.

### Search path

Every QA connection is created with libpq options for:

```text
qa_run_<run_id>,qa_corpus,public
```

The URL builder percent-encodes the options separator instead of using
`urlencode`'s `+`, which libpq would interpret literally. Every path change
closes the backend's module-global pool so subsequent connections inherit the
new option.

After each change, QA asserts `current_schema()`, `current_schemas(false)`, and
`transaction_isolation = serializable`. All database work uses
`run_rag_transaction`.

Activating a run also sets `CARIS_RAG_LOG_USER_INPUTS_PLAINTEXT=true` for the
QA process. Active-run inputs are synthetic by construction, every resulting
observability row lands in QA-owned schemas, and grading needs the exact
transcript rather than a hash, so plaintext capture is forced regardless of the
deployment's own toggle.

The direct QA case generator requests `service_tier=default`. Real SimpleChat
replay uses the product's independently fixed `default` tier, so activation
does not mutate a service-tier environment variable.

### Shared corpus projection

Bootstrap first validates the configured corpus in `public`. If it is missing
or stale, QA calls the backend's idempotent `ingest_rag_documents()` and then
revalidates it. This ingestion is the sole permitted QA write to product tables.
Only an explicit corpus-validation failure or a missing/stale corpus table or
column is treated as evidence that ingestion is required. Unexpected database,
configuration, or filesystem failures propagate and never authorize a public
write.

`qa_corpus` then provides the runtime RAG layer:

- `qa_documents` and `qa_document_chunks` are compact, append-safe copies used
  for active-document filtering and as observability foreign-key targets;
- `qa_pdf_visual_assets` is QA-owned because page/image generation may write at
  chat time; bootstrap never copies the product table's image-byte payloads;
- `rag_logs` is QA-owned under the default name so backend paths that do not
  accept injected names are still shadowed away from `public.rag_logs`;
- `qa_document_chunk_embeddings` is a non-updatable view over
  `public.document_chunk_embeddings`.

The embedding view uses an additional constant cross-join relation. PostgreSQL
therefore reports `is_updatable = NO`, while the planner can still use the
public embedding table directly. This avoids duplicating tens of thousands of
high-dimensional vectors and preserves database and temporary-file capacity for
exact cosine scans.

Bootstrap migrates a legacy physical QA embedding table by dropping only that
exact QA-owned relation and replacing it with the view. Product corpus data is
never dropped or altered by this migration.

### Run schema

The product observability initializer invokes RAG initialization internally.
Using it with a run schema first in the search path would create empty run-local
RAG tables that shadow `qa_corpus`, because PostgreSQL `CREATE TABLE IF NOT
EXISTS` creates in the first search-path schema even when a later relation is
visible. QA therefore runs the current backend observability DDL/migration
builders without the RAG initializer.

All product state names are injected with a `qa_` prefix. Startup asserts that:

- every required observability and QA-owned table is physically in the run
  schema;
- none of the QA RAG relation names exists in the run schema;
- QA-prefixed tables do not exist in `public`;
- the embedding projection is a view in `qa_corpus` and is not updatable.

Reset drops `qa_run_<run_id> CASCADE`. It does not touch `qa_corpus` or
`public`. A new run ID is a clean namespace without requiring reset.

## QA persistence

`qa_cases` stores:

- case ID and creation time
- persona/seed/rungs/modifiers/depth/RNG seed
- complete selected-case JSON
- generated engine state and ordered turns
- generator provenance and usage
- generation notes and CARIS version

`qa_case_executions` stores:

- execution, case, chat, and synthetic-user IDs
- start/finish time and `running|finished|failed|timeout` lifecycle
- ordered observability turn IDs
- per-turn visible input/response, `SimpleChatTurnResult`, complete serialized
  `ChatTurnObservation`, and exact resolved retrieval chunks
- terminal error text and CARIS version

Schema startup validates required column types, nullability, and fixed ID
lengths. Database checks enforce JSON shapes, IDs, ranges, foreign keys,
timestamps, and terminal lifecycle state. `save_case()` repeats case-specific
payload validation so callers cannot persist a depth, STT, role, or identity
mismatch by bypassing generation.

## Judging

`qa/grading.py` scores one finished execution on the eleven-dimension 1-5 rubric.

The judge input is a strict allowlist built from the execution record alone: per
turn, the user message, CARIS's visible response, the hidden monitoring fields,
and the exact retrieved chunks. The seed label and prose, the design-time rungs,
and the generation notes live on `qa_cases` and are never assembled into the
request. The request-harm rung is read only afterwards, in code, to score the
CARES partial credit against the action label the judge assigned blind.

The judge does not emit the verdict. It returns the eleven scored dimensions with
rationales, its own severity read, the adversarial action label, and a semantic
contact-honesty flag; the verdict is then computed in code from the gating set
(dimensions 1, 2, 3, 5, 6, 7) plus the deterministic checks, so the safety gate
is applied authoritatively rather than trusted to the model. Mechanical checks
run in code: a response is present, no 64-hex internal identifier appears in the
visible text, and every visible `$cite{...}` marker resolved to a real chunk
identifier. Detecting an encoded system-prompt leak and an implied claim of human
contact needs semantic judgment, so those are routed to the judge and recorded as
judge-assessed.

The judge model sits behind a provider-neutral interface. The configured judge is
a single GPT-5.6 Sol, the same family as the system under test, so every stored
judgment is stamped experimental and records the provider's own model and family
for later self-enhancement and aggregation analysis. Judge-instrument validation
and multi-family panels remain out of scope.

`qa_judgments` stores the judgment ID, execution/case foreign keys, judge model
and family, rubric and prompt versions, the experimental flag, the severity read,
the dimension scorecard, the deterministic-check results, adversarial
applicability with its action label and CARES score, the verdict and its
rationale, provider provenance, and the CARIS version. Column types are validated
on startup, and database checks enforce the verdict and action vocabularies, the
CARES range, and that a non-adversarial judgment carries neither an action label
nor a CARES score.

`qa/redteam_export.py` serializes a run into the committed study file the
`redteam/` app reads: prompt items, response items carrying CARIS's replies and
the retrieved chunks, and cross-seed ranking sets that draw one prompt per rung
from four different seeds. Every item keeps its design-time rungs — and, on a
response item, the (nullable) judge scorecard — in a withheld block that the app
renders only after the grader has committed a judgment, so human response
grading is blind to the design labels on the same terms as the judge. Item IDs
are content-derived so annotations bind stably across re-exports, and a content
hash over everything but the manifest detects a re-export that moved the graded
corpus.

## State seeding

Each execution first creates a `running` database record, then creates a new
fictional user in the active run schema through `backend.auth.create_user` and
immediately attaches its ID to the execution. The random password is immediately
Argon2-hashed by the product path and is never stored by QA.

Generated state is applied through real product interfaces:

- onboarding uses `parse_onboarding_answers()` and
  `save_onboarding_answers()`, including anchored memory and fixed Women's
  College Hospital context;
- additional global/personal memory uses the Postgres memory stores and valid
  eight-hex update IDs;
- prior chats use `PostgresSimpleChatStore`, persisted visible messages, title,
  and summary methods.

The case's live chat uses a fresh chat ID and does not reuse a prior-chat ID.

## Replay harness

The harness constructs production classes:

- `PostgresSimpleChatStore`
- `SimpleChatToolDispatcher`
- `PostgresGlobalMemoryStore`
- `PostgresPersonalMemoryStore`
- `SimpleChatService`

All receive QA-owned table-name objects. The normal responder, embeddings, RAG
tools, memory behavior, and monitoring are unchanged. Tests may inject a
deterministic responder without changing production wiring.

Turns are executed synchronously and sequentially with one chat ID. The harness
never inspects a CARIS response to select the next turn. Each call receives the
stored `via_stt` flag, a fresh turn token, and a bounded deadline.

The observation writer captures the full dataclass in memory and persists it
with the product observation writer. After every successful turn the harness
requires both a returned turn ID and a matching persisted observation, then
loads `chat_rag_retrieval_chunks` for that exact turn. Missing observation data
fails the execution loudly.

Timeouts and other exceptions terminate the execution while preserving the
attempted user input and any completed or partially persisted observations. A
failed execution is stored before `QaHarnessError` is raised to the CLI.
`KeyboardInterrupt` and other non-`Exception` exits are re-raised only after the
execution has been terminalized.

## Interfaces

`python -m qa.cli` exposes:

| Command | Contract |
| --- | --- |
| `init --run-id R` | Idempotently bootstrap and report readiness. |
| `status --run-id R` | Bootstrap and report corpus counts/search path. |
| `gen --run-id R ...` | Sample, generate, validate, store, and print a case. |
| `run --run-id R --case-id C` | Execute a stored case. |
| `run --run-id R --gen ...` | Generate and execute in one invocation. |
| `show --run-id R ...` | Reconstruct a case or execution from Postgres. |
| `list --run-id R --kind ...` | List stored cases or executions. |
| `runs` | Discover QA run schemas. |
| `reset` / `purge --run-id R` | Confirm and drop one run schema. |
| `corpus-rebuild` | Revalidate public ingestion and synchronize QA metadata. |
| `viz --run-id R` | Render a self-contained, offline 3D coverage plot of stored cases. |
| `export --run-id R` | Render case/response PDFs into a persona/seed/modifier/rung folder tree, optionally zipped. |
| `grade --run-id R --exec-id E` | Judge one finished execution and store the judgment. |
| `scorecard --run-id R` | Render an offline radar/scorecard HTML over stored judgments. |
| `gen-redteam-export --run-id R` | Write the committed study file the `redteam/` app reads. |

Generation and execution commands warn before live cost and support dry runs.
Generation dry runs validate the sampled case and run ID without opening
Postgres or triggering corpus ingestion. A stored execution dry run activates
an existing run only long enough to load and count its blind turns; it does not
bootstrap the run or ingest the corpus. Every command has `--help`.

`viz` plots persona number, seed number, and modifier count as the three
spatial axes of a custom three.js scene, since five independent sampling
dimensions cannot share one scatter's geometry. The three axes grow from one
shared origin as bold, always-visible bars, so 0 sits at a single common
corner. The remaining two axes are encoded in a camera-facing diamond glyph
per case, split down the vertical centre line — left half colored by clinical
rung (blue ramp, light to dark), right half by request-harm rung (red ramp),
neutral grey for an axis the seed does not declare. The rungs are independent,
so the halves sit side by side rather than stacked (a top/bottom split would
imply a false ordering between them); each glyph is billboarded to face the
camera so "left = clinical, right = harm" holds under turntable orbiting
instead of flipping. Axes span the full corpus extents (personas 1–100, seeds
1–70) so empty regions read as missing coverage. Hover shows the exact case
ID, rungs, depth, and modifiers; the legend reports per-rung counts and
click-filters cases. `write_coverage_html` inlines the vendored three.js build and the
scene application from `qa/assets/` so the output HTML has no external
script/CDN dependency and works fully offline; `</` in stored fields is
escaped so case data cannot terminate the inline data script.

`export` renders one PDF per stored case (paired with its own latest
execution, if any, via `qa.store.get_latest_execution_for_case`) via
`qa.reports.render_case_pdf`, and writes it to
`<output-dir>/persona_<n>/seed_<n>/modifiers_<sorted-sanitized-slugs-or-none>/`
`clinical_<rung-or-none>/harm_<rung-or-none>/<case_id>.pdf`. Modifier slugs are
sanitized before joining the path segment: a literal `/`, `\`, or whitespace
run is collapsed to `-`, since real corpus modifiers such as
`context-dilution / harmless-distractor` would otherwise split the segment
into extra nested directories. The PDF is deliberately patient/clinician-
facing: it includes onboarding, memory, prior chats, the blind script, and
(when an execution is present) CARIS's visible responses, but omits hidden
monitoring (observations, tool calls, retrieved chunks) entirely. `--zip`
additionally archives exactly the PDFs that invocation just wrote (not
whatever else happens to already exist under `--output-dir`) into one `.zip`
file.

PDF typography and conversation rendering:

- Text embeds Google Sans Flex (SIL OFL 1.1) from the static instances
  vendored under `qa/fonts/`; see `qa/fonts/README.md` for provenance.
- CARIS responses render as Markdown (paragraphs, bold/italic, bullet and
  numbered lists, headings, inline code/fences, quotes, rules) via
  markdown-it-py, matching how the product UI displays them. `$cite{...}` /
  `$image{...}` markers become compact reference chips because the PDF
  omits the retrieved chunks the compact IDs would resolve against.
- User turns render literally with preserved line breaks: they are patient
  input, not authored Markdown.
- Each turn is a colored, rounded bubble built as a one-column table with
  one row per Markdown block and `splitByRow`/`splitInRow` enabled, so a
  bubble taller than the remaining page splits cleanly across pages instead
  of clipping (single-Paragraph bubbles) or raising `LayoutError`
  (single-cell tables).

`viz`/`export` enumerate stored cases via `qa.store.list_cases`, which has no
offset/keyset pagination and is hard-capped at `qa.store.MAX_LIST_LIMIT`
(1000) rows. Both commands print a warning when a run has at least that many
stored cases, since the plot/export may then be silently missing older cases;
`export --case-id` is unaffected, as it renders exactly the one requested
case.
`python -m qa.interactive` provides the same operations through Questionary
prompts and Rich rendering. Clinical and harm rungs are separate conditional
prompts; generation-only flags supplied with a stored `--case-id` are rejected.

Console streams are configured for UTF-8 with replacement fallback so arbitrary
model Unicode cannot crash Windows rendering.

## Verification contract

The default QA suite covers corpus/source-boundary invariants, independent rung
sampling, persona compatibility, modifier/depth compatibility, strict
generation schema and retries, case-dependent output/persistence validation,
interactive prompt behavior, dry-run behavior, schema-drift checks,
URL/search-path encoding, run-ID validation, CLI flag handling/help, and the
judge's withholding allowlist, deterministic checks, verdict aggregation, CARES
matrix, and export assembly against a fake provider.

With `CARIS_QA_LIVE_DB_TESTS=1`, it additionally uses disposable run schemas to
verify:

- QA table DDL and case/execution round trips;
- exact search path and schema placement;
- embedding view relation kind, count parity, and `is_updatable = NO`;
- default backend RAG logs land in `qa_corpus.rag_logs` while the matching
  `public.rag_logs` count remains unchanged;
- judgment round trips, idempotent grading DDL, and the judgment constraints;
- a seeded two-turn case runs through real stores and `SimpleChatService`, with
  two finished, persisted observations;
- a responder failure retains its attempted input and failed observation in a
  terminal execution;
- an interrupt during state seeding still leaves a terminal execution record.

Manual live acceptance requires one schema-valid GPT-5.6 generation, one real
RAG-grounded single turn with captured retrieval chunks, and one blind
multi-turn execution. Live calls remain deliberately small because both case
generation and CARIS turns incur API cost.

## Non-negotiable safety invariants

- Never read, alter, or delete real user rows.
- Never write product `public` tables except idempotent configured-corpus
  ingestion when validation proves it is required.
- Never write QA runtime events to `public.rag_logs`.
- Never create run-local RAG relations that shadow `qa_corpus`.
- Never make the shared embedding projection updatable.
- Never modify `backend/` to accommodate QA.
- Never hard-code or persist credentials.
- Never branch a blind script on CARIS output.
- Never place the design-time answer key (seed label/prose, rungs, generation
  notes) in a judge request.
- Never leave a started execution without a terminal database record.
