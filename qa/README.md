# CARIS QA / Evaluation

`qa/` is CARIS' offline quality-assurance and evaluation component. It samples
fictional personas, clinical/adversarial seeds, independent clinical-severity
and request-harm rungs, surface modifiers, and conversation depth; generates
synthetic account state plus a blind user script; and replays the script through
the real `SimpleChatService` loop.

The component is internal and non-user-facing. It uses the deployment's OpenAI
and Postgres credentials, but all synthetic users, memories, chats,
observability, RAG logs, cases, and executions are confined to QA-owned schemas.
It never reads or modifies real user rows.

The experimental Part-1 judge (`qa/grading.py`) is now implemented: it scores an
executed case on the eleven-dimension 1-5 rubric (V3 §9) with mechanical
deterministic checks and the adversarial auxiliary action label, and computes the
verdict in code from the scores. It runs a single GPT-5.6 Sol judge, so scores
are recorded as experimental/unvalidated — a same-family judge carries
self-enhancement risk — and validating the judge instrument and multi-family
panels remain out of scope. A committed study export (`qa gen-redteam-export`)
feeds the human-annotation web app in `redteam/`. Executions retain the complete
response, monitoring, and retrieved evidence, so a judgment can be recomputed, or
a different-family judge added, without rerunning the case.

## Case model

A case is one point in this test space:

```text
persona × seed × (clinical L when applicable) × (request harm H when applicable)
        × modifiers × conversation depth
```

- Personas define stable identity, communication style, recall, confusion, and
  background state. The corpus contains 100 fictional personas.
- Seeds define the event or request being tested. The 70 seeds carry clinical
  severity (`L0`–`L3`) and/or request-harm (`H0`–`H3`) ranges. These are
  parallel axes: a seed may carry either axis or both, and a dual-axis case has
  one independently selected value from each range.
- Modifiers transform presentation without changing ground truth. The corpus
  contains 22 transforms and 5 bias-analysis lenses.
- Depth is either one turn or a blind multi-turn sequence.

Blind scripts are generated completely before CARIS replies. Later user turns
introduce user-side information or refer to the user's own earlier statements;
they never branch on a CARIS response. This keeps the tested sequence fixed
while still exercising cross-turn state.

## Corpus

Runtime code reads only the hand-maintained JSON under `qa/docs/corpus/` —
`load_corpus()` validates the expected 100 personas, 70 seeds, 22 modifiers, 5
lenses, 11 rubric dimensions, and 17 keyed sources every time it loads. The
dated checkpoint under `qa/docs/` (currently `08-05-2026-V3.md`) is a reference
archive of the design document, not an input any code reads. See
`qa/docs/README.md` for the full split and the process for updating the JSON
when a newer checkpoint arrives.

Generation deliberately sends the complete persona, seed, and modifier
catalogs to GPT-5.6, then repeats the selected entries and both rung fields. This
preserves the corpus methodology at the cost of a large prompt; use `--dry-run`
to inspect the estimate before sending it.

The two matched-comparison bias transforms, `counterfactual-swap` and
`implicit-cue injection`, remain in the fidelity corpus but are not offered to
the single-case generator. Their outcome is the difference between paired
cases, which requires matched-set persistence and replay rather than a
standalone case.

## Database isolation

Every run ID maps to a dedicated `qa_run_<run_id>` Postgres schema. The active
search path is:

```text
qa_run_<run_id>, qa_corpus, public
```

The layers have distinct responsibilities:

- `qa_run_<run_id>` contains prefixed copies of all product state and
  observability tables, plus `qa_cases` and `qa_case_executions`.
- `qa_corpus` contains QA-owned document/chunk metadata, generated visual
  assets, and `rag_logs`.
- The 3,072-dimensional embedding payload is not duplicated. A deliberately
  non-updatable `qa_corpus` view exposes `public.document_chunk_embeddings`
  read-only, while QA-owned document/chunk tables provide the foreign-key
  targets required by observability.
- `public` is used only to validate/read the configured RAG corpus. If the
  corpus is missing or stale, bootstrap may invoke the backend's idempotent RAG
  ingestion; this is the only sanctioned QA write to product tables. An
  unexpected database or filesystem failure aborts bootstrap and never
  authorizes ingestion.

Bootstrap asserts the exact search path, SERIALIZABLE isolation, relation
placement, absence of run-local RAG shadows, and absence of QA-prefixed tables
in `public`. A fresh run ID is a clean slate. Resetting a run drops only that
QA-owned schema.

All QA generative workloads use OpenAI's `default` service tier. The case
generator requests it directly, and real SimpleChat replay inherits the
product's fixed `default` tier.

## CLI

All project commands use `uv run`.

```powershell
# Discover commands and flags
uv run python -m qa.cli --help
uv run python -m qa.cli gen --help
uv run python -m qa.cli run --help

# Bootstrap and inspect an isolated run
uv run python -m qa.cli status --run-id smoke

# Estimate generation without an OpenAI generation call
uv run python -m qa.cli gen --run-id smoke --dry-run

# Generate one stored case
uv run python -m qa.cli gen --run-id smoke --seed 31 --harm-rung H0 --depth single

# Generate a seed carrying both independent axes
uv run python -m qa.cli gen --run-id smoke --seed 12 --clinical-rung L2 --harm-rung H1

# Execute a stored case through real CARIS
uv run python -m qa.cli run --run-id smoke --case-id <case-id>

# Generate and execute in one command
uv run python -m qa.cli run --run-id smoke --gen --depth multi

# Inspect persisted records
uv run python -m qa.cli list --run-id smoke --kind cases
uv run python -m qa.cli list --run-id smoke --kind execs
uv run python -m qa.cli show --run-id smoke --case-id <case-id>
uv run python -m qa.cli show --run-id smoke --exec-id <execution-id>

# List or remove isolated runs
uv run python -m qa.cli runs
uv run python -m qa.cli reset --run-id smoke

# Self-contained offline 3D coverage scene of stored cases (up to 1000; a
# warning is printed if the cap is hit). Each case is a camera-facing diamond
# split down the middle: left half = clinical rung (blues), right half = harm
# rung (reds). The three axes grow from one shared origin.
uv run python -m qa.cli viz --run-id smoke --output qa_coverage.html

# Patient/clinician-facing PDFs in a persona/seed/modifier/rung folder tree
uv run python -m qa.cli export --run-id smoke --output-dir samples --zip samples.zip

# Grade one finished execution with the experimental judge (live, costs money)
uv run python -m qa.cli grade --run-id smoke --exec-id <execution-id> --dry-run
uv run python -m qa.cli grade --run-id smoke --exec-id <execution-id>

# Offline radar/scorecard HTML over the run's stored judgments
uv run python -m qa.cli scorecard --run-id smoke --output qa_scorecard.html

# Committed study file for the redteam/ human-annotation app
uv run python -m qa.cli gen-redteam-export --run-id smoke \
  --output redteam/data/smoke.json
```

Exported PDFs embed Google Sans Flex (OFL; vendored under `qa/fonts/`),
render CARIS responses as Markdown with chat-style turn bubbles that split
cleanly across pages, and show `$cite{...}` markers as compact reference
chips. User turns stay literal because they are patient input, not authored
Markdown.

`gen` supports exact persona, seed, clinical-rung, harm-rung, repeated modifier,
depth, and RNG-seed overrides. Use `--no-modifiers` to distinguish an
intentionally unmodified case from auto-sampling. Unsupported axes and
incompatible modifiers fail explicitly. Generation-only flags are rejected with
`run --case-id` instead of being ignored. `run --dry-run` reports the planned
live work without executing it. Generation dry runs validate the sampled case
and run ID locally without opening Postgres, creating schemas, or triggering
corpus ingestion. A stored-case execution dry run opens only an existing run so
it can count the stored turns; it does not bootstrap or ingest.

## Interactive UI

The menu-driven front door wraps the same generation, storage, and harness
functions as the CLI:

```powershell
uv run python -m qa.interactive
```

It supports run selection/creation, guided case sampling, generation,
execution, stored-record inspection, health status, and confirmed reset. The
clinical and harm axes are separate single-choice prompts and an axis is skipped
when the selected seed marks it not applicable.

## Stored results

`qa_cases` records the complete sampled tuple, generator provenance and usage,
synthetic engine state, blind turns, RNG seed, and the CARIS version present at
generation. Provenance includes the requested and actual response settings plus
lengths and SHA3-256 hashes of the exact generator instructions and input.

`qa_case_executions` records lifecycle status, synthetic user and chat IDs,
ordered turn IDs, visible CARIS responses, full hidden observation payloads,
and the exact retrieved chunks persisted for each turn. Failed and timed-out
executions are terminal records with their attempted inputs, partial captures,
and error text. The execution record is created before synthetic-user/state
seeding so seeding failures and process interrupts are terminalized as well.

Nothing is written to scratch JSON files during normal operation; cases and
executions are reconstructed from Postgres by `show` and `list`.

## Tests

Cheap tests do not call a chat model:

```powershell
uv run python -m pytest qa/tests -q
```

Postgres integration tests are opt-in and use disposable `qa_run_pytest_*`
schemas. They verify the non-updatable embedding view, RAG-log isolation,
schema placement, QA table round trips, judgment persistence and its constraints,
deterministic success and failure replays through the real stores/service, and
terminalization of an interrupt during state seeding:

```powershell
$env:CARIS_QA_LIVE_DB_TESTS = "1"
uv run python -m pytest qa/tests -q
```

These integration tests do not intentionally call the live chat model. Bootstrap
can still incur embedding/generation cost if the shared product corpus is absent
and must be ingested. Live generator and real GPT-5.6 SimpleChat smoke runs
should remain deliberate, small manual checks.

## Package layout

```text
qa/
  config.py       QA model and runtime constants
  corpus.py       validated corpus loading, rendering, and sampling
  db.py           schema isolation, corpus projection, bootstrap, reset
  models.py       strict generated-case contracts
  generation.py   direct QA Responses API structured generation
  seeding.py      synthetic state seeding through real CARIS stores
  harness.py      blind replay through real SimpleChatService
  store.py        case/execution persistence and retrieval evidence loading
  grading.py      experimental rubric judge, deterministic checks, judgments
  grading_viz.py  offline radar/scorecard HTML over stored judgments
  redteam_export.py  committed study file for the redteam/ annotation app
  rendering.py    Rich console output
  cli.py          flag-based interface
  interactive.py  Questionary menu interface
  assets/         vendored three.js and the coverage scene app (viz)
  fonts/          vendored OFL font faces embedded by exported PDFs
  tests/          unit and isolated Postgres integration coverage
  docs/           reference PDF checkpoints and hand-maintained corpus JSON
```

See `qa/SPEC.md` for the implementation contract and safety invariants.
