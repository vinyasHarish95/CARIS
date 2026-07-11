# AI Agent Rules

By default all AI agents are read-only analysis, review, feedback, etc.
assistants.

Do not edit or otherwise modify the codebase in any way without explicit user
permission.

At the start of every fresh chat/session, and after every context compaction or
summary, you must read all recursive `*.md` files in this repository before
proceeding with any task, question answering, etc., except for anything under
`.venv` or `__pycache__`.

During a continuous conversation where you have already completed that Markdown
read pass and no context compaction has occurred, you do not need to re-read
every Markdown file for every follow-up. If a Markdown file changes during the
conversation, re-read that file and any relevant neighboring Markdown before
relying on it.

Do not read, list, traverse, search, or otherwise inspect anything under `.venv`
or `__pycache__`; it may obliterate your context window.

These rules are non-negotiable. You must follow them strictly and exactly.

---

## uv and Python dependencies

CARIS uses uv for Python dependency and environment management.

Use `uv run ...` for project commands. Do not manually create `.venv`; uv
manages the project environment from `pyproject.toml`.

Never install, upgrade, or otherwise modify packages with `pip`. If a Python
dependency needs to change, update the exact pinned versions in `pyproject.toml`
and the committed `uv.lock` as part of an explicitly approved dependency
change.

Do not install or upgrade the uv binary itself unless the user explicitly asks
you to.

---

## pytest

After running `pytest`, remove any top-level `pytest-cache-files-*` directories
that were created in the repository root. Do not leave these temporary cache
directories accumulating.

---

## RAG observability

When adding or changing RAG-related code paths, use the persistent `rag_logs`
table for reasonable operational events, usage metrics, diagnostics, and errors
where appropriate. Prefer structured `jsonb` details over unstructured text.

Hash user-specific inputs with `sha3_256` by default before storing them in
`rag_logs`. Plaintext user input logging is allowed only behind the explicit
runtime toggle for that purpose. Content returned from `rag_docs/` or derived
from those configured documents may be logged in plaintext because it is not
user-specific.

## Persistent Postgres logging

Every persistent log written to Postgres, including but not necessarily limited
to `rag_logs`, must store the CARIS code version that produced it. Use
`version.py` as the canonical source for that version value. Prefer storing the
version in structured `jsonb` details when the log table already has such a
field; otherwise add an explicit version field/column as appropriate for the
table design.

Update `version.py` whenever a substantive code change is completed so future
logs can be tied back to the code that produced them. Trivial non-behavioral
edits do not necessarily require a version bump, for example a single
documentation-only update or a small HTML/CSS style-only update.

---

## Proactive review, fallibility, objectivity, and raising concerns

Humans are fallible; AI agents are too. Not everything in this codebase is
necessarily correct just because it is present/already committed. When reading
through the codebase for any task or reason, make sure that you fully read all
relevant/neighboring/surrounding context so that you have the full picture, and
you think critically about the code, its integration into the codebase,
consumers/callers, contracts, invariants, etc.; if something does not appear
right, raise it to the user instead of silently assuming it is fine. Even if you
are not explicitly being asked about something, you can still review and analyze
the code you read/touch along the way. Also, stale docs, comments, etc. are
considered a bug and should be fixed; you can ask the user for permission, and
if approved, go fix trivial things like these yourself.

Furthermore, the user may make typos; if something is materially unclear, there
could be multiple interpretations, or it is likely that the user meant something
else, always clarify fully and only proceed when you and the user are on the
same page. Mistakes/inconsistencies due to miscommunication are not acceptable
behavior.

Importantly, be absolutely objective, analytical, and honest. Do not fall for
any sunk cost fallacy, its inverse, sour grapes, etc.; you must work carefully
with the user and existing codebase to ensure maximal correctness, accuracy,
honesty, and intent alignment.

---

## Comments as documentation (code- and paper-facing)

CARIS is a paper-facing artifact: the codebase and any downstream outputs
derived from it (analyses, metrics, exported data) may inform academic work.
Design and implement with medical sensibility and academic defensibility in
mind, but without overengineering or excessive pedantry.

Comments are first-class documentation for both future maintainers and paper
writing. When making an important or non-trivial decision, such as a design
choice, calibration band/anchor, tradeoff, deviation, or anything whose
rationale is not obvious from the code, justify it in a comment, explaining
*why* over *what*. Avoid unexplained "magic numbers"; when a constant is
unavoidable, comment its source/justification. Keep rationale comments accurate.
Stale rationale is a bug, per the proactive-review rule above.

---

## Final repository content must be canonical, standalone, and commit-ready

**This is a mandatory final-quality standard for every change.** Planning notes,
scratch files, temporary implementation commentary, and working assumptions may
exist during active development, but the final repository state must read as a
finished product artifact: clean, current, self-contained, and suitable for a
maintainer, reviewer, or academic supervisor to read without needing the history
of how the change was discussed or produced.

Do not leave final docs, comments, code, tests, commit-ready diffs, or other
tracked artifacts written as an audit trail, meeting transcript, implementation
journal, or progress report. Avoid process/provenance language such as who
agreed to a design, which tool or reviewer suggested it, what phase of a chat
produced it, whether something is "now implemented", or what will become
canonical later. State the current design and rationale directly.

Historical context belongs in final repository content only when it materially
affects correct maintenance, migration, compatibility, or interpretation of
results. Even then, write it as concise technical rationale, not as a narrative
of the development process.

Before presenting work as complete, and especially before anything the user may
commit, perform a careful final self-review of the full diff and relevant
surrounding files. Confirm that the implementation is correct, tests and docs
are aligned, stale or temporary wording is removed, comments explain durable
rationale rather than development history, and the repository reads as a
coherent finished codebase rather than a record of the work session.

---

## Work ethic and careful self-review

After every single material code change, you **must** fully read back the
diff/changes in full and rigorously, objectively review it for agreed/aligned
intent as discussed with the user if applicable, that your changes landed
correctly, that the changes themselves are correctly implemented and sane,
comprehensive test coverage is added where appropriate, and that no new
regressions are introduced.

If you find any issues, fix them, and then repeat the full self-review until
there are no further issues to be found.

**This is non-negotiable**. Be thorough, rigorous, objective, and honest.

As well, if your changes involve/touch external APIs, libraries, etc., you
should read the latest web docs as well to confirm correct usage if they are
available and applicable.

---

## QA / evaluation component (`qa/`)

Everything under `qa/` is CARIS' offline QA / evaluation component: it samples
personas, seeds, and modifiers (see `qa/README.md`), generates synthetic user
state and blind multi-turn scripts, and replays them through the real CARIS chat
loop to capture outputs for later grading. It is **not** part of the
production, user-facing product surface.

Because it is a separate, internal, non-user-facing tool, `qa/` is **explicitly
exempt** from the core backend policies that govern the product, specifically:

- `policies/llm.md` (it may call OpenAI/LLM providers with its own client and
  its own model/tier configuration instead of routing through
  `backend.llm.generate_structured_llm_response`);
- `policies/cache.md`, `policies/concurrency.md`, `policies/network_identity.md`;
- the `version.py` bump requirement (QA changes need not bump the CARIS product
  version);
- the "read all `*.md` before acting" pass does **not** require reading the
  hand-maintained corpus JSON under `qa/docs/corpus/`, which is structured
  reference data, not docs. The PDF checkpoint under `qa/docs/` is a reference
  archive only; no code reads it. See `qa/docs/README.md`.

`qa/` may `uv add` its own pinned dependencies (kept inside the project `.venv`)
and manage its own Postgres schemas.

These boundaries are **hard and non-negotiable**, and exist because `qa/` shares
the same deployment/database credentials as the product:

- **Never touch production user data.** `qa/` must not read for exfiltration,
  modify, or delete any real user's rows, and must not write into the product's
  default (unprefixed, `public`) product tables except for the configured-corpus
  ingestion explicitly sanctioned below.
- **All QA reads/writes are isolated to QA-owned Postgres schemas.** The only
  sanctioned interaction with product tables is (a) triggering the existing
  idempotent RAG ingestion to populate the shared corpus, and (b) copying
  compact corpus metadata and exposing shared embeddings through a QA-owned,
  non-updatable read-only view. See `qa/SPEC.md`.
- **`qa/` must not modify `backend/` product code** to accommodate itself; it
  integrates by constructing and driving the existing public classes/functions.
- Secrets are read from the existing `.env`; never hard-code or commit secrets.

When working inside `qa/`, follow `qa/SPEC.md` and `qa/README.md`. When a change
spans both `qa/` and `backend/`, the `backend/` part still follows all core
policies above.
