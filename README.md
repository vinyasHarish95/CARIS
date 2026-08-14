# CARIS

Connections and Adaptive Responses Information System: a retrieval-augmented
assistant supporting older adults through the outpatient total joint
replacement (TJR) process.

---

# Design Docs

See the `design_docs` folder for the system architecture and design documentation.

---

# RAG Docs

Read `rag_docs/README.md` for details on how to add new documents for RAG.

---

# Legal Documents

The Terms of Service and Privacy Policy prose live in `terms/ToS.md` and
`terms/PP.md` and are served at `/terms` and `/privacy`. See
`design_docs/users.md` (Legal Documents) for how they are rendered and versioned.

---

# Backend

Powered by Flask. Lives in `backend`.

---

# Testing

Uses `pytest`. Lives in `tests`.

The default test suite is live by design. It exercises the real Postgres-backed
paths and includes live OpenAI smoke tests for multimodal RAG page ingestion and
embeddings, so a valid `.env`, a reachable Postgres database, and a usable
`OPENAI_API_KEY` are expected when running the full suite. This is deliberate
end-to-end coverage, not a test bug or an accidental external dependency.

Run tests with:

```powershell
uv run python -m pytest
```

Relevant live OpenAI tests are in `tests/test_page_ingestion.py` and
`tests/test_embeddings.py`; live Postgres coverage is spread across the database,
auth, observability, ingestion, retrieval, and SimpleChat tests.

## Offline QA / Evaluation

The isolated synthetic-case generator and real-loop replay harness live in
`qa/`. See `qa/README.md` for its corpus, safety boundaries, CLI, interactive UI,
and test commands. Start with:

```powershell
uv run python -m qa.cli --help
uv run python -m qa.cli status --run-id smoke
uv run python -m qa.interactive
```

# Running CARIS

First, copy `.env.example` into `.env` and fill it out with real values.
For direct local HTTP development, set `CARIS_SESSION_COOKIE_SECURE=false`;
production HTTPS deployments should leave secure cookies enabled.

Run the backend entrypoint with:

```powershell
uv run python -m backend.entrypoint
```

When ACS phone calling is enabled, run the raw WebSocket media gateway as a
sibling process:

```powershell
uv run python -m backend.voice_media_gateway
```

CARIS uses uv for Python dependency and environment management. Project
dependencies live in `pyproject.toml` with exact version pins, and the committed
`uv.lock` records the resolved environment used for reproducible installs.
`uv run` creates/syncs `.venv` before running the command when needed.

---

# Creating Login Users

Create CARIS login accounts (including the first admin) with the
`backend.users_cli` CLI, which prompts for a password:

```powershell
uv run python -m backend.users_cli create-admin <username>
uv run python -m backend.users_cli create-user <username> --role user
```

---

To AI agents: you must read `AGENTS.md` in full immediately upon reading this.
