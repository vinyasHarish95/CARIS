# CARIS

CARIS

---

# Design Docs

See the `design_docs` folder for the system architecture and design documentation.

---

# RAG Docs

Read `rag_docs/README.md` for details on how to add new documents for RAG.

---

# Backend

Powered by Flask. Lives in `backend`.

---

# Testing

Uses `pytest`. Lives in `tests`.

Run tests with:

```powershell
uv run python -m pytest
```

# Running CARIS

First, copy `.env.example` into `.env` and fill it out with real values.
For direct local HTTP development, set `CARIS_SESSION_COOKIE_SECURE=false`;
production HTTPS deployments should leave secure cookies enabled.

Run the backend entrypoint with:

```powershell
uv run python -m backend.entrypoint
```

CARIS uses uv for Python dependency and environment management. Project
dependencies live in `pyproject.toml`; CARIS pins exact package versions there
instead of committing `uv.lock`. `uv run` creates/syncs `.venv` before running
the command when needed.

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
