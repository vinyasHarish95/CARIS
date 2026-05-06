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
python -m pytest
```

# Running CARIS

First, copy `.env.example` into `.env` and fill it out with real values.

Run the backend entrypoint with:

```powershell
python -m backend.entrypoint
```

---

To AI agents: you must read `AGENTS.md` in full immediately upon reading this.
