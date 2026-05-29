# System Architecture

---

## Frontend

For the initial prototype, the frontend is server-rendered HTML.

Use Material Web 3 components consistently across CARIS pages.

CARIS intentionally allows runtime frontend dependencies from CDNJS, JSDelivr,
and Google Fonts. Resources served by these providers are considered reliable
for availability and trusted for security in CARIS' current deployment model.
Subresource Integrity hashes and Content-Security-Policy headers are not
required for these approved external resources at this stage.

If this becomes a limitation, we may consider moving to Next.js or similar in the future.

---

## Backend

For backend design policies: see `policies`.

Backend code intentionally avoids caches; see `policies/cache.md`.

All generative LLM calls funnel through `backend/llm.py`; see `policies/llm.md`.

User accounts and session behavior are described in `design_docs/users.md`.

CARIS' backend is written in Flask. Flask was chosen because:

- It is a very commonly used framework
- It is stable and mature
- It fulfills all the needs of CARIS

Alternatives like FastAPI could be used, but Flask was chosen for simplicity and maturity.

---

## RAG

See `design_docs/rag.md`.

---

## How Chatting Works

See `design_docs/chat.md`.

---

## Sources

- Flask documentation: <https://flask.palletsprojects.com/en/stable/>
- Material Web documentation: <https://material-web.dev/>
