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

These three providers are approved runtime dependencies and are **out of CARIS'
current threat model**: CARIS accepts scripts and assets from them without
Subresource Integrity or a restricting Content-Security-Policy, and does not
defend against the scenario where one of these CDNs is itself compromised or
serves malicious content. This acceptance deliberately extends to
security-relevant libraries loaded from these CDNs, including the client-side
HTML sanitizer (`DOMPurify`) and Markdown renderer (`marked`) that CARIS relies
on to neutralize untrusted chat/model/admin content. A compromise of CDNJS,
JSDelivr, or Google Fonts is considered an accepted risk, not a CARIS bug.
Only these three origins are approved; do not add new runtime CDN origins
without revisiting this decision. If CARIS ever needs to defend against CDN
compromise, the fix is to self-host these assets (or pin them with SRI) and add
a `script-src` Content-Security-Policy; this is a documented future option, not
a current requirement.

If CARIS needs stronger frontend build control later, the documented replacement
path is to self-host assets or move to a bundled frontend build.

---

## Backend

For backend design policies: see `policies`.

Backend code intentionally avoids caches; see `policies/cache.md`.

All generative LLM calls funnel through `backend/llm.py`; see `policies/llm.md`.

User accounts and session behavior are described in `design_docs/users.md`.

The admin/medical review dashboard, including escalation monitoring, score
calibration, view-lens personas, and persisted per-admin preferences, is described in
`design_docs/escalation_monitoring.md` and governed by
`policies/admin_dashboard.md`.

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

Speech-to-text voice input for the chat composer is described in
`design_docs/stt.md`, and text-to-speech playback of CARIS responses in
`design_docs/tts.md`. The inbound phone-call interface over Azure
Communication Services is described in `design_docs/phone_calls.md`.
`design_docs/multilingual.md` covers the language question those three share,
including what the published speech benchmarks do and do not justify.

---

## Sources

- Flask documentation: <https://flask.palletsprojects.com/en/stable/>
- Material Web documentation: <https://material-web.dev/>
