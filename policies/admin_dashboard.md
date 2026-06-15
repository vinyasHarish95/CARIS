# Admin Dashboard Policy

This policy governs the CARIS admin/medical dashboard's view, filter, and review
controls. The product/design rationale lives in
`design_docs/escalation_monitoring.md`; the observability schema is in
`design_docs/observability.md`.

---

## Rule 1: Dashboard knobs persist server-side, per admin

Every admin-dashboard control that mutates view/filter state — the
`dashboard_view` lens, the time window, and the escalation priority threshold —
must persist **server-side, per admin user**, in `admin_dashboard_preferences`
(one row per admin, `user_id` PK, `ON DELETE CASCADE`). It must not live only in
the query string or in `localStorage`, so a reviewer's configuration is
consistent across refresh, browser, and device.

Persisted values are written only by an explicit, CSRF-protected
`POST /admin/preferences` ("Apply"). `GET /admin` reads the row (or sane
defaults for a fresh admin: `dashboard_view = medical`, threshold `40`, default
window — a focused clinical queue until the admin deliberately broadens or lowers
the threshold).

Each new first-class knob gets a typed column and a startup migration
(`policies/db.md` Rule 6), not an untyped grab-bag. A `details jsonb` column
exists only for forward-compatible spillover, not as a substitute for typing a
real knob.

## Rule 2: The persona is a view lens, not an authorization boundary

`dashboard_view` (Medical / Everything, stored as `medical` / `superadmin`) only
filters which escalation types and which sections a reviewer sees. It is
self-selected and carries **no** access-control guarantees: every persona is
still `role='admin'` with full underlying data access. The field is named
`dashboard_view` (not `user_type`) specifically so it is never mistaken for
authz. Real enforced access control is a separate, larger design and is out of
scope; do not build security decisions on top of `dashboard_view`.

## Rule 3: `?window=` is a transient override, never persisted

The time window may be transiently overridden via the `?window=` query string
(for deep links and the polling/ack round-trips). Such an override applies to
the current page load only and must never be written to
`admin_dashboard_preferences`; only the Apply POST persists the window. The
override is still validated (`resolve_admin_time_window`).

## Rule 4: One server-computed set of effective filters

The escalation view is governed by a single server-computed **effective-filters**
set — `{escalation_types (from the persona), priority_threshold (from prefs),
time_window (the `?window=` override if present, else the persisted window)}` —
applied identically to (a) the rendered page, (b) the live-polling partial, and
(c) grouped ack. The server recomputes view/types/threshold from prefs on every
request and never trusts the client for them; only the time-window override is
client-supplied, and it is validated. This guarantees the page, its refresh, and
its ack all act on exactly the same rows: a page opened with a transient window
cannot silently refresh or ack against a different window.

Headline escalation counts and charts must respect the active effective filters
(or explicitly show "shown vs total") so the summary can never contradict the
queue.

## Rule 5: Review-status writes are global but filter-scoped on ack

`chat_turn_escalations.review_status` is global per row (not per-admin). Because
admins have different thresholds and windows, grouped ack marks read **only the
currently-`new` rows of the targeted (chat, type) group that satisfy all of the
acking admin's active effective filters**. An admin can only mark-read what they
can actually see; sub-threshold, out-of-window, or out-of-persona rows stay
`new` for an admin with a wider lens. Ack endpoints are idempotent and safe to
retry (a re-ack or an already-target row is a no-op), so a failed poll or
double-submit never corrupts review state.

---

## Sources

- Flask request/response and `url_for`:
  <https://flask.palletsprojects.com/en/stable/api/>
- OWASP CSRF prevention guidance:
  <https://cheatsheetseries.owasp.org/cheatsheets/Cross-Site_Request_Forgery_Prevention_Cheat_Sheet.html>
