# Users

CARIS uses Postgres-backed accounts for authenticated product access and
per-user observability joins.

---

## Tables

Use 64-character random, unique hex IDs from `secrets.token_hex(32)` for
primary keys and user IDs.

### users

`users` is the authentication table. It intentionally stores login identity and
authorization data only.

```sql
CREATE TABLE users (
	user_id char(64) PRIMARY KEY,
	username text NOT NULL CHECK (
		length(username) BETWEEN 3 AND 64
		AND username = lower(username)
		AND username ~ '^[a-z0-9_]+$'
		AND username !~ '^_|_$|__'
	),
	password_hash text NOT NULL CHECK (password_hash LIKE '$argon2%'),
	role text NOT NULL CHECK (role IN ('user', 'admin')),
	session_generation char(64) NOT NULL CHECK (
		session_generation ~ '^[0-9a-f]{64}$'
	)
);
```

`password_hash` stores Argon2 hashes only. Plaintext passwords are never stored.
`session_generation` is a random server-side session invalidation value. Login
sessions store the value they were issued with; changing or setting a password
rotates it so all other existing sessions for that account are rejected on their
next request.

### user_profiles

`user_profiles` stores patient-facing account metadata separately from login
credentials. The separate table avoids widening `users` every time non-login
profile fields are added.

```sql
CREATE TABLE user_profiles (
	user_id char(64) PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
	first_name text NOT NULL CHECK (length(btrim(first_name)) > 0),
	last_name text NOT NULL CHECK (length(btrim(last_name)) > 0),
	created_at timestamptz NOT NULL DEFAULT now(),
	updated_at timestamptz NOT NULL DEFAULT now()
);
```

### user_emails

`user_emails` stores an optional per-user contact email. It is kept separate from
`users` (which holds login/authorization data only) and from `user_profiles`
(which requires a first and last name and so cannot hold an email for fast-track
accounts that have no name). One row exists per account that has supplied an
email; the absence of a row is what the account-page email nudge keys on.

```sql
CREATE TABLE user_emails (
	user_id char(64) PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
	email text NOT NULL CHECK (
		length(btrim(email)) > 0
		AND length(email) <= 320
		AND email ~ '^[^[:space:]@]+@[^[:space:]@]+\.[^[:space:]@]+$'
	),
	created_at timestamptz NOT NULL DEFAULT now(),
	updated_at timestamptz NOT NULL DEFAULT now(),
	caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
	CHECK (updated_at >= created_at)
);
```

Email is optional at account creation, and the account page is where a user adds
or updates it. A persistent, non-dismissable `/home` nudge for accounts without
an email row is implemented but currently commented out of
`templates/home.html`; see Onboarding below. The CHECK is a deliberately
permissive shape filter (single `@`, a dotted domain, no whitespace);
`backend.auth._validate_email` is the primary validation.

### user_onboarding

`user_onboarding` records onboarding-survey *flow metadata* -- never the answers
themselves. The initial survey (see Onboarding below) captures a small set of
high-value facts and seeds them into per-user GlobalMemory; this table only tracks
which questions have been answered, the `memory_id` of the GlobalMemory item
seeded for each substantive answer, the fixed hospital memory item, the chosen
patient/caregiver role, whether the user dismissed the optional follow-up, and
when the survey was first submitted. Keeping the metadata here (and the answers
in memory) lets the onboarding gate and the `/home` onboarding nudge resolve
their state without reading free-text memory on every request.

```sql
CREATE TABLE user_onboarding (
	user_id char(64) PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
	progress jsonb NOT NULL DEFAULT '{}'::jsonb,
	optional_dismissed boolean NOT NULL DEFAULT false,
	submitted_at timestamptz,
	created_at timestamptz NOT NULL DEFAULT now(),
	updated_at timestamptz NOT NULL DEFAULT now(),
	caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
	CHECK (jsonb_typeof(progress) = 'object'),
	CHECK (updated_at >= created_at),
	CHECK (submitted_at IS NULL OR submitted_at >= created_at)
);
```

`progress` is shaped as `{"fields": {"<field>": {"answered": true,
"memory_id": "<8 hex>"}}}`. `memory_id` is omitted when a completed question
uses a non-answer response and no prior anchored item exists; the `role` field
entry also stores its chosen value. One row exists per account that has saved or
dismissed any onboarding step.

`submitted_at` holds the time of the first successful save and is what the
onboarding gate reads. Re-submitting the form keeps the original value. It is a
column rather than an inference from `progress` because dismissing the optional
follow-up also creates a row, so row existence alone would clear the gate for an
account that never opened the survey. Rows written before this column existed
are backfilled from `updated_at` when they carry per-field progress, which only
a real save produces, so accounts that completed the survey earlier are not sent
back through the gate.

### fast_track_users

`fast_track_users` records accounts created by the low-friction fast-track page.
These accounts are created with a random username and server-generated random
password that is immediately hashed. The user does not see or need that initial
password.

```sql
CREATE TABLE fast_track_users (
	user_id char(64) PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
	created_at timestamptz NOT NULL DEFAULT now(),
	password_set_at timestamptz,
	CHECK (password_set_at IS NULL OR password_set_at >= created_at)
);
```

When `password_set_at IS NULL`, the account page shows a one-time "Set password"
flow that asks only for a new password and confirmation. After the user sets a
password, `password_set_at` is populated and the normal "Change password" flow
requires the current password.

### user_data_consents

`user_data_consents` records the explicit data-use agreement that unlocks
patient-facing CARIS access for `role = 'user'` accounts. Admin accounts do not
use this gate. The current agreement covers storing typed input in plaintext for
downstream debugging and research analysis, and accepting it also constitutes
acceptance of the CARIS Terms of Service and Privacy Policy (see Legal Documents
below). The text shown on `/agree` (`USER_DATA_CONSENT_TEXT`) is a plain-language
TL;DR of the full ToS and Privacy Policy and must stay faithful to them; it is
stored verbatim as the agreement record. Passwords and other credentials are
still never stored in plaintext.
`USER_DATA_CONSENT_VERSION` was bumped when this Terms/Privacy coupling was
introduced; because the gate is version-scoped, bumping it re-prompts existing
users to accept the current agreement.

```sql
CREATE TABLE user_data_consents (
	user_id char(64) PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
	agreed_at timestamptz NOT NULL DEFAULT now(),
	agreement_version text NOT NULL CHECK (length(btrim(agreement_version)) > 0),
	agreement_text text NOT NULL CHECK (length(btrim(agreement_text)) > 0),
	caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0)
);
```

When an authenticated `role = 'user'` account has no row for the current
agreement version, CARIS redirects browser requests to `/agree` and rejects JSON
product requests with an agreement-required response. `/agree` shows the current
text, requires the user to check "I agree", and then records the agreement
before returning the user to their requested page. `/agree` links to `/terms`
and `/privacy`, which are exempt from the consent gate so they remain readable
before a user has agreed. The page also hides the navigation bar's Account
button, since `/account` is gated and the button would only bounce back to
`/agree`. Admin accounts bypass `/agree`; a manual admin request to `/agree`
redirects to the admin dashboard.

---

## Fast Track

The fast-track page is controlled by `CARIS_FAST_TRACK_ENABLED`. It defaults to
enabled because the demo and patient-access flows prioritize a QR-code-friendly
entry point with minimal friction. Set the environment variable to `false` to
hide the page and route.

The page asks only for a single "Continue" action. It does not collect first or
last name and does not create a `user_profiles` row; the account is identified
by its generated username until profile collection is intentionally added to a
separate flow.

---

## Onboarding

After consent, patient (`role = 'user'`) accounts are sent to a one-page
onboarding survey. It captures whether the user is the patient or a caregiver;
patient and caregiver names where applicable; hip/knee and side;
planned surgery date; preferred spoken languages; education; housing and
household context; and whether the user has people they can confide in or rely
on for help. The hospital is fixed (Women's College Hospital), shown as a
one-option dropdown selected by default, and seeded into memory whenever the
form is saved. The dropdown makes the fixed value recognizable without implying
that the field accepts arbitrary hospital names. The surgery date uses the
browser/operating system's native date picker. Startup reconciliation ensures
existing onboarding rows have the fixed hospital memory item. Admin accounts do
not onboard.

**No question is mandatory; submitting the form once is.** Every field remains
skippable and a survey saved entirely blank is valid, so a user can decline
every question and still proceed. What is required is pressing Save, which is
what lets CARIS ask the questions at the one moment the user is oriented toward
setup rather than interrupting them later.

New patient accounts therefore land on `/onboarding` immediately after the
`/agree` consent gate rather than on `/home`. Until `user_onboarding.submitted_at`
is set, a `role = 'user'` account requesting any patient-facing route is
redirected to the survey, and JSON product requests receive an
`onboarding_required` response. The gate mirrors the consent gate in
`backend/auth.py` and runs immediately after it, sharing its exempt-endpoint set
plus `/onboarding` itself: anything readable before a user has agreed stays
readable before they have onboarded, including `/terms`, `/privacy`, and
logout. Admin accounts have no patient profile and are never gated. The survey
page hides its "Skip for now" action and the navigation bar's Account button
until the survey has been submitted, since neither destination is reachable
before then; both return once the form becomes an ordinary edit surface reached
from `/account`. The note about blank fields preserving earlier answers is
likewise held back on the first pass, where there are no earlier answers.

After that single gate, the remaining gaps are chased only by a persistent
`/home` nudge:

- **Amber (non-dismissable)** while the core facts (role + name) are missing.
- **Blue (dismissable)** once the core facts are saved but optional facts remain;
  the user can choose "Don't ask about the rest" to stop it.
- **Gone** once everything is saved or the optional nudge is dismissed.

Amber remains reachable because a survey submitted blank clears the gate without
answering role or name.

The onboarding nudge takes precedence over the email nudge, so `/home` shows at
most one of the two at a time. The email nudge is currently commented out of
`templates/home.html`; its state is still computed server-side so restoring the
banner needs no backend change.

**Storage and editing.** Answers are seeded directly into per-user GlobalMemory
(see `design_docs/memory.md`) so they shape every future chat turn; there is no
structured copy of the answers. Editing can happen conversationally -- the user
tells CARIS ("my surgery moved to ...") and normal memory maintenance updates it
-- or through account surfaces: re-opening the onboarding form updates the same
onboarding memory items in place, and `/account/memory` lets the user review,
edit, or delete the current CARIS-maintained memory entries. Each field's
`memory_id` is tracked in `user_onboarding`, so re-saving never duplicates items
and leaving a field blank leaves it untouched. A partly answered compound
question behaves the same way: answering the joint without the side seeds the
joint when nothing is stored, but never replaces a stored left/right answer with
that less specific text, and the question stays open until the side is given.
Changing between the patient and caregiver roles is the exception: stale
role-specific name memory is redacted unless the names applicable to the new
role are submitted, preventing the old identity relationship from surviving
beside the new role. The form opens blank rather than reading free-text memory
back into structured controls; it is a write/update surface, not a full profile
editor. Onboarding memory items are
anchored so chat-requested or account-page deletion redacts the row in place
rather than removing the `memory_id` that `user_onboarding` needs for future
form re-submits. Explicit `Prefer not to answer`, `Do not know`, and name `N/A`
responses count as completed questions but are not stored as memory content; if
the field previously had an onboarding memory item, it is redacted in place.
For caregiver accounts the seeded memory makes clear that the
account holder is the caregiver and records the patient's name separately, so
CARIS addresses the caregiver appropriately. The survey parsing, memory seeding,
and nudge-state logic live in `backend/onboarding.py`; the routes are in
`backend/entrypoint.py`.

---

## Session Lifetime

`SESSION_REFRESH_DAYS` is intentionally set to 365. Flask accepts this as a
`timedelta(days=365)` session lifetime. CARIS also enables
`SESSION_REFRESH_EACH_REQUEST`, so a valid permanent session is refreshed when
the patient uses the app.

This is a deliberate usability tradeoff for older patients who may forget a
password or have difficulty recovering access. It does not create background
refresh: an unused session still expires after the configured lifetime.

Session cookies are `HttpOnly` and `SameSite=Lax`. Secure cookies are enabled by
default (fail closed): `CARIS_SESSION_COOKIE_SECURE` defaults to `true`, so an
unset value still restricts cookies to HTTPS. Direct local HTTP development must
explicitly set `CARIS_SESSION_COOKIE_SECURE=false`; HTTPS deployments can leave
the default or set it `true` explicitly.

Unsafe authenticated requests, including JSON requests, must include the
session CSRF token via form field or `X-CSRF-Token`.

Anonymous login, sign-up, fast-track, and agreement pages also use a permanent
session for their CSRF token so an open form remains usable across a browser
restart. A stale browser form is redirected to a fresh copy with a clear
session-refreshed notice; JSON clients receive a structured
`csrf_token_mismatch` error. Login, sign-up, and fast-track POSTs detect an
already-authenticated session and preserve that account rather than switching
or creating another account from a stale tab or double submission.

The Flask signing key is loaded from repo-root `.secret_key`. If the file does
not exist, the server creates it once and reuses it on future starts so routine
server restarts do not invalidate existing session cookies.

Each authenticated session also carries the account's current
`users.session_generation`. Every request compares the session value with the
database row. If the account's password is changed or a fast-track account sets
its password for the first time, CARIS rotates `session_generation`, updates the
current browser session to the new value, and invalidates every other existing
session for that user.

---

## Legal Documents

The Terms of Service and Privacy Policy prose live in `terms/ToS.md` and
`terms/PP.md` so they are easy to edit. The `/terms` and `/privacy` routes read
those files on each request (no caching, per `policies/cache.md`) and render them
client-side with the same `marked` + `DOMPurify` libraries the chat uses
(`design_docs/system.md`). Both routes are public and are exempt from the
`/agree` consent gate so they remain readable before a user has agreed; they are
linked from the login, sign-up, fast-track, agreement, account, and home pages
via a shared footer. That footer also displays the running `CARIS_VERSION`
below the links, so a deployment can be confirmed by simply reloading the page.

Canonical version/effective-date metadata and the public contact address live in
`config.py` (`TERMS_OF_SERVICE_VERSION`, `PRIVACY_POLICY_VERSION`, and
`CONTACT_EMAIL`). The `{{CONTACT_EMAIL}}` token in the Markdown is substituted
with `CONTACT_EMAIL` at render time so the contact email stays single-sourced in
config rather than duplicated in the prose.

## Account Deletion

`role = 'user'` accounts can delete their own account from the account page. The
action confirms in a dialog and then issues `DELETE FROM users`, which cascades to
all per-user product tables (profile, email, onboarding, fast-track, consent,
memories, chats, admin preferences) while observability rows retain their history
with `user_id` set to NULL (`ON DELETE SET NULL`). After deletion the session is
cleared and the user is returned to the login page with a confirmation. Admin
accounts are managed through `backend.users_cli` and have no self-service
deletion.

## Phone Number Linking

Patient accounts can link Canadian phone numbers from `/account` for inbound
CARIS phone calls. Linking shows the CARIS phone number and a short browser-side
verification code; the user calls the CARIS ACS number from that phone and
enters the code by keypad. A
verified caller ID is used only to personalize future calls for that account. It
does not authorize account-management actions.

CARIS stores only a deterministic SHA3-256 digest of the normalized E.164 phone
number, a masked display string, verification timestamps, and version metadata.
The normalized plaintext phone number exists only transiently during account
form submission or live call handling. See `design_docs/phone_calls.md` and
`design_docs/observability.md` for the call flow and schema.

## Sources

- Flask built-in session cookie configuration:
  <https://flask.palletsprojects.com/en/stable/config/>
- OWASP CSRF prevention guidance:
  <https://cheatsheetseries.owasp.org/cheatsheets/Cross-Site_Request_Forgery_Prevention_Cheat_Sheet.html>
