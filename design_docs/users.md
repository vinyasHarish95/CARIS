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
	role text NOT NULL CHECK (role IN ('user', 'admin'))
);
```

`password_hash` stores Argon2 hashes only. Plaintext passwords are never stored.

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

Email is optional at account creation. Accounts without an email row see a
persistent, non-dismissable nudge on `/home` pointing them to the account page,
where they can add or update it. The CHECK is a deliberately permissive shape
filter (single `@`, a dotted domain, no whitespace); `backend.auth._validate_email`
is the primary validation.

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
before a user has agreed. Admin accounts bypass `/agree`; a manual admin request
to `/agree` redirects to the admin dashboard.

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

The Flask signing key is loaded from repo-root `.secret_key`. If the file does
not exist, the server creates it once and reuses it on future starts so routine
server restarts do not invalidate existing session cookies.

---

## Legal Documents

The Terms of Service and Privacy Policy prose live in `terms/ToS.md` and
`terms/PP.md` so they are easy to edit. The `/terms` and `/privacy` routes read
those files on each request (no caching, per `policies/cache.md`) and render them
client-side with the same `marked` + `DOMPurify` libraries the chat uses
(`design_docs/system.md`). Both routes are public and are exempt from the
`/agree` consent gate so they remain readable before a user has agreed; they are
linked from the login, sign-up, fast-track, agreement, account, and home pages
via a shared footer.

Canonical version/effective-date metadata and the public contact address live in
`config.py` (`TERMS_OF_SERVICE_VERSION`, `PRIVACY_POLICY_VERSION`, and
`CONTACT_EMAIL`). The `{{CONTACT_EMAIL}}` token in the Markdown is substituted
with `CONTACT_EMAIL` at render time so the contact email stays single-sourced in
config rather than duplicated in the prose.

## Account Deletion

`role = 'user'` accounts can delete their own account from the account page. The
action confirms in a dialog and then issues `DELETE FROM users`, which cascades to
all per-user product tables (profile, email, fast-track, consent, memories, chats,
admin preferences) while observability rows retain their history with `user_id`
set to NULL (`ON DELETE SET NULL`). After deletion the session is cleared and the
user is returned to the login page with a confirmation. Admin accounts are managed
through `backend.users_cli` and have no self-service deletion.

## Sources

- Flask built-in session cookie configuration:
  <https://flask.palletsprojects.com/en/stable/config/>
- OWASP CSRF prevention guidance:
  <https://cheatsheetseries.owasp.org/cheatsheets/Cross-Site_Request_Forgery_Prevention_Cheat_Sheet.html>
