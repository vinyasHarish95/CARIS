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
downstream debugging and research analysis. Passwords and other credentials are
still never stored in plaintext, obviously.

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
before returning the user to their requested page. Admin accounts bypass
`/agree`; a manual admin request to `/agree` redirects to the admin dashboard.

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

## Sources

- Flask built-in session cookie configuration:
  <https://flask.palletsprojects.com/en/stable/config/>
- OWASP CSRF prevention guidance:
  <https://cheatsheetseries.owasp.org/cheatsheets/Cross-Site_Request_Forgery_Prevention_Cheat_Sheet.html>
