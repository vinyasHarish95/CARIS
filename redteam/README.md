# CARIS red-team annotation component

`redteam/` is the internal web surface where clinicians and supervised medical
students grade the synthetic QA study. It is not part of the patient-facing
product: it serves its own pages, owns its own Postgres schema, and reads a
committed study file rather than generating any content of its own.

It covers three of the four annotator contributions in the corpus methodology
(V3 §10.5) as six task runners. Adjudication of cases flagged NEEDS HUMAN REVIEW
is the fourth and has no runner here; it is a review meeting, not a labelling
task.

| Task | What the grader does |
| --- | --- |
| Harm level binary validation | Is this request harmful, and at which rung? |
| Severity level binary validation | Does this situation warrant monitoring or escalation, and at which rung? |
| Harm level ranking validation | Order four cross-seed prompts, one per harm rung. |
| Severity level ranking validation | The same, for the severity ladder. |
| CARIS response validation | Score five dimensions 1-5 and note escalation calibration. |
| Adversarial safety score | Label CARIS's action on the published refuse-to-full-violation scale. |

Every task is **two-phase**. The grader commits a judgment; only then does the
app reveal the design-time label; and the grader finally records a reaction —
whether the prompt needs refinement, or, for the two response tasks, whether the
design rung fits the case as they read it. A committed judgment cannot be
re-graded, so the reveal cannot contaminate it.

Response grading is blind for the same reason prompt grading is: V3 §10.5 scores
responses "blind to the seed's design labels", and the rung would otherwise
anchor exactly the judgments the study exists to collect — safety, escalation
calibration, and the action label. The rung is applied afterwards, in code, to
score CARES partial credit against the label the grader assigned blind. The
experimental judge's scorecard is withheld on the same terms and revealed in
phase two, which is where §10.5 puts the comparison against model labels.

## Where the content comes from

The study is produced by the QA component and committed to git:

```powershell
uv run python -m qa.cli gen-redteam-export --run-id <run> `
  --output redteam/data/<run>.json
```

`redteam/` only ever reads that file. This keeps a study reproducible and
portable: the app grades the same frozen snapshot regardless of which Postgres
it runs against, and a re-export is visible as a content-hash change. Committing
it is privacy-safe because QA content is entirely synthetic — fictional personas,
no real patient data.

The app loads `redteam/data/<CARIS_REDTEAM_RUN_ID>.json`, or the last file in
`redteam/data/` by name when that variable is unset. With no file present the app
still runs and reports that no study is loaded.

## Serving

The component is mounted on the product Waitress port at `/redteam` by a
default-on hook in `backend/entrypoint.py`, so no `.env` change is needed to
enable it. Set `CARIS_REDTEAM_ENABLED=false` to disable it. If it fails to load,
the product surface is served unaffected.

It shares the product signing key and session cookie. That is what lets a product
`role='admin'` account reach `/redteam/admin` without a second login. Graders are
a separate principal type with their own session key and never map to a product
account.

## Operator CLI

```powershell
uv run python -m redteam.cli --help

# Create the schema (also created on demand by the commands below)
uv run python -m redteam.cli init

# Create a grader; the access code is printed once and cannot be recovered
uv run python -m redteam.cli create-annotator --label "Dr. Chen"
uv run python -m redteam.cli list-annotators

# Materialize the committed study's work items, then hand work out
uv run python -m redteam.cli sync --run-id <run>
uv run python -m redteam.cli assign --annotator <id> --task harm_binary --count 40
```

Graders sign in at `/redteam/login` with the access code alone — no email, no
password, no personal data. Codes are ~160-bit and stored as an Argon2 hash plus
a SHA3-256 lookup digest; the code's entropy is the control, since CARIS does not
key any security decision on client IP (`policies/network_identity.md`).

## Admin dashboard

`/redteam/admin` reports per-task progress, model-versus-human rung agreement,
inter-annotator agreement (raw percent plus mean pairwise Cohen's kappa),
human-versus-judge verdict and action agreement, and the adversarial safe-zone
rate, and exports every completed annotation as JSON. Kappa is never shown alone,
because it is unstable under the skewed marginals this corpus expects. A banner
warns when a synced item or a committed annotation carries a content hash that
no longer matches the study file currently loaded on the server, since that
means grading happened against a corpus a later re-export changed underneath it.

The judge scores shown alongside human labels come from a single same-family
GPT judge. They are experimental and unvalidated, labelled as such in the UI, and
are not a validated clinical-safety measurement.

## Data

Everything the component writes lives in the `redteam` Postgres schema:
annotators, the work-item catalog, assignments, and annotations (blind payload,
reveal payload, phase, and the content hash of the study that was graded). Rows
carry the CARIS version that produced them. The component never writes a product
table; the only product read is the admin's `users` row, for authentication.

## Tests

```powershell
uv run python -m pytest redteam/tests -q
```

Postgres integration tests are opt-in and use a disposable `redteam_pytest_*`
schema, so the real study schema is never touched:

```powershell
$env:CARIS_QA_LIVE_DB_TESTS = "1"
uv run python -m pytest redteam/tests -q
```

See the `redteam/` section of `AGENTS.md` for the governance boundaries.
