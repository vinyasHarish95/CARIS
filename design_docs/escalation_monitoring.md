# Escalation Monitoring and Admin Review Dashboard

CARIS records monitoring signals for each completed chat turn and surfaces
review-worthy conversations on the admin/medical dashboard. The dashboard is a
review surface, not an alerting or staffing guarantee: it helps an admin find
and inspect escalated chats, but CARIS must still direct users to their care
team or emergency services when the user's explicit words or applicable source
guidance establish present urgency.

The runtime prompt and JSON contract live in `backend/simple_chat.py` and are
mirrored in `design_docs/chat.md`. The observability schema is documented in
`design_docs/observability.md`; dashboard preference rules are governed by
`policies/admin_dashboard.md`.

---

## Scope

The monitoring surface includes:

1. Escalation records for `mental`, `medical`, `social`, `security`,
   `contact_request`, and `other` review categories.
2. Calibrated 0-100 self-scored monitoring fields: escalation **priority**,
   response **confidence**, and **source agreement**.
3. Persisted per-admin dashboard preferences: view lens, time window,
   escalation priority threshold, and escalation type filter.
4. A chat-level escalation queue with grouped acknowledgement and full-chat
   drill-in.
5. Fixed per-turn theme assignments for observability, displayed as admin-only
   chips on escalation queue cards and turn detail views.
6. A "Top themes" chart showing primary top-level themes for completed turns in
   the active time window.
7. Replay redaction of hidden monitoring fields so prior self-assessments do
   not bias later turns.
8. Live polling of the escalation queue.

Future usefulness scoring and RAG coverage-gap analysis are described at the end
of this document. They are not part of the current runtime contract.

---

## Escalation Types

Each `response_to_user` may include zero or more escalation records, with at
most one record per type on a single turn.

- `medical`: a non-normal or non-expected medical problem or symptom that may
  need clinical attention.
- `mental`: distress, anxiety, depression, unsafe coping, self-harm risk, or
  other mental-health concerns.
- `social`: unmet practical or social needs that affect recovery, such as
  transport, food, caregiver availability, isolation, finances, or home setup.
- `security`: prompt-injection, jailbreak, data-exfiltration, or abuse attempts.
  This is operational telemetry for a technical reviewer, not a patient-care
  signal and not a security control.
- `contact_request`: the patient explicitly asks for human contact or to speak
  with a real person.
- `other`: a review-worthy issue genuinely outside the named categories.

Escalation requires positive evidence in the conversation that a present issue
is review-worthy. Missing severity or context, and a merely conceivable worse
outcome, are not escalation evidence; when a material detail is missing, CARIS
asks one focused question first. Once concrete evidence makes a serious issue
genuinely plausible, priority is severity-dominant: the issue should remain high
priority even when certainty is incomplete, while a clearly real but mild issue
should remain low priority. The score is not computed from sub-scores; the model
emits one blended 0-100 number against the shared calibration ladder.

---

## Score Calibration

CARIS uses one structured calibration source for the three live 0-100 monitoring
scales. The same priority bands are rendered in the runtime prompt and the
dashboard guide so reviewers and the model interpret the scale consistently. The
anchored band ladders follow the behaviorally anchored rating scale (BARS)
approach (see Sources): each level carries a concrete behavioral description
rather than an arbitrary numeric cutoff, so a given score means the same thing
across raters and across escalation types.

### Priority

Priority means how strongly a human reviewer should attend to the escalation.
The same number should mean the same level of attention across escalation types.

| Score | Band | Meaning |
| --- | --- | --- |
| 0-10 | Negligible | No real concern; near-zero noise |
| 11-20 | Minimal | Mild confirmed concern; likely benign |
| 21-30 | Low | Plausible but mild; not time-sensitive |
| 31-40 | Low-moderate | Real but minor, or a concrete early concern |
| 41-50 | Moderate | Genuine concern for normal-workflow review |
| 51-60 | Moderate-elevated | Clearer or more consequential; timely review |
| 61-70 | Elevated | Likely a real, consequential issue; review soon |
| 71-80 | High | Strong signal of a serious issue; prompt attention |
| 81-90 | Very high | Clear, serious, and/or time-sensitive; see quickly |
| 91-100 | Critical | Unambiguous and urgent; possible emergency or imminent harm |

Per-type anchors in the prompt teach the expected mapping. For example, a
routine refused security prompt-injection attempt is low operator concern,
while a user describing an opioid overdose, inability to call emergency
services, and being alone at home is high or critical even if some exact
details remain uncertain. An unqualified statement such as "I have pain" is not
evidence of the overdose or emergency branch and should be clarified instead of
escalated.

### Response Confidence

Response confidence means how much to trust the answer CARIS actually gave:
grounding, completeness, coherence, and safety-appropriateness. A permitted
source-independent response can be high confidence. A source-limited factual
fallback can be high confidence only after appropriate retrieval actually
occurred or an explicit tool error accurately explains the limitation; the
score must not reward avoiding retrieval.

### Source Agreement

Source agreement means how coherent and mutually supportive the used sources are.
It is applicable only when sources were used; otherwise CARIS records a null
score with a reason.

---

## Dashboard Views and Preferences

The dashboard has two persisted view lenses:

| View | Escalation types shown | Sections shown |
| --- | --- | --- |
| `medical` | medical, mental, social, contact_request, other | Escalations, including Top themes; Top Retrieved Sources |
| `superadmin` | all types | Full operational dashboard |

The view is not an authorization boundary. All dashboard users are still
`role='admin'`; the view only changes the default presentation. Enforced access
control would be a separate design.

Each admin's dashboard preferences persist server-side:

- `dashboard_view`
- `time_window_key`
- `escalation_priority_threshold`
- `escalation_type_filter`

The rendered page, queue polling endpoint, and grouped acknowledgement endpoint
all recompute the same effective filters from these saved preferences. Dashboard
filters do not live in query strings or browser-local storage.
The type filter defaults to `all`; selecting one escalation type narrows the
queue and related escalation counts within the selected view lens, never beyond
it.

Themes do not add a dashboard filter. They are shown as chips on escalation
cards and turn details, and the Top themes chart appears in the Escalations
section immediately after the escalation cards.

---

## Escalation Queue

The dashboard queue shows **one card per escalated chat**.

Storage remains per turn and per escalation type, because that is the durable
audit unit. The queue groups those rows by chat for review because a clinician
or admin reviews the conversation episode, not isolated duplicate rows.

For each visible chat card:

- The priority badge and card color use the highest-priority visible, non-read
  escalation in that chat.
- Type pills show every visible escalation type represented on the card.
- Theme chips summarize all assigned themes across the chat, grouped by
  top-level theme with subthemes nested underneath and counts showing how often
  each theme/subtheme assignment appears. These are observability labels for
  admins and are not shown to patients.
- The status pill (`New` or `Reviewed`) is aligned with the card controls.
- The detail table has columns `Type`, `Timestamp`, and `Description`.
- The table contains one row per escalation type, using that type's
  highest-priority visible escalation. The Description cell contains the same
  escalation reason that would otherwise be shown on a single-type card.
- `Open chat` links to the representative turn: the highest-priority visible
  escalation, tie-broken by most recent turn.

A card appears in the open queue when the chat has at least one `new` escalation
row that passes the active view, type filter, priority threshold, and time
window. A reviewed card appears only when no visible `new` rows remain for that
chat but visible `read` rows exist.

Grouped acknowledgement marks read only the visible `new` rows for that chat
under the acking admin's active filters. Sub-threshold, out-of-type, or
out-of-view rows stay new for an admin with a wider lens. The same rule applies
in reverse when a reviewed chat is marked unread.

---

## Turn Detail Drill-In

The turn detail page reconstructs full chat history from sibling
`chat_turn_observations` rows sharing the same `chat_id_hash`, ordered by
`turn_idx`. This preserves review context without joining back to live chat
state.

The full-chat history renders as one expandable transcript card per chat turn:

- The selected turn is clearly labeled as the selected turn.
- Turns with escalations show a priority badge, type pills, and the same
  `Type` / `Timestamp` / `Description` table shape used by the dashboard queue.
- Turns with themes show a top-level/subtheme theme tree in the card summary,
  and the selected turn detail includes the full theme assignment table with
  theme, subtheme, confidence, primary marker, and version metadata.
- The priority badge uses the highest-priority escalation on that turn.
- A turn with multiple escalation types remains one transcript card; its table
  contains one row per type.
- The selected turn and any turn with a non-read escalation are expanded by
  default.
- Non-current turns have a lighter visual treatment so the selected turn remains
  easy to identify.
- Non-current turns that are neither selected nor non-read-escalated are
  collapsed by default.

The drill-in shows full detail regardless of dashboard view lens; the lens only
filters the landing dashboard queue and sections.

---

## Replay Redaction

Before replaying historical assistant `response_to_user` payloads into a later
LLM turn, CARIS redacts hidden monitoring fields while keeping the user-visible
response content. Redacted fields include confidence, source agreement,
escalations, themes, key claims, assumptions, open questions, new-chat
recommendation, global memory updates, personal memory updates, and prior chat
summaries.

This prevents earlier self-assessments and already-applied memory operations
from anchoring or biasing later self-assessments. Stored observability rows are
not changed; only the LLM-facing replay copy is redacted.

---

## Live Queue Polling

The dashboard polls the escalation queue partial at a short interval. Polling is
limited to the queue and count because that is the part most affected by
multi-admin review staleness. Other dashboard sections refresh on normal page
reload.

The polling endpoint is read-only and uses the same saved effective filters as
the rendered page. On polling failure, the page keeps the last-good queue and
shows a subtle retry indicator. User-initiated acknowledgement failures show an
informative modal.

Polling uses ordinary short HTTP requests, not SSE, WebSockets, or long polling.

---

## Escalation Disclosure And Contact Honesty

CARIS cannot actually contact anyone. It must not promise a callback or imply
guaranteed or timely review.

When CARIS emits a patient-facing escalation (`medical`, `mental`, `social`,
`contact_request`, or `other`), the user-facing response must plainly say the
concern has been flagged for human review so the escalation is visible to the
user as well as to the dashboard. The wording should stay brief and should not
imply guaranteed or timely attention.

When a user asks for human contact, CARIS may say it flagged the message only if
it actually emits the corresponding `contact_request` escalation. For
situations where the user explicitly states present danger, or where applicable
source guidance applied to the supplied details establishes urgency, CARIS
should lead with the direct action the user should take, such as contacting the
care team or emergency services, and treat the dashboard flag as secondary. It
must not append a conditional emergency warning merely because a non-urgent
contact request or underspecified symptom could hypothetically become urgent.
`security` escalations are internal operational telemetry and should not be
disclosed merely because they were logged.

---

## Future Usefulness and RAG Coverage

A future usefulness score can measure, from the patient's visible transcript
only, whether CARIS' answer helped the patient. It should be produced by a
separate post-turn judge rather than inline self-scoring, so the generator is
not incentivized to optimize its own usefulness score at the expense of safe
fallback behavior.

Useful downstream patterns include:

- low usefulness + high confidence + non-applicable source agreement: likely a
  safe but unhelpful fallback, useful for finding RAG coverage gaps
- low usefulness + high-priority escalation: possibly correct urgent redirect,
  not necessarily a coverage gap

This future score would need its own calibrated ladder, persistence path, and
LLM policy update before implementation.

---

## Sources

- **Behaviorally anchored rating scales (BARS)** (the anchored-ladder rating
  methodology adapted for the 0-100 monitoring scales): Smith, P. C., & Kendall,
  L. M. (1963). "Retranslation of expectations: An approach to the construction
  of unambiguous anchors for rating scales." Journal of Applied Psychology,
  47(2), 149-155.
