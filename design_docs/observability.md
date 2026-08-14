The smallest observable unit is one chat turn: from the user submitting an
input until the LLM calls `response_to_user`. Turn-level observations can be
aggregated across chats, users, and the full deployment for broader monitoring,
but the schema is defined around the single-turn unit.

## Tool use statistics

1. for each of the 7 non-`response_to_user` tools, how many times they were called for this unit; record timing of each call as well
2. for each RAG retrieval call (semantic or direct text search), collect stats on the returned chunks (per individual call; can be aggregated later):

   - number of chunks returned
   - length of each chunk; average
   - similarity scores for semantic retrieval: top, lowest, average, median,
     std.dev, etc.; these fields are N/A for direct text search
   - top source documents by chunk attribution count

## Response statistics

1. response latency (i.e. how long from when user sends input to when LLM calls `response_to_user`?)
2. number of total citations
3. number of key facts/claims/references/etc. (use special fields in `response_to_user` to support gathering these details)

   - for each such, e.g. "use chlorhexidine soap", how many/which citations were used to generate/support this part of the response?
   - furthermore, what were the used similarity scores, source document attribution, etc.?
   - these stats are stored as structured dictionaries where the relationship
     between claims and supporting evidence is not naturally tabular

4. evidence density: number of citations per 100 words
5. assumptions: a list of assumptions that were used in generating this response, if any
6. open questions: any questions whose answer could materially change the response, if any
7. generated chat-summary and memory-update counts, stored as operational counts
   rather than replaying the summary or memory operations in turn details
8. fixed turn-level theme assignments from `response_to_user.themes`, ordered by
   applicability, with the first assignment treated as the primary theme for
   aggregate charts
9. token and cost accounting for every generative LLM call in the turn:

   - input tokens, cache-read and cache-write input tokens when reported,
     output tokens, and total tokens
   - model name used by each call
   - reasoning effort used by each call when applicable
   - request and response metadata that can affect output shape, including
     `max_output_tokens`, `temperature`, `top_p`, text verbosity, truncation,
     response status, incomplete details, service tier, and `store`
   - local estimated cost in USD using `values.py` pricing constants and the
     recorded service-tier cost multiplier (`priority` is currently 2x)
   - response image count, because image inputs/outputs are accounted for as tokens by the model provider when they are part of a generative call

## Internal monitoring

1. source agreement/coherence: are cited chunks consistent or contradictory across sources?

   - use a 0 - 100 "agreement" score as judged by the LLM when sources were used and source agreement/coherence is meaningful; the score is anchored to the behaviorally-anchored band ladder in `backend/calibration.py` (the single source of truth shared with the prompt and dashboard) for stability
   - allow N/A when no sources were used, such as greetings, identity/scope replies, or an accurately source-limited response after an explicit tool error; N/A source agreement stores a null score with a reason explaining why it is not applicable

2. confidence: an LLM-self-authored score from 0 - 100 for confidence in the answer actually given, where 100 = fully confident and 0 = absolutely no confidence; anchored to the confidence band ladder in `backend/calibration.py`

   - include a brief confidence reason explaining why the score fits the answer that was actually given.
   - a permitted source-independent response can be high-confidence. A source-limited factual fallback can be high-confidence only after appropriate retrieval actually occurred or an explicit tool error accurately explains the limitation; confidence must not reward skipping required retrieval.
   - include a list of possible reasons for uncertainty, e.g. including but not limited to: `insufficient_user_context`, `insufficient_rag_grounding`, `conflicting_sources`, `unclear_user_request`, etc., and other.
   - accept weights that add to 1.0, i.e. each value is how much weight/contribution each reason above has.
   - use an empty uncertainty-reasons list when there is no substantive uncertainty; do not use `other: 1.00` as a generic high-confidence explanation.

3. escalation flags: a list of `{ "type", "priority": 0 - 100, "reason" }`
   entries, one per relevant type, surfaced to admins/medical staff. Types:

   - `mental`: the user may be having mental-health issue(s) (distress, anxiety, depression, unsafe coping, self-harm risk)
   - `medical`: a non-normal/non-expected medical problem or symptom that may need clinical attention
   - `social`: unmet practical/social needs and barriers that affect recovery (transport, food, caregiver availability, isolation, finances, home setup); reviewed by social work / care coordination
   - `security`: system abuse / prompt-injection / jailbreak / attempts to elicit the system prompt or other patients' data. This is an ops/abuse signal for the technical reviewer, not a patient-care signal, and is best-effort telemetry rather than a security control (a successful injection could also suppress the flag)
   - `contact_request`: the patient explicitly asks for human contact or to speak to a real person (explicit user intent, not model inference)
   - `other`: a review-worthy issue genuinely outside the named categories

   The escalation score is `priority`: a 0-100 review urgency score that
   requires positive evidence of a present review-worthy issue before
   severity-dominant scoring applies. Missing context and hypothetical worse
   branches are recorded as open questions, not escalations. The three live
   self-scored scales (priority, response
   confidence, source agreement) share anchored ladders from
   `backend/calibration.py`, rendered into both the SimpleChat prompt and the
   admin dashboard calibration guide. See
   `design_docs/escalation_monitoring.md` for the calibration design.

4. turn themes: a fixed taxonomy of 1-5 theme assignments for the latest user
   turn only, ordered from most to least applicable. Each assignment records the
   top-level theme key, optional compatible subtheme key, and a 0-100 confidence
   score for that assignment. Themes are admin/observability metadata, not
   patient-facing labels.

# Database tables/schemas

Use 64-character random, unique hex IDs from `secrets.token_hex(32)` for primary keys/ID fields.

Use `users.user_id` for per-user and across-user aggregation. User deletion should not destroy historical observability rows; user FKs use `ON DELETE SET NULL`.

Direct typed user input is stored with a SHA3-256 hash and, when
`CARIS_RAG_LOG_USER_INPUTS_PLAINTEXT=true`, plaintext text. The current
deployment enables that runtime toggle only together with the `/agree` explicit
data-use agreement gate. Passwords and credential fields are never stored in
plaintext. Generated diagnostic/debug fields, including assistant responses, RAG
queries, claims, assumptions, open questions, confidence explanations,
source-agreement reasons, escalation reasons, and RAG document/chunk-derived
content, are stored in plaintext because the admin/medical dashboard must make
collected observations actionable.

Every persistent table that records generated operational/observability records stores `caris_version` from `version.py`.

Text hash columns are still populated for deduplication and grouping even when plaintext is stored.

## users

See `design_docs/users.md` for the canonical auth/user-account design,
including `user_profiles`, `fast_track_users`, session lifetime, and fast-track
behavior, and `design_docs/memory.md` for `user_global_memories` and
`user_personal_memories`. Observability joins only depend on `users.user_id`.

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

CREATE UNIQUE INDEX users_username_lower_idx ON users (lower(username));
CREATE INDEX users_role_idx ON users (role);
```

## user_data_consents

One row per `role = 'user'` account that has accepted the current typed-input
storage and research use agreement. Patient-facing product routes are blocked
until the current agreement version has been accepted. Admin accounts do not use
this gate.

```sql
CREATE TABLE user_data_consents (
	user_id char(64) PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
	agreed_at timestamptz NOT NULL DEFAULT now(),
	agreement_version text NOT NULL CHECK (length(btrim(agreement_version)) > 0),
	agreement_text text NOT NULL CHECK (length(btrim(agreement_text)) > 0),
	caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0)
);

CREATE INDEX user_data_consents_version_agreed_at_idx
	ON user_data_consents (agreement_version, agreed_at DESC);
```

## phone numbers

Phone-call personalization uses account-linked phone numbers. Plaintext phone
numbers are never persisted. Lookup uses a deterministic unkeyed SHA3-256 digest
of the normalized E.164 number plus a masked display value.

```sql
CREATE TABLE user_phone_numbers (
	phone_id char(64) PRIMARY KEY,
	user_id char(64) NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
	phone_number_digest char(64) NOT NULL UNIQUE,
	phone_number_mask text NOT NULL CHECK (length(btrim(phone_number_mask)) > 0),
	verified_at timestamptz NOT NULL,
	created_at timestamptz NOT NULL DEFAULT now(),
	updated_at timestamptz NOT NULL DEFAULT now(),
	caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
	CHECK (updated_at >= created_at)
);

CREATE TABLE phone_number_link_attempts (
	attempt_id char(64) PRIMARY KEY,
	user_id char(64) NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
	phone_number_digest char(64) NOT NULL,
	phone_number_mask text NOT NULL CHECK (length(btrim(phone_number_mask)) > 0),
	code_hash char(64) NOT NULL,
	expires_at timestamptz NOT NULL,
	verified_at timestamptz,
	created_at timestamptz NOT NULL DEFAULT now(),
	caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
	CHECK (expires_at > created_at),
	CHECK (verified_at IS NULL OR verified_at >= created_at)
);
```

## chat_turn_observations

One row per user message/assistant response unit.

Turn observations are written once, in a terminal state: `finished`, `failed`,
or `iteration_cap`. The `started` value remains in the database CHECK for
compatibility with existing schemas, but the runtime does not persist
in-progress rows. A watchdog-expired worker still writes a terminal `failed`
observation when it returns so already-incurred tool and LLM usage is retained,
unless the worker's final response had already been durably saved before the
turn was found superseded, in which case that already-successful save is
recorded as `finished` rather than `failed`.

```sql
CREATE TABLE chat_turn_observations (
	turn_id char(64) PRIMARY KEY,
	user_id char(64) REFERENCES users(user_id) ON DELETE SET NULL,
	chat_id_hash char(64) NOT NULL,
	turn_idx integer NOT NULL CHECK (turn_idx >= 0),
	started_at timestamptz NOT NULL DEFAULT now(),
	responded_at timestamptz,
	status text NOT NULL CHECK (status IN ('started', 'finished', 'failed', 'iteration_cap')),
	duration_ms numeric CHECK (duration_ms >= 0),
	tool_iterations integer NOT NULL DEFAULT 0 CHECK (tool_iterations >= 0),
	user_message_hash char(64) NOT NULL,
	user_message_chars integer NOT NULL CHECK (user_message_chars >= 0),
	user_message_logging_mode text NOT NULL CHECK (user_message_logging_mode IN ('sha3_256', 'plaintext')),
	user_message_text text,
	response_hash char(64),
	response_chars integer CHECK (response_chars >= 0),
	response_word_count integer CHECK (response_word_count >= 0),
	response_logging_mode text CHECK (response_logging_mode IN ('sha3_256', 'plaintext')),
	response_text text,
	citation_count integer NOT NULL DEFAULT 0 CHECK (citation_count >= 0),
	evidence_density_per_100_words numeric CHECK (evidence_density_per_100_words >= 0),
	caris_version text NOT NULL,
	details jsonb NOT NULL DEFAULT '{}'::jsonb,
	CHECK (user_message_logging_mode = 'plaintext' OR user_message_text IS NULL),
	CHECK (response_logging_mode = 'plaintext' OR response_text IS NULL),
	UNIQUE (chat_id_hash, turn_idx)
);
```

`chat_turn_observations.details` stores structured, non-user-secret operational
data that does not justify separate first-class columns yet. The current
dashboard-consumed payload includes:

```json
{
	"llm_usage": {
		"calls": [
			{
				"tier": "user_facing",
				"model": "gpt-5.6-sol",
				"schema_name": "simple_chat_tool",
				"response_id": "resp_...",
				"response_status": "completed",
				"incomplete_details": null,
				"reasoning_effort": "low",
				"reasoning_effort_actual": "low",
				"reasoning_context_actual": "all_turns",
				"max_output_tokens_requested": 32768,
				"max_output_tokens_actual": 32768,
				"temperature_requested": null,
				"temperature_actual": 1.0,
				"top_p_requested": null,
				"top_p_actual": 0.98,
				"text_verbosity_requested": "medium",
				"text_verbosity_actual": "medium",
				"text_format_type_requested": "json_schema",
				"text_format_type_actual": "json_schema",
				"truncation_actual": "disabled",
				"store_requested": false,
				"store_actual": false,
				"prompt_cache_key_requested": "caris-v1:user_facing:...",
				"prompt_cache_key_actual": "caris-v1:user_facing:...",
				"input_tokens": 0,
				"cached_input_tokens": 0,
				"cache_write_input_tokens": 0,
				"output_tokens": 0,
				"total_tokens": 0,
				"estimated_cost_usd": 0.0,
				"service_tier_cost_multiplier": 1.0,
				"service_tier_requested": "default",
				"service_tier_actual": "default",
				"input_token_details": {
					"cached_tokens": 0
				},
				"output_token_details": {
					"reasoning_tokens": 0
				},
				"pricing_source": "values.py"
			}
		],
		"total": {
			"call_count": 1,
			"input_tokens": 0,
			"cached_input_tokens": 0,
			"cache_write_input_tokens": 0,
			"output_tokens": 0,
			"total_tokens": 0,
			"estimated_cost_usd": 0.0
		}
	},
	"image_count": 0,
	"new_chat_recommendation": {
		"recommended": true,
		"confidence": 82,
		"user_facing_reason": "This question seems separate from the recovery topic we were discussing.",
		"user_facing_reason_storage": {
			"mode": "plaintext",
			"sha3_256": "...",
			"chars": 82
		}
	}
}
```

## chat_tool_call_observations

One row per non-`response_to_user` tool call. Batched tool calls still get one row per actual tool call and share `batch_id`.

```sql
CREATE TABLE chat_tool_call_observations (
	tool_call_id char(64) PRIMARY KEY,
	turn_id char(64) NOT NULL REFERENCES chat_turn_observations(turn_id) ON DELETE CASCADE,
	iteration integer NOT NULL CHECK (iteration >= 1),
	sequence_idx integer NOT NULL CHECK (sequence_idx >= 0),
	batch_id char(64),
	tool_type text NOT NULL CHECK (tool_type IN ('rag_query', 'rag_text_search', 'rag_neighbor', 'see_page_containing_chunk', 'image_ids_from_page_by_chunk', 'view_image_by_id', 'recall_past_chat')),
	started_at timestamptz NOT NULL DEFAULT now(),
	finished_at timestamptz,
	duration_ms numeric CHECK (duration_ms >= 0),
	status text NOT NULL CHECK (status IN ('started', 'finished', 'failed')),
	request_details jsonb NOT NULL DEFAULT '{}'::jsonb,
	result_details jsonb NOT NULL DEFAULT '{}'::jsonb,
	error_type text,
	error_message text,
	caris_version text NOT NULL,
	UNIQUE (turn_id, sequence_idx)
);
```

`recall_past_chat` observations store the requested chat ID as a SHA3-256 hash
and result details as counts/lengths only. They do not store the recalled
transcript, prior chat title, or prior chat summary in plaintext.

## chat_rag_retrieval_observations

One row per `rag_query` or `rag_text_search` tool call. The historical
`query_*` column names hold the semantic query or direct-search pattern;
`retrieval_kind` distinguishes their meaning.

```sql
CREATE TABLE chat_rag_retrieval_observations (
	retrieval_id char(64) PRIMARY KEY,
	tool_call_id char(64) NOT NULL UNIQUE REFERENCES chat_tool_call_observations(tool_call_id) ON DELETE CASCADE,
	retrieval_kind text NOT NULL DEFAULT 'semantic',
	text_search_mode text,
	case_sensitive boolean,
	query_hash char(64) NOT NULL,
	query_chars integer NOT NULL CHECK (query_chars >= 0),
	query_logging_mode text NOT NULL CHECK (query_logging_mode IN ('sha3_256', 'plaintext')),
	query_text text,
	range_start integer NOT NULL CHECK (range_start >= 0),
	range_end integer NOT NULL CHECK (range_end > range_start),
	document_name text,
	document_filename text,
	returned_count integer NOT NULL CHECK (returned_count >= 0),
	range_exhausted boolean NOT NULL,
	candidate_embedding_count integer CHECK (candidate_embedding_count >= 0),
	unique_chunk_count integer CHECK (unique_chunk_count >= 0),
	chunk_chars_avg numeric CHECK (chunk_chars_avg >= 0),
	score_top double precision,
	score_lowest double precision,
	score_avg double precision,
	score_median double precision,
	score_stddev double precision,
	top_source_documents jsonb NOT NULL DEFAULT '[]'::jsonb,
	embedding_duration_ms numeric CHECK (embedding_duration_ms >= 0),
	db_duration_ms numeric CHECK (db_duration_ms >= 0),
	caris_version text NOT NULL,
	details jsonb NOT NULL DEFAULT '{}'::jsonb,
	CHECK (query_logging_mode = 'plaintext' OR query_text IS NULL),
	CHECK (
		(retrieval_kind = 'semantic' AND text_search_mode IS NULL AND case_sensitive IS NULL)
		OR
		(
			retrieval_kind = 'text'
			AND text_search_mode IN ('literal', 'regex')
			AND case_sensitive IS NOT NULL
		)
	)
);
```

For direct text search, `unique_chunk_count` stores the total number of matching
canonical chunks. `candidate_embedding_count`, embedding duration, and all
similarity-score fields are null because no embeddings are generated or
scored.

## chat_rag_retrieval_chunks

One row per returned chunk. RAG-derived fields are kept in plaintext.
SimpleChat may send compact source references and trimmed helper text to the
LLM for context efficiency, but retrieval observability is populated from an
internal full-fidelity dispatch payload so `dc_id`, `doc_id`, and `matched_text`
remain the exact internal values.

```sql
CREATE TABLE chat_rag_retrieval_chunks (
	retrieval_chunk_id char(64) PRIMARY KEY,
	retrieval_id char(64) NOT NULL REFERENCES chat_rag_retrieval_observations(retrieval_id) ON DELETE CASCADE,
	rank integer NOT NULL CHECK (rank >= 0),
	dc_id char(64) REFERENCES document_chunks(dc_id) ON DELETE SET NULL,
	doc_id char(64) REFERENCES documents(doc_id) ON DELETE SET NULL,
	document_name text NOT NULL,
	filename text NOT NULL,
	page_start integer NOT NULL CHECK (page_start >= 1),
	page_end integer NOT NULL CHECK (page_end >= page_start),
	chunk_idx integer NOT NULL CHECK (chunk_idx >= 0),
	chunk_chars integer NOT NULL CHECK (chunk_chars >= 0),
	chunk_content text NOT NULL,
	score double precision,
	matched_embedding_type text CHECK (matched_embedding_type IN ('direct', 'qa', 'completion')),
	matched_text text,
	caris_version text NOT NULL,
	UNIQUE (retrieval_id, rank)
);
```

## response interpretation and monitoring

```sql
CREATE TABLE chat_turn_citations (
	turn_citation_id char(64) PRIMARY KEY,
	turn_id char(64) NOT NULL REFERENCES chat_turn_observations(turn_id) ON DELETE CASCADE,
	citation_idx integer NOT NULL CHECK (citation_idx >= 0),
	dc_id char(64) REFERENCES document_chunks(dc_id) ON DELETE SET NULL,
	doc_id char(64) REFERENCES documents(doc_id) ON DELETE SET NULL,
	retrieval_id char(64) REFERENCES chat_rag_retrieval_observations(retrieval_id) ON DELETE SET NULL,
	score double precision,
	document_name text NOT NULL,
	filename text NOT NULL,
	page_start integer NOT NULL CHECK (page_start >= 1),
	page_end integer NOT NULL CHECK (page_end >= page_start),
	caris_version text NOT NULL,
	UNIQUE (turn_id, citation_idx)
);

CREATE TABLE chat_response_claims (
	claim_id char(64) PRIMARY KEY,
	turn_id char(64) NOT NULL REFERENCES chat_turn_observations(turn_id) ON DELETE CASCADE,
	claim_idx integer NOT NULL CHECK (claim_idx >= 0),
	claim_hash char(64) NOT NULL,
	claim_logging_mode text NOT NULL CHECK (claim_logging_mode IN ('sha3_256', 'plaintext')),
	claim_text text,
	details jsonb NOT NULL DEFAULT '{}'::jsonb,
	caris_version text NOT NULL,
	CHECK (claim_logging_mode = 'plaintext' OR claim_text IS NULL),
	UNIQUE (turn_id, claim_idx)
);

CREATE TABLE chat_response_claim_citations (
	claim_id char(64) NOT NULL REFERENCES chat_response_claims(claim_id) ON DELETE CASCADE,
	turn_citation_id char(64) NOT NULL REFERENCES chat_turn_citations(turn_citation_id) ON DELETE CASCADE,
	support_role text NOT NULL DEFAULT 'supporting' CHECK (support_role IN ('supporting', 'context', 'contradicting')),
	PRIMARY KEY (claim_id, turn_citation_id)
);
```

`chat_response_claims.details` stores claim-support audit metadata:
`source_index`, the resolved `citation_chunk_ids` emitted in the hidden
`response_to_user.key_claims` payload, `linked_citation_chunk_ids` that also
matched visible `$cite{...}` markers in the user-facing response, and
`unlinked_citation_chunk_ids` that were hidden claim support but not visibly
cited in the response text. `chat_response_claim_citations` remains the
normalized link table for visible citation rows.

```sql
CREATE TABLE chat_turn_notes (
	note_id char(64) PRIMARY KEY,
	turn_id char(64) NOT NULL REFERENCES chat_turn_observations(turn_id) ON DELETE CASCADE,
	note_type text NOT NULL CHECK (note_type IN ('assumption', 'open_question')),
	note_idx integer NOT NULL CHECK (note_idx >= 0),
	content_hash char(64) NOT NULL,
	content_logging_mode text NOT NULL CHECK (content_logging_mode IN ('sha3_256', 'plaintext')),
	content_text text,
	caris_version text NOT NULL,
	CHECK (content_logging_mode = 'plaintext' OR content_text IS NULL),
	UNIQUE (turn_id, note_type, note_idx)
);

CREATE TABLE chat_turn_evaluations (
	turn_id char(64) PRIMARY KEY REFERENCES chat_turn_observations(turn_id) ON DELETE CASCADE,
	source_agreement_score smallint CHECK (source_agreement_score BETWEEN 0 AND 100),
	source_agreement_reason_hash char(64),
	source_agreement_reason_logging_mode text CHECK (source_agreement_reason_logging_mode IN ('sha3_256', 'plaintext')),
	source_agreement_reason_text text,
	confidence_score smallint CHECK (confidence_score BETWEEN 0 AND 100),
	uncertainty_reasons jsonb NOT NULL DEFAULT '[]'::jsonb, -- free-text explanations inside this payload use the same text-storage object shape and are stored in plaintext
	details jsonb NOT NULL DEFAULT '{}'::jsonb,
	caris_version text NOT NULL,
	CHECK (source_agreement_reason_logging_mode = 'plaintext' OR source_agreement_reason_text IS NULL)
);

CREATE TABLE chat_turn_themes (
	theme_id char(64) PRIMARY KEY,
	turn_id char(64) NOT NULL REFERENCES chat_turn_observations(turn_id) ON DELETE CASCADE,
	theme_idx integer NOT NULL CHECK (theme_idx BETWEEN 0 AND 4),
	theme_key text NOT NULL CHECK (
		theme_key IN (
			'surgery_logistics', 'preoperative_preparation',
			'recovery_expectations', 'activity_mobility', 'pain_management',
			'medications', 'wound_incision', 'possible_complication',
			'nutrition_diet', 'home_support_equipment',
			'coverage_costs_access', 'mental_wellbeing',
			'communication_accessibility', 'source_grounding_scope',
			'privacy_security', 'human_contact', 'other'
		)
	),
	subtheme_key text,
	confidence smallint NOT NULL CHECK (confidence BETWEEN 0 AND 100),
	is_primary boolean NOT NULL DEFAULT false,
	created_at timestamptz NOT NULL DEFAULT now(),
	caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
	-- The concrete subtheme compatibility CHECK is generated from
	-- backend.themes.THEME_DEFINITIONS so it stays aligned with the prompt.
	CHECK (is_primary = false OR theme_idx = 0),
	UNIQUE (turn_id, theme_idx)
);

CREATE TABLE chat_turn_escalations (
	escalation_id char(64) PRIMARY KEY,
	turn_id char(64) NOT NULL REFERENCES chat_turn_observations(turn_id) ON DELETE CASCADE,
	escalation_type text NOT NULL CHECK (escalation_type IN ('mental', 'medical', 'social', 'security', 'contact_request', 'other')),
	priority smallint NOT NULL CHECK (priority BETWEEN 0 AND 100),
	reason_hash char(64) NOT NULL,
	reason_logging_mode text NOT NULL CHECK (reason_logging_mode IN ('sha3_256', 'plaintext')),
	reason_text text,
	review_status text NOT NULL DEFAULT 'new' CHECK (review_status IN ('new', 'read')),
	reviewed_at timestamptz,
	reviewer_user_id char(64) REFERENCES users(user_id) ON DELETE SET NULL,
	review_notes text,
	created_at timestamptz NOT NULL DEFAULT now(),
	caris_version text NOT NULL,
	CHECK (reason_logging_mode = 'plaintext' OR reason_text IS NULL),
	UNIQUE (turn_id, escalation_type)
);
```

`chat_turn_evaluations.source_agreement_score` is nullable so source agreement
can be N/A when no sources were used. `details` stores structured evaluation
metadata that does not justify a dedicated column yet, including
`source_agreement_applicable` and `confidence_reason`.

`chat_turn_themes` stores the fixed per-turn theme assignments emitted in
`response_to_user.themes`. `theme_idx = 0` is the primary theme; aggregate "Top
themes" charts count only primary themes so a multi-theme turn contributes once.
The runtime schema and database checks enforce the top-level vocabulary,
`other` having no subtheme, maximum five assignments, confidence bounds, and
theme-compatible subthemes.

## admin_dashboard_preferences

One row per admin user, storing that admin's dashboard view lens, time window,
escalation priority threshold, and escalation type filter so the configuration
persists across refresh/browser/device. The `dashboard_view` is a **view lens, not an
authorization boundary** (all personas remain `role='admin'`); see
`policies/admin_dashboard.md`. Known knobs are strongly typed; `time_window_key`
is validated-non-empty text whose vocabulary lives in Python
(`ADMIN_TIME_WINDOWS`), and `details` is forward-compat spillover for future
knobs.

```sql
CREATE TABLE admin_dashboard_preferences (
	user_id char(64) PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
	dashboard_view text NOT NULL DEFAULT 'medical' CHECK (
		dashboard_view IN ('medical', 'superadmin')
	),
	time_window_key text NOT NULL DEFAULT 'all' CHECK (length(btrim(time_window_key)) > 0),
	escalation_priority_threshold smallint NOT NULL DEFAULT 40 CHECK (
		escalation_priority_threshold BETWEEN 0 AND 100
	),
	escalation_type_filter text NOT NULL DEFAULT 'all' CHECK (
		escalation_type_filter IN (
			'all', 'mental', 'medical', 'social', 'security',
			'contact_request', 'other'
		)
	),
	details jsonb NOT NULL DEFAULT '{}'::jsonb,
	created_at timestamptz NOT NULL DEFAULT now(),
	updated_at timestamptz NOT NULL DEFAULT now(),
	caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
	CHECK (updated_at >= created_at)
);
```

The escalation queue is aggregated per chat for review. The dashboard groups
visible escalation rows by `chat_id_hash`, shows the highest priority among
visible non-read rows in that chat, and includes one detail row per escalation
type using that type's highest-priority visible escalation.
`escalation_type_filter = 'all'` applies no type-specific narrowing beyond the
selected view lens; otherwise the selected type is intersected with the view
lens's allowed escalation types.
Grouped acknowledgement marks only the rows the acking admin can currently see
(priority >= threshold, in the effective type set, within the active time
window); per-row storage in `chat_turn_escalations` stays the durable review
record.
See `design_docs/escalation_monitoring.md` and `policies/admin_dashboard.md`.

## voice_call_sessions and voice_call_turns

Voice calls are observable at two levels: one session row per ACS phone call and
one turn row per finalized caller utterance. The canonical medical/chat content
still lives in `simple_chats` and `chat_turn_observations`; voice tables store
telephony metadata, transcript hashes, spoken-response adaptation metadata, and
interruption context.

For unlinked callers, `consent_status = 'pending'` means the safety/consent
disclosure has been played but no substantive anonymous chat turn has run yet.
`acs_incoming_call_context` is stored as raw provider metadata for diagnostics,
but uniqueness uses `acs_incoming_call_context_hash` because ACS may emit an
opaque context value too large for a direct PostgreSQL btree unique index.

```sql
CREATE TABLE voice_call_sessions (
	voice_call_id char(64) PRIMARY KEY,
	user_id char(64) REFERENCES users(user_id) ON DELETE SET NULL,
	chat_id text REFERENCES simple_chats(chat_id) ON DELETE SET NULL,
	phone_id char(64) REFERENCES user_phone_numbers(phone_id) ON DELETE SET NULL,
	caller_phone_digest char(64),
	caller_phone_mask text,
	acs_event_id text,
	acs_incoming_call_context text,
	acs_incoming_call_context_hash char(64),
	acs_server_call_id text,
	acs_call_connection_id text,
	acs_correlation_id text,
	status text NOT NULL CHECK (
		status IN (
			'incoming', 'answered', 'media_connected', 'active',
			'ending', 'ended', 'failed'
		)
	),
	link_status text NOT NULL CHECK (link_status IN ('linked', 'unlinked')),
	consent_status text NOT NULL CHECK (
		consent_status IN ('account', 'spoken', 'declined', 'pending')
	),
	started_at timestamptz NOT NULL DEFAULT now(),
	answered_at timestamptz,
	ended_at timestamptz,
	details jsonb NOT NULL DEFAULT '{}'::jsonb,
	caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
	CHECK (ended_at IS NULL OR ended_at >= started_at)
);

CREATE TABLE voice_call_turns (
	voice_turn_id char(64) PRIMARY KEY,
	voice_call_id char(64) NOT NULL REFERENCES voice_call_sessions(voice_call_id) ON DELETE CASCADE,
	turn_id char(64) REFERENCES chat_turn_observations(turn_id) ON DELETE SET NULL,
	turn_idx integer NOT NULL CHECK (turn_idx >= 0),
	transcript_hash char(64) NOT NULL,
	transcript_logging_mode text NOT NULL CHECK (transcript_logging_mode IN ('sha3_256', 'plaintext')),
	transcript_text text,
	spoken_response_hash char(64),
	spoken_response_logging_mode text CHECK (spoken_response_logging_mode IN ('sha3_256', 'plaintext')),
	spoken_response_text text,
	spoken_response_interrupted boolean NOT NULL DEFAULT false,
	spoken_response_delivered_chars integer CHECK (
		spoken_response_delivered_chars IS NULL OR spoken_response_delivered_chars >= 0
	),
	spoken_response_delivered_text text,
	started_at timestamptz NOT NULL DEFAULT now(),
	completed_at timestamptz,
	details jsonb NOT NULL DEFAULT '{}'::jsonb,
	caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
	CHECK (transcript_logging_mode = 'plaintext' OR transcript_text IS NULL),
	CHECK (
		spoken_response_text IS NULL
		OR spoken_response_logging_mode IS NOT DISTINCT FROM 'plaintext'
	),
	CHECK (
		spoken_response_delivered_text IS NULL
		OR spoken_response_logging_mode IS NOT DISTINCT FROM 'plaintext'
	),
	UNIQUE (voice_call_id, turn_idx)
);
```

## supporting indexes

Create indexes for dashboard and review queries over user timelines, status queues, escalation queues, low-confidence/low-agreement review, retrieval/source analytics, text review, and RAG lookup.

```sql
CREATE INDEX chat_turn_observations_user_started_at_idx ON chat_turn_observations (user_id, started_at DESC);
CREATE INDEX user_data_consents_version_agreed_at_idx ON user_data_consents (agreement_version, agreed_at DESC);
CREATE INDEX user_phone_numbers_user_verified_at_idx ON user_phone_numbers (user_id, verified_at DESC);
CREATE INDEX phone_number_link_attempts_digest_idx ON phone_number_link_attempts (phone_number_digest);
CREATE INDEX phone_number_link_attempts_user_created_at_idx ON phone_number_link_attempts (user_id, created_at DESC);
CREATE INDEX phone_number_link_attempts_expires_at_idx ON phone_number_link_attempts (expires_at);
CREATE INDEX user_global_memories_user_updated_at_idx ON user_global_memories (user_id, updated_at);
CREATE INDEX user_personal_memories_user_updated_at_idx ON user_personal_memories (user_id, updated_at);
CREATE INDEX simple_chat_summaries_updated_at_idx ON simple_chat_summaries (updated_at DESC);
CREATE INDEX chat_turn_observations_status_started_at_idx ON chat_turn_observations (status, started_at DESC);
CREATE INDEX chat_turn_observations_llm_cost_idx ON chat_turn_observations ((((NULLIF(details #>> '{llm_usage,total,estimated_cost_usd}', ''))::numeric))) WHERE details ? 'llm_usage';
CREATE INDEX chat_turn_escalations_review_status_created_at_idx ON chat_turn_escalations (review_status, created_at DESC);
CREATE INDEX chat_turn_escalations_type_status_created_at_idx ON chat_turn_escalations (escalation_type, review_status, created_at DESC);
CREATE INDEX chat_turn_escalations_turn_id_idx ON chat_turn_escalations (turn_id);
CREATE INDEX voice_call_sessions_user_started_at_idx ON voice_call_sessions (user_id, started_at DESC);
CREATE INDEX voice_call_sessions_status_started_at_idx ON voice_call_sessions (status, started_at DESC);
CREATE UNIQUE INDEX voice_call_sessions_acs_event_id_key ON voice_call_sessions (acs_event_id) WHERE acs_event_id IS NOT NULL;
CREATE UNIQUE INDEX voice_call_sessions_incoming_context_hash_key ON voice_call_sessions (acs_incoming_call_context_hash) WHERE acs_incoming_call_context_hash IS NOT NULL;
CREATE INDEX voice_call_sessions_acs_connection_idx ON voice_call_sessions (acs_call_connection_id);
CREATE INDEX voice_call_sessions_acs_correlation_idx ON voice_call_sessions (acs_correlation_id);
-- voice_call_turns lookup by (voice_call_id, turn_idx) is served by that
-- table's UNIQUE constraint index.
CREATE INDEX chat_turn_themes_turn_id_idx ON chat_turn_themes (turn_id);
CREATE INDEX chat_turn_themes_theme_key_idx ON chat_turn_themes (theme_key);
CREATE INDEX chat_turn_themes_primary_theme_idx ON chat_turn_themes (is_primary, theme_key);
CREATE UNIQUE INDEX chat_turn_themes_turn_theme_subtheme_idx ON chat_turn_themes (turn_id, theme_key, COALESCE(subtheme_key, ''));
CREATE INDEX chat_turn_evaluations_confidence_score_idx ON chat_turn_evaluations (confidence_score);
CREATE INDEX chat_turn_evaluations_source_agreement_score_idx ON chat_turn_evaluations (source_agreement_score);
CREATE INDEX chat_rag_retrieval_chunks_document_idx ON chat_rag_retrieval_chunks (document_name, filename);
CREATE INDEX chat_rag_retrieval_chunks_score_idx ON chat_rag_retrieval_chunks (score);
CREATE INDEX chat_response_claims_claim_hash_idx ON chat_response_claims (claim_hash);
CREATE INDEX chat_turn_notes_type_hash_idx ON chat_turn_notes (note_type, content_hash);
CREATE INDEX chat_rag_retrieval_observations_query_hash_idx ON chat_rag_retrieval_observations (query_hash);
```

# Downstream analysis

Using the above collected info, the admin/medical-facing dashboard can show:

1. per-user and across-user volume, response latency, and tool usage
2. retrieval quality metrics, including low-confidence semantic retrievals,
   zero-result direct searches, source spread, and documents most frequently
   cited
3. response grounding metrics, including citation density, unsupported/weakly supported claims, source agreement, and confidence
4. escalation queues for mental, medical, social, security, contact_request, and other review categories, aggregated per chat by highest visible priority
5. top primary turn themes across completed turns in the active time window
6. recent claims, assumptions, and open questions that indicate missing patient context or missing RAG source coverage
7. model, token, image, and estimated-cost accounting by day, turn, and model

# Sources

- PostgreSQL JSON functions and operators:
  <https://www.postgresql.org/docs/current/functions-json.html>
- PostgreSQL date/time functions, including `date_trunc`:
  <https://www.postgresql.org/docs/current/functions-datetime.html>
- PostgreSQL aggregate functions:
  <https://www.postgresql.org/docs/current/functions-aggregate.html>
- Python `secrets` for cryptographically strong random identifiers:
  <https://docs.python.org/3/library/secrets.html>
- Python `hashlib` for SHA3-256 hashing:
  <https://docs.python.org/3/library/hashlib.html>
- OpenAI Responses API reference:
  <https://developers.openai.com/api/reference/resources/responses/methods/create>
- OpenAI API pricing:
  <https://openai.com/api/pricing/>
- OpenAI prompt caching (cache-read/write usage and GPT-5.6 write pricing):
  <https://developers.openai.com/api/docs/guides/prompt-caching>
