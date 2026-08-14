Memory gives CARIS durable user context for personalization and continuity.
The design separates high-value durable facts from lower-stakes personal
details so the main memory stays clean without losing small continuity cues.

---

# Scope

Memory is used to personalize and contextualize conversations. It is not a
source of medical grounding or factual authority. CARIS continues to use RAG to
ground factual, medical, procedural, source-specific, and safety-relevant
claims.

# GlobalMemory

One per-user global memory surface stores durable, useful context that should
shape future CARIS responses. A JSON array looking like:

```json
[
	{
		"id": "<8 hex chars>", // = 4 bytes = 32 bits = 4 billion; far more than enough; must be a unique ID; retry on collision
		"content": "e.g. user is feeling lonely because their family is out-of-town", // one memory per item; related descriptors/lists are OK, but do not bundle unrelated memories
		"timestamp": "<Toronto tz>"
	}
]
```

## Semantics

Operations are explicitly encoded within JSON key names:

```json
{
	"a67e3c91__new": "<str>", // a new memory item
	"b4a6cd28__upd": "<str>", // update (edit) an existing memory item; "timestamp" updated as well
	"45a33c0f__del": "<str>" // delete an existing memory item
}
```

Only the `__new`, `__upd`, and `__del` operations are valid. The prefix must be
an 8-character hex memory ID. New operations must not reuse an existing ID, and
update/delete operations must refer to an existing ID.

## Usage

Memory is injected into the system prompt for each chat turn. When CARIS applies
a memory update after one turn, the next turn receives the updated memory.

## Concise

Because this memory surface is injected into every chat, entries should be
concise and unambiguous.

Use terse language without dropping meaning or creating material ambiguities.
The user does not directly see memory entries, but they must remain accurate and
understandable to maintainers and future model turns.

No max item count, max item length, or other hard memory limits are specified.

## Storage

Global memory may be stored in plaintext.

`user_global_memories` and `user_personal_memories` share one table shape, one
row per memory item:

```sql
CREATE TABLE user_global_memories (
	user_id char(64) NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
	memory_id char(8) NOT NULL CHECK (memory_id ~ '^[0-9a-f]{8}$'),
	content text NOT NULL CHECK (length(btrim(content)) > 0),
	deletable boolean NOT NULL DEFAULT true,
	created_at timestamptz NOT NULL DEFAULT now(),
	updated_at timestamptz NOT NULL DEFAULT now(),
	caris_version text NOT NULL CHECK (length(btrim(caris_version)) > 0),
	PRIMARY KEY (user_id, memory_id),
	CHECK (updated_at >= created_at)
);
```

Each memory row carries a `deletable` flag. Ordinary CARIS-authored memory uses
`deletable = true`: a `__del` operation removes the row. Anchored memory uses
`deletable = false`: a `__del` operation redacts the row in place with a neutral
removed-detail sentinel, preserving the `memory_id`. Account deletion still
deletes all memory rows through the `users` cascade.

## User review and correction

Patient accounts can review and correct the two current memory surfaces from
the account area. The `/account/memory` page lists GlobalMemory and
PersonalContextMemory separately and lets the user edit or delete existing
items. The page does not create arbitrary new memory entries; CARIS and
onboarding remain the writers that decide which details are useful to remember.

Manual edits and deletions use the same validated update path as chat memory
maintenance. Deleting an ordinary item removes its row. Deleting an anchored
item redacts the row in place and hides it from the account memory page while
preserving the `memory_id` needed by onboarding re-submits.

## Integration

Memory maintenance is a responsibility and contract of every `response_to_user`
call. Add a new key, `"global_memory_updates"`, in `response_to_user`; use an
empty object when there are no updates to apply. Apply any changes after the
turn ends.

## Onboarding seeding

The onboarding survey (see `design_docs/users.md`) is the one writer of
GlobalMemory outside the per-turn `response_to_user` contract. On submit it
seeds one concise GlobalMemory item per substantively answered field, plus the
fixed hospital context, via the store's in-transaction
`apply_updates`, so a patient's first chat is already contextualized without an
interview. Re-submitting the form updates those same items in place -- the
`memory_id` seeded for each field is recorded in the `user_onboarding` table --
so it never duplicates entries, and any later chat edits to a field left blank
on re-submit are preserved, as is an item whose question was only partly
answered on re-submit and would otherwise be replaced by less specific text.
Role-specific names are the exception: switching between patient and caregiver
redacts stale name memory unless names for the new role are submitted. Explicit
non-answer choices (`Prefer not to answer`, `Do not know`, and `N/A` for a name)
mark progress without being stored in memory. If the field already has an
onboarding memory item, that response redacts it in place.
Seeded onboarding facts are anchored (`deletable = false`) so chat-requested
deletion also redacts rather than removes them; this keeps the form's metadata
pointer valid for later re-submits. CARIS may still update the anchored content
as the user mentions changes. Startup reconciliation repairs any existing
onboarding row that is missing the fixed hospital memory pointer.

# PersonalContextMemory

One per-user companion memory surface stores low-stakes personal details that
may help CARIS feel continuous and attentive without promoting those details to
the main durable-facts surface.

Personal context memory uses the same item shape, update-key syntax, storage
rules, and per-turn prompt injection as GlobalMemory. Runtime responses maintain
it with the `"personal_memory_updates"` field in every `response_to_user` call;
use `{}` when no low-stakes personal-context update is useful.

Appropriate entries include small conversational details such as hobbies, light
preferences, familiar names the user mentions, pleasant routines, and recurring
likes or dislikes. They are for tone, rapport, and gentle personalization only.
Clear low-stakes details should still be captured when they appear incidentally
inside a medical or safety-relevant turn; the medical issue governs the answer
and escalation, but a separate volunteered hobby, routine, favorite food, plant,
pet, show, familiar name, or similar rapport cue can belong in personal context
memory.

Do not store medical instructions, RAG/source facts, active escalation state,
security or prompt-injection attempts, internal tool behavior, or unsupported
guesses in personal context memory. Do not use it as medical grounding or as a
reason to skip RAG.

# Past Chat Context

Each completed `response_to_user` also provides a fresh `"chat_summary"`: one
concise paragraph summarizing the latest user-facing state of that chat. CARIS
stores the latest summary per chat and injects previous chats' titles and
summaries, excluding the current chat, into the next prompt.

Past-chat summaries are continuity hints, not source evidence. They help CARIS
notice relevant prior conversations and decide when more detail is worth
retrieving.

When a prior chat's summary suggests the full visible transcript would
materially help the current turn, CARIS can call `recall_past_chat` with that
past chat's ID. The tool returns only the user-facing transcript. It does not
return hidden monitoring fields, memory updates, reasoning items, or tool
internals. Recalled transcripts are compacted out of replay after the active
turn and replaced with a placeholder, so a one-off recall does not permanently
inflate future prompt context.

Explicit continuity questions should lower the recall threshold. If the user
asks whether CARIS remembers something, whether they previously mentioned
something, or says the topic came up in a past chat, CARIS should recall any
plausibly related past chat before saying the detail is unknown. This keeps the
summary index concise while still allowing full transcript lookup for subtle
details that summaries may omit.

---

# Sources

- **MemGPT: Towards LLMs as Operating Systems** (Packer et al., 2023):
  motivates external memory tiers for long conversations that exceed a model's
  immediate context window. CARIS uses a simpler, explicit implementation
  (current memory, summaries, and on-demand past-chat recall), but the paper is
  relevant background for the need to separate durable memory from replayed
  conversation context. <https://arxiv.org/abs/2310.08560>
