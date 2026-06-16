Memory gives CARIS durable user context for personalization and continuity.
The design is intentionally minimal because memory systems can create stale,
over-broad, or incorrect context when they try to remember too much.

---

# Scope

Memory is used to personalize and contextualize conversations. It is not a
source of medical grounding or factual authority. CARIS continues to use RAG to
ground factual, medical, procedural, source-specific, and safety-relevant
claims.

# GlobalMemory

One per-user global memory surface. A JSON array looking like:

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

## Integration

Memory maintenance is a responsibility and contract of every `response_to_user`
call. Add a new key, `"global_memory_updates"`, in `response_to_user`; use an
empty object when there are no updates to apply. Apply any changes after the
turn ends.
