Memory is important and high-ROI for personalized context and providing relevant responses.

From early demos and feedback, it also seems to be a common expectation, since ChatGPT and similar have memory.

However, memory is non-trivial to implement as there are many ways to design it, and no system has perfect recall.

Below is the design for CARIS' memory system, which is intentionally minimal to focus on correctness and reliability.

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

The memory is always injected into the system prompt of chats dynamically, i.e., it is always up-to-date.

To be clear: if in a chat, a user sends a message, and CARIS updates memory, then on the subsequent turn, the latest memory is injected.

Basically: always put the latest memory into system prompt on each turn.

## Concise

Since this memory surface will be injected into every chat, it should be concise and cut the fluff.

Use terse, concise language (but without dropping meaning or creating material ambiguities); user doesn't directly see memory, so this is OK.

No max item count, max item length, or other hard memory limits are specified
for now.

## Storage

Global memory may be stored in plaintext.

## Integration

Memory maintenance is a responsibility and contract of every `response_to_user`
call. Add a new key, `"global_memory_updates"`, in `response_to_user`; use an
empty object when there are no updates to apply. Apply any changes after the
turn ends.
