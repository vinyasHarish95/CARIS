# Backend Cache Policy

Backend code must not add caches for performance or convenience.

This includes process-local/global dictionaries, LRU caches, file caches, database-backed materialized caches, and any other duplicated data store whose correctness depends on invalidation.

Prefer recomputing from the source of truth, issuing a direct database query, or encoding enough stable information in an identifier to resolve the requested resource without hidden mutable cache state.

State required for product behavior, such as an active in-memory prototype chat session, is allowed only when it is the authoritative state for that feature and is not a derived copy of another source of truth.

Any exception to this policy must be explicitly approved in a design document before implementation.

Approved exception: `pdf_visual_assets` is allowed as a persistent derived
asset store for deterministic rendered/extracted PDF images used by SimpleChat
LLM replay. It is keyed by deterministic asset IDs, stores source FKs with
cascading hard-delete behavior, and exists to preserve full-fidelity
conversation history across server restarts without storing base64 image
payloads inside chat rows. This exception does not permit unrelated caches.
