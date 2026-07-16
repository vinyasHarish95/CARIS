# Rule 1: Use Lock() Wherever More Than 1 Thread Touches Code

Always wrap shared-state critical sections in a `threading.Lock`. Do not rely
on the Python GIL to serialize otherwise unlocked behavior; free-threaded Python
builds make that assumption unsafe, and explicit locks document the intended
concurrency boundary.

# Rule 2: Prefer Threads Over Processes Whenever Possible

Threads are more predictable/memory-shareable; when background work is needed,
use threads rather than extra processes unless a design doc explicitly approves
otherwise. Waitress runs one process with a bounded request thread pool, and
long-running work moves to background threads coordinated by explicit scheduler
state, `threading.Condition`, and `threading.Lock`.

# Rule 3: Waitress Serves A Bounded Request Thread Pool

Run Waitress with one process and `CARIS_WAITRESS_THREADS` request threads,
defaulting to 16. Do not rely on request-thread serialization for correctness;
shared mutable state must still be protected by narrow `threading.Lock`
critical sections.

# Rule 4: Long-Running Work Uses Background Threads And Polling

Do not run long chat turns, LLM calls, PDF work, or other long-running jobs in
the request thread. Start the work in a background `threading.Thread`,
coordinate with bounded queue state and `threading` synchronization primitives,
and return a job ID immediately. Browser clients should use ordinary HTTP
polling to check status and retrieve results.

Keep locks scoped to state reads/writes. Do not hold application locks while
performing LLM/API calls, database queries, PDF rendering/extraction, or other
blocking work.

SimpleChat uses a keyed background scheduler. The default
`CARIS_SIMPLE_CHAT_JOB_WORKERS` value is 4, so independent chats can progress
in parallel. Jobs for a single chat are serialized FIFO under the scheduler
lock to preserve turn order. At most 8 waiting jobs are accepted by default;
running jobs are counted separately. A queued job may wait for at most 3,600
seconds by default (`CARIS_SIMPLE_CHAT_MAX_QUEUE_WAIT_SECONDS`) before it fails
and releases any retained STT audio. Terminal job snapshots are
retained for one day by default. Running jobs have a separate wall-clock
deadline controlled by `CARIS_SIMPLE_CHAT_JOB_TIMEOUT_SECONDS`, defaulting to
1,200 seconds. When a running job exceeds that deadline, the scheduler marks it
failed, releases any retained STT audio and that chat for the next queued turn,
and uses a process-local per-turn token in `SimpleChatService` so a
late-returning worker cannot overwrite newer chat state.

# Rule 5: No Keep-Alive Transports For Product Flows

Do not rely on native SSE, WebSockets, long polling, or another transport that
requires a held-open request for core product behavior. Use short HTTP requests
and polling so request threads stay available under concurrent browser activity.

Approved exception: the ACS phone-call media gateway in
`design_docs/phone_calls.md` may use raw WebSockets for realtime bidirectional
call audio. This exception is limited to the dedicated media gateway; it must not
run inside Waitress request threads, and ordinary browser-facing CARIS product
flows continue to use short HTTP requests and polling.

---

## Sources

- Python `threading` documentation for `Thread`, daemon-thread behavior,
  `Lock`, context-manager use, and the Python 3.13 free-threaded-build note:
  <https://docs.python.org/3.13/library/threading.html>
- Python `collections.deque` documentation for efficient FIFO append/pop queue
  state: <https://docs.python.org/3.13/library/collections.html#collections.deque>
- Waitress `serve` arguments for request-thread count and request header/body
  limits: <https://docs.pylonsproject.org/projects/waitress/en/v3.0.2/arguments.html>
- Azure Communication Services bidirectional audio streaming over WebSockets:
  <https://learn.microsoft.com/en-us/azure/communication-services/concepts/call-automation/audio-streaming-concept>
