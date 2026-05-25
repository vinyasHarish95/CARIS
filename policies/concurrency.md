# Rule 1: Use Lock() Wherever More Than 1 Thread Touches Code

This should go without saying, but still saying to be explicit and careful. Always wrap critical sections in a `threading.Lock`. Do NOT rely on the Python GIL to serialize otherwise un-locked behavior, as the GIL is not something to rely on, and may be removed/optional in future releases of Python.

# Rule 2: Prefer Threads Over Processes Whenever Possible

Threads are more predictable/memory-shareable; when background work is needed,
use threads rather than extra processes unless a design doc explicitly approves
otherwise. Waitress runs one process with a bounded request thread pool, and
long-running work moves to background threads coordinated by `Queue` and `Lock`.

# Rule 3: Waitress Serves A Bounded Request Thread Pool

Run Waitress with one process and 32 request threads by default. Do not rely on
request-thread serialization for correctness; shared mutable state must still be
protected by narrow `threading.Lock` critical sections.

# Rule 4: Long-Running Work Uses Background Threads And Polling

Do not run long chat turns, LLM calls, PDF work, or other long-running jobs in
the request thread. Start the work in a background `threading.Thread`, coordinate
with `Queue` and `Lock`, and return a job ID immediately. Browser clients should
use ordinary HTTP polling to check status and retrieve results.

Keep locks scoped to state reads/writes. Do not hold application locks while
performing LLM/API calls, database queries, PDF rendering/extraction, or other
blocking work.

# Rule 5: No Keep-Alive Transports For Product Flows

Do not rely on native SSE, WebSockets, long polling, or another transport that
requires a held-open request for core product behavior. Use short HTTP requests
and polling so request threads stay available under concurrent browser activity.
