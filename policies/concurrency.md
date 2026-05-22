# Rule 1: Use Lock() Wherever More Than 1 Thread Touches Code

This should go without saying, but still saying to be explicit and careful. Always wrap critical sections in a `threading.Lock`. Do NOT rely on the Python GIL to serialize otherwise un-locked behavior, as the GIL is not something to rely on, and may be removed/optional in future releases of Python.

# Rule 2: Prefer Threads Over Processes Whenever Possible

Threads are more predictable/memory-shareable; when background work is needed,
use threads rather than extra processes unless a design doc explicitly approves
otherwise. Request serving is the exception in this prototype: Waitress runs one
request thread, and long-running work moves to background threads coordinated by
`Queue` and `Lock`.

# Rule 3: Waitress Serves One Request Thread

Run Waitress with one process and one request thread for the prototype. This
keeps request handling simple and predictable.

# Rule 4: Long-Running Work Uses Background Threads And Polling

Do not run long chat turns, LLM calls, PDF work, or other long-running jobs in
the request thread. Start the work in a background `threading.Thread`, coordinate
with `Queue` and `Lock`, and return a job ID immediately. Browser clients should
use ordinary HTTP polling to check status and retrieve results.

# Rule 5: No Keep-Alive Transports For Product Flows

Do not rely on native SSE, WebSockets, long polling, or another transport that
requires a held-open request for core product behavior. Use short HTTP requests
and polling so the app remains compatible with one Waitress request thread.
