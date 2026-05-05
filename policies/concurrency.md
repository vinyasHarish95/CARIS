# Rule 1: Use Lock() Wherever More Than 1 Thread Touches Code

This should go without saying, but still saying to be explicit and careful. Always wrap critical sections in a `threading.Lock`. Do NOT rely on the Python GIL to serialize otherwise un-locked behavior, as the GIL is not something to rely on, and may be removed/optional in future releases of Python.

# Rule 2: Prefer Threads Over Processes Whenever Possible

Threads are more predictable/memory-shareable; when possible, use threads. e.g.: for waitress/gunicorn, use 1 process with multiple worker threads, instead of multiple processes. This prevents a whole class of potential issues.
