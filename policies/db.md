These rules are present to ensure the correctness, robustness, and atomicity of database operations.

---

# Rule 1: Must Always Use Transactions

Every DB operation must be wrapped in a transaction for safety. This includes read-only operations. Never touch the database without opening a transaction.

# Rule 2: SERIALIZABLE

Always connect to Postgres with SERIALIZABLE isolation to prevent any ghost/racy read/writes, etc.

# Rule 3: Long-running Work Musn't Be In a DB Transaction

Never run a blocking/long call within a DB transaction (e.g. calling an LLM API); call it before, and have the minimal surface necessary within a DB transaction to prevent unnecessary blocking, especially with Rule 2 above.

# Rule 4: Strong Foreign Keys

Foreign Keys (FKs) must always be present when applicable; never drop because of laziness, or expecting/designing the code to handle this. Be strict and correct whenever possible.

# Rule 5: Ensure Proper CASCADE

Beyond explicitly/contextually approved tables, e.g. for logging, dropping a row from a table should drop all relevant rows from other tables. No table should ever grow unbounded/unaccounted for/forgotten to be cleaned up, unless obviously appropriate otherwise, like for logging.
