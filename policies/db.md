These rules are present to ensure the correctness, robustness, and atomicity of database operations.

---

# Rule 1: Must Always Use Transactions

Every DB operation must be wrapped in a transaction for safety. This includes read-only operations. Never touch the database without opening a transaction.

# Rule 2: SERIALIZABLE

Always connect to Postgres with SERIALIZABLE isolation to prevent any ghost/racy read/writes, etc.

Every production database operation must use `backend.rag.db.run_rag_transaction`
or an equivalent wrapper that retries the entire transaction body on
Postgres transient concurrency failures such as `serialization_failure` and
`deadlock_detected`. Retrying only an individual SQL statement is incorrect
because SERIALIZABLE retry safety depends on re-running all transaction decision
logic.

# Rule 3: Long-running Work Musn't Be In a DB Transaction

Never run a blocking/long call within a DB transaction (e.g. calling an LLM API); call it before, and have the minimal surface necessary within a DB transaction to prevent unnecessary blocking, especially with Rule 2 above.

# Rule 4: Strong Foreign Keys

Foreign Keys (FKs) must always be present when applicable; never drop because of laziness, or expecting/designing the code to handle this. Be strict and correct whenever possible.

# Rule 5: Ensure Proper CASCADE

Beyond explicitly/contextually approved tables, e.g. for logging, dropping a row from a table should drop all relevant rows from other tables. No table should ever grow unbounded/unaccounted for/forgotten to be cleaned up, unless obviously appropriate otherwise, like for logging.

# Rule 6: Schema Changes Need Migrations Or Explicit Drift Failure

`CREATE TABLE IF NOT EXISTS` is not enough for evolving tables. Any substantive
schema change must include the needed `ALTER TABLE ... IF NOT EXISTS` migration
or a startup validation that fails clearly when an existing table is too old to
run safely.

---

## Sources

- **PostgreSQL transaction isolation** (SERIALIZABLE semantics, SSI, expected
  `serialization_failure` errors): <https://www.postgresql.org/docs/current/transaction-iso.html>
- **PostgreSQL `SET TRANSACTION`** (isolation level syntax / scope):
  <https://www.postgresql.org/docs/current/sql-set-transaction.html>
- **psycopg 3 connection pools** (the `psycopg_pool.ConnectionPool` we use in
  `backend/rag/db.py`, including `configure` callback, `min_size` / `max_size`,
  and the "return connection to pool immediately after each discrete unit of
  work" guidance): <https://www.psycopg.org/psycopg3/docs/advanced/pool.html>
- **psycopg 3 transactions** (`with conn.transaction():` semantics and
  nesting): <https://www.psycopg.org/psycopg3/docs/basic/transactions.html>
- **pgvector / pgvector-python** (PostgreSQL extension and `register_vector`
  per-connection setup that the pool's `configure` callback runs):
  <https://github.com/pgvector/pgvector> and
  <https://github.com/pgvector/pgvector-python>
