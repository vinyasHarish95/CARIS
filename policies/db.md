These rules are present to ensure the correctness, robustness, and atomicity of database operations.

---

# Rule 1: Must Always Use Transactions

Every DB operation must be wrapped in a transaction for safety. This includes read-only operations. Never touch the database without opening a transaction.

# Rule 2: SERIALIZABLE

Always connect to Postgres with SERIALIZABLE isolation to prevent inconsistent
or race-prone reads and writes.

Every production database operation must use `backend.rag.db.run_rag_transaction`
or an equivalent wrapper that retries the entire transaction body on
Postgres transient concurrency failures such as `serialization_failure` and
`deadlock_detected`, and transient connection failures reported by psycopg
before the transaction body has completed. Do not auto-retry a connection
failure after the transaction body completed, because commit status may be
ambiguous. Retrying only an individual SQL statement is incorrect because
SERIALIZABLE and connection-failure retry safety depend on re-running all
transaction decision logic.

Production connection pools must validate pooled connections before handing
them to callers, for example with psycopg's `ConnectionPool.check_connection`,
so stale/dead idle connections are discarded before use.

Every production connection must also have finite operational bounds. CARIS
defaults to a 30-second connection attempt, 60-second pool-acquisition wait,
15-minute statement timeout, 2-minute lock wait, and 5-minute
idle-in-transaction timeout. These are deliberately generous and configurable,
but they must not be disabled with zero/infinite values. A timed-out operation
or pool-acquisition wait is not automatically retried, so the configured bound
is not silently multiplied. An entered transaction is rolled back.
Serialization failures, deadlocks, and transient connection failures retain the
whole-transaction retry rules above.

# Rule 3: Long-running Work Must Not Be In a DB Transaction

Never run a blocking or long-running call within a DB transaction, such as an
LLM API call. Run the blocking work before the transaction and keep the
transaction surface as small as possible, especially with Rule 2 above.

# Rule 4: Strong Foreign Keys

Foreign keys (FKs) must always be present when applicable. Do not omit them in
favor of application-only cleanup logic. Be strict and correct whenever possible.

# Rule 5: Ensure Proper CASCADE

Beyond explicitly approved tables, such as append-only logging tables, deleting
a row should delete dependent rows from related tables. Tables should not grow
unbounded or require undocumented manual cleanup.

# Rule 6: Schema Changes Need Migrations Or Explicit Drift Failure

`CREATE TABLE IF NOT EXISTS` is not enough for evolving tables. Any substantive
schema change must include the needed `ALTER TABLE ... IF NOT EXISTS` migration
or a startup validation that fails clearly when an existing table is too old to
run safely.

---

## Sources

- **PostgreSQL transaction isolation** (SERIALIZABLE semantics, SSI, expected
  `serialization_failure` errors): <https://www.postgresql.org/docs/current/transaction-iso.html>
- **PostgreSQL serialization failure handling** (retry `serialization_failure`
  and sometimes `deadlock_detected`; retry the complete transaction including
  decision logic): <https://www.postgresql.org/docs/current/mvcc-serialization-failure-handling.html>
- **PostgreSQL `SET TRANSACTION`** (isolation level syntax / scope):
  <https://www.postgresql.org/docs/current/sql-set-transaction.html>
- **psycopg 3 connection pools** (the `psycopg_pool.ConnectionPool` we use in
  `backend/rag/db.py`, including `configure` callback, `min_size` / `max_size`,
  background connection creation/replacement, connection quality checks, and
  the "return connection to pool immediately after each discrete unit of work"
  guidance): <https://www.psycopg.org/psycopg3/docs/advanced/pool.html>
- **psycopg pool API reference** (`ConnectionPool` constructor `check`
  callback, `check()`, `check_connection()`, `min_size` replacement behavior,
  and `reconnect_timeout`): <https://www.psycopg.org/psycopg3/docs/api/pool.html#psycopg_pool.ConnectionPool>
- **psycopg 3 transactions** (`with conn.transaction():` semantics and
  nesting): <https://www.psycopg.org/psycopg3/docs/basic/transactions.html>
- **pgvector / pgvector-python** (PostgreSQL extension and `register_vector`
  per-connection setup that the pool's `configure` callback runs):
  <https://github.com/pgvector/pgvector> and
  <https://github.com/pgvector/pgvector-python>
