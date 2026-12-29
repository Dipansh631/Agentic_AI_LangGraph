# Production-Grade Stateful AI Chatbot with LangGraph

A production-grade, stateful AI chatbot built in Python using **LangGraph** that solves LLM statelessness, context-window overflow, and cross-thread personalization—packaged with a reproducible **Docker** and **Docker Compose** deployment.

---

## 1. Core Architecture & Persistence

* **Stateless Inference Model:** Treat the LLM strictly as a stateless inference function; manage all continuity externally.
* **Short-Term Memory (Thread-Scoped):** Implement a persistent PostgreSQL checkpointer (`PostgresSaver`) keyed by `thread_id`. Never use `InMemorySaver` in production.
* **Long-Term Memory (User-Scoped):** Implement a persistent store (`PostgresStore` or Redis-backed store) organized with tuple namespaces, such as:
  * `("users", user_id, "profile")`
  * `("users", user_id, "preferences")`
* **Memory Categories:** Support **episodic**, **semantic**, and **procedural** memory categories with explicit metadata and scope tagging so durable facts survive restarts and thread switches.

---

## 2. Containerization & Infrastructure (Docker)

* **Multi-Stage `Dockerfile`:** Configure the Python chatbot service with:
  * Non-root user execution
  * Pinned dependencies
  * Clean healthcheck
  * Proper `PYTHONPATH` setup
* **`docker-compose.yml` Orchestration:**
  * `postgres`: Configured with a named volume for durable storage, healthchecks, and environment-backed credentials via `.env`.
  * `redis` *(optional)*: Included if using Redis-backed long-term memory or caching.
  * `app`: LangGraph chatbot service depending on the `postgres` healthcheck, mounting only non-secret config in development and reading secrets from environment variables or Docker secrets.
* **Database Initialization:** Include idempotent `setup()` initialization handling for `PostgresSaver` and `PostgresStore` tables on startup (or via an init/migration step).
* **Operations (`Makefile` / CLI):** Provide commands for building/starting, viewing logs, and tearing down the stack:

```bash
# Build and start all services in detached mode
docker compose up -d --build

# Follow application and database logs
docker compose logs -f

# Stop and remove containers (preserves named volumes)
docker compose down
```

---

## 3. Context Window & Overflow Management

* **Explicit Token Budget:** Enforce an input token budget well below the model's maximum context window.
* **Hybrid Overflow Strategy:**
  * **Trimming:** Bound recent messages kept in the active window.
  * **Deletion:** Use `RemoveMessage` to drop superseded messages from graph state history.
  * **Incremental Summarization:** Merge the existing `summary` state with evicted messages and attach the updated rolling summary as a system message.
* **Archival Separation:** Keep raw archival and audit logs outside the live LLM prompt buffer.

---

## 4. Memory Lifecycle (`Create -> Store -> Retrieve -> Inject`)

1. **Extraction & Deduplication:**
   * Run a dedicated extractor LLM with structured Pydantic output:
     * `MemoryDecision`: `should_write: bool`, `memories: list[MemoryItem]`
     * `MemoryItem`: `text: str`, `is_new: bool`
   * Compare candidate memories against existing user memories.
   * Store only atomic, stable, user-stated facts when `is_new` is `True`; ignore transient noise.
2. **Selective Retrieval:**
   * Query memories by namespace combined with semantic search (embeddings with a top-`k` limit) instead of dumping the entire store into every turn.
3. **Injection:**
   * Never expose the raw store directly to the model.
   * Inject only the retrieved memories and the rolling summary into the short-term prompt context prior to model invocation.

---

## 5. Graph Workflow & Behavior Contract

* **Graph State & Injection:** Wire the LangGraph workflow with:
  * Explicit state: `messages`, `summary`
  * `RunnableConfig`: `thread_id`, `user_id`
  * Injected `store`
* **Execution Flow:**

```text
START -> remember (extract / deduplicate / write) -> chat (retrieve / inject / trim-or-summarize / respond) -> END
```

*(Note: The `remember` step can run asynchronously/post-turn if latency constraints require it.)*

* **Response Grounding:** Ground responses naturally in retrieved user memories (name, preferences, active projects, tone) without fabricating unstated facts.
* **Deterministic Verification Tests (Containerized):**
  * **Restart-Persistence Test:** Restart both `app` and `postgres` containers and verify that `thread_id` checkpoints and user memories remain intact.
  * **Duplicate-Message Idempotency Test:** Send repeated/duplicate inputs and verify no duplicate long-term memory entries are created.