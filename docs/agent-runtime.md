# Agent Runtime Integration Contract

Integration boundaries for Rust services embedding `takos-agent-engine`.

> Note: Takos itself runs its production agent loop natively in pure JavaScript/TypeScript inside the Worker runtime (`takos/src/worker/application/services/agent/`). The legacy Rust container wrapper (`takos/containers/agent/`) has been retired.

## Authority Boundaries

When a host control plane embeds `takos-agent-engine` as a run-scoped executor:

- **Host control plane owns durable product state**:
  - Conversation threads, messages, summaries, explicit memory, and retrieval indexes
  - Run lifecycle, lease management, cancellation, usage accounting, and event streams
  - Skill catalogs, tool policy enforcement, external MCP discovery, and tool authorization
- **Embedded `takos-agent-engine` owns bounded loop execution**:
  - Graph step and tool-round budget enforcement
  - Provider-neutral transcript assembly and native `tool_call_id` correlation
  - Execution-kind classification (read-only parallelization vs. side-effecting sequential barriers)
  - Optional run-scoped checkpointing (`LoopStateRepository`)

Do not treat ephemeral worker disks or in-memory state as durable recovery authority. Host applications managing their own history should pass `ExecutionProfile::ExternalContext` so the engine executes the streamlined 5-node model/tool loop without duplicating host history into local raw/abstract memory stores.

## Tool & Idempotency Contract

1. **Tool catalog**: The host owns the authoritative tool list, authorization checks, and side-effect classification (`ToolExecutor::execution_kind`). Unclassified calls default to side-effecting.
2. **Idempotency propagation**: `ToolExecutor::execute_with_context` provides `session_id`, `loop_id`, a deterministic `idempotency_key`, timeout, and `CancellationToken`. Side-effecting executors must propagate `idempotency_key` to their durable storage/API fence and cancel child requests when signaled.
3. **Indeterminate outcomes**: Read-only timeouts may return structured tool errors to the model. Post-dispatch timeouts or cancellations of side-effecting calls return `EngineError::ToolOutcomeIndeterminate` with the `idempotency_key` so the host never guesses or blindly retries unknown mutations.
4. **Payload bounds**: Tool results are bounded by `max_tool_result_bytes` and `context_budget.reserve_tools`. Persist large outputs externally as durable artifacts and return compact previews/references to the engine.

## Transcript & Correlation Protocol

- Canonical tool calls use the flat `{ id, name, arguments }` representation.
- Provider adapters must preserve exact `tool_call_id` values across assistant calls, tool execution events, and tool-result messages.
- Context trimming treats each assistant tool-call message and its matching tool-result messages as an indivisible group so orphaned tool exchanges are never sent to an LLM provider.

## Verification Commands

```bash
cargo fmt --all --check
cargo check --locked --lib --no-default-features
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked --all-targets --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --all-features
cargo +1.85.0 check --locked --all-targets --all-features
```
