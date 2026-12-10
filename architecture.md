# takos-agent-engine Architecture

Technical specification of the `takos-agent-engine` Rust library crate.

## 1. Purpose & Design Principles

`takos-agent-engine` is a stateless, library-first Rust runtime for building stateful LLM agents.

- **Library-first**: Exposes `lib.rs` with low-level (`ExecutionGraph`, `GraphRunner`) and high-level (`run_turn`, `run_turn_with_options`, `resume_loop`, `recover_interrupted_loop_with_options`, `run_maintenance_pass`) APIs. Binary wiring belongs exclusively in `examples/` or embedding applications.
- **Stateless core**: Holds zero internal session or memory state. All persistence is injected through `NodeRepository`, `VectorIndex`, `GraphRepository`, and `LoopStateRepository`.
- **Append-friendly, fenced persistence**: Primary events are appended as `RawNode`s and structured knowledge as `AbstractNode`s. Side effects carry deterministic `operation_key` values (`loop:{loop_id}:user_input`, `loop:{loop_id}:tool:{round}:{index}:{name}`, `loop:{loop_id}:assistant_output`, and digest-derived distillation keys) recorded as first-writer-wins durable receipts.

## 2. Module Layout

```text
src/
  lib.rs
  config.rs
  error.rs
  ids.rs
  test_support.rs
  domain/
  engine/
    mod.rs
    execution_graph.rs
    graph_spec.rs
    nodes.rs
    session_engine.rs
    context_assembler.rs
  memory/
  storage/
    object_store/
  model/
  tools/
examples/
  demo.rs
  object_demo.rs
  common/support.rs
```

## 3. Execution Graph

The default `ExecutionProfile::MemoryAware` graph runs a bounded 14-node pipeline:

```text
ingest_user_input
  -> load_session_view
  -> build_activation_query
  -> activate_memory
  -> assemble_context
  -> run_model
       ├─ (no tool calls) -> persist_assistant_output
       └─ (tool calls) -> execute_tools
                            -> build_followup_activation_query
                            -> reactivate_memory
                            -> reassemble_context
                            -> run_model_after_tools
                            -> (rounds < max_tool_rounds ? execute_tools : persist_assistant_output)
  -> persist_assistant_output
  -> mark_session_overflow
  -> distill_current_loop
  -> finish
```

`ExecutionProfile::ExternalContext` uses a streamlined 5-node graph (`assemble_context` -> `run_model` <-> `execute_tools` -> `finish`) when the embedding host owns conversation history and long-term memory.

## 4. Domain Models

### RawNode
Primary immutable record (`UserUtterance`, `AssistantUtterance`, `ToolResult`, `Note`, `Event`) serving as both session history and raw long-term memory. Tracks `distillation_state`, `was_pushed_out_of_session`, `importance` (`0.0..=1.0`), and optional `operation_key`.

### AbstractNode
Structured knowledge distilled from `RawNode`s. Contains a title, summary, entity-relation graph fragment with raw provenance references, `session_id`, `abstraction_level`, `confidence`, `importance`, and `operation_key`. Indexed for both vector search and bounded graph traversal.

### LoopState & LoopStatus
Serializable execution checkpoint (`Running`, `Paused`, `Finished`, `Cancelled`, `TimedOut`, `Failed`) storing `checkpoint_version`, profile-specific `graph_id`, `session_id`, `loop_id`, step/round counters, active window decisions, and full `ExecutionState` JSON.

- `resume_loop` resumes only `LoopStatus::Paused` checkpoints and rejects schema, `graph_id`, `session_id`, or `loop_id` mismatches as `RecoveryUnsafe`.
- `recover_interrupted_loop_with_options` handles crashed `Running` checkpoints explicitly: it never resends model requests automatically and only replays pending tool calls where `ToolExecutor::recovery_is_idempotent` returns `true` using the original `idempotency_key`.

## 5. Storage Abstractions & File Object Backend

The four core storage traits are `NodeRepository`, `VectorIndex`, `GraphRepository`, and `LoopStateRepository`.

The bundled durable single-host object backend stores canonical JSON objects alongside materialized per-session and per-day indexes:

```text
store.json                                  # format_version and metadata
.store.lock                                 # OS advisory lock (paired with in-process mutex)
raw/{id}.json                               # RawNode objects
abstract/{id}.json                          # AbstractNode objects
embeddings/{raw,abstract}/{id}.json         # Vector embeddings
graph/{id}.json                             # Relation graphs
checkpoints/{session}--{loop}.json          # LoopState checkpoints
journal/current.json                        # Write-ahead journal for atomic multi-object commits
receipts/{raw,abstract}_operation/{hash}.json
claims/distillation/{session}--{loop}.json  # Distillation lease/fence
quarantine/                                 # Corrupted regular objects
indexes/
  session/{session_id}.json
  loop/{loop_id}.json
  timeline/raw/{YYYYMMDD}.json
  backlog/{undistilled_raw,pushed_undistilled_raw}.json
  vector/{raw,abstract}/{session_id}.json
```

Guarantees and limits:
- Every raw/abstract commit and lifecycle batch writes a WAL entry first; reopening replays incomplete mutations idempotently and verifies/rebuilds indexes from canonical objects.
- Rejects symlinks and path escapes outside the store root.
- Quarantines corrupted regular objects; fails closed on a corrupted WAL so unapplied mutations are never silently dropped.
- Designed for a single filesystem root; multi-host deployments must provide distributed transactional/fenced implementations of the repository traits.

## 6. Memory Activation, Context Budgeting & Distillation

- **Activation**: Combines semantic cosine similarity, importance bias, time decay (`0.015/day`), and an overflow bonus (`+0.12`) with relaxed similarity thresholds (`0.72` -> `0.63`) for undistilled raw nodes pushed out of the session window. Raw and abstract pools are balanced by `target_ratio`.
- **Context Assembly**: Allocates `total_tokens` into `reserve_system`, `reserve_tools`, `reserve_working`, and splits the remainder between recent session nodes and activated memory. Tool-call/tool-result exchanges are kept atomic during history trimming.
- **Exploration Tools**: `semantic_search_memory`, `graph_search_memory`, `provenance_lookup`, and `timeline_search` clamp all limits to `EngineConfig` ceilings and override any model-supplied session ID with the active `session_id`.
- **Distillation & Maintenance**: Acquires a `(session_id, loop_id)` distillation lease/fence containing the input raw-ID digest before committing `AbstractNode`s and marking inputs `Distilled`. `run_maintenance_pass` processes undistilled overflow backlogs in bounded batches.

## 7. Runtime Safety, Cancellation & Observability

- **Budgets**: Enforces hard limits for `max_graph_steps` (64), `max_tool_rounds` (8), `max_tool_calls_per_round` (16), `max_session_nodes` (512), `max_loop_nodes` (256), `max_tool_argument_bytes` (256 KiB), `max_tool_result_bytes` (1 MiB), and per-class timeouts (`Standard`, `ToolExecution`, `Distillation`). Runtime overrides cannot exceed `EngineConfig` ceilings.
- **Tool execution**: Adjacent read-only calls run in parallel; side-effecting (and unclassified) calls run sequentially as barriers. Read-only timeouts surface as model-visible tool errors; post-dispatch side-effecting timeouts or cancellations halt the run with `EngineError::ToolOutcomeIndeterminate`.
- **Observability**: Emits `tracing` spans carrying `session_id`, `loop_id`, current node ID, graph step count, tool round count, and maintenance batch metadata.
