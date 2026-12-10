# takos-agent-engine

A stateless, library-first Rust agent execution engine with unified session history and long-term two-tier graph memory.

`takos-agent-engine` is a reusable library crate, not a standalone service. All storage, LLM inference, embedding, and tool execution backends are injected through traits. Takos itself runs its agent loop natively in pure JavaScript/TypeScript inside the Worker runtime (`takos/src/worker/application/services/agent/`); this repository is maintained as an independent Rust library crate for Rust services embedding an agent loop.

## Key Capabilities

- **Two-tier memory**: Stores utterances, tool outputs, and events as `RawNode` primary records and distills them into structured `AbstractNode` knowledge graph fragments with raw provenance links.
- **Overflow-preserving context management**: Records pushed out of the active session context window are marked for relaxed reactivation and background distillation instead of being discarded.
- **Bounded graph runtime**: Executes declarative `ExecutionGraph` workflows with hard ceilings on graph steps, tool rounds, tool calls per round, payload sizes, and per-node timeouts.
- **Checkpointing & explicit recovery**: Saves `LoopState` checkpoints before side-effect boundaries, supports resuming `LoopStatus::Paused` runs via `resume_loop`, and requires explicit idempotent recovery (`recover_interrupted_loop_with_options`) for interrupted runs.
- **Side-effect safety**: Distinguishes read-only from side-effecting tool calls, propagates stable idempotency keys, and stops with `EngineError::ToolOutcomeIndeterminate` if a side-effecting call times out or is cancelled after dispatch.
- **Session-scoped memory tools**: Includes four typed memory exploration tools (`semantic_search_memory`, `graph_search_memory`, `provenance_lookup`, `timeline_search`) that strictly enforce the current `session_id`.

## Installation

The crate is `publish = false` (not published to crates.io). Pin it by Git revision (MSRV: Rust 1.85):

```toml
[dependencies]
takos-agent-engine = { git = "https://github.com/takos-inc/takos-agent-engine", rev = "<commit-sha>", features = ["openai-embeddings"] }
```

Optional Cargo features:

- `openai-embeddings`: Enables `OpenAiCompatibleEmbedder` for OpenAI-compatible embedding endpoints (`Debug` output redacts API keys as `[REDACTED]`).

## Quickstart

Build and run the included examples:

```bash
cargo build
cargo run --example demo
cargo run --example object_demo
```

The high-level entry points are `run_turn`, `run_turn_with_options`, `resume_loop`, `recover_interrupted_loop_with_options`, and `run_maintenance_pass`.

### Execution Profiles

- `ExecutionProfile::MemoryAware` (default): 14-node graph that ingests utterances as `RawNode`s, loads session views, activates memory, assembles budgeted context, executes model/tool rounds, marks session overflow, and distills the completed loop.
- `ExecutionProfile::ExternalContext`: Lightweight 5-node model/tool loop for host applications that manage their own conversation history and memory externally.

```rust
use takos_agent_engine::{ExecutionProfile, RunOptions};

let options = RunOptions {
    execution_profile: ExecutionProfile::ExternalContext,
    conversation_history: host_owned_history,
    ..RunOptions::default()
};
```

Both profiles enforce identical graph-step limits, tool-round caps, timeouts, cancellation handling, native tool-call ID correlation, and bounded transcript truncation.

### Configuration

`EngineConfig` loads from TOML and validates all budgets and thresholds fail-closed via `EngineConfig::validate()`:

```toml
system_prompt = "You are a helpful agent."

[memory.activation]
top_k_total = 20
use_time_decay = true
overflow_raw_threshold_relaxation = true

[memory.activation.target_ratio]
raw = 1
abstract = 1

[memory.retrieval.similarity_threshold]
raw = 0.72
abstract = 0.74

[memory.retrieval]
relaxed_threshold_for_pushed_raw = 0.63

[context_budget]
total_tokens = 64000
reserve_system = 4000
reserve_tools = 12000
reserve_working = 8000
session_ratio = 0.5
memory_ratio = 0.5

[tools]
memory_search = true
graph_search = true
provenance_lookup = true
timeline_search = true
max_memory_search_top_k = 32
max_graph_search_depth = 4
max_graph_search_hits = 128
max_provenance_raw_nodes = 128
max_timeline_search_limit = 100
max_tool_argument_bytes = 262144
max_tool_result_bytes = 1048576

[runtime]
max_graph_steps = 64
max_tool_rounds = 8
node_timeout_ms = 10000
model_timeout_ms = 60000
tool_timeout_ms = 30000
distillation_timeout_ms = 15000
maintenance_batch_size = 32
max_tool_calls_per_round = 16
max_session_nodes = 512
max_loop_nodes = 256
```

### Custom Graphs

Implement `GraphNode` and execute custom workflows directly with `GraphRunner`:

```rust
use std::sync::Arc;

let mut graph = ExecutionGraph::new("my_start_node");
graph.add_node(Arc::new(MyCustomNode));
graph.add_node(Arc::new(AnotherNode));
graph.add_edge("my_start_node", DEFAULT_EDGE, "another_node");

let runner = GraphRunner::new(Arc::new(graph));
let result = runner.run(state, config, deps, options).await?;
```

## Trait Injection & Storage

All external capabilities are injected through traits: `ModelRunner`, `Embedder`, `ToolExecutor`, `Distiller`, `ScoringPolicy`, `TokenEstimator`, `NodeRepository`, `VectorIndex`, `GraphRepository`, and `LoopStateRepository`.

The `storage` module exports a durable single-host file-backed object store (`FileObjectStore`, `ObjectNodeRepository`, `ObjectVectorIndex`, `ObjectGraphRepository`, `ObjectLoopStateRepository`) featuring write-ahead journaling, operation-key receipts, OS advisory locking (`.store.lock`), symlink rejection, quarantine for corrupted objects, and materialized per-session/per-day indexes. For multi-host deployments, implement the repository traits against a distributed transactional store.

## Development & Verification

```bash
bun run check
```

Or run the Cargo checks directly:

```bash
cargo fmt --all --check
cargo check --locked --lib --no-default-features
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked --all-targets --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --all-features
cargo +1.85.0 check --locked --all-targets --all-features
```

## Documentation

- [`architecture.md`](architecture.md) — Internal design, domain models, storage layout, and runtime guarantees
- [`docs/agent-runtime.md`](docs/agent-runtime.md) — Embedding contract and runtime trust boundaries
- [`SECURITY.md`](SECURITY.md) — Vulnerability reporting policy

## License

MIT License.
