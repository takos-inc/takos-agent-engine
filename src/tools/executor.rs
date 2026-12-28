use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::future::Future;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

use crate::config::ToolsConfig;
use crate::error::{EngineError, Result};
use crate::ids::{LoopId, SessionId};
use crate::model::runner::ToolCallRequest;

use super::memory_tools::{
    GraphSearchParams, MemorySearchParams, MemoryToolBounds, MemoryTools, ProvenanceLookupParams,
    TimelineSearchParams,
};

tokio::task_local! {
    static ACTIVE_TOOLS_CONFIG: ToolsConfig;
}

pub(crate) async fn scope_active_tools_config<F>(tools_config: ToolsConfig, future: F) -> F::Output
where
    F: Future,
{
    ACTIVE_TOOLS_CONFIG.scope(tools_config, future).await
}

fn active_tools_config() -> Option<ToolsConfig> {
    ACTIVE_TOOLS_CONFIG.try_with(Clone::clone).ok()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallResult {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    pub name: String,
    pub content: serde_json::Value,
    pub summary: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolExecutionKind {
    /// Safe to overlap with adjacent read-only calls from the same model turn.
    ReadOnly,
    /// Must run alone and in provider order.
    SideEffecting,
}

/// Stable execution identity supplied to every tool invocation.
///
/// Side-effecting executors must forward `idempotency_key` to their durable
/// boundary and should observe `cancellation_token` when they own a child
/// process or request. The key is identical when an explicitly-safe recovery
/// retries the same checkpoint.
#[derive(Clone)]
pub struct ToolExecutionContext {
    pub session_id: SessionId,
    pub loop_id: LoopId,
    pub idempotency_key: String,
    pub timeout: Duration,
    /// Maximum serialized result envelope accepted by the engine.
    ///
    /// Remote/process executors should enforce this before materializing a
    /// `serde_json::Value` in this process, returning an artifact reference and
    /// bounded preview when the complete result is larger.
    pub max_result_bytes: usize,
    pub cancellation_token: Option<CancellationToken>,
}

impl std::fmt::Debug for ToolExecutionContext {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ToolExecutionContext")
            .field("session_id", &self.session_id)
            .field("loop_id", &self.loop_id)
            .field("idempotency_key", &self.idempotency_key)
            .field("timeout", &self.timeout)
            .field("max_result_bytes", &self.max_result_bytes)
            .field(
                "cancellation_requested",
                &self
                    .cancellation_token
                    .as_ref()
                    .is_some_and(CancellationToken::is_cancelled),
            )
            .finish()
    }
}

#[async_trait]
pub trait ToolExecutor: Send + Sync {
    /// Fail closed: executors must explicitly classify calls as read-only
    /// before the engine will overlap them.
    fn execution_kind(&self, _call: &ToolCallRequest) -> ToolExecutionKind {
        ToolExecutionKind::SideEffecting
    }

    /// Whether a `Running` checkpoint may safely invoke this call again with
    /// the same [`ToolExecutionContext::idempotency_key`]. Read-only calls are
    /// safe by definition; side-effecting executors must opt in only after
    /// their remote boundary durably fences that key.
    fn recovery_is_idempotent(&self, call: &ToolCallRequest) -> bool {
        self.execution_kind(call) == ToolExecutionKind::ReadOnly
    }

    async fn execute(&self, call: ToolCallRequest) -> Result<ToolCallResult>;

    /// Context-aware execution path. Existing executors remain source
    /// compatible through the default delegation, while production executors
    /// can override this to propagate idempotency and cancellation.
    async fn execute_with_context(
        &self,
        _context: ToolExecutionContext,
        call: ToolCallRequest,
    ) -> Result<ToolCallResult> {
        self.execute(call).await
    }
}

pub struct DefaultToolExecutor {
    memory_tools: MemoryTools,
    tools_config: Option<ToolsConfig>,
}

impl DefaultToolExecutor {
    #[must_use]
    pub const fn new(memory_tools: MemoryTools) -> Self {
        Self {
            memory_tools,
            tools_config: None,
        }
    }

    #[must_use]
    pub const fn with_config(memory_tools: MemoryTools, tools_config: ToolsConfig) -> Self {
        Self {
            memory_tools,
            tools_config: Some(tools_config),
        }
    }

    fn effective_tools_config(&self) -> ToolsConfig {
        self.tools_config
            .clone()
            .or_else(active_tools_config)
            .unwrap_or_default()
    }
}

fn ensure_tool_enabled(enabled: bool, tool_name: &str) -> Result<()> {
    if enabled {
        Ok(())
    } else {
        Err(EngineError::Tool(format!(
            "tool {tool_name} is disabled by config"
        )))
    }
}

#[async_trait]
impl ToolExecutor for DefaultToolExecutor {
    fn execution_kind(&self, _call: &ToolCallRequest) -> ToolExecutionKind {
        ToolExecutionKind::ReadOnly
    }

    async fn execute(&self, call: ToolCallRequest) -> Result<ToolCallResult> {
        Err(EngineError::Tool(format!(
            "DefaultToolExecutor::execute requires an authoritative ToolExecutionContext for tool {}; call execute_with_context instead",
            call.name
        )))
    }

    async fn execute_with_context(
        &self,
        context: ToolExecutionContext,
        call: ToolCallRequest,
    ) -> Result<ToolCallResult> {
        if context
            .cancellation_token
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
        {
            return Err(EngineError::Cancelled);
        }

        let tools_config = self.effective_tools_config();
        let bounds = MemoryToolBounds::from(&tools_config);
        let session_id = context.session_id.to_string();
        let tool_call_id = call.id.clone();

        match call.name.as_str() {
            "semantic_search_memory" => {
                ensure_tool_enabled(tools_config.memory_search, &call.name)?;
                let mut params: MemorySearchParams = serde_json::from_value(call.arguments)
                    .map_err(|err| {
                        EngineError::Tool(format!("invalid semantic search args: {err}"))
                    })?;
                params.top_k = bounds.clamp_memory_search_top_k(params.top_k);
                params.session_id = Some(session_id);
                let result = self.memory_tools.semantic_search(params).await?;
                let summary = format!(
                    "semantic_search_memory raw_hits={} abstract_hits={}",
                    result.raw_hits.len(),
                    result.abstract_hits.len()
                );
                Ok(ToolCallResult {
                    tool_call_id,
                    name: call.name,
                    content: serde_json::to_value(&result).map_err(|err| {
                        EngineError::Tool(format!("failed to serialize result: {err}"))
                    })?,
                    summary,
                })
            }
            "graph_search_memory" => {
                ensure_tool_enabled(tools_config.graph_search, &call.name)?;
                let mut params: GraphSearchParams = serde_json::from_value(call.arguments)
                    .map_err(|err| {
                        EngineError::Tool(format!("invalid graph search args: {err}"))
                    })?;
                params.max_depth = bounds.clamp_graph_search_depth(params.max_depth);
                params.max_hits = bounds.clamp_graph_search_hits(params.max_hits);
                params.session_id = Some(session_id);
                let result = self.memory_tools.graph_search(params).await?;
                let summary = format!("graph_search_memory hits={}", result.hits.len());
                Ok(ToolCallResult {
                    tool_call_id,
                    name: call.name,
                    content: serde_json::to_value(&result).map_err(|err| {
                        EngineError::Tool(format!("failed to serialize result: {err}"))
                    })?,
                    summary,
                })
            }
            "provenance_lookup" => {
                ensure_tool_enabled(tools_config.provenance_lookup, &call.name)?;
                let mut params: ProvenanceLookupParams = serde_json::from_value(call.arguments)
                    .map_err(|err| EngineError::Tool(format!("invalid provenance args: {err}")))?;
                params.limit = bounds.clamp_provenance_raw_nodes(params.limit);
                params.session_id = Some(session_id);
                let result = self.memory_tools.provenance_lookup(params).await?;
                let summary = format!("provenance_lookup raw_nodes={}", result.raw_nodes.len());
                Ok(ToolCallResult {
                    tool_call_id,
                    name: call.name,
                    content: serde_json::to_value(&result).map_err(|err| {
                        EngineError::Tool(format!("failed to serialize result: {err}"))
                    })?,
                    summary,
                })
            }
            "timeline_search" => {
                ensure_tool_enabled(tools_config.timeline_search, &call.name)?;
                let mut params: TimelineSearchParams = serde_json::from_value(call.arguments)
                    .map_err(|err| EngineError::Tool(format!("invalid timeline args: {err}")))?;
                params.limit = bounds.clamp_timeline_search_limit(params.limit);
                params.session_id = Some(session_id);
                let result = self.memory_tools.timeline_search(params).await?;
                let summary = format!("timeline_search raw_nodes={}", result.raw_nodes.len());
                Ok(ToolCallResult {
                    tool_call_id,
                    name: call.name,
                    content: serde_json::to_value(&result).map_err(|err| {
                        EngineError::Tool(format!("failed to serialize result: {err}"))
                    })?,
                    summary,
                })
            }
            other => Err(EngineError::Tool(format!("unknown tool: {other}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::domain::{
        AbstractNode, AbstractNodeMetadata, GraphFragment, RawNode, RawNodeKind, References,
    };
    use crate::model::Embedder;
    use crate::storage::{
        GraphRepository, InMemoryGraphRepository, InMemoryNodeRepository, InMemoryVectorIndex,
        NodeRepository, VectorIndex,
    };
    use crate::test_support::TestHashEmbedder;
    use crate::tools::memory_tools::{
        GraphSearchResult, MemorySearchResult, ProvenanceLookupResult, TimelineSearchResult,
    };

    struct ExecutorHarness {
        executor: DefaultToolExecutor,
        repo: Arc<InMemoryNodeRepository>,
        vector: Arc<InMemoryVectorIndex>,
        graph: Arc<InMemoryGraphRepository>,
        embedder: TestHashEmbedder,
    }

    fn setup(config: Option<ToolsConfig>) -> ExecutorHarness {
        let repo = Arc::new(InMemoryNodeRepository::default());
        let vector = Arc::new(InMemoryVectorIndex::default());
        let graph = Arc::new(InMemoryGraphRepository::default());
        let embedder = TestHashEmbedder::default();
        let memory_tools = MemoryTools::new(
            repo.clone() as Arc<dyn NodeRepository>,
            vector.clone() as Arc<dyn VectorIndex>,
            graph.clone() as Arc<dyn GraphRepository>,
            Arc::new(embedder.clone()) as Arc<dyn Embedder>,
        );
        let executor = match config {
            Some(tools_config) => DefaultToolExecutor::with_config(memory_tools, tools_config),
            None => DefaultToolExecutor::new(memory_tools),
        };
        ExecutorHarness {
            executor,
            repo,
            vector,
            graph,
            embedder,
        }
    }

    fn test_context(session_id: SessionId) -> ToolExecutionContext {
        ToolExecutionContext {
            session_id,
            loop_id: LoopId::new(),
            idempotency_key: "test-key".to_string(),
            timeout: Duration::from_secs(5),
            max_result_bytes: 64 * 1024,
            cancellation_token: None,
        }
    }

    #[tokio::test]
    async fn context_free_execute_fails_closed() {
        let h = setup(None);
        let err = h
            .executor
            .execute(ToolCallRequest {
                id: Some("call-1".to_string()),
                name: "timeline_search".to_string(),
                arguments: serde_json::json!({}),
            })
            .await
            .expect_err("context-free execute must fail closed");
        assert!(matches!(err, EngineError::Tool(msg) if msg.contains("execute_with_context")));
    }

    #[tokio::test]
    async fn execute_with_context_isolates_all_memory_tools_to_context_session() -> Result<()> {
        let h = setup(None);
        let session_a = SessionId::new();
        let session_b = SessionId::new();

        let raw_a = RawNode::text(
            RawNodeKind::UserUtterance,
            Some(session_a),
            None,
            "user",
            "session-a confidential secret",
            0.9,
            Vec::new(),
        );
        let raw_b = RawNode::text(
            RawNodeKind::UserUtterance,
            Some(session_b),
            None,
            "user",
            "session-b normal note",
            0.9,
            Vec::new(),
        );
        h.repo.insert_raw(raw_a.clone()).await?;
        h.repo.insert_raw(raw_b.clone()).await?;

        let emb_a = h
            .embedder
            .embed_text("session-a confidential secret")
            .await?;
        let emb_b = h.embedder.embed_text("session-b normal note").await?;
        h.vector
            .index_raw_with_session(raw_a.id, emb_a, Some(session_a))
            .await?;
        h.vector
            .index_raw_with_session(raw_b.id, emb_b, Some(session_b))
            .await?;

        let mut abs_a = AbstractNode::new(
            "secret-a",
            "session-a confidential abstract",
            References {
                raw_node_ids: vec![raw_a.id],
                abstract_node_ids: Vec::new(),
            },
            GraphFragment::default(),
            AbstractNodeMetadata::default(),
        );
        abs_a.session_id = Some(session_a);
        h.repo.insert_abstract(abs_a.clone()).await?;
        h.graph.index_abstract(&abs_a).await?;

        let mut abs_b = AbstractNode::new(
            "note-b",
            "session-b own abstract",
            References {
                raw_node_ids: vec![raw_b.id],
                abstract_node_ids: Vec::new(),
            },
            GraphFragment::default(),
            AbstractNodeMetadata::default(),
        );
        abs_b.session_id = Some(session_b);
        h.repo.insert_abstract(abs_b.clone()).await?;
        h.graph.index_abstract(&abs_b).await?;

        // 1. timeline_search: omitted or foreign session_id must only return session_b.
        for args in [
            serde_json::json!({ "limit": 50 }),
            serde_json::json!({ "session_id": session_a.to_string(), "limit": 50 }),
        ] {
            let result = h
                .executor
                .execute_with_context(
                    test_context(session_b),
                    ToolCallRequest {
                        id: Some("timeline".to_string()),
                        name: "timeline_search".to_string(),
                        arguments: args,
                    },
                )
                .await?;
            let parsed: TimelineSearchResult = serde_json::from_value(result.content).unwrap();
            assert_eq!(parsed.raw_nodes.len(), 1);
            assert_eq!(parsed.raw_nodes[0].id, raw_b.id);
        }

        // 2. semantic_search_memory: foreign session_id must not expose session_a;
        //    omitted session_id must match session_b's own memory.
        let attack_semantic = h
            .executor
            .execute_with_context(
                test_context(session_b),
                ToolCallRequest {
                    id: Some("sem-attack".to_string()),
                    name: "semantic_search_memory".to_string(),
                    arguments: serde_json::json!({
                        "query": "session-a confidential secret",
                        "target": "raw",
                        "top_k": 10,
                        "session_id": session_a.to_string(),
                    }),
                },
            )
            .await?;
        let parsed_attack: MemorySearchResult =
            serde_json::from_value(attack_semantic.content).unwrap();
        assert!(
            parsed_attack
                .raw_hits
                .iter()
                .all(|hit| hit.node.session_id == Some(session_b)),
            "foreign session_id must never return session_a nodes"
        );

        let own_semantic = h
            .executor
            .execute_with_context(
                test_context(session_b),
                ToolCallRequest {
                    id: Some("sem-own".to_string()),
                    name: "semantic_search_memory".to_string(),
                    arguments: serde_json::json!({
                        "query": "session-b normal note",
                        "target": "raw",
                        "top_k": 5,
                    }),
                },
            )
            .await?;
        let parsed_own: MemorySearchResult = serde_json::from_value(own_semantic.content).unwrap();
        assert_eq!(parsed_own.raw_hits.len(), 1);
        assert_eq!(parsed_own.raw_hits[0].node.id, raw_b.id);

        // 3. graph_search_memory: omitted or foreign session_id cannot traverse session_a,
        //    while session_b's own node succeeds.
        for args in [
            serde_json::json!({ "start_node_id": abs_a.id.to_string(), "max_depth": 2 }),
            serde_json::json!({
                "start_node_id": abs_a.id.to_string(),
                "max_depth": 2,
                "session_id": session_a.to_string(),
            }),
        ] {
            let err = h
                .executor
                .execute_with_context(
                    test_context(session_b),
                    ToolCallRequest {
                        id: Some("graph-attack".to_string()),
                        name: "graph_search_memory".to_string(),
                        arguments: args,
                    },
                )
                .await
                .expect_err("foreign abstract node must be rejected");
            assert!(matches!(err, EngineError::Tool(_)));
        }

        let own_graph = h
            .executor
            .execute_with_context(
                test_context(session_b),
                ToolCallRequest {
                    id: Some("graph-own".to_string()),
                    name: "graph_search_memory".to_string(),
                    arguments: serde_json::json!({
                        "start_node_id": abs_b.id.to_string(),
                        "max_depth": 1,
                    }),
                },
            )
            .await?;
        let parsed_graph: GraphSearchResult = serde_json::from_value(own_graph.content).unwrap();
        assert_eq!(parsed_graph.hits.len(), 1);
        assert_eq!(parsed_graph.hits[0].node.id, abs_b.id);

        // 4. provenance_lookup: omitted or foreign session_id cannot read session_a,
        //    while session_b's own node succeeds.
        for args in [
            serde_json::json!({ "abstract_node_id": abs_a.id.to_string(), "limit": 8 }),
            serde_json::json!({
                "abstract_node_id": abs_a.id.to_string(),
                "limit": 8,
                "session_id": session_a.to_string(),
            }),
        ] {
            let err = h
                .executor
                .execute_with_context(
                    test_context(session_b),
                    ToolCallRequest {
                        id: Some("prov-attack".to_string()),
                        name: "provenance_lookup".to_string(),
                        arguments: args,
                    },
                )
                .await
                .expect_err("foreign provenance lookup must be rejected");
            assert!(matches!(err, EngineError::Tool(_)));
        }

        let own_prov = h
            .executor
            .execute_with_context(
                test_context(session_b),
                ToolCallRequest {
                    id: Some("prov-own".to_string()),
                    name: "provenance_lookup".to_string(),
                    arguments: serde_json::json!({
                        "abstract_node_id": abs_b.id.to_string(),
                        "limit": 8,
                    }),
                },
            )
            .await?;
        let parsed_prov: ProvenanceLookupResult = serde_json::from_value(own_prov.content).unwrap();
        assert_eq!(parsed_prov.abstract_node.id, abs_b.id);
        assert_eq!(parsed_prov.raw_nodes.len(), 1);
        assert_eq!(parsed_prov.raw_nodes[0].id, raw_b.id);

        Ok(())
    }

    #[tokio::test]
    async fn execute_with_context_enforces_config_bounds_and_disable_flags() -> Result<()> {
        let session = SessionId::new();
        let h = setup(Some(ToolsConfig {
            memory_search: false,
            max_timeline_search_limit: 2,
            ..ToolsConfig::default()
        }));

        for index in 0..5 {
            let node = RawNode::text(
                RawNodeKind::UserUtterance,
                Some(session),
                None,
                "user",
                format!("msg-{index}"),
                0.5,
                Vec::new(),
            );
            h.repo.insert_raw(node).await?;
        }

        let disabled = h
            .executor
            .execute_with_context(
                test_context(session),
                ToolCallRequest {
                    id: Some("disabled".to_string()),
                    name: "semantic_search_memory".to_string(),
                    arguments: serde_json::json!({ "query": "msg" }),
                },
            )
            .await
            .expect_err("disabled tool must fail closed");
        assert!(matches!(disabled, EngineError::Tool(msg) if msg.contains("disabled")));

        let timeline = h
            .executor
            .execute_with_context(
                test_context(session),
                ToolCallRequest {
                    id: Some("clamped".to_string()),
                    name: "timeline_search".to_string(),
                    arguments: serde_json::json!({ "limit": 500 }),
                },
            )
            .await?;
        let parsed: TimelineSearchResult = serde_json::from_value(timeline.content).unwrap();
        assert_eq!(parsed.raw_nodes.len(), 2);

        Ok(())
    }
}
