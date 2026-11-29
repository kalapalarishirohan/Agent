use std::process::Command;

use crate::bridge::NeuralBackend;
use crate::calculator::Calculator;
use crate::context::ContextManager;
use crate::memory::MemoryManager;
use crate::models::{AIRequest, AIResponse, ModelCommand, OrchestrationAction, ToolKind};
use crate::orchestrator::Orchestrator;
use crate::router::IntentRouter;

pub struct RustAIEngine<B: NeuralBackend> {
    context_manager: ContextManager,
    memory_manager: MemoryManager,
    backend: B,
}

impl<B: NeuralBackend> RustAIEngine<B> {
    pub fn new(backend: B) -> Self {
        Self {
            context_manager: ContextManager::default(),
            memory_manager: MemoryManager::new(),
            backend,
        }
    }

    pub fn model_summary(&self) -> (String, String, String) {
        self.backend.model_summary()
    }

    pub fn clear_session(&mut self, user_id: &str) {
        self.memory_manager.clear_user(user_id);
    }

    pub fn process(&mut self, request: &AIRequest) -> Result<AIResponse, String> {
        // 1. Build bounded multi-turn context in Rust
        let context = self.context_manager.build_context(request);

        // 2. Classify intent in Rust
        let intent = IntentRouter::classify(&request.message);

        // 3. Load session memories in Rust
        let memories = self.memory_manager.get_memories(&request.user_id);

        // 4. Decide orchestration action in Rust
        let action = Orchestrator::decide(intent);
        let (params, _, _) = self.backend.model_summary();

        match action {
            OrchestrationAction::Tool(ToolKind::Calculator) => {
                if let Ok(result) = Calculator::evaluate_message(&request.message) {
                    return Ok(AIResponse {
                        content: format!("The result is {result}"),
                        tool_used: Some("calculator".to_string()),
                        intent: intent.as_str().to_string(),
                        provider: "YUGMA:rust-calculator".to_string(),
                        params,
                        entropy: None,
                        loss: None,
                    });
                }
                // Fallback to PyTorch model if arithmetic phrase wasn't pure math
                let reply = self.backend.invoke(
                    ModelCommand::Infer,
                    &request.message,
                    &context,
                    &memories,
                    &request.effort,
                )?;
                Ok(AIResponse {
                    content: reply.content,
                    tool_used: None,
                    intent: intent.as_str().to_string(),
                    provider: reply.provider,
                    params: reply.params,
                    entropy: reply.entropy,
                    loss: reply.loss,
                })
            }
            OrchestrationAction::Tool(ToolKind::Clock) => {
                let now = local_clock_string();
                Ok(AIResponse {
                    content: format!("It is currently {now}."),
                    tool_used: Some("clock".to_string()),
                    intent: intent.as_str().to_string(),
                    provider: "YUGMA:rust-clock".to_string(),
                    params,
                    entropy: None,
                    loss: None,
                })
            }
            OrchestrationAction::Memory => {
                let content = self
                    .memory_manager
                    .handle_command(&request.user_id, &request.message);
                Ok(AIResponse {
                    content,
                    tool_used: Some("memory".to_string()),
                    intent: intent.as_str().to_string(),
                    provider: "YUGMA:rust-memory".to_string(),
                    params,
                    entropy: None,
                    loss: None,
                })
            }
            OrchestrationAction::Model(cmd) => {
                let payload_msg = if cmd == ModelCommand::Train {
                    request
                        .message
                        .split_once(':')
                        .map(|(_, rest)| rest.trim())
                        .unwrap_or(request.message.trim())
                        .to_string()
                } else {
                    request.message.clone()
                };
                let reply = self.backend.invoke(
                    cmd,
                    &payload_msg,
                    &context,
                    &memories,
                    &request.effort,
                )?;
                Ok(AIResponse {
                    content: reply.content,
                    tool_used: None,
                    intent: intent.as_str().to_string(),
                    provider: reply.provider,
                    params: reply.params,
                    entropy: reply.entropy,
                    loss: reply.loss,
                })
            }
        }
    }
}

fn local_clock_string() -> String {
    if let Ok(output) = Command::new("date").arg("+%A, %B %d, %Y at %I:%M %p").output() {
        if output.status.success() {
            let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !text.is_empty() {
                return text;
            }
        }
    }
    "local system time unavailable".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bridge::NeuralReply;
    use crate::models::Message;

    struct MockPyTorch {
        calls: Vec<(ModelCommand, String, usize, usize)>,
    }

    impl NeuralBackend for MockPyTorch {
        fn model_summary(&self) -> (String, String, String) {
            ("117248".into(), "300".into(), "2.3209".into())
        }

        fn invoke(
            &mut self,
            cmd: ModelCommand,
            message: &str,
            context: &[Message],
            memories: &[String],
            _effort: &str,
        ) -> Result<NeuralReply, String> {
            self.calls
                .push((cmd, message.to_string(), context.len(), memories.len()));
            Ok(NeuralReply {
                provider: "YUGMA:pytorch-transformer".into(),
                params: "117248".into(),
                entropy: Some("1.5".into()),
                loss: Some("2.3209".into()),
                content: format!("YUGMA neural reply to: {message}"),
            })
        }
    }

    #[test]
    fn orchestrates_calculator_memory_and_neural_calls_in_rust() {
        let mut engine = RustAIEngine::new(MockPyTorch { calls: Vec::new() });

        let calc_res = engine
            .process(&AIRequest {
                user_id: "u1".into(),
                message: "calculate 6 * 7".into(),
                history: vec![],
                effort: "Medium".into(),
            })
            .unwrap();
        assert_eq!(calc_res.content, "The result is 42");
        assert_eq!(calc_res.tool_used.as_deref(), Some("calculator"));
        assert_eq!(calc_res.provider, "YUGMA:rust-calculator");

        let mem_save = engine
            .process(&AIRequest {
                user_id: "u1".into(),
                message: "remember my name is Rishi".into(),
                history: vec![],
                effort: "Medium".into(),
            })
            .unwrap();
        assert_eq!(mem_save.tool_used.as_deref(), Some("memory"));
        assert_eq!(mem_save.provider, "YUGMA:rust-memory");

        let neural_res = engine
            .process(&AIRequest {
                user_id: "u1".into(),
                message: "Explain active recall".into(),
                history: vec![Message {
                    role: "user".into(),
                    content: "hi".into(),
                }],
                effort: "Medium".into(),
            })
            .unwrap();
        assert_eq!(neural_res.provider, "YUGMA:pytorch-transformer");
        assert_eq!(engine.backend.calls.len(), 1);
        assert_eq!(engine.backend.calls[0].0, ModelCommand::Infer);
        assert_eq!(engine.backend.calls[0].2, 2); // 1 history + 1 current message
        assert_eq!(engine.backend.calls[0].3, 1); // 1 saved memory passed to PyTorch
    }
}
