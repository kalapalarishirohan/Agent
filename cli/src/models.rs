#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct AIRequest {
    pub user_id: String,
    pub message: String,
    pub history: Vec<Message>,
    pub effort: String,
}

#[derive(Debug, Clone)]
pub struct AIResponse {
    pub content: String,
    pub tool_used: Option<String>,
    pub intent: String,
    pub provider: String,
    pub params: String,
    pub entropy: Option<String>,
    pub loss: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Intent {
    Calculator,
    Memory,
    Clock,
    ModelStatus,
    TrainFact,
    Conversation,
}

impl Intent {
    pub fn as_str(&self) -> &'static str {
        match self {
            Intent::Calculator => "calculator",
            Intent::Memory => "memory",
            Intent::Clock => "clock",
            Intent::ModelStatus => "model_status",
            Intent::TrainFact => "train",
            Intent::Conversation => "conversation",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolKind {
    Calculator,
    Clock,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelCommand {
    Status,
    Train,
    Infer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrchestrationAction {
    Tool(ToolKind),
    Memory,
    Model(ModelCommand),
}
