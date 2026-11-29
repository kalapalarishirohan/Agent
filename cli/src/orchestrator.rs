use crate::models::{Intent, ModelCommand, OrchestrationAction, ToolKind};

pub struct Orchestrator;

impl Orchestrator {
    pub fn decide(intent: Intent) -> OrchestrationAction {
        match intent {
            Intent::Calculator => OrchestrationAction::Tool(ToolKind::Calculator),
            Intent::Clock => OrchestrationAction::Tool(ToolKind::Clock),
            Intent::Memory => OrchestrationAction::Memory,
            Intent::ModelStatus => OrchestrationAction::Model(ModelCommand::Status),
            Intent::TrainFact => OrchestrationAction::Model(ModelCommand::Train),
            Intent::Conversation => OrchestrationAction::Model(ModelCommand::Infer),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_every_intent_to_expected_action() {
        assert_eq!(
            Orchestrator::decide(Intent::Calculator),
            OrchestrationAction::Tool(ToolKind::Calculator)
        );
        assert_eq!(
            Orchestrator::decide(Intent::Clock),
            OrchestrationAction::Tool(ToolKind::Clock)
        );
        assert_eq!(
            Orchestrator::decide(Intent::Memory),
            OrchestrationAction::Memory
        );
        assert_eq!(
            Orchestrator::decide(Intent::ModelStatus),
            OrchestrationAction::Model(ModelCommand::Status)
        );
        assert_eq!(
            Orchestrator::decide(Intent::TrainFact),
            OrchestrationAction::Model(ModelCommand::Train)
        );
        assert_eq!(
            Orchestrator::decide(Intent::Conversation),
            OrchestrationAction::Model(ModelCommand::Infer)
        );
    }
}
