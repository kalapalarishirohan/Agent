use crate::models::{AIRequest, Message};

pub struct ContextManager {
    max_history: usize,
}

impl Default for ContextManager {
    fn default() -> Self {
        Self { max_history: 20 }
    }
}

impl ContextManager {
    pub fn build_context(&self, request: &AIRequest) -> Vec<Message> {
        let skip = request.history.len().saturating_sub(self.max_history);
        let mut context: Vec<Message> = request.history.iter().skip(skip).cloned().collect();
        context.push(Message {
            role: "user".to_string(),
            content: request.message.clone(),
        });
        context
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn appends_current_message_to_bounded_history() {
        let cm = ContextManager { max_history: 2 };
        let req = AIRequest {
            user_id: "u1".into(),
            message: "third".into(),
            history: vec![
                Message {
                    role: "user".into(),
                    content: "zero".into(),
                },
                Message {
                    role: "user".into(),
                    content: "first".into(),
                },
                Message {
                    role: "assistant".into(),
                    content: "second".into(),
                },
            ],
            effort: "Medium".into(),
        };
        let ctx = cm.build_context(&req);
        assert_eq!(ctx.len(), 3);
        assert_eq!(ctx[0].content, "first");
        assert_eq!(ctx[2].content, "third");
    }
}
