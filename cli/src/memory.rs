use std::collections::HashMap;

pub struct MemoryManager {
    memories: HashMap<String, Vec<String>>,
}

impl Default for MemoryManager {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryManager {
    pub fn new() -> Self {
        Self {
            memories: HashMap::new(),
        }
    }

    pub fn get_memories(&self, user_id: &str) -> Vec<String> {
        self.memories.get(user_id).cloned().unwrap_or_default()
    }

    pub fn save_memory(&mut self, user_id: &str, fact: String) {
        self.memories
            .entry(user_id.to_string())
            .or_default()
            .push(fact);
    }

    pub fn clear_user(&mut self, user_id: &str) {
        self.memories.remove(user_id);
    }

    pub fn handle_command(&mut self, user_id: &str, message: &str) -> String {
        let text = message.trim();
        let lower = text.to_lowercase();

        if lower.contains("do you know")
            || lower.contains("what do you know")
            || lower.contains("what is my name")
            || lower.contains("what did i")
        {
            let saved = self.get_memories(user_id);
            if saved.is_empty() {
                return "I don't have anything saved about you yet. Tell me something with `remember ...` and I'll keep it in session memory.".to_string();
            }
            let bullets = saved
                .iter()
                .map(|m| format!("- {m}"))
                .collect::<Vec<_>>()
                .join("\n");
            return format!("Here is what I remember from this session:\n{bullets}");
        }

        if lower.contains("forget") {
            self.clear_user(user_id);
            return "Cleared your saved session memories.".to_string();
        }

        let fact = extract_fact(text);
        if fact.is_empty() {
            return "What would you like me to remember?".to_string();
        }
        self.save_memory(user_id, fact.clone());
        format!("Got it — I'll remember: \"{fact}\".")
    }
}

fn extract_fact(text: &str) -> String {
    let lower = text.to_lowercase();
    if let Some(rest) = strip_prefix_ci(text, &lower, "please remember that ") {
        return rest;
    }
    if let Some(rest) = strip_prefix_ci(text, &lower, "please remember ") {
        return rest;
    }
    if let Some(rest) = strip_prefix_ci(text, &lower, "remember that ") {
        return rest;
    }
    if let Some(rest) = strip_prefix_ci(text, &lower, "remember ") {
        return rest;
    }
    if let Some(rest) = strip_prefix_ci(text, &lower, "my name is ") {
        return format!("Your name is {rest}");
    }
    if let Some(rest) = strip_prefix_ci(text, &lower, "call me ") {
        return format!("Your name is {rest}");
    }
    String::new()
}

fn strip_prefix_ci(original: &str, lower: &str, prefix: &str) -> Option<String> {
    if lower.starts_with(prefix) && original.len() >= prefix.len() {
        Some(original[prefix.len()..].trim().to_string())
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saves_recalls_and_forgets_memories() {
        let mut mm = MemoryManager::new();
        let save_reply = mm.handle_command("u1", "remember my name is Rishi");
        assert!(save_reply.contains("my name is Rishi"));

        let recall = mm.handle_command("u1", "what do you know about me?");
        assert!(recall.contains("my name is Rishi"));

        let forget = mm.handle_command("u1", "forget everything");
        assert!(forget.contains("Cleared"));
        assert!(mm.get_memories("u1").is_empty());
    }
}
