use crate::models::Intent;

pub struct IntentRouter;

impl IntentRouter {
    pub fn classify(message: &str) -> Intent {
        let trimmed = message.trim();
        let lower = trimmed.to_lowercase();

        if matches!(
            lower.as_str(),
            "model status" | "status" | "model info" | "architecture"
        ) {
            return Intent::ModelStatus;
        }

        if lower.starts_with("learn:") || lower.starts_with("teach:") || lower.starts_with("train:") {
            return Intent::TrainFact;
        }

        if Self::looks_like_math(&lower) {
            return Intent::Calculator;
        }

        const MEMORY_PHRASES: &[&str] = &[
            "remember",
            "my name is",
            "call me ",
            "do you know me",
            "what do you know about me",
            "what is my name",
            "forget",
        ];
        if MEMORY_PHRASES.iter().any(|p| lower.contains(p)) {
            return Intent::Memory;
        }

        const CLOCK_PHRASES: &[&str] = &[
            "current time",
            "what time",
            "what date",
            "today's date",
            "day is it",
        ];
        if CLOCK_PHRASES.iter().any(|p| lower.contains(p)) {
            return Intent::Clock;
        }

        Intent::Conversation
    }

    fn looks_like_math(lower: &str) -> bool {
        let has_digit = lower.chars().any(|c| c.is_ascii_digit());
        if !has_digit {
            return false;
        }

        let math_keywords = [
            "calculate",
            "multiply",
            "divide",
            "plus",
            "minus",
            "add ",
            "subtract",
            "what is ",
            "solve ",
            "compute ",
        ];
        if math_keywords.iter().any(|k| lower.contains(k)) {
            return true;
        }

        let clean = lower.trim_end_matches('?').trim();
        let all_math_chars = !clean.is_empty()
            && clean.chars().all(|c| {
                c.is_ascii_digit()
                    || matches!(c, '+' | '-' | '*' | '/' | '%' | '^' | '(' | ')' | '.' | ' ')
            });
        let has_operator = clean
            .chars()
            .any(|c| matches!(c, '+' | '-' | '*' | '/' | '%' | '^'));
        all_math_chars && has_operator
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_intents_correctly() {
        assert_eq!(IntentRouter::classify("calculate 12 * 8"), Intent::Calculator);
        assert_eq!(IntentRouter::classify("42 + 8?"), Intent::Calculator);
        assert_eq!(IntentRouter::classify("remember my name is Rishi"), Intent::Memory);
        assert_eq!(IntentRouter::classify("what time is it"), Intent::Clock);
        assert_eq!(IntentRouter::classify("model status"), Intent::ModelStatus);
        assert_eq!(IntentRouter::classify("learn: Rust is fast"), Intent::TrainFact);
        assert_eq!(
            IntentRouter::classify("What is the capital of Telangana?"),
            Intent::Conversation
        );
    }
}
