pub struct Calculator;

impl Calculator {
    pub fn evaluate_message(message: &str) -> Result<String, String> {
        let expr = Self::extract_expression(message)
            .ok_or_else(|| "No valid mathematical expression found".to_string())?;
        let val = Self::eval_str(&expr)?;
        Ok(Self::format_number(val))
    }

    pub fn extract_expression(message: &str) -> Option<String> {
        let mut text = message
            .to_lowercase()
            .trim()
            .trim_end_matches(['?', '='])
            .to_string();

        for (from, to) in [
            ("divided by", "/"),
            ("multiplied by", "*"),
            ("times", "*"),
            ("plus", "+"),
            ("minus", "-"),
            ("over", "/"),
        ] {
            text = text.replace(from, to);
        }

        if let Some(expr) = Self::extract_verb_pair(&text, "add", &["and", "to"], "+") {
            return Some(expr);
        }
        if let Some(expr) = Self::extract_verb_pair(&text, "multiply", &["and", "by"], "*") {
            return Some(expr);
        }
        if let Some(expr) = Self::extract_verb_pair(&text, "divide", &["by"], "/") {
            return Some(expr);
        }
        if let Some(expr) = Self::extract_subtract_from(&text) {
            return Some(expr);
        }

        for phrase in [
            "calculate",
            "what is",
            "whats",
            "what's",
            "solve",
            "evaluate",
            "compute",
        ] {
            text = text.replace(phrase, " ");
        }

        let candidate: String = text
            .chars()
            .filter(|c| {
                c.is_ascii_digit()
                    || matches!(c, '+' | '-' | '*' | '/' | '(' | ')' | '.' | '%' | '^' | ' ')
            })
            .collect();
        let trimmed = candidate.trim().to_string();
        let has_digit = trimmed.chars().any(|c| c.is_ascii_digit());
        let has_op = trimmed
            .chars()
            .any(|c| matches!(c, '+' | '-' | '*' | '/' | '%' | '^'));

        if has_digit && has_op {
            Some(trimmed)
        } else {
            None
        }
    }

    fn extract_verb_pair(
        text: &str,
        verb: &str,
        connectors: &[&str],
        op: &str,
    ) -> Option<String> {
        let idx = text.find(verb)?;
        let rest = text[idx + verb.len()..].trim();
        for conn in connectors {
            let pattern = format!(" {conn} ");
            if let Some(pos) = rest.find(&pattern) {
                let left = Self::first_number(rest[..pos].trim())?;
                let right = Self::first_number(rest[pos + pattern.len()..].trim())?;
                return Some(format!("{left} {op} {right}"));
            }
        }
        None
    }

    fn extract_subtract_from(text: &str) -> Option<String> {
        let idx = text.find("subtract")?;
        let rest = text[idx + "subtract".len()..].trim();
        let pos = rest.find(" from ")?;
        let a = Self::first_number(rest[..pos].trim())?;
        let b = Self::first_number(rest[pos + " from ".len()..].trim())?;
        Some(format!("{b} - {a}"))
    }

    fn first_number(s: &str) -> Option<String> {
        let mut out = String::new();
        for ch in s.chars() {
            if ch.is_ascii_digit() || ch == '.' || (ch == '-' && out.is_empty()) {
                out.push(ch);
            } else if !out.is_empty() {
                break;
            }
        }
        if out.is_empty() || out == "-" {
            None
        } else {
            Some(out)
        }
    }

    pub fn eval_str(expr: &str) -> Result<f64, String> {
        let tokens = tokenize(expr)?;
        let mut parser = Parser { tokens, pos: 0 };
        let val = parser.parse_expr()?;
        if parser.pos != parser.tokens.len() {
            return Err("Unexpected trailing tokens".to_string());
        }
        if !val.is_finite() {
            return Err("Result is not finite".to_string());
        }
        Ok(val)
    }

    fn format_number(val: f64) -> String {
        if (val.fract()).abs() < 1e-12 && val.abs() < 1e15 {
            format!("{}", val.round() as i64)
        } else {
            let s = format!("{val:.8}");
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Num(f64),
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Caret,
    LParen,
    RParen,
}

fn tokenize(expr: &str) -> Result<Vec<Token>, String> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = expr.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() || c == '.' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                i += 1;
            }
            let num_str: String = chars[start..i].iter().collect();
            let num: f64 = num_str
                .parse()
                .map_err(|_| format!("Invalid number: {num_str}"))?;
            tokens.push(Token::Num(num));
            continue;
        }
        let tok = match c {
            '+' => Token::Plus,
            '-' => Token::Minus,
            '*' => Token::Star,
            '/' => Token::Slash,
            '%' => Token::Percent,
            '^' => Token::Caret,
            '(' => Token::LParen,
            ')' => Token::RParen,
            other => return Err(format!("Unsupported character: '{other}'")),
        };
        tokens.push(tok);
        i += 1;
    }
    Ok(tokens)
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<Token> {
        if self.pos < self.tokens.len() {
            let tok = self.tokens[self.pos].clone();
            self.pos += 1;
            Some(tok)
        } else {
            None
        }
    }

    fn parse_expr(&mut self) -> Result<f64, String> {
        let mut left = self.parse_term()?;
        while let Some(tok) = self.peek() {
            match tok {
                Token::Plus => {
                    self.next();
                    left += self.parse_term()?;
                }
                Token::Minus => {
                    self.next();
                    left -= self.parse_term()?;
                }
                _ => break,
            }
        }
        Ok(left)
    }

    fn parse_term(&mut self) -> Result<f64, String> {
        let mut left = self.parse_power()?;
        while let Some(tok) = self.peek() {
            match tok {
                Token::Star => {
                    self.next();
                    left *= self.parse_power()?;
                }
                Token::Slash => {
                    self.next();
                    let right = self.parse_power()?;
                    if right == 0.0 {
                        return Err("Division by zero".to_string());
                    }
                    left /= right;
                }
                Token::Percent => {
                    self.next();
                    let right = self.parse_power()?;
                    if right == 0.0 {
                        return Err("Modulo by zero".to_string());
                    }
                    left %= right;
                }
                _ => break,
            }
        }
        Ok(left)
    }

    fn parse_power(&mut self) -> Result<f64, String> {
        let base = self.parse_unary()?;
        if let Some(Token::Caret) = self.peek() {
            self.next();
            let exp = self.parse_power()?;
            if exp.abs() > 1000.0 {
                return Err("Exponent too large".to_string());
            }
            Ok(base.powf(exp))
        } else {
            Ok(base)
        }
    }

    fn parse_unary(&mut self) -> Result<f64, String> {
        match self.peek() {
            Some(Token::Plus) => {
                self.next();
                self.parse_unary()
            }
            Some(Token::Minus) => {
                self.next();
                Ok(-self.parse_unary()?)
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<f64, String> {
        match self.next() {
            Some(Token::Num(n)) => Ok(n),
            Some(Token::LParen) => {
                let inner = self.parse_expr()?;
                match self.next() {
                    Some(Token::RParen) => Ok(inner),
                    _ => Err("Missing closing parenthesis".to_string()),
                }
            }
            _ => Err("Expected number or '('".to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluates_natural_language_and_precedence() {
        assert_eq!(Calculator::evaluate_message("calculate 12 * 8").unwrap(), "96");
        assert_eq!(Calculator::evaluate_message("what is 15 plus 25?").unwrap(), "40");
        assert_eq!(Calculator::evaluate_message("multiply 9 by 8").unwrap(), "72");
        assert_eq!(Calculator::evaluate_message("subtract 3 from 10").unwrap(), "7");
        assert_eq!(Calculator::evaluate_message("(2 + 3) * 4^2").unwrap(), "80");
    }
}
