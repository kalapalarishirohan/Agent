use std::env;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use crate::models::{Message, ModelCommand};

#[derive(Debug, Clone)]
pub struct NeuralReply {
    pub provider: String,
    pub params: String,
    pub entropy: Option<String>,
    pub loss: Option<String>,
    pub content: String,
}

pub trait NeuralBackend {
    fn model_summary(&self) -> (String, String, String);
    fn invoke(
        &mut self,
        cmd: ModelCommand,
        message: &str,
        context: &[Message],
        memories: &[String],
        effort: &str,
    ) -> Result<NeuralReply, String>;
}

pub struct PyTorchWorker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    pub params: String,
    pub steps: String,
    pub loss: String,
}

impl PyTorchWorker {
    pub fn start() -> Result<Self, String> {
        let root = resolve_repo_root()?;
        let python = resolve_python(&root);
        let bridge_script = root.join("cli/bridge.py");

        let mut child = Command::new(&python)
            .arg("-B")
            .arg(&bridge_script)
            .current_dir(&root)
            .env("PYTHONPATH", &root)
            .env("PYTHONWARNINGS", "ignore")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| {
                format!(
                    "Failed to start PyTorch YUGMA worker ({}): {e}",
                    python.display()
                )
            })?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "Failed to open worker stdin".to_string())?;
        let stdout_raw = child
            .stdout
            .take()
            .ok_or_else(|| "Failed to open worker stdout".to_string())?;
        let mut stdout = BufReader::new(stdout_raw);

        let mut ready_line = String::new();
        stdout
            .read_line(&mut ready_line)
            .map_err(|e| format!("Failed waiting for PyTorch YUGMA startup: {e}"))?;

        let parts: Vec<&str> = ready_line.trim_end_matches(['\r', '\n']).split('\t').collect();
        if parts.first() != Some(&"READY") || parts.len() < 4 {
            return Err(format!("Unexpected YUGMA worker handshake: {ready_line}"));
        }

        Ok(Self {
            child,
            stdin,
            stdout,
            params: parts[1].to_string(),
            steps: parts[2].to_string(),
            loss: parts[3].to_string(),
        })
    }
}

impl NeuralBackend for PyTorchWorker {
    fn model_summary(&self) -> (String, String, String) {
        (self.params.clone(), self.steps.clone(), self.loss.clone())
    }

    fn invoke(
        &mut self,
        cmd: ModelCommand,
        message: &str,
        context: &[Message],
        memories: &[String],
        effort: &str,
    ) -> Result<NeuralReply, String> {
        let cmd_str = match cmd {
            ModelCommand::Status => "status",
            ModelCommand::Train => "train",
            ModelCommand::Infer => "infer",
        };

        let context_json: Vec<String> = context
            .iter()
            .map(|m| {
                format!(
                    "{{\"role\":\"{}\",\"content\":\"{}\"}}",
                    json_escape(&m.role),
                    json_escape(&m.content)
                )
            })
            .collect();

        let memories_json: Vec<String> = memories
            .iter()
            .map(|m| format!("\"{}\"", json_escape(m)))
            .collect();

        let payload = format!(
            "{{\"cmd\":\"{}\",\"message\":\"{}\",\"effort\":\"{}\",\"context\":[{}],\"memories\":[{}]}}\n",
            cmd_str,
            json_escape(message),
            json_escape(effort),
            context_json.join(","),
            memories_json.join(",")
        );

        self.stdin
            .write_all(payload.as_bytes())
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("Failed sending request to YUGMA worker: {e}"))?;

        let mut response_line = String::new();
        self.stdout
            .read_line(&mut response_line)
            .map_err(|e| format!("Failed reading YUGMA worker response: {e}"))?;

        let trimmed = response_line.trim_end_matches(['\r', '\n']);
        let parts: Vec<&str> = trimmed.split('\t').collect();
        match parts.first().copied() {
            Some("REPLY") if parts.len() >= 6 => {
                let entropy = unescape_field(parts[3]);
                let loss = unescape_field(parts[4]);
                Ok(NeuralReply {
                    provider: unescape_field(parts[1]),
                    params: unescape_field(parts[2]),
                    entropy: if entropy.is_empty() { None } else { Some(entropy) },
                    loss: if loss.is_empty() { None } else { Some(loss) },
                    content: unescape_field(parts[5]),
                })
            }
            Some("ERR") if parts.len() >= 2 => Err(unescape_field(parts[1])),
            _ => Err(format!("Unexpected YUGMA worker output: {trimmed}")),
        }
    }
}

impl Drop for PyTorchWorker {
    fn drop(&mut self) {
        let _ = self.stdin.write_all(b"{\"cmd\":\"exit\"}\n");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}

fn resolve_repo_root() -> Result<PathBuf, String> {
    if let Ok(home) = env::var("YUGMA_HOME") {
        let p = PathBuf::from(home);
        if p.join("cli/bridge.py").is_file() {
            return Ok(p);
        }
    }

    if let Ok(cwd) = env::current_dir() {
        for ancestor in cwd.ancestors() {
            if ancestor.join("cli/bridge.py").is_file() {
                return Ok(ancestor.to_path_buf());
            }
        }
    }

    if let Some(manifest_dir) = option_env!("CARGO_MANIFEST_DIR") {
        let manifest_path = Path::new(manifest_dir);
        if let Some(root) = manifest_path.parent() {
            if root.join("cli/bridge.py").is_file() {
                return Ok(root.to_path_buf());
            }
        }
    }

    Err("Could not locate YUGMA repository root (set YUGMA_HOME or run inside the repo)."
        .to_string())
}

fn resolve_python(repo_root: &Path) -> PathBuf {
    let venv_unix = repo_root.join(".venv/bin/python");
    if venv_unix.is_file() {
        return venv_unix;
    }
    let venv_win = repo_root.join(".venv/Scripts/python.exe");
    if venv_win.is_file() {
        return venv_win;
    }
    PathBuf::from("python3")
}

fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 8);
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

fn unescape_field(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}
