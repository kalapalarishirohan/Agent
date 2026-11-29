use std::env;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

const RESET: &str = "\x1b[0m";
const BOLD: &str = "\x1b[1m";
const DIM: &str = "\x1b[2m";
const CYAN: &str = "\x1b[36m";
const GREEN: &str = "\x1b[32m";
const YELLOW: &str = "\x1b[33m";
const RED: &str = "\x1b[31m";

struct Palette {
    enabled: bool,
}

impl Palette {
    fn new() -> Self {
        let no_color = env::var_os("NO_COLOR").is_some();
        Self { enabled: !no_color }
    }

    fn wrap(&self, code: &str, text: &str) -> String {
        if self.enabled {
            format!("{code}{text}{RESET}")
        } else {
            text.to_string()
        }
    }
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

struct YugmaBridge {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    params: String,
    steps: String,
    loss: String,
}

impl YugmaBridge {
    fn start() -> Result<Self, String> {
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
            .map_err(|e| format!("Failed to start Python PyTorch bridge ({}): {e}", python.display()))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "Failed to capture bridge stdin".to_string())?;
        let stdout_raw = child
            .stdout
            .take()
            .ok_or_else(|| "Failed to capture bridge stdout".to_string())?;
        let mut stdout = BufReader::new(stdout_raw);

        let mut ready_line = String::new();
        stdout
            .read_line(&mut ready_line)
            .map_err(|e| format!("Failed waiting for YUGMA PyTorch engine startup: {e}"))?;

        let parts: Vec<&str> = ready_line.trim_end_matches(['\r', '\n']).split('\t').collect();
        if parts.first() != Some(&"READY") || parts.len() < 4 {
            return Err(format!("Unexpected YUGMA bridge handshake: {ready_line}"));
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

    fn ask(&mut self, message: &str, effort: &str) -> Result<Reply, String> {
        let line = format!(
            "{{\"cmd\":\"chat\",\"message\":\"{}\",\"effort\":\"{}\"}}\n",
            json_escape(message),
            json_escape(effort)
        );
        self.stdin
            .write_all(line.as_bytes())
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("Failed writing to YUGMA bridge: {e}"))?;

        let mut response_line = String::new();
        self.stdout
            .read_line(&mut response_line)
            .map_err(|e| format!("Failed reading from YUGMA bridge: {e}"))?;

        let trimmed = response_line.trim_end_matches(['\r', '\n']);
        let parts: Vec<&str> = trimmed.split('\t').collect();
        match parts.first().copied() {
            Some("REPLY") if parts.len() >= 6 => Ok(Reply {
                intent: unescape_field(parts[1]),
                provider: unescape_field(parts[2]),
                tool_used: unescape_field(parts[3]),
                params: unescape_field(parts[4]),
                content: unescape_field(parts[5]),
            }),
            Some("ERR") if parts.len() >= 2 => Err(unescape_field(parts[1])),
            _ => Err(format!("Unexpected bridge output: {trimmed}")),
        }
    }

    fn clear(&mut self) -> Result<(), String> {
        self.stdin
            .write_all(b"{\"cmd\":\"clear\"}\n")
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("Failed clearing session: {e}"))?;
        let mut line = String::new();
        self.stdout
            .read_line(&mut line)
            .map_err(|e| format!("Failed reading clear acknowledgement: {e}"))?;
        Ok(())
    }
}

impl Drop for YugmaBridge {
    fn drop(&mut self) {
        let _ = self.stdin.write_all(b"{\"cmd\":\"exit\"}\n");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
    }
}

struct Reply {
    intent: String,
    provider: String,
    tool_used: String,
    params: String,
    content: String,
}

fn print_help(palette: &Palette) {
    println!("{}", palette.wrap(BOLD, "YUGMA Terminal CLI (Rust + PyTorch)"));
    println!("Usage:");
    println!("  yugma                      Start interactive terminal chat");
    println!("  yugma \"<prompt>\"           Ask a single question and exit");
    println!("  yugma --status             Show YUGMA PyTorch model status");
    println!("  yugma --effort <level>     Set effort: Low, Medium, or Max Effort");
    println!("  yugma --help               Show this help message");
    println!("\nInteractive commands:");
    println!("  /status                    Inspect YUGMA Transformer weights & dataset");
    println!("  /learn <fact>              Train YUGMA incrementally on a new fact");
    println!("  /clear                     Reset conversation history and session memory");
    println!("  /help                      Show interactive commands");
    println!("  /exit                      Quit terminal chat");
}

fn print_reply(palette: &Palette, reply: &Reply) {
    println!(
        "\n{} {}",
        palette.wrap(&format!("{BOLD}{GREEN}"), "yugma >"),
        reply.content
    );
    let tool_part = if reply.tool_used.is_empty() {
        String::new()
    } else {
        format!(" · tool: {}", reply.tool_used)
    };
    println!(
        "{}\n",
        palette.wrap(
            DIM,
            &format!(
                "[intent: {} · {}{} · {} params]",
                reply.intent, reply.provider, tool_part, reply.params
            )
        )
    );
}

fn main() {
    let palette = Palette::new();
    let args: Vec<String> = env::args().skip(1).collect();

    let mut effort = String::from("Medium");
    let mut show_status = false;
    let mut prompt_parts: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_help(&palette);
                return;
            }
            "--status" => {
                show_status = true;
            }
            "--effort" => {
                if i + 1 < args.len() {
                    effort = args[i + 1].clone();
                    i += 1;
                } else {
                    eprintln!("Error: --effort requires a value (Low, Medium, or Max Effort)");
                    std::process::exit(2);
                }
            }
            other => prompt_parts.push(other.to_string()),
        }
        i += 1;
    }

    let mut bridge = match YugmaBridge::start() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("{} {err}", palette.wrap(RED, "error:"));
            std::process::exit(1);
        }
    };

    if show_status {
        match bridge.ask("model status", &effort) {
            Ok(reply) => println!("{}", reply.content),
            Err(err) => {
                eprintln!("{} {err}", palette.wrap(RED, "error:"));
                std::process::exit(1);
            }
        }
        return;
    }

    if !prompt_parts.is_empty() {
        let prompt = prompt_parts.join(" ");
        match bridge.ask(&prompt, &effort) {
            Ok(reply) => {
                println!("{}", reply.content);
            }
            Err(err) => {
                eprintln!("{} {err}", palette.wrap(RED, "error:"));
                std::process::exit(1);
            }
        }
        return;
    }

    println!(
        "{}",
        palette.wrap(&format!("{BOLD}{CYAN}"), "YUGMA · Rust + PyTorch Terminal")
    );
    println!(
        "{}",
        palette.wrap(
            DIM,
            &format!(
                "Loaded checkpoint: {} params · {} training steps · loss {}",
                bridge.params, bridge.steps, bridge.loss
            )
        )
    );
    println!(
        "{}\n",
        palette.wrap(
            DIM,
            "Commands: /status  /learn <fact>  /clear  /help  /exit"
        )
    );

    let stdin = io::stdin();
    let mut input = String::new();
    loop {
        print!("{} ", palette.wrap(&format!("{BOLD}{CYAN}"), "you >"));
        if io::stdout().flush().is_err() {
            break;
        }
        input.clear();
        match stdin.read_line(&mut input) {
            Ok(0) => break,
            Ok(_) => {}
            Err(err) => {
                eprintln!("{} {err}", palette.wrap(RED, "error:"));
                break;
            }
        }

        let trimmed = input.trim();
        if trimmed.is_empty() {
            continue;
        }

        match trimmed {
            "/exit" | "/quit" | "exit" | "quit" => break,
            "/help" => {
                print_help(&palette);
                println!();
                continue;
            }
            "/clear" => {
                if let Err(err) = bridge.clear() {
                    eprintln!("{} {err}", palette.wrap(RED, "error:"));
                } else {
                    println!("{}\n", palette.wrap(YELLOW, "Cleared session history & memory."));
                }
                continue;
            }
            "/status" => match bridge.ask("model status", &effort) {
                Ok(reply) => print_reply(&palette, &reply),
                Err(err) => eprintln!("{} {err}", palette.wrap(RED, "error:")),
            },
            _ if trimmed.starts_with("/learn ") => {
                let fact = trimmed.trim_start_matches("/learn ").trim();
                let cmd_msg = format!("learn: {fact}");
                match bridge.ask(&cmd_msg, &effort) {
                    Ok(reply) => print_reply(&palette, &reply),
                    Err(err) => eprintln!("{} {err}", palette.wrap(RED, "error:")),
                }
            }
            _ => match bridge.ask(trimmed, &effort) {
                Ok(reply) => print_reply(&palette, &reply),
                Err(err) => eprintln!("{} {err}", palette.wrap(RED, "error:")),
            },
        }
    }
}
