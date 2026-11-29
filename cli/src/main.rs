mod bridge;
mod calculator;
mod context;
mod engine;
mod memory;
mod models;
mod orchestrator;
mod router;

use std::env;
use std::io::{self, Write};

use bridge::PyTorchWorker;
use engine::RustAIEngine;
use models::{AIRequest, AIResponse, Message};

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
        Self {
            enabled: env::var_os("NO_COLOR").is_none(),
        }
    }

    fn wrap(&self, code: &str, text: &str) -> String {
        if self.enabled {
            format!("{code}{text}{RESET}")
        } else {
            text.to_string()
        }
    }
}

fn print_help(palette: &Palette) {
    println!(
        "{}",
        palette.wrap(BOLD, "YUGMA Terminal CLI (Rust Orchestrator + PyTorch Transformer)")
    );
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

fn print_reply(palette: &Palette, reply: &AIResponse) {
    println!(
        "\n{} {}",
        palette.wrap(&format!("{BOLD}{GREEN}"), "yugma >"),
        reply.content
    );
    let tool_part = match &reply.tool_used {
        Some(t) if !t.is_empty() => format!(" · tool: {t}"),
        _ => String::new(),
    };
    let entropy_part = match &reply.entropy {
        Some(e) if !e.is_empty() => format!(" · entropy {e}"),
        _ => String::new(),
    };
    let loss_part = match &reply.loss {
        Some(l) if !l.is_empty() => format!(" · loss {l}"),
        _ => String::new(),
    };
    println!(
        "{}\n",
        palette.wrap(
            DIM,
            &format!(
                "[intent: {} · {}{} · {} params{}{}]",
                reply.intent, reply.provider, tool_part, reply.params, entropy_part, loss_part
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

    let worker = match PyTorchWorker::start() {
        Ok(w) => w,
        Err(err) => {
            eprintln!("{} {err}", palette.wrap(RED, "error:"));
            std::process::exit(1);
        }
    };
    let mut ai = RustAIEngine::new(worker);

    if show_status {
        let req = AIRequest {
            user_id: "terminal_user".into(),
            message: "model status".into(),
            history: vec![],
            effort,
        };
        match ai.process(&req) {
            Ok(reply) => println!("{}", reply.content),
            Err(err) => {
                eprintln!("{} {err}", palette.wrap(RED, "error:"));
                std::process::exit(1);
            }
        }
        return;
    }

    if !prompt_parts.is_empty() {
        let req = AIRequest {
            user_id: "terminal_user".into(),
            message: prompt_parts.join(" "),
            history: vec![],
            effort,
        };
        match ai.process(&req) {
            Ok(reply) => println!("{}", reply.content),
            Err(err) => {
                eprintln!("{} {err}", palette.wrap(RED, "error:"));
                std::process::exit(1);
            }
        }
        return;
    }

    let (params, steps, loss) = ai.model_summary();
    println!(
        "{}",
        palette.wrap(
            &format!("{BOLD}{CYAN}"),
            "YUGMA · Rust Orchestrator + PyTorch Terminal"
        )
    );
    println!(
        "{}",
        palette.wrap(
            DIM,
            &format!("Loaded checkpoint: {params} params · {steps} training steps · loss {loss}")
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
    let mut history: Vec<Message> = Vec::new();
    let user_id = "terminal_user";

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
                history.clear();
                ai.clear_session(user_id);
                println!("{}\n", palette.wrap(YELLOW, "Cleared session history & memory."));
                continue;
            }
            _ => {
                let message = if trimmed == "/status" {
                    "model status".to_string()
                } else if let Some(rest) = trimmed.strip_prefix("/learn ") {
                    format!("learn: {}", rest.trim())
                } else {
                    trimmed.to_string()
                };

                let req = AIRequest {
                    user_id: user_id.to_string(),
                    message: message.clone(),
                    history: history.clone(),
                    effort: effort.clone(),
                };

                match ai.process(&req) {
                    Ok(reply) => {
                        print_reply(&palette, &reply);
                        history.push(Message {
                            role: "user".to_string(),
                            content: message,
                        });
                        history.push(Message {
                            role: "assistant".to_string(),
                            content: reply.content,
                        });
                    }
                    Err(err) => eprintln!("{} {err}", palette.wrap(RED, "error:")),
                }
            }
        }
    }
}
