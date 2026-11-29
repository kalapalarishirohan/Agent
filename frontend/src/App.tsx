import { useEffect, useRef, useState } from "react";
import { Moon, RotateCcw, Sun } from "lucide-react";
import { PromptInput } from "@/components/ui/ai-chat-input";
import { useTheme } from "@/components/theme-provider";

const YUGMA_MODELS = ["YUGMA"];

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  model?: string;
  effort?: string;
  intent?: string;
  provider?: string;
  toolUsed?: string | null;
  attachments?: string[];
}

interface ChatApiResponse {
  content: string;
  tool_used?: string | null;
  metadata?: {
    intent?: string;
    provider?: string;
    model?: string;
    effort?: string;
    params?: number;
    entropy?: number;
  };
}

function classifyIntent(message: string): string {
  const text = message.toLowerCase().trim();
  if (
    ["calculate", "multiply", "divide", "plus", "minus", "add", "subtract", "solve"].some((w) =>
      text.includes(w)
    ) ||
    /^\s*[-+]?\d+(?:\.\d+)?(?:\s*[-+*/%^()]+\s*[-+]?\d+(?:\.\d+)?|\s*[()])+\s*\??\s*$/.test(text)
  ) {
    return "calculator";
  }
  if (
    ["remember", "my name is", "call me ", "do you know", "what do you know", "what is my name"].some(
      (w) => text.includes(w)
    )
  ) {
    return "memory";
  }
  if (["search", "latest", "today", "news", "time", "date"].some((w) => text.includes(w))) {
    return "web_search";
  }
  return "conversation";
}

function trySafeArithmetic(message: string): string | null {
  let expr = message
    .toLowerCase()
    .trim()
    .replace(/\?$/, "")
    .replace(/\bdivided\s+by\b/g, "/")
    .replace(/\bmultiplied\s+by\b/g, "*")
    .replace(/\btimes\b/g, "*")
    .replace(/\bplus\b/g, "+")
    .replace(/\bminus\b/g, "-");

  for (const phrase of ["calculate", "what is", "whats", "what's", "solve", "compute"]) {
    expr = expr.replaceAll(phrase, " ");
  }

  expr = expr.replace(/[^0-9+\-*/().\s]/g, "").trim();
  if (!expr || !/\d/.test(expr) || !/[+\-*/]/.test(expr)) {
    return null;
  }

  try {
    const result = Function(`"use strict"; return (${expr})`)() as unknown;
    if (typeof result === "number" && Number.isFinite(result)) {
      return `The result is ${result}`;
    }
  } catch {
    return null;
  }
  return null;
}

function generateClientFallback(
  message: string,
  history: ChatMessage[],
  meta: { model: string; effort: string }
): ChatApiResponse {
  const trimmed = message.trim();
  const lower = trimmed.toLowerCase();
  const intent = classifyIntent(trimmed);

  if (intent === "calculator") {
    const calc = trySafeArithmetic(trimmed);
    if (calc) {
      return {
        content: calc,
        tool_used: "calculator",
        metadata: { intent, model: "YUGMA", provider: "YUGMA:client-calculator" },
      };
    }
  }

  if (/\b(time|date|today)\b/.test(lower)) {
    return {
      content: `It is currently ${new Date().toLocaleString()}.`,
      metadata: { intent, model: "YUGMA", provider: "YUGMA:client-clock" },
    };
  }

  const userTurns = history.filter((m) => m.role === "user");
  if (/\b(previous|earlier|last question|what did i ask)\b/.test(lower)) {
    const last = userTurns.at(-1)?.content;
    return {
      content: last
        ? `Earlier in this conversation you asked: "${last}".`
        : "You haven't sent any earlier messages in this conversation yet.",
      metadata: { intent, model: "YUGMA", provider: "YUGMA:client-fallback" },
    };
  }

  if (/^(hi|hello|hey|yo|hola)[!.?]*$/i.test(trimmed)) {
    return {
      content:
        userTurns.length > 0
          ? `Hello again! We have ${userTurns.length} prompt(s) in this thread. What would you like to ask YUGMA next?`
          : "Hello! I'm YUGMA. Start the Python backend (`python server.py`) to run full YUGMA PyTorch inference across all student & states knowledge, or try `calculate 24 * 15` right here.",
      metadata: { intent, model: "YUGMA", provider: "YUGMA:client-fallback" },
    };
  }

  return {
    content: `YUGMA received "${trimmed}" (${meta.effort}). Start \`python server.py\` from the repo root to run inference and live training on the trained YUGMA PyTorch model.`,
    metadata: { intent, model: "YUGMA", provider: "YUGMA:client-fallback" },
  };
}

export function App() {
  const { theme, setTheme } = useTheme();
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isThinking, setIsThinking] = useState(false);
  const [backendStatus, setBackendStatus] = useState<"checking" | "connected" | "offline">(
    "checking"
  );
  const [modelParams, setModelParams] = useState<number | null>(null);
  const [conversationId, setConversationId] = useState(() => `conv-${Date.now()}`);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isThinking]);

  useEffect(() => {
    let active = true;
    fetch("/api/health")
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error("Health check failed"))))
      .then((data: { status?: string; params?: number }) => {
        if (!active) return;
        setBackendStatus(data.status === "ok" ? "connected" : "offline");
        if (typeof data.params === "number") {
          setModelParams(data.params);
        }
      })
      .catch(() => {
        if (!active) return;
        setBackendStatus("offline");
      });
    return () => {
      active = false;
    };
  }, []);

  const isDark =
    theme === "dark" ||
    (theme === "system" &&
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-color-scheme: dark)").matches);

  const handleSendMessage = async (
    message: string,
    meta: { model: string; effort: string; attachments: File[] }
  ) => {
    const attachmentNames = meta.attachments.map((f) => f.name);
    const trimmed = message.trim();
    const userMsg: ChatMessage = {
      id: `user-${Date.now()}`,
      role: "user",
      content: trimmed || `[${attachmentNames.length} image(s) attached]`,
      attachments: attachmentNames,
    };

    const nextHistory = [...messages, userMsg];
    setMessages(nextHistory);
    setIsThinking(true);

    let reply: ChatApiResponse;
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          user_id: "user_001",
          conversation_id: conversationId,
          message: trimmed,
          history: messages.map((m) => ({ role: m.role, content: m.content })),
          model: "YUGMA",
          effort: meta.effort,
          attachments: attachmentNames,
        }),
      });
      if (!res.ok) {
        throw new Error(`API returned ${res.status}`);
      }
      reply = (await res.json()) as ChatApiResponse;
      setBackendStatus("connected");
      if (typeof reply.metadata?.params === "number") {
        setModelParams(reply.metadata.params);
      }
    } catch {
      setBackendStatus("offline");
      reply = generateClientFallback(trimmed, messages, meta);
    }

    const aiMsg: ChatMessage = {
      id: `ai-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      role: "assistant",
      content: reply.content,
      model: "YUGMA",
      effort: meta.effort,
      intent: reply.metadata?.intent ?? classifyIntent(trimmed),
      provider: reply.metadata?.provider,
      toolUsed: reply.tool_used ?? null,
    };

    setMessages((prev) => [...prev, aiMsg]);
    setIsThinking(false);
  };

  const handleClear = () => {
    setMessages([]);
    setConversationId(`conv-${Date.now()}`);
  };

  const hasMessages = messages.length > 0;
  const statusLabel =
    backendStatus === "connected"
      ? modelParams
        ? `YUGMA · ${modelParams.toLocaleString()} params`
        : "YUGMA · connected"
      : backendStatus === "offline"
        ? "Offline fallback"
        : "Connecting…";

  return (
    <div className="relative flex min-h-svh flex-col bg-neutral-50 text-foreground dark:bg-background">
      <header className="sticky top-0 z-20 flex items-center justify-between px-5 py-3.5">
        <div className="flex items-center gap-2.5">
          <span className="size-2 rounded-full bg-foreground/80" aria-hidden="true" />
          <span className="text-sm font-semibold tracking-tight">YUGMA</span>
          <span className="rounded-full border border-border bg-card px-2 py-0.5 text-[11px] font-medium text-muted-foreground">
            {statusLabel}
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          {hasMessages && (
            <button
              type="button"
              onClick={handleClear}
              aria-label="New conversation"
              className="inline-flex h-8 items-center gap-1.5 rounded-full border border-border bg-card px-3 text-xs font-medium text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
            >
              <RotateCcw className="size-3.5" aria-hidden="true" />
              <span>Clear</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => setTheme(isDark ? "light" : "dark")}
            aria-label={isDark ? "Switch to light mode" : "Switch to dark mode"}
            className="inline-flex size-8 items-center justify-center rounded-full border border-border bg-card text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
          >
            {isDark ? (
              <Sun className="size-3.5" aria-hidden="true" />
            ) : (
              <Moon className="size-3.5" aria-hidden="true" />
            )}
          </button>
        </div>
      </header>

      <main className="mx-auto flex w-full max-w-2xl flex-1 flex-col px-4">
        {!hasMessages ? (
          <div className="flex flex-1 flex-col items-center justify-center pb-16">
            <h1 className="mb-2 text-2xl font-medium tracking-tight text-foreground">
              Ask YUGMA anything
            </h1>
            <p className="mb-7 text-center text-sm text-muted-foreground">
              Trained for students (study tips, Math, CS, Science, interviews) &amp; states · try{" "}
              <code className="rounded bg-muted px-1.5 py-0.5 text-xs">student topics</code> or{" "}
              <code className="rounded bg-muted px-1.5 py-0.5 text-xs">calculate 12 * 8</code>
            </p>
            <div className="flex w-full justify-center">
              <PromptInput
                models={YUGMA_MODELS}
                onSubmit={handleSendMessage}
                placeholder="Ask YUGMA anything..."
              />
            </div>
          </div>
        ) : (
          <>
            <div
              className="flex-1 space-y-5 pt-4 pb-8"
              aria-live="polite"
              aria-label="Conversation messages"
            >
              {messages.map((msg) => (
                <div
                  key={msg.id}
                  className={msg.role === "user" ? "flex justify-end" : "flex justify-start"}
                >
                  <div
                    className={
                      msg.role === "user"
                        ? "max-w-[82%] rounded-2xl bg-primary px-4 py-2.5 text-sm leading-relaxed text-primary-foreground"
                        : "max-w-[86%] space-y-1.5 rounded-2xl border border-border bg-card px-4 py-3 text-sm leading-relaxed text-card-foreground"
                    }
                  >
                    <p className="whitespace-pre-wrap">{msg.content}</p>
                    {msg.attachments && msg.attachments.length > 0 && (
                      <div className="mt-1.5 flex flex-wrap gap-1">
                        {msg.attachments.map((name) => (
                          <span
                            key={name}
                            className="rounded-md bg-primary-foreground/15 px-1.5 py-0.5 text-[11px]"
                          >
                            {name}
                          </span>
                        ))}
                      </div>
                    )}
                    {msg.role === "assistant" && (
                      <div className="flex flex-wrap items-center gap-2 pt-1 text-[11px] text-muted-foreground">
                        <span>{msg.model}</span>
                        <span aria-hidden="true">·</span>
                        <span>{msg.effort}</span>
                        {msg.intent && (
                          <>
                            <span aria-hidden="true">·</span>
                            <span>intent: {msg.intent}</span>
                          </>
                        )}
                        {msg.provider && (
                          <>
                            <span aria-hidden="true">·</span>
                            <span>{msg.provider}</span>
                          </>
                        )}
                        {msg.toolUsed && (
                          <>
                            <span aria-hidden="true">·</span>
                            <span>tool: {msg.toolUsed}</span>
                          </>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              ))}

              {isThinking && (
                <div className="flex justify-start">
                  <div className="rounded-2xl border border-border bg-card px-4 py-3 text-sm text-muted-foreground">
                    YUGMA is thinking…
                  </div>
                </div>
              )}
              <div ref={bottomRef} />
            </div>

            <div className="sticky bottom-0 flex w-full justify-center bg-gradient-to-t from-neutral-50 via-neutral-50/95 to-transparent pt-3 pb-6 dark:from-background dark:via-background/95">
              <PromptInput
                models={YUGMA_MODELS}
                onSubmit={handleSendMessage}
                placeholder="Ask YUGMA anything..."
              />
            </div>
          </>
        )}
      </main>
    </div>
  );
}

export default App;
