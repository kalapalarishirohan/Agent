import { useEffect, useRef, useState } from "react";
import { Moon, RotateCcw, Sun } from "lucide-react";
import { PromptInput } from "@/components/ui/ai-chat-input";
import { useTheme } from "@/components/theme-provider";

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  model?: string;
  effort?: string;
  intent?: string;
  toolUsed?: string | null;
  attachments?: string[];
}

function classifyIntent(message: string): string {
  const text = message.toLowerCase().trim();
  if (
    ["calculate", "multiply", "divide", "plus", "minus", "add", "subtract"].some((w) =>
      text.includes(w)
    )
  ) {
    return "calculator";
  }
  if (["search", "latest", "today", "news"].some((w) => text.includes(w))) {
    return "web_search";
  }
  if (["remember", "do you know me", "what do you know about me"].some((w) => text.includes(w))) {
    return "memory";
  }
  return "conversation";
}

function trySafeArithmetic(message: string): string | null {
  const expr = message
    .toLowerCase()
    .replace(/\b(calculate|what is|multiply|divide)\b/g, "")
    .trim();

  if (!expr || !/^[0-9+\-*/().\s]+$/.test(expr)) {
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

export function App() {
  const { theme, setTheme } = useTheme();
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isThinking, setIsThinking] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isThinking]);

  const isDark =
    theme === "dark" ||
    (theme === "system" &&
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-color-scheme: dark)").matches);

  const handleSendMessage = (
    message: string,
    meta: { model: string; effort: string; attachments: File[] }
  ) => {
    const attachmentNames = meta.attachments.map((f) => f.name);
    const userMsg: ChatMessage = {
      id: `user-${Date.now()}`,
      role: "user",
      content: message.trim() || `[${attachmentNames.length} image(s) attached]`,
      attachments: attachmentNames,
    };

    setMessages((prev) => [...prev, userMsg]);
    setIsThinking(true);

    const intent = classifyIntent(message);
    window.setTimeout(() => {
      let content =
        "The model layer is not connected yet. Your request was successfully processed by the AI engine preview.";
      let toolUsed: string | null = null;

      if (intent === "calculator") {
        const calcResult = trySafeArithmetic(message);
        if (calcResult) {
          content = calcResult;
          toolUsed = "calculator";
        }
      }

      const aiMsg: ChatMessage = {
        id: `ai-${Date.now()}`,
        role: "assistant",
        content,
        model: meta.model,
        effort: meta.effort,
        intent,
        toolUsed,
      };

      setMessages((prev) => [...prev, aiMsg]);
      setIsThinking(false);
    }, 350);
  };

  const hasMessages = messages.length > 0;

  return (
    <div className="relative flex min-h-svh flex-col bg-neutral-50 text-foreground dark:bg-background">
      <header className="sticky top-0 z-20 flex items-center justify-between px-5 py-3.5">
        <div className="flex items-center gap-2">
          <span className="size-2 rounded-full bg-foreground/80" aria-hidden="true" />
          <span className="text-sm font-semibold tracking-tight">my-ai</span>
        </div>

        <div className="flex items-center gap-1.5">
          {hasMessages && (
            <button
              type="button"
              onClick={() => setMessages([])}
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
              How can I help?
            </h1>
            <p className="mb-7 text-sm text-muted-foreground">
              Start a conversation or try <code className="rounded bg-muted px-1.5 py-0.5 text-xs">calculate 12 * 8</code>
            </p>
            <div className="flex w-full justify-center">
              <PromptInput onSubmit={handleSendMessage} placeholder="Ask anything..." />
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
                  className={
                    msg.role === "user" ? "flex justify-end" : "flex justify-start"
                  }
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
                    Thinking…
                  </div>
                </div>
              )}
              <div ref={bottomRef} />
            </div>

            <div className="sticky bottom-0 flex w-full justify-center bg-gradient-to-t from-neutral-50 via-neutral-50/95 to-transparent pt-3 pb-6 dark:from-background dark:via-background/95">
              <PromptInput onSubmit={handleSendMessage} placeholder="Ask anything..." />
            </div>
          </>
        )}
      </main>
    </div>
  );
}

export default App;
