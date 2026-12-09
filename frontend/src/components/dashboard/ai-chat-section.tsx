
"use client";

import { useEffect, useRef, useState } from "react";
import {
  Bot,
  CheckCircle2,
  Circle,
  Loader2,
  Lock,
  Minus,
  Network,
  RotateCcw,
  X,
  XCircle,
} from "lucide-react";

import type { AuthUser } from "@/auth/types";
import type { ChatResponse } from "@/lib/api/chat";
import {
  applyProgressEvent,
  createInitialProgressState,
  finalizeProgressFailure,
  parseSseEvents,
  type ChatProgressState,
} from "@/lib/chat/progress.mjs";
import { AI_CHAT_DISABLED_MESSAGE } from "@/lib/dashboard/constants";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Textarea } from "@/components/ui/textarea";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Prism as SyntaxHighlighter } from "react-syntax-highlighter";
import { oneDark } from "react-syntax-highlighter/dist/esm/styles/prism";

interface AiChatSectionProps {
  enabled: boolean;
  user: AuthUser;
  repositoryName: string;
  repositoryId?: string;
}

type ChatMessage = {
  id: string;
  role: "user" | "assistant";
  content: string;
  completion_status?: string;
  citation_status?: string;
  citation_summary?: {
    total: number;
    valid: number;
    invalid: number;
  };
  sources?: {
    file_path: string;
    language: string;
    line_range?: string | null;
    verification_status?: string | null;
    cited?: boolean | null;
  }[];
  architecture_context_used?: boolean;
  architecture_entities?: {
    entity_type: string;
    name: string;
    file_path?: string | null;
    details?: string | null;
  }[];
};

const _CITE_TARGET =
  "(?:\\[[^\\[\\]\\n]*\\.(?:py|tsx?|jsx?|json|ya?ml|toml|md|sql|txt|env|css|html|sh)(?::L\\d+(?:-L\\d+)?)?\\]|\\[[^\\[\\]\\n]+:L\\d+(?:-L\\d+)?\\]|[A-Za-z0-9_.\\/-]+\\.(?:py|tsx?|jsx?|json|ya?ml|toml|md|sql|txt|env|css|html|sh):L\\d+(?:-L\\d+)?)";

const INLINE_CITATION_RE = new RegExp(
  `(?:\\(\\s*(?:Cite\\s+As\\s*:\\s*)?\`?${_CITE_TARGET}\`?\\s*\\)|(?:Cite\\s+As\\s*:\\s*)?\`${_CITE_TARGET}\`|(?:Cite\\s+As\\s*:\\s*)?${_CITE_TARGET})(?![(\\[])`,
  "gi",
);

function formatAssistantDisplayContent(content: string): string {
  if (!content) return "";
  const segments = content.split(/(```[\s\S]*?```)/g);
  return segments
    .map((seg, idx) => {
      if (idx % 2 === 1) return seg;
      return seg
        .replace(INLINE_CITATION_RE, "")
        .replace(/\[\s*(?:(?:and|,)\s*)*\]/gi, "")
        .replace(/\(\s*\)/g, "")
        .replace(/[ \t]+([.,;:!?])/g, "$1")
        .replace(/[ \t]{2,}/g, " ")
        .replace(/[ \t]+$/gm, "");
    })
    .join("")
    .trim();
}

export function AiChatSection({
  enabled,
  repositoryName,
  repositoryId,
}: AiChatSectionProps) {
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [failedQuestion, setFailedQuestion] = useState<string | null>(null);
  const [progress, setProgress] = useState<ChatProgressState | null>(null);

  const bottomRef = useRef<HTMLDivElement>(null);
  const activeRepositoryRef = useRef(repositoryName);
  const requestSequenceRef = useRef(0);
  const messageCounterRef = useRef(0);
  const isMountedRef = useRef(true);
  const abortControllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      requestSequenceRef.current += 1;
      abortControllerRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    activeRepositoryRef.current = repositoryName;
    requestSequenceRef.current += 1;
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    setMessages([]);
    setQuestion("");
    setError("");
    setFailedQuestion(null);
    setProgress(null);
    setLoading(false);
  }, [repositoryName, enabled]);

  useEffect(() => {
    if (!messages.length && !progress) return;

    bottomRef.current?.scrollIntoView({
      behavior: "smooth",
      block: "nearest",
    });
  }, [messages, loading, progress]);

  function handleCancel() {
    abortControllerRef.current?.abort();
  }

  async function handleSend(overrideQuestion?: string) {
    const currentQuestion = (overrideQuestion ?? question).trim();
    const targetRepository = repositoryName;

    if (!currentQuestion || loading || !enabled || !targetRepository) {
      return;
    }

    const requestId = ++requestSequenceRef.current;
    const isRetry = typeof overrideQuestion === "string";
    if (!isRetry) {
      const userMessageId = `${targetRepository}-user-${++messageCounterRef.current}`;
      setMessages((prev) => [
        ...prev,
        {
          id: userMessageId,
          role: "user",
          content: currentQuestion,
        },
      ]);
      setQuestion("");
    }

    setLoading(true);
    setError("");
    setFailedQuestion(null);
    setProgress(createInitialProgressState());

    const controller = new AbortController();
    abortControllerRef.current = controller;

    try {
      const response = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          repository_name: targetRepository,
          repository_id: repositoryId,
          question: currentQuestion,
        }),
        signal: controller.signal,
      });

      const isStale = () =>
        !isMountedRef.current ||
        requestId !== requestSequenceRef.current ||
        activeRepositoryRef.current !== targetRepository;

      if (isStale()) return;

      if (!response.ok || !response.body) {
        let detail = "Failed to contact AI. Please try again.";
        try {
          const errBody = await response.json();
          if (typeof errBody?.detail === "string" && errBody.detail) {
            detail = errBody.detail;
          }
        } catch {
          // ignore
        }
        if (response.status === 401) {
          setError("Your session has expired. Please sign in again.");
        } else if (response.status === 403) {
          setError("Access denied: You do not own or have permission to query this repository.");
        } else if (response.status === 404) {
          setError("The requested repository could not be found or is not connected.");
        } else {
          setError(detail);
        }
        setFailedQuestion(currentQuestion);
        setProgress((prev) => (prev ? finalizeProgressFailure(prev, "failed") : null));
        return;
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let receivedResult: ChatResponse | null = null;
      let streamError: string | null = null;

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        if (isStale()) return;

        buffer += decoder.decode(value, { stream: true });
        const { events, rest } = parseSseEvents(buffer);
        buffer = rest;

        for (const evt of events) {
          if (evt?.type === "stage") {
            setProgress((prev) => applyProgressEvent(prev ?? createInitialProgressState(), evt));
          } else if (evt?.type === "result" && evt.data) {
            receivedResult = evt.data as ChatResponse;
          } else if (evt?.type === "error") {
            streamError = typeof evt.detail === "string" ? evt.detail : "Failed to analyze repository.";
          }
        }
      }

      if (isStale()) return;

      if (streamError || !receivedResult) {
        setError(streamError || "Analysis did not return a complete response. Please try again.");
        setFailedQuestion(currentQuestion);
        setProgress((prev) => (prev ? finalizeProgressFailure(prev, "failed") : null));
        return;
      }

      const assistantMessageId = `${targetRepository}-assistant-${++messageCounterRef.current}`;
      const completionStatus = (receivedResult as ChatResponse & { completion_status?: string })
        .completion_status;

      setMessages((prev) => [
        ...prev,
        {
          id: assistantMessageId,
          role: "assistant",
          content: receivedResult.answer,
          completion_status: completionStatus,
          citation_status: receivedResult.citation_status,
          citation_summary: receivedResult.citation_summary,
          sources: receivedResult.source_details ?? receivedResult.sources,
          architecture_context_used: receivedResult.architecture_context_used,
          architecture_entities: receivedResult.architecture_entities,
        },
      ]);
      setProgress(null);
    } catch (err) {
      if (
        !isMountedRef.current ||
        requestId !== requestSequenceRef.current ||
        activeRepositoryRef.current !== targetRepository
      ) {
        return;
      }

      if (err instanceof DOMException && err.name === "AbortError") {
        setError("Analysis cancelled.");
        setFailedQuestion(currentQuestion);
        setProgress((prev) => (prev ? finalizeProgressFailure(prev, "cancelled") : null));
      } else {
        console.error("AI Chat error:", err);
        setError("Failed to contact AI. Please try again.");
        setFailedQuestion(currentQuestion);
        setProgress((prev) => (prev ? finalizeProgressFailure(prev, "failed") : null));
      }
    } finally {
      if (
        isMountedRef.current &&
        requestId === requestSequenceRef.current &&
        activeRepositoryRef.current === targetRepository
      ) {
        abortControllerRef.current = null;
        setLoading(false);
      }
    }
  }

  return (
    <Card id="ai-chat" className="border-border/60 scroll-mt-20">
      <CardHeader className="flex flex-row items-center justify-between space-y-0">
        <div className="flex items-center gap-2">
          <CardTitle className="text-base font-semibold">
            AI Chat
          </CardTitle>

          {!enabled && (
            <Badge variant="secondary" className="gap-1">
              <Lock className="size-3" />
              Locked
            </Badge>
          )}
        </div>
      </CardHeader>

      <CardContent className="space-y-4">
        {!enabled ? (
          <div className="flex flex-col items-center rounded-xl border border-dashed bg-muted/30 px-6 py-10 text-center">
            <div className="mb-4 flex size-12 items-center justify-center rounded-full bg-violet-500/10">
              <Bot className="size-6 text-violet-600 dark:text-violet-400" />
            </div>

            <p className="text-sm font-medium">
              AI Chat is not available yet
            </p>

            <p className="mt-1 max-w-md text-sm text-muted-foreground">
              {AI_CHAT_DISABLED_MESSAGE}
            </p>
          </div>
        ) : (
          <>
            <div className="rounded-lg border bg-muted/30 p-4 text-sm text-muted-foreground">
              Ask questions about{" "}
              <span className="font-medium text-foreground">{repositoryName}</span>{" "}
              — explore source files, code structure, implemented features,
              technologies, and potential improvements based on indexed repository code.
            </div>

            <div className="max-h-[500px] space-y-4 overflow-y-auto pr-2">
              {messages.map((message) => (
                <div
                  key={message.id}
                  className={`rounded-xl border p-5 shadow-sm ${
                    message.role === "user"
                      ? "bg-violet-50 dark:bg-violet-950/20"
                      : "bg-background"
                  }`}
                >
                  {message.role === "user" ? (
                    <>
                      <h4 className="mb-2 font-semibold">You</h4>

                      <p className="whitespace-pre-wrap text-sm">
                        {message.content}
                      </p>
                    </>
                  ) : (
                    <>
                      <div className="mb-2 flex flex-wrap items-center gap-2">
                        <h4 className="font-semibold">AI Response</h4>
                        {message.architecture_context_used && (
                          <Badge
                            variant="outline"
                            className="gap-1 border-violet-500/40 bg-violet-500/10 text-xs text-violet-600 dark:text-violet-400"
                          >
                            <Network className="size-3" />
                            Architecture-Aware RAG
                          </Badge>
                        )}
                        {message.completion_status === "incomplete" && (
                          <Badge
                            variant="outline"
                            className="border-amber-500/40 bg-amber-500/10 text-xs text-amber-700 dark:text-amber-400"
                          >
                            Partial response (truncated)
                          </Badge>
                        )}
                      </div>

                      <div className="prose prose-sm max-w-none break-words dark:prose-invert">
                        <ReactMarkdown
                          remarkPlugins={[remarkGfm]}
                          components={{
                            code({ children, className, ...props }) {
                              const match =
                                /language-(\w+)/.exec(className || "");

                              if (match) {
                                return (
                                  <SyntaxHighlighter
                                    style={oneDark}
                                    language={match[1]}
                                    PreTag="div"
                                    customStyle={{
                                      borderRadius: "10px",
                                      padding: "16px",
                                      overflowX: "auto",
                                      fontSize: "14px",
                                    }}
                                  >
                                    {String(children).replace(/\n$/, "")}
                                  </SyntaxHighlighter>
                                );
                              }

                              return (
                                <code
                                  className="rounded-md bg-muted px-1.5 py-1 font-mono text-[13px]"
                                  {...props}
                                >
                                  {children}
                                </code>
                              );
                            },

                            h1: ({ children }) => (
                              <h1 className="mb-4 mt-6 text-3xl font-bold">
                                {children}
                              </h1>
                            ),

                            h2: ({ children }) => (
                              <h2 className="mb-3 mt-5 text-2xl font-semibold">
                                {children}
                              </h2>
                            ),

                            h3: ({ children }) => (
                              <h3 className="mb-2 mt-4 text-xl font-semibold">
                                {children}
                              </h3>
                            ),

                            p: ({ children }) => (
                              <p className="mb-3 leading-7">
                                {children}
                              </p>
                            ),

                            ul: ({ children }) => (
                              <ul className="mb-3 list-disc space-y-1 pl-6">
                                {children}
                              </ul>
                            ),

                            ol: ({ children }) => (
                              <ol className="mb-3 list-decimal space-y-1 pl-6">
                                {children}
                              </ol>
                            ),

                            li: ({ children }) => <li>{children}</li>,

                            strong: ({ children }) => (
                              <strong className="font-semibold">
                                {children}
                              </strong>
                            ),

                            em: ({ children }) => (
                              <em className="italic">{children}</em>
                            ),

                            blockquote: ({ children }) => (
                              <blockquote className="my-4 border-l-4 border-violet-500 pl-4 italic text-muted-foreground">
                                {children}
                              </blockquote>
                            ),

                            table: ({ children }) => (
                              <div className="my-4 overflow-x-auto">
                                <table className="min-w-full border border-border">
                                  {children}
                                </table>
                              </div>
                            ),

                            thead: ({ children }) => (
                              <thead className="bg-muted">
                                {children}
                              </thead>
                            ),

                            tbody: ({ children }) => <tbody>{children}</tbody>,

                            tr: ({ children }) => (
                              <tr className="border-b">{children}</tr>
                            ),

                            th: ({ children }) => (
                              <th className="border px-4 py-2 text-left font-semibold">
                                {children}
                              </th>
                            ),

                            td: ({ children }) => (
                              <td className="border px-4 py-2">
                                {children}
                              </td>
                            ),

                            hr: () => <hr className="my-6 border-border" />,
                          }}
                        >
                          {formatAssistantDisplayContent(message.content)}
                        </ReactMarkdown>
                      </div>

                      {message.architecture_entities && message.architecture_entities.length > 0 && (
                        <div className="mt-4 rounded-lg border border-violet-200/50 bg-violet-50/50 p-3 dark:border-violet-900/30 dark:bg-violet-950/20">
                          <div className="mb-2 flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-violet-700 dark:text-violet-300">
                            <span className="flex items-center gap-1.5">
                              <Network className="size-3.5" />
                              Architectural Entities Referenced ({message.architecture_entities.length})
                            </span>
                          </div>
                          <div className="flex flex-wrap gap-1.5">
                            {message.architecture_entities.map((ent, idx) => (
                              <span
                                key={idx}
                                className="inline-flex items-center gap-1 rounded border border-border/60 bg-background/80 px-2 py-0.5 font-mono text-xs shadow-2xs"
                                title={ent.details || ent.file_path || undefined}
                              >
                                <span className="font-sans text-[10px] uppercase text-muted-foreground">
                                  {ent.entity_type}:
                                </span>
                                <span className="font-semibold text-foreground">{ent.name}</span>
                                {ent.file_path && (
                                  <span className="text-[11px] text-muted-foreground">
                                    ({ent.file_path.split("/").pop()})
                                  </span>
                                )}
                              </span>
                            ))}
                          </div>
                        </div>
                      )}

                      {message.sources && message.sources.length > 0 && (
                        <div className="mt-4 border-t pt-4">
                          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                            <h5 className="text-sm font-semibold">
                              Sources
                            </h5>
                            {message.citation_status && (
                              <span className="rounded-full border px-2 py-0.5 text-xs text-muted-foreground">
                                {message.citation_status === "ALL_VALID"
                                  ? "Verified citations"
                                  : message.citation_status === "PARTIALLY_VALID"
                                    ? "Partial citation coverage"
                                    : message.citation_status === "NO_CITATIONS"
                                      ? "Unverified (no inline citations)"
                                      : message.citation_status === "ALL_INVALID"
                                        ? "Citations rejected"
                                        : "Fallback / unverified"}
                              </span>
                            )}
                          </div>

                          <div className="space-y-2">
                            {message.sources.map((source, i) => (
                              <div
                                key={i}
                                className="flex flex-wrap items-center justify-between gap-2 rounded-md border px-3 py-2 text-sm"
                              >
                                <span className="break-all">
                                  📄 {source.file_path}
                                  {source.line_range ? `:${source.line_range}` : ""}
                                </span>

                                <div className="flex shrink-0 items-center gap-2">
                                  {typeof source.cited === "boolean" && (
                                    <span className="rounded bg-muted px-1.5 py-0.5 text-xs text-muted-foreground">
                                      {source.cited ? "Cited & verified" : "Retrieved context"}
                                    </span>
                                  )}
                                  <span className="text-muted-foreground">
                                    {source.language}
                                  </span>
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </>
                  )}
                </div>
              ))}

              {loading && progress && (
                <div
                  role="status"
                  aria-live="polite"
                  aria-label="Analyzing your repository"
                  className="rounded-lg border border-border/70 bg-background p-4"
                >
                  <div className="mb-3 flex items-center justify-between gap-2">
                    <h4 className="text-sm font-semibold text-foreground">
                      Analyzing your repository
                    </h4>
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      onClick={handleCancel}
                      className="h-7 gap-1 px-2 text-xs text-muted-foreground hover:text-foreground"
                    >
                      <X className="size-3.5" />
                      Cancel
                    </Button>
                  </div>

                  <ul className="space-y-2 text-xs">
                    {progress.stages.map((stage) => {
                      const isActive = stage.status === "active";
                      const isCompleted = stage.status === "completed";
                      const isSkipped = stage.status === "skipped";
                      const isFailed = stage.status === "failed";

                      return (
                        <li
                          key={stage.id}
                          className="flex items-start gap-2.5 transition-opacity"
                        >
                          <span className="mt-0.5 shrink-0" aria-hidden="true">
                            {isCompleted && (
                              <CheckCircle2 className="size-4 text-emerald-600 dark:text-emerald-400" />
                            )}
                            {isActive && (
                              <Loader2 className="size-4 animate-spin text-primary" />
                            )}
                            {isFailed && (
                              <XCircle className="size-4 text-destructive" />
                            )}
                            {isSkipped && (
                              <Minus className="size-4 text-muted-foreground/60" />
                            )}
                            {stage.status === "pending" && (
                              <Circle className="size-4 text-muted-foreground/40" />
                            )}
                          </span>
                          <div className="min-w-0 flex-1">
                            <p
                              className={
                                isActive
                                  ? "font-medium text-foreground"
                                  : isCompleted
                                    ? "font-medium text-foreground/85"
                                    : isFailed
                                      ? "font-medium text-destructive"
                                      : "text-muted-foreground"
                              }
                            >
                              {stage.label}
                              {isSkipped && (
                                <span className="ml-1.5 text-[11px] font-normal text-muted-foreground/70">
                                  (Skipped)
                                </span>
                              )}
                            </p>
                            {isActive && (
                              <p className="mt-0.5 text-[11px] text-muted-foreground">
                                {stage.description}
                              </p>
                            )}
                          </div>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              )}

              {error && (
                <div
                  role="alert"
                  className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-destructive/30 bg-destructive/10 px-3 py-2 text-sm text-destructive"
                >
                  <span>{error}</span>
                  {failedQuestion && !loading && (
                    <Button
                      type="button"
                      variant="outline"
                      size="sm"
                      onClick={() => void handleSend(failedQuestion)}
                      className="h-7 gap-1 border-destructive/40 text-xs text-destructive hover:bg-destructive/10"
                    >
                      <RotateCcw className="size-3" />
                      Retry
                    </Button>
                  )}
                </div>
              )}

              <div ref={bottomRef} />
            </div>

            <div className="space-y-2">
              <Textarea
                placeholder="Ask about your repository..."
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                disabled={loading}
                rows={3}
                className="resize-none"
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    void handleSend();
                  }
                }}
              />

              <div className="flex justify-end">
                <Button
                  type="button"
                  onClick={() => void handleSend()}
                  disabled={
                    !question.trim() ||
                    loading ||
                    !enabled ||
                    !repositoryName
                  }
                >
                  {loading ? (
                    <>
                      <Loader2 className="mr-2 size-4 animate-spin" />
                      Sending...
                    </>
                  ) : (
                    "Send message"
                  )}
                </Button>
              </div>
            </div>
          </>
        )}
      </CardContent>
    </Card>
  );
}
