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
  Send,
  Sparkles,
  GitBranch,
  Bug,
  Lightbulb,
  FileCode2,
  ArrowUpRight,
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

const suggestions = [
  {
    icon: GitBranch,
    title: "Explain architecture",
    description: "Understand how the project is structured.",
    prompt:
      "Explain the overall architecture of this repository and how its main components interact.",
  },
  {
    icon: FileCode2,
    title: "Explore key files",
    description: "Discover important files and their purpose.",
    prompt:
      "Identify the most important files in this repository and explain what each one does.",
  },
  {
    icon: Bug,
    title: "Find potential issues",
    description: "Look for bugs and areas to improve.",
    prompt:
      "Analyze this repository and identify potential bugs, code quality issues, or risks.",
  },
  {
    icon: Lightbulb,
    title: "Suggest improvements",
    description: "Find opportunities to improve the code.",
    prompt:
      "Suggest practical improvements for this repository, considering its existing code and architecture.",
  },
];

const suggestionStyles = [
  {
    card: "from-[#DCD0EB] via-[#E5DAF0] to-[#EEE7F5] hover:border-[#B5A0D0]",
    icon: "border-[#C3AFDA] bg-[#CDBBE1] text-[#70568F]",
    label: "text-[#70568F]",
    number: "01",
    category: "STRUCTURE",
  },
  {
    card: "from-[#EADCC4] via-[#EFE4D1] to-[#F5EDE0] hover:border-[#CBB28D]",
    icon: "border-[#D6C19F] bg-[#E2CFAD] text-[#94754E]",
    label: "text-[#A1845E]",
    number: "02",
    category: "DISCOVERY",
  },
  {
    card: "from-[#CCDDEC] via-[#D8E5F1] to-[#E5EDF6] hover:border-[#9BB8D4]",
    icon: "border-[#A9C3DC] bg-[#B8CFE3] text-[#496E91]",
    label: "text-[#496E91]",
    number: "03",
    category: "CODE HEALTH",
  },
  {
    card: "from-[#EBD6C7] via-[#F0E0D4] to-[#F5EAE1] hover:border-[#CDAE97]",
    icon: "border-[#D8BDA8] bg-[#E4CBB8] text-[#9A7658]",
    label: "text-[#A1845E]",
    number: "04",
    category: "IDEAS",
  },
];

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

  const compactComposer = messages.length > 0 || loading || !!progress || !!error;

  const bottomRef = useRef<HTMLDivElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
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

  useEffect(() => {
    const textarea = composerRef.current;
    if (!textarea || !enabled) return;

    textarea.style.height = "auto";
    const minimum = compactComposer ? 56 : Math.min(210, window.innerHeight * 0.30);
    const maximum = compactComposer ? Math.max(56, Math.min(140, window.innerHeight * 0.22)) : Math.min(340, window.innerHeight * 0.38);
    textarea.style.height = `${Math.min(maximum, Math.max(minimum, textarea.scrollHeight + 2))}px`;
  }, [question, compactComposer, enabled]);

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
          // Ignore invalid error response.
        }

        if (response.status === 401) {
          setError("Your session has expired. Please sign in again.");
        } else if (response.status === 403) {
          setError(
            "Access denied: You do not own or have permission to query this repository."
          );
        } else if (response.status === 404) {
          setError(
            "The requested repository could not be found or is not connected."
          );
        } else {
          setError(detail);
        }

        setFailedQuestion(currentQuestion);
        setProgress((prev) =>
          prev ? finalizeProgressFailure(prev, "failed") : null
        );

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
            setProgress((prev) =>
              applyProgressEvent(prev ?? createInitialProgressState(), evt)
            );
          } else if (evt?.type === "result" && evt.data) {
            receivedResult = evt.data as ChatResponse;
          } else if (evt?.type === "error") {
            streamError =
              typeof evt.detail === "string"
                ? evt.detail
                : "Failed to analyze repository.";
          }
        }
      }

      if (isStale()) return;

      if (streamError || !receivedResult) {
        setError(
          streamError ||
            "Analysis did not return a complete response. Please try again."
        );

        setFailedQuestion(currentQuestion);
        setProgress((prev) =>
          prev ? finalizeProgressFailure(prev, "failed") : null
        );

        return;
      }

      const assistantMessageId = `${targetRepository}-assistant-${++messageCounterRef.current}`;

      const completionStatus = (
        receivedResult as ChatResponse & { completion_status?: string }
      ).completion_status;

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
          architecture_context_used:
            receivedResult.architecture_context_used,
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
        setProgress((prev) =>
          prev ? finalizeProgressFailure(prev, "cancelled") : null
        );
      } else {
        console.error("AI Chat error:", err);
        setError("Failed to contact AI. Please try again.");
        setFailedQuestion(currentQuestion);
        setProgress((prev) =>
          prev ? finalizeProgressFailure(prev, "failed") : null
        );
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
    <div className="relative flex h-[calc(100dvh-76px)] min-h-0 w-full min-w-0 flex-col">
      {/* Ambient glass background */}
      <div className="pointer-events-none absolute -left-24 top-20 size-72 rounded-full bg-[#A3B18A]/20 blur-[110px]" />
      <div className="pointer-events-none absolute -right-20 top-96 size-80 rounded-full bg-[#D8C8A8]/20 blur-[120px]" />

      <Card
        id="ai-chat"
        className="relative flex min-h-0 flex-1 flex-col overflow-hidden gap-0 rounded-none border-0 bg-[#F8F9F3]/90 py-0 shadow-none"
      >
        {/* Workspace header */}
        <CardHeader className="shrink-0 rounded-none border-b border-[#D4DFCC] bg-gradient-to-r from-[#CBDDC0] to-[#E9EFE0] px-4 py-3 backdrop-blur-xl sm:px-6">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <div className="flex size-12 items-center justify-center rounded-2xl border border-white/70 bg-gradient-to-br from-[#71866A] to-[#40563D] text-white shadow-lg shadow-[#52634D]/20">
                <Bot className="size-6" />
              </div>

              <div>
                <CardTitle className="font-sans text-xl font-bold tracking-tight text-[#303A32] sm:text-2xl">
                  RepoMind AI
                </CardTitle>

                <p className="mt-1 font-sans text-xs text-[#777B72] sm:text-sm">
                  Your repository&apos;s intelligent companion
                </p>
              </div>
            </div>

            {enabled ? (
              <Badge className="gap-1.5 rounded-full border border-[#C9D9C1] bg-[#EAF1E5] px-3 py-1.5 font-sans text-[#52634D] hover:bg-[#EAF1E5]">
                <span className="size-1.5 rounded-full bg-[#718F62]" />
                AI Ready
              </Badge>
            ) : (
              <Badge className="gap-1.5 rounded-full border border-[#D8D4C6] bg-[#F1EEE5] px-3 py-1.5 font-sans text-[#77725F] hover:bg-[#F1EEE5]">
                <Lock className="size-3" />
                Locked
              </Badge>
            )}
          </div>
        </CardHeader>

        <CardContent className="flex min-h-0 flex-1 flex-col gap-3 overflow-hidden p-3 sm:px-4 sm:py-3">
          {!enabled ? (
            <div className="flex flex-col items-center rounded-3xl border border-dashed border-[#C9D2C1] bg-white/55 px-6 py-16 text-center backdrop-blur-xl">
              <div className="mb-5 flex size-16 items-center justify-center rounded-3xl border border-white bg-[#E9EFE4] text-[#52634D] shadow-sm">
                <Lock className="size-7" />
              </div>

              <h3 className="font-sans text-lg font-bold text-[#303A32]">
                AI Chat isn&apos;t available yet
              </h3>

              <p className="mt-2 max-w-md font-sans text-sm leading-7 text-[#777B72]">
                {AI_CHAT_DISABLED_MESSAGE}
              </p>
            </div>
          ) : (
            <>
              {/* Scrollable workspace */}
              <div className="min-h-0 flex-1 space-y-3 overflow-y-auto overscroll-contain">
              {/* Compact welcome and quick prompts */}
              {messages.length === 0 && (
                <>
                  <div className="relative overflow-hidden rounded-[20px] border border-[#CAD9C1] bg-gradient-to-br from-[#C8DBB9] via-[#E1EAD5] to-[#F2EBDD] px-4 py-2 text-center sm:py-3">
                    <div className="pointer-events-none absolute -right-8 -top-16 size-48 rounded-full bg-white/70 blur-3xl" />
                    <div className="relative mx-auto mb-2 flex size-10 items-center justify-center rounded-xl border border-white/80 bg-white/65 text-[#526B50] shadow-sm">
                      <Sparkles className="size-5" />
                    </div>
                    <h2 className="relative text-xl font-bold tracking-tight text-[#304831] sm:text-2xl">Let&apos;s explore your code.</h2>
                    <p className="relative mt-1 text-sm font-medium leading-6 text-[#52634D]">Discover, understand and improve your repository.</p>
                  </div>
                  <div className="space-y-2">
                    <div className="flex items-center gap-2 px-1 text-xs font-semibold text-[#526B50]">
                      <Sparkles className="size-3.5" />
                      A little inspiration to get started
                    </div>
                    <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 xl:grid-cols-4">
                      {suggestions.map((item, index) => {
                        const Icon = item.icon;
                        const style = suggestionStyles[index];
                        return (
                          <button key={item.title} type="button" onClick={() => { setQuestion(item.prompt); composerRef.current?.focus(); }} title={item.description} className={`group flex min-w-0 items-center gap-2 rounded-xl border border-[#D1DCC8] bg-gradient-to-br ${style.card} px-3 py-3 text-left shadow-sm transition-all duration-200 motion-safe:hover:-translate-y-0.5 hover:shadow-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#849777]`}>
                            <span className={`flex size-8 shrink-0 items-center justify-center rounded-lg border ${style.icon}`}><Icon className="size-4" /></span>
                            <span className="min-w-0 flex-1 text-sm font-semibold leading-5 text-[#354431]">{item.title}</span>
                            <ArrowUpRight className="size-3.5 shrink-0 text-[#657B5D]" />
                          </button>
                        );
                      })}
                    </div>
                  </div>
                </>
              )}

              {/* Conversation area */}
              <div className={messages.length || progress || error ? "min-h-0 space-y-4 px-1 py-2 sm:px-2" : "h-0 overflow-hidden"}>
                {messages.map((message) => {
                  const isUser = message.role === "user";

                  return (
                    <div
                      key={message.id}
                      className={`flex w-full ${
                        isUser ? "justify-end" : "justify-start"
                      }`}
                    >
                      <div
                        className={
                          isUser
                            ? "w-fit max-w-[88%] rounded-[24px] rounded-br-md border border-[#B9CDAE] bg-gradient-to-br from-[#E4EEDC] to-[#D3E3C8] px-4 py-3 text-[#304831] shadow-[0_9px_25px_rgba(67,90,61,0.16)] sm:max-w-[78%]"
                            : "w-full max-w-[96%] rounded-[24px] rounded-tl-md border border-[#D7E2CF] bg-[#FCFDF8] p-4 text-[#303A32] shadow-[0_8px_28px_rgba(65,78,55,0.06)] backdrop-blur-xl sm:p-6"
                        }
                      >
                        {isUser ? (
                          <>
                            <div className="mb-2 flex items-center justify-end gap-2">
                              <span className="font-sans text-xs font-semibold text-[#52634D]">
                                You
                              </span>

                              <div className="flex size-7 items-center justify-center rounded-full bg-[#BFD2B4]">
                                <span className="font-sans text-xs font-bold">
                                  Y
                                </span>
                              </div>
                            </div>

                            <p className="whitespace-pre-wrap font-sans text-[15px] font-bold leading-7 text-[#304831]">
                              {message.content}
                            </p>
                          </>
                        ) : (
                          <>
                            {/* AI message heading */}
                            <div className="mb-4 flex flex-wrap items-center gap-2 border-b border-[#E3E8DE] pb-3">
                              <div className="flex size-8 items-center justify-center rounded-xl border border-[#DCE5D5] bg-[#EDF2E9] text-[#52634D]">
                                <Bot className="size-4" />
                              </div>

                              <span className="font-sans text-sm font-semibold text-[#43543D]">
                                RepoMind AI
                              </span>

                              {message.architecture_context_used && (
                                <Badge className="gap-1 rounded-full border border-[#C9D9C1] bg-[#EDF3E8] font-sans text-[10px] text-[#52634D] hover:bg-[#EDF3E8]">
                                  <Network className="size-3" />
                                  Architecture-aware
                                </Badge>
                              )}

                              {message.completion_status === "incomplete" && (
                                <Badge className="rounded-full border border-[#E8D6AF] bg-[#F8F0DF] font-sans text-[10px] text-[#94723C] hover:bg-[#F8F0DF]">
                                  Partial response
                                </Badge>
                              )}
                            </div>

                            {/* AI response typography */}
                            <div className="font-sans text-[14px] font-medium leading-7 text-[#465342] sm:text-[15px] [&_a]:font-semibold [&_a]:text-[#52634D] [&_blockquote]:my-4 [&_blockquote]:rounded-r-xl [&_blockquote]:border-l-4 [&_blockquote]:border-[#849777] [&_blockquote]:bg-[#EDF2E9]/70 [&_blockquote]:py-2 [&_blockquote]:pl-4 [&_blockquote]:italic [&_blockquote]:text-[#777B72] [&_h1]:mb-4 [&_h1]:mt-6 [&_h1]:text-2xl [&_h1]:font-semibold [&_h1]:text-[#303A32] [&_h2]:mb-3 [&_h2]:mt-5 [&_h2]:text-xl [&_h2]:font-semibold [&_h2]:text-[#3E5038] [&_h3]:mb-2 [&_h3]:mt-4 [&_h3]:text-lg [&_h3]:font-semibold [&_h3]:text-[#43543D] [&_li]:my-1 [&_ol]:mb-3 [&_ol]:list-decimal [&_ol]:space-y-1 [&_ol]:pl-6 [&_p]:mb-3 [&_p]:leading-7 [&_strong]:font-semibold [&_strong]:text-[#3E5038] [&_ul]:mb-3 [&_ul]:list-disc [&_ul]:space-y-1 [&_ul]:pl-6">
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
                                            borderRadius: "14px",
                                            padding: "18px",
                                            overflowX: "auto",
                                            fontSize: "13px",
                                            lineHeight: "1.7",
                                            border:
                                              "1px solid rgba(255,255,255,0.1)",
                                          }}
                                        >
                                          {String(children).replace(/\n$/, "")}
                                        </SyntaxHighlighter>
                                      );
                                    }

                                    return (
                                      <code
                                        className="rounded-md border border-[#DFE6D9] bg-[#EDF2E9] px-1.5 py-1 font-mono text-[13px] text-[#4C6244]"
                                        {...props}
                                      >
                                        {children}
                                      </code>
                                    );
                                  },

                                  table: ({ children }) => (
                                    <div className="my-4 overflow-x-auto rounded-xl border border-[#DDE5D8]">
                                      <table className="min-w-full border-collapse">
                                        {children}
                                      </table>
                                    </div>
                                  ),

                                  thead: ({ children }) => (
                                    <thead className="bg-[#EDF2E9]">
                                      {children}
                                    </thead>
                                  ),

                                  tbody: ({ children }) => (
                                    <tbody>{children}</tbody>
                                  ),

                                  tr: ({ children }) => (
                                    <tr className="border-b border-[#E1E6DC] last:border-0">
                                      {children}
                                    </tr>
                                  ),

                                  th: ({ children }) => (
                                    <th className="border-r border-[#E1E6DC] px-4 py-3 text-left font-semibold text-[#43543D] last:border-0">
                                      {children}
                                    </th>
                                  ),

                                  td: ({ children }) => (
                                    <td className="border-r border-[#E1E6DC] px-4 py-3 last:border-0">
                                      {children}
                                    </td>
                                  ),

                                  hr: () => (
                                    <hr className="my-6 border-[#E1E6DC]" />
                                  ),
                                }}
                              >
                                {formatAssistantDisplayContent(message.content)}
                              </ReactMarkdown>
                            </div>

                            {/* Architecture entities */}
                            {message.architecture_entities &&
                              message.architecture_entities.length > 0 && (
                                <div className="mt-5 rounded-2xl border border-[#DCE5D5] bg-[#F0F4EC]/75 p-4">
                                  <div className="mb-3 flex items-center gap-2 font-sans text-xs font-bold uppercase tracking-wider text-[#52634D]">
                                    <Network className="size-4" />
                                    Architectural entities (
                                    {message.architecture_entities.length})
                                  </div>

                                  <div className="flex flex-wrap gap-2">
                                    {message.architecture_entities.map(
                                      (ent, idx) => (
                                        <span
                                          key={idx}
                                          className="inline-flex items-center gap-1.5 rounded-xl border border-[#D8E2D1] bg-white/75 px-3 py-2 font-mono text-xs text-[#465740] shadow-sm"
                                          title={
                                            ent.details ||
                                            ent.file_path ||
                                            undefined
                                          }
                                        >
                                          <span className="font-sans text-[10px] uppercase text-[#8A9682]">
                                            {ent.entity_type}:
                                          </span>

                                          <span className="font-semibold">
                                            {ent.name}
                                          </span>

                                          {ent.file_path && (
                                            <span className="text-[11px] text-[#8A9682]">
                                              (
                                              {ent.file_path.split("/").pop()})
                                            </span>
                                          )}
                                        </span>
                                      )
                                    )}
                                  </div>
                                </div>
                              )}

                            {/* Sources */}
                            {message.sources &&
                              message.sources.length > 0 && (
                                <div className="mt-5 border-t border-[#E2E8DD] pt-4">
                                  <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                                    <h5 className="flex items-center gap-2 font-sans text-sm font-semibold text-[#43543D]">
                                      <FileCode2 className="size-4 text-[#71866A]" />
                                      Sources
                                    </h5>

                                    {message.citation_status && (
                                      <span className="rounded-full border border-[#DCE5D5] bg-[#EDF2E9] px-3 py-1 font-sans text-[11px] font-medium text-[#62765A]">
                                        {message.citation_status === "ALL_VALID"
                                          ? "Verified citations"
                                          : message.citation_status ===
                                              "PARTIALLY_VALID"
                                            ? "Partial citation coverage"
                                            : message.citation_status ===
                                                "NO_CITATIONS"
                                              ? "Unverified (no inline citations)"
                                              : message.citation_status ===
                                                  "ALL_INVALID"
                                                ? "Citations rejected"
                                                : "Fallback / unverified"}
                                      </span>
                                    )}
                                  </div>

                                  <div className="space-y-2">
                                    {message.sources.map((source, i) => (
                                      <div
                                        key={i}
                                        className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#E0E6DB] bg-white/55 px-3 py-3 font-sans text-xs"
                                      >
                                        <span className="break-all font-medium text-[#52634D]">
                                          📄 {source.file_path}
                                          {source.line_range
                                            ? `:${source.line_range}`
                                            : ""}
                                        </span>

                                        <div className="flex shrink-0 items-center gap-2">
                                          {typeof source.cited === "boolean" && (
                                            <span className="rounded-lg bg-[#EDF2E9] px-2 py-1 text-[10px] text-[#65795D]">
                                              {source.cited
                                                ? "Cited & verified"
                                                : "Retrieved context"}
                                            </span>
                                          )}

                                          <span className="text-[#8A9682]">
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
                    </div>
                  );
                })}

                {/* Premium analysis progress */}
                {loading && progress && (
                  <div
                    role="status"
                    aria-live="polite"
                    aria-label="Analyzing your repository"
                    className="relative max-w-[96%] overflow-hidden rounded-[26px] border border-white/90 bg-white/75 p-3 shadow-[0_12px_40px_rgba(65,78,55,0.08)] backdrop-blur-2xl sm:p-4"
                  >
                    <div className="pointer-events-none absolute -right-16 -top-20 size-48 rounded-full bg-[#A3B18A]/15 blur-3xl" />
                    <div className="pointer-events-none absolute -bottom-20 -left-16 size-48 rounded-full bg-[#D8C8A8]/20 blur-3xl" />

                    {/* Header */}
                    <div className="relative mb-1 flex items-center justify-between gap-3">
                      <div className="flex items-center gap-3">
                        <div className="relative flex size-9 items-center justify-center rounded-2xl border border-[#DCE5D5] bg-gradient-to-br from-[#EDF3E8] to-[#DFE9D8] text-[#526D49] shadow-sm">
                          <Sparkles className="size-4 animate-pulse" />
                          <span className="absolute -right-1 -top-1 size-3 rounded-full border-2 border-white bg-[#7F9B70]" />
                        </div>

                        <div>
                          <h4 className="font-sans text-sm font-semibold tracking-tight text-[#354431] sm:text-base">
                            RepoMind is thinking
                          </h4>
                          <p className="mt-0.5 font-sans text-xs text-[#727C6C]">
                            Working through your repository
                          </p>
                        </div>
                      </div>

                      <Button
                        type="button"
                        variant="ghost"
                        size="sm"
                        onClick={handleCancel}
                        className="h-8 gap-1.5 rounded-xl font-sans text-xs text-[#858C7E] transition-colors hover:bg-[#EDF2E9] hover:text-[#43543D]"
                      >
                        <X className="size-3.5" />
                        Cancel
                      </Button>
                    </div>

                    {/* Progress bar */}
                    <div className="relative mb-2">
                      <div className="mb-1 flex items-center justify-between">
                        <span className="font-sans text-[10px] font-semibold uppercase tracking-[0.18em] text-[#849777]">
                          Analysis journey
                        </span>
                        <span className="font-sans text-[11px] font-medium text-[#899382]">
                          {
                            progress.stages.filter(
                              (stage) => stage.status === "completed"
                            ).length
                          }{" "}
                          of {progress.stages.length} completed
                        </span>
                      </div>

                      <div className="h-1.5 overflow-hidden rounded-full bg-[#E9EDE5]">
                        <div
                          className="h-full rounded-full bg-gradient-to-r from-[#849777] via-[#71866A] to-[#526D49] shadow-[0_0_12px_rgba(113,134,106,0.25)] transition-all duration-700 ease-out"
                          style={{
                            width: `${
                              progress.stages.length
                                ? ((progress.stages.filter(
                                    (stage) => stage.status === "completed"
                                  ).length +
                                    progress.stages.filter(
                                      (stage) => stage.status === "active"
                                    ).length *
                                      0.5) /
                                    progress.stages.length) *
                                  100
                                : 0
                            }%`,
                          }}
                        />
                      </div>
                    </div>

                    {/* Stage bubbles */}
                    <div className="relative space-y-1">
                      {progress.stages.map((stage) => {
                        const isActive = stage.status === "active";
                        const isCompleted = stage.status === "completed";
                        const isSkipped = stage.status === "skipped";
                        const isFailed = stage.status === "failed";

                        return (
                          <div
                            key={stage.id}
                            className={`group relative flex items-center gap-2 rounded-xl border px-2 py-1 transition-all duration-300 ${
                              isActive
                                ? "border-[#C9D9C1] bg-gradient-to-r from-[#EDF3E9] to-[#F7F8F2] shadow-[0_5px_20px_rgba(82,109,73,0.09)]"
                                : isCompleted
                                  ? "border-transparent bg-white/40"
                                  : "border-transparent bg-white/20"
                            }`}
                          >
                            {/* Status bubble */}
                            <div
                              className={`relative flex size-7 shrink-0 items-center justify-center rounded-full border transition-all duration-300 ${
                                isCompleted
                                  ? "border-[#C7DCC0] bg-gradient-to-br from-[#E8F2E2] to-[#DCEAD5] text-[#5E8152] shadow-sm"
                                  : isActive
                                    ? "border-[#71866A] bg-gradient-to-br from-[#607957] to-[#465D40] text-white shadow-[0_0_0_5px_rgba(132,151,119,0.12)]"
                                    : isFailed
                                      ? "border-red-200 bg-red-50 text-red-500"
                                      : isSkipped
                                        ? "border-[#E2DED3] bg-[#F3F0E8] text-[#827B69]"
                                        : "border-[#E1E5DC] bg-white/80 text-[#B1B9AA]"
                              }`}
                            >
                              {isCompleted && (
                                <CheckCircle2 className="size-4" />
                              )}

                              {isActive && (
                                <>
                                  <Loader2 className="size-4 animate-spin" />
                                  <span className="absolute -inset-1 animate-ping rounded-full border border-[#849777]/30 opacity-40" />
                                </>
                              )}

                              {isFailed && <XCircle className="size-4" />}

                              {isSkipped && <Minus className="size-4" />}

                              {stage.status === "pending" && (
                                <Circle className="size-4" />
                              )}
                            </div>

                            {/* Stage information */}
                            <div className="min-w-0 flex-1">
                              <p
                                className={`font-sans text-xs transition-colors sm:text-sm ${
                                  isActive
                                    ? "font-semibold text-[#354431]"
                                    : isCompleted
                                      ? "font-medium text-[#62765A]"
                                      : isFailed
                                        ? "font-medium text-red-600"
                                        : "font-medium text-[#727C6C]"
                                }`}
                              >
                                {stage.label}
                              </p>

                              {isActive && (
                                <p className="mt-0.5 font-sans text-xs leading-4 text-[#7D8975]">
                                  {stage.description}
                                </p>
                              )}

                              {isSkipped && (
                                <p className="mt-0.5 font-sans text-[11px] text-[#827B69]">
                                  This step was skipped
                                </p>
                              )}

                              {isFailed && (
                                <p className="mt-0.5 font-sans text-[11px] text-red-500">
                                  This step could not be completed
                                </p>
                              )}
                            </div>

                            {/* Status label */}
                            <div className="shrink-0">
                              {isCompleted && (
                                <span className="rounded-full border border-[#D5E4CE] bg-[#EDF4E9] px-2 py-0.5 font-sans text-[10px] font-semibold text-[#66815B]">
                                  Done
                                </span>
                              )}

                              {isActive && (
                                <span className="rounded-full border border-[#C9D9C1] bg-white/80 px-2 py-0.5 font-sans text-[10px] font-semibold text-[#526D49]">
                                  Active
                                </span>
                              )}

                              {isSkipped && (
                                <span className="rounded-full border border-[#E6E1D6] bg-[#F6F3EC] px-2 py-0.5 font-sans text-[10px] font-medium text-[#99917E]">
                                  Skipped
                                </span>
                              )}

                              {isFailed && (
                                <span className="rounded-full border border-red-200 bg-red-50 px-2 py-0.5 font-sans text-[10px] font-semibold text-red-600">
                                  Failed
                                </span>
                              )}

                              {stage.status === "pending" && (
                                <span className="rounded-full bg-[#F3F4EF] px-2 py-0.5 font-sans text-[10px] font-medium text-[#A1A99A]">
                                  Waiting
                                </span>
                              )}
                            </div>
                          </div>
                        );
                      })}
                    </div>

                    {/* Footer */}
                    <div className="relative mt-2 flex items-center gap-2 border-t border-[#E7EAE2] pt-2">
                      <Sparkles className="size-3.5 shrink-0 text-[#849777]" />
                      <p className="font-sans text-[11px] font-medium text-[#899382]">
                        Please wait while RepoMind prepares your response.
                      </p>
                    </div>
                  </div>
                )}

                {/* Error and retry */}
                {error && (
                  <div
                    role="alert"
                    className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-red-200 bg-red-50/80 px-4 py-3 font-sans text-sm text-red-700"
                  >
                    <span>{error}</span>

                    {failedQuestion && !loading && (
                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        onClick={() => void handleSend(failedQuestion)}
                        className="h-8 gap-1.5 rounded-lg border-red-200 bg-white/70 font-sans text-xs text-red-700 hover:bg-red-100"
                      >
                        <RotateCcw className="size-3.5" />
                        Retry
                      </Button>
                    )}
                  </div>
                )}

                <div ref={bottomRef} />
              </div>

              </div>
              {/* Floating glass composer */}
              <div className={`relative z-10 shrink-0 rounded-[22px] border border-[#526B4E] bg-gradient-to-r from-[#40583E] via-[#455F42] to-[#526B4E] shadow-[0_8px_30px_rgba(65,88,58,0.12)] backdrop-blur-2xl transition-all duration-300 focus-within:border-[#829F76] focus-within:ring-4 focus-within:ring-[#A3B98F]/20 ${compactComposer ? "p-2" : "p-3 sm:p-4"}`}>
                <label htmlFor="repomind-question" className={compactComposer ? "sr-only" : "mb-2 flex items-center gap-2 px-1 text-sm font-bold text-[#F5F8EF]"}>
                  <Sparkles className="size-4 text-[#DCE8D4]" />
                  What&apos;s on your mind?
                </label>
                <div className={compactComposer ? "flex items-end gap-2" : "flex flex-col gap-2"}>
                <Textarea
                  id="repomind-question"
                  ref={composerRef}
                  placeholder={messages.length ? "Ask a follow-up question..." : "Ask RepoMind anything about your repository..."}
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  disabled={loading}
                  rows={compactComposer ? 1 : 6}
                  className={`min-w-0 flex-1 resize-none overflow-y-auto [field-sizing:fixed] motion-safe:transition-[height] motion-safe:duration-200 ${compactComposer ? "min-h-[56px] max-h-[140px]" : "min-h-[min(210px,30dvh)] max-h-[min(340px,38dvh)]"} rounded-xl border border-[#BDCFB2] !bg-[#FAFCF6] px-3 py-3 font-sans text-[15px] font-medium leading-7 text-[#304831] shadow-none placeholder:font-normal placeholder:text-[#697C63] focus-visible:ring-0 focus-visible:ring-offset-0`}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) {
                      e.preventDefault();
                      void handleSend();
                    }
                  }}
                />

                <div className={compactComposer ? "flex shrink-0 items-center pb-1" : "flex flex-wrap items-center justify-between gap-3 pt-1"}>
                  <p className={compactComposer ? "hidden" : "pl-2 font-sans text-xs text-[#E3EDDB]"}>
                    Enter to send · Shift + Enter for a new line
                  </p>

                  <Button
                    type="button"
                    onClick={() => void handleSend()}
                    disabled={
                      !question.trim() ||
                      loading ||
                      !enabled ||
                      !repositoryName
                    }
                    className="h-10 gap-2 rounded-xl border border-[#DCE8D4] bg-gradient-to-r from-[#E3EDDB] to-[#C8DBB9] px-5 font-sans text-sm font-semibold text-[#304831] shadow-md shadow-[#52634D]/20 transition-all duration-300 hover:-translate-y-0.5 hover:from-[#F5F8EF] hover:to-[#DCE8D4] hover:shadow-lg disabled:translate-y-0 disabled:opacity-45"
                  >
                    {loading ? (
                      <>
                        <Loader2 className="size-4 animate-spin" />
                        Thinking...
                      </>
                    ) : (
                      <>
                        Send
                        <Send className="size-4" />
                      </>
                    )}
                  </Button>
                </div>
                </div>
                {compactComposer && <p className="mt-1 px-1 text-[10px] text-[#E3EDDB]">Enter to send · Shift + Enter for a new line</p>}
              </div>
            </>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
