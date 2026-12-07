import { useState, type FormEvent } from "react";
import { Loader2, Send, Sparkles, Zap } from "lucide-react";
import { apiClient, ApiError } from "../api/client";
import {
  OUTPUT_FORMATS,
  RETRIEVAL_MODES,
  type OutputFormat,
  type RetrievalMode,
  type UserRole,
} from "../api/types";
import { ResponsePanel, type QueryResultEnvelope } from "./ResponsePanel";

const DEMO_PROMPTS: readonly {
  label: string;
  question: string;
  suggestedFormat: OutputFormat;
}[] = [
  {
    label: "Leave Conflict (2024 vs 2026)",
    question:
      "How many annual paid vacation days do full-time employees get? Compare the 2024 handbook with the 2026 HR leave policy.",
    suggestedFormat: "comparison_matrix",
  },
  {
    label: "Carryover Version Diff",
    question:
      "How did the deadline for using carried-over annual vacation days change in the 2026 HR leave update?",
    suggestedFormat: "version_changelog",
  },
  {
    label: "Expense Compliance Checklist",
    question:
      "What are the itemized receipt requirements, approval thresholds, and submission deadlines for corporate expenses?",
    suggestedFormat: "compliance_checklist",
  },
  {
    label: "Unanswerable (401k Match)",
    question:
      "What percentage does Northstar Systems match for employee 401(k) retirement contributions?",
    suggestedFormat: "narrative",
  },
];

interface ChatWorkspaceProps {
  role: UserRole;
  workspaceId: string;
  onQueryCompleted: () => void;
}

export function ChatWorkspace({
  role,
  workspaceId,
  onQueryCompleted,
}: ChatWorkspaceProps) {
  const [engineMode, setEngineMode] = useState<"agentic" | "baseline">(
    "agentic"
  );
  const [outputFormat, setOutputFormat] = useState<OutputFormat>("narrative");
  const [retrievalMode, setRetrievalMode] =
    useState<RetrievalMode>("hybrid_rerank");
  const [includeArchived, setIncludeArchived] = useState(true);
  const [topK, setTopK] = useState(5);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<QueryResultEnvelope | null>(null);

  async function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const cleaned = question.trim();
    if (!cleaned) {
      setError("Enter a question to run.");
      return;
    }

    setLoading(true);
    setError(null);
    try {
      if (engineMode === "agentic") {
        const data = await apiClient.queryAgent({
          question: cleaned,
          role,
          workspaceId,
          includeArchived,
          outputFormat,
          topK,
        });
        setResult({ mode: "agentic", data });
      } else {
        const data = await apiClient.queryBaseline({
          question: cleaned,
          role,
          workspaceId,
          includeArchived,
          retrievalMode,
          topK,
        });
        setResult({ mode: "baseline", data });
      }
      onQueryCompleted();
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : "Query failed.";
      setError(msg);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-5">
      {/* Control Bar */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div className="grid gap-3 md:grid-cols-12 md:items-end">
          {/* Engine Mode Toggle */}
          <div className="md:col-span-4">
            <span className="mb-1.5 block text-xs font-medium text-slate-400">
              Orchestration Mode
            </span>
            <div className="grid grid-cols-2 rounded-lg border border-slate-700 bg-slate-950 p-1">
              <button
                type="button"
                onClick={() => setEngineMode("agentic")}
                className={`flex items-center justify-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-semibold transition ${
                  engineMode === "agentic"
                    ? "bg-indigo-600 text-white shadow"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <Sparkles className="h-3.5 w-3.5" />
                <span>Agentic Verified</span>
              </button>
              <button
                type="button"
                onClick={() => setEngineMode("baseline")}
                className={`flex items-center justify-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-semibold transition ${
                  engineMode === "baseline"
                    ? "bg-indigo-600 text-white shadow"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <Zap className="h-3.5 w-3.5" />
                <span>Fast Baseline</span>
              </button>
            </div>
          </div>

          {/* Output Format OR Retrieval Mode */}
          <div className="md:col-span-4">
            {engineMode === "agentic" ? (
              <label className="block">
                <span className="mb-1.5 block text-xs font-medium text-slate-400">
                  Output Format
                </span>
                <select
                  value={outputFormat}
                  onChange={(e) =>
                    setOutputFormat(e.target.value as OutputFormat)
                  }
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs font-medium text-slate-100 focus:border-indigo-500 focus:outline-none"
                >
                  {OUTPUT_FORMATS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </label>
            ) : (
              <label className="block">
                <span className="mb-1.5 block text-xs font-medium text-slate-400">
                  Retrieval Mode
                </span>
                <select
                  value={retrievalMode}
                  onChange={(e) =>
                    setRetrievalMode(e.target.value as RetrievalMode)
                  }
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs font-medium text-slate-100 focus:border-indigo-500 focus:outline-none"
                >
                  {RETRIEVAL_MODES.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </label>
            )}
          </div>

          {/* Top-K */}
          <div className="md:col-span-2">
            <label className="block">
              <span className="mb-1.5 block text-xs font-medium text-slate-400">
                Top-K
              </span>
              <input
                type="number"
                min={1}
                max={20}
                value={topK}
                onChange={(e) =>
                  setTopK(Math.max(1, Math.min(20, Number(e.target.value) || 5)))
                }
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
              />
            </label>
          </div>

          {/* Include Archived Toggle */}
          <div className="md:col-span-2">
            <label className="flex cursor-pointer items-center gap-2 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-200">
              <input
                type="checkbox"
                checked={includeArchived}
                onChange={(e) => setIncludeArchived(e.target.checked)}
                className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-900 text-indigo-500 focus:ring-indigo-500"
              />
              <span>Archived</span>
            </label>
          </div>
        </div>

        {/* Quick Demo Prompt Pills */}
        <div className="mt-4 flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-medium text-slate-500">
            Quick prompts:
          </span>
          {DEMO_PROMPTS.map((demo) => (
            <button
              key={demo.label}
              type="button"
              onClick={() => {
                setQuestion(demo.question);
                if (engineMode === "agentic") {
                  setOutputFormat(demo.suggestedFormat);
                }
              }}
              className="rounded-full border border-slate-700/80 bg-slate-950 px-3 py-1 text-[11px] text-slate-300 transition hover:border-indigo-500/70 hover:text-indigo-200"
            >
              {demo.label}
            </button>
          ))}
        </div>

        {/* Query Form */}
        <form onSubmit={handleSubmit} className="mt-4 space-y-3">
          <textarea
            rows={3}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask a policy, compliance, or multi-document version comparison question..."
            className="w-full rounded-xl border border-slate-700 bg-slate-950 px-4 py-3 text-sm text-slate-100 placeholder:text-slate-500 focus:border-indigo-500 focus:outline-none"
          />
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-xs text-slate-500">
              Pre-filtered for role{" "}
              <span className="font-mono text-slate-300">{role}</span> in
              workspace{" "}
              <span className="font-mono text-slate-300">
                {workspaceId || "default"}
              </span>
            </p>
            <button
              type="submit"
              disabled={loading || !question.trim()}
              className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>Verifying...</span>
                </>
              ) : (
                <>
                  <Send className="h-3.5 w-3.5" />
                  <span>Run Intelligence Query</span>
                </>
              )}
            </button>
          </div>
        </form>
      </div>

      {/* Error Callout */}
      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* Loading Spinner & Progress Skeleton */}
      {loading && (
        <div className="space-y-4 rounded-xl border border-indigo-500/30 bg-slate-900/70 p-5">
          <div className="flex items-center gap-3">
            <Loader2 className="h-5 w-5 shrink-0 animate-spin text-indigo-400" />
            <div>
              <p className="text-sm font-semibold text-white">
                {engineMode === "agentic"
                  ? "Routing query → Retrieving evidence → Verifying conflicts..."
                  : "Embedding query → Retrieving RBAC-filtered chunks → Synthesizing answer..."}
              </p>
              <p className="mt-0.5 text-xs text-slate-400">
                Enforcing role <span className="font-mono text-indigo-300">{role}</span>{" "}
                pre-filters in workspace{" "}
                <span className="font-mono text-slate-300">{workspaceId || "default"}</span>
              </p>
            </div>
          </div>

          {engineMode === "agentic" && (
            <div className="grid gap-2 sm:grid-cols-3">
              <div className="rounded-lg border border-indigo-500/30 bg-indigo-500/10 px-3 py-2 text-xs text-indigo-200">
                1. Route &amp; Decompose Query
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 text-xs text-slate-300">
                2. Hybrid + Rerank Retrieval
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 text-xs text-slate-300">
                3. Grounding &amp; Conflict Verification
              </div>
            </div>
          )}

          <div className="animate-pulse space-y-2.5 pt-1">
            <div className="h-3.5 w-3/4 rounded bg-slate-800" />
            <div className="h-3.5 w-full rounded bg-slate-800" />
            <div className="h-3.5 w-5/6 rounded bg-slate-800" />
            <div className="mt-3 flex gap-2 pt-2">
              <div className="h-6 w-36 rounded-md bg-slate-800/80" />
              <div className="h-6 w-32 rounded-md bg-slate-800/80" />
            </div>
          </div>
        </div>
      )}

      {/* Results */}
      {!loading && result && <ResponsePanel result={result} />}
    </div>
  );
}
