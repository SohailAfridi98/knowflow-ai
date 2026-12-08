import {
  Children,
  Fragment,
  isValidElement,
  cloneElement,
  useState,
  type ReactElement,
  type ReactNode,
} from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  ShieldAlert,
  ShieldCheck,
  Table2,
} from "lucide-react";
import type {
  AgenticQueryResponse,
  BaselineQueryResponse,
  StructuredPayload,
} from "../api/types";

export type QueryResultEnvelope =
  | { mode: "agentic"; data: AgenticQueryResponse }
  | { mode: "baseline"; data: BaselineQueryResponse };

interface ResponsePanelProps {
  result: QueryResultEnvelope;
}

const INLINE_CITATION_SPLIT_RE = /(\[[^\]\[,]+?,\s*(?:p\.?|page)\s*\d+\])/gi;
const INLINE_CITATION_EXACT_RE = /^\[[^\]\[,]+?,\s*(?:p\.?|page)\s*\d+\]$/i;

function renderWithCitationBadges(node: ReactNode): ReactNode {
  return Children.map(node, (child, childIdx) => {
    if (typeof child === "string") {
      const parts = child.split(INLINE_CITATION_SPLIT_RE);
      if (parts.length === 1) {
        return child;
      }
      return (
        <Fragment key={childIdx}>
          {parts.map((part, idx) =>
            INLINE_CITATION_EXACT_RE.test(part) ? (
              <span
                key={idx}
                className="mx-0.5 inline-flex items-center rounded border border-indigo-500/40 bg-indigo-500/15 px-1.5 py-0.5 align-baseline font-mono text-[11px] font-medium text-indigo-200"
              >
                {part}
              </span>
            ) : (
              part
            )
          )}
        </Fragment>
      );
    }

    if (isValidElement<{ children?: ReactNode }>(child) && child.props.children) {
      return cloneElement(child as ReactElement<{ children?: ReactNode }>, {
        children: renderWithCitationBadges(child.props.children),
      });
    }

    return child;
  });
}

const MARKDOWN_COMPONENTS: Components = {
  p: ({ children }) => (
    <p className="mb-3 text-sm leading-relaxed text-slate-200 last:mb-0">
      {renderWithCitationBadges(children)}
    </p>
  ),
  ul: ({ children }) => (
    <ul className="mb-3 list-disc space-y-1.5 pl-5 text-sm text-slate-200 last:mb-0">
      {children}
    </ul>
  ),
  ol: ({ children }) => (
    <ol className="mb-3 list-decimal space-y-1.5 pl-5 text-sm text-slate-200 last:mb-0">
      {children}
    </ol>
  ),
  li: ({ children }) => (
    <li className="leading-relaxed">{renderWithCitationBadges(children)}</li>
  ),
  strong: ({ children }) => (
    <strong className="font-semibold text-white">
      {renderWithCitationBadges(children)}
    </strong>
  ),
  em: ({ children }) => (
    <em className="italic text-slate-100">
      {renderWithCitationBadges(children)}
    </em>
  ),
  h1: ({ children }) => (
    <h4 className="mb-2 mt-4 text-base font-semibold text-white first:mt-0">
      {renderWithCitationBadges(children)}
    </h4>
  ),
  h2: ({ children }) => (
    <h4 className="mb-2 mt-3 text-sm font-semibold text-white first:mt-0">
      {renderWithCitationBadges(children)}
    </h4>
  ),
  h3: ({ children }) => (
    <h5 className="mb-1.5 mt-3 text-xs font-semibold uppercase tracking-wide text-slate-300 first:mt-0">
      {renderWithCitationBadges(children)}
    </h5>
  ),
  blockquote: ({ children }) => (
    <blockquote className="mb-3 border-l-2 border-indigo-500/60 pl-3 text-sm text-slate-300">
      {renderWithCitationBadges(children)}
    </blockquote>
  ),
  code: ({ children }) => (
    <code className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-xs text-indigo-200">
      {children}
    </code>
  ),
};

function StructuredOutputCard({ payload }: { payload: StructuredPayload }) {
  if (payload.format === "comparison_matrix") {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
          <Table2 className="h-4 w-4 text-indigo-400" />
          <span>Structured Output — Comparison Matrix</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
              <tr>
                <th className="py-2 pr-3">Topic</th>
                <th className="py-2 pr-3">Document</th>
                <th className="py-2 pr-3">Rule Value</th>
                <th className="whitespace-nowrap py-2 pr-3">Effective</th>
                <th className="py-2 pr-3">Status</th>
                <th className="py-2 pr-3">Authority</th>
                <th className="py-2">Citation</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80 text-slate-200">
              {payload.rows.map((row, idx) => (
                <tr key={`${row.document}-${idx}`}>
                  <td className="py-2 pr-3 font-medium text-white">
                    {row.topic}
                  </td>
                  <td className="py-2 pr-3 font-mono text-[11px] text-slate-300">
                    {row.document}
                  </td>
                  <td className="py-2 pr-3">{row.rule_value}</td>
                  <td className="whitespace-nowrap py-2 pr-3 text-slate-400">
                    {row.effective_date ?? "—"}
                  </td>
                  <td className="py-2 pr-3">
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${
                        row.status === "active"
                          ? "bg-emerald-500/15 text-emerald-300"
                          : "bg-amber-500/15 text-amber-300"
                      }`}
                    >
                      {row.status}
                    </span>
                  </td>
                  <td className="py-2 pr-3">
                    {row.authoritative ? (
                      <span className="inline-flex items-center gap-1 text-emerald-300">
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        Authoritative
                      </span>
                    ) : (
                      <span className="text-slate-500">Superseded</span>
                    )}
                  </td>
                  <td className="py-2 font-mono text-[11px] text-indigo-300">
                    {row.citation}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    );
  }

  if (payload.format === "version_changelog") {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-white">
            <Table2 className="h-4 w-4 text-indigo-400" />
            <span>Structured Output — Version Changelog</span>
          </div>
          <span className="rounded-md border border-slate-700 bg-slate-950 px-2.5 py-0.5 font-mono text-xs text-slate-300">
            {payload.old_version} → {payload.new_version}
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
              <tr>
                <th className="py-2 pr-3">Change</th>
                <th className="py-2 pr-3">Topic</th>
                <th className="py-2 pr-3">Previous Rule</th>
                <th className="py-2 pr-3">New Rule</th>
                <th className="py-2">Citation</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80 text-slate-200">
              {payload.changes.map((chg, idx) => (
                <tr key={`${chg.topic}-${idx}`}>
                  <td className="py-2 pr-3">
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${
                        chg.change_type === "added"
                          ? "bg-emerald-500/15 text-emerald-300"
                          : chg.change_type === "removed"
                            ? "bg-rose-500/15 text-rose-300"
                            : "bg-indigo-500/20 text-indigo-200"
                      }`}
                    >
                      {chg.change_type}
                    </span>
                  </td>
                  <td className="py-2 pr-3 font-medium text-white">
                    {chg.topic}
                  </td>
                  <td className="py-2 pr-3 text-slate-400">
                    {chg.previous_rule ?? "—"}
                  </td>
                  <td className="py-2 pr-3 text-slate-100">
                    {chg.new_rule ?? "—"}
                  </td>
                  <td className="py-2 font-mono text-[11px] text-indigo-300">
                    {chg.citation}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    );
  }

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
        <Table2 className="h-4 w-4 text-indigo-400" />
        <span>Structured Output — Compliance Checklist</span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
            <tr>
              <th className="py-2 pr-3">Requirement</th>
              <th className="py-2 pr-3">Owner Role</th>
              <th className="py-2 pr-3">Deadline / Frequency</th>
              <th className="py-2">Citation</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/80 text-slate-200">
            {payload.items.map((item, idx) => (
              <tr key={`${item.requirement}-${idx}`}>
                <td className="py-2 pr-3 font-medium text-white">
                  {item.requirement}
                </td>
                <td className="py-2 pr-3 text-slate-300">{item.owner_role}</td>
                <td className="py-2 pr-3 text-amber-200">
                  {item.deadline_or_frequency}
                </td>
                <td className="py-2 font-mono text-[11px] text-indigo-300">
                  {item.source_citation}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function ResponsePanel({ result }: ResponsePanelProps) {
  const [traceOpen, setTraceOpen] = useState(false);

  const abstained = result.mode === "agentic" ? result.data.abstained : false;
  const authoritativeSource =
    result.mode === "agentic" ? result.data.authoritative_source : null;
  const conflicts = result.mode === "agentic" ? result.data.conflicts : [];
  const structuredPayload =
    result.mode === "agentic" ? result.data.structured_payload : null;
  const citations = result.data.citations;
  const retrievedChunks = result.data.retrieved_chunks;

  const trace =
    result.mode === "agentic"
      ? {
          route: result.data.trace.route,
          retryCount: result.data.trace.retry_count,
          retrievalMode: result.data.trace.retrieval_mode,
          chunkCount: result.data.trace.retrieved_chunk_count,
          verified: result.data.trace.verification_passed ? "Passed" : "Failed",
          latencyMs: result.data.trace.latency_ms,
          subQueries: result.data.trace.sub_queries,
        }
      : {
          route: `baseline:${result.data.retrieval_mode}`,
          retryCount: 0,
          retrievalMode: result.data.retrieval_mode,
          chunkCount: result.data.retrieved_chunks.length,
          verified: "N/A (Baseline)",
          latencyMs: result.data.latency_ms,
          subQueries: [] as string[],
        };

  return (
    <div className="space-y-4">
      {/* Abstention Banner or Grounded Markdown Answer */}
      {abstained ? (
        <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-4">
          <div className="flex items-start gap-3">
            <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />
            <div>
              <h3 className="text-sm font-semibold text-amber-200">
                Safe Abstention — Insufficient Evidence
              </h3>
              <p className="mt-1 text-sm leading-relaxed text-amber-100/90">
                {result.data.answer}
              </p>
            </div>
          </div>
        </div>
      ) : (
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-white">Grounded Answer</h3>
            {authoritativeSource && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-0.5 text-xs font-medium text-emerald-300">
                <ShieldCheck className="h-3.5 w-3.5" />
                <span>Authoritative: {authoritativeSource}</span>
              </span>
            )}
          </div>
          <div className="prose-invert max-w-none">
            <ReactMarkdown components={MARKDOWN_COMPONENTS}>
              {result.data.answer}
            </ReactMarkdown>
          </div>
        </div>
      )}

      {/* Policy Conflict Alert Cards */}
      {conflicts.length > 0 && (
        <div className="space-y-3">
          {conflicts.map((conflict, idx) => (
            <div
              key={`${conflict.topic}-${idx}`}
              className="rounded-xl border border-amber-500/40 bg-amber-950/20 p-4"
            >
              <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-amber-200">
                <AlertTriangle className="h-4 w-4 text-amber-400" />
                <span>Policy Conflict Detected: {conflict.topic}</span>
              </div>

              <div className="grid gap-3 md:grid-cols-2">
                <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
                  <p className="font-mono text-xs font-semibold text-slate-300">
                    {conflict.doc_a}
                  </p>
                  <p className="mt-1 text-xs text-slate-300">
                    {conflict.value_a}
                  </p>
                </div>

                <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
                  <p className="font-mono text-xs font-semibold text-slate-300">
                    {conflict.doc_b}
                  </p>
                  <p className="mt-1 text-xs text-slate-300">
                    {conflict.value_b}
                  </p>
                </div>
              </div>

              <div className="mt-3 flex flex-wrap items-center gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-200">
                <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
                <span>
                  <strong className="font-mono">
                    {conflict.authoritative_doc}
                  </strong>{" "}
                  is authoritative — {conflict.resolution_reason}
                </span>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Structured Output */}
      {structuredPayload && (
        <StructuredOutputCard payload={structuredPayload} />
      )}

      {/* Page-Level Citations */}
      {citations.length > 0 && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="mb-2.5 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
            <BookOpen className="h-3.5 w-3.5 text-indigo-400" />
            <span>Page-Level Citations ({citations.length})</span>
          </div>
          <ul className="space-y-1.5">
            {citations.map((cite) => (
              <li
                key={cite.chunk_id}
                className="flex flex-wrap items-center gap-2 rounded-lg border border-slate-800/80 bg-slate-950/60 px-3 py-1.5 text-xs"
              >
                <span className="font-mono font-medium text-indigo-300">
                  {cite.filename}
                </span>
                <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[11px] text-slate-200">
                  p. {cite.page_number}
                </span>
                {cite.section_heading && (
                  <span className="text-slate-400">
                    {cite.section_heading}
                  </span>
                )}
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Collapsible Execution Trace */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/50">
        <button
          type="button"
          onClick={() => setTraceOpen((prev) => !prev)}
          className="flex w-full items-center justify-between px-4 py-3 text-left text-xs font-semibold text-slate-300 transition hover:text-white"
        >
          <span className="flex items-center gap-2">
            <Cpu className="h-4 w-4 text-indigo-400" />
            <span>
              Execution Trace — Route:{" "}
              <span className="font-mono text-indigo-300">{trace.route}</span> ·{" "}
              {trace.latencyMs.toFixed(1)} ms
            </span>
          </span>
          {traceOpen ? (
            <ChevronDown className="h-4 w-4 text-slate-400" />
          ) : (
            <ChevronRight className="h-4 w-4 text-slate-400" />
          )}
        </button>

        {traceOpen && (
          <div className="space-y-4 border-t border-slate-800 px-4 py-4">
            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-5">
              <div className="rounded-lg border border-slate-800 bg-slate-950 p-2.5">
                <p className="text-[10px] uppercase text-slate-500">Route</p>
                <p className="mt-0.5 font-mono text-xs text-slate-100">
                  {trace.route}
                </p>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-950 p-2.5">
                <p className="text-[10px] uppercase text-slate-500">
                  Retrieval
                </p>
                <p className="mt-0.5 font-mono text-xs text-slate-100">
                  {trace.retrievalMode}
                </p>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-950 p-2.5">
                <p className="text-[10px] uppercase text-slate-500">Retries</p>
                <p className="mt-0.5 font-mono text-xs text-slate-100">
                  {trace.retryCount}
                </p>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-950 p-2.5">
                <p className="text-[10px] uppercase text-slate-500">Verified</p>
                <p className="mt-0.5 font-mono text-xs text-slate-100">
                  {trace.verified}
                </p>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-950 p-2.5">
                <p className="text-[10px] uppercase text-slate-500">Latency</p>
                <p className="mt-0.5 font-mono text-xs text-slate-100">
                  {trace.latencyMs.toFixed(1)} ms
                </p>
              </div>
            </div>

            {trace.subQueries.length > 0 && (
              <div>
                <p className="mb-1.5 text-[11px] font-semibold uppercase text-slate-400">
                  Decomposed Sub-Queries
                </p>
                <div className="flex flex-wrap gap-1.5">
                  {trace.subQueries.map((sq, idx) => (
                    <span
                      key={`${sq}-${idx}`}
                      className="rounded-md border border-slate-800 bg-slate-950 px-2 py-1 text-xs text-slate-300"
                    >
                      {sq}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {retrievedChunks.length > 0 && (
              <div>
                <p className="mb-1.5 text-[11px] font-semibold uppercase text-slate-400">
                  Retrieved Evidence Chunks ({retrievedChunks.length})
                </p>
                <div className="space-y-2">
                  {retrievedChunks.map((chunk) => (
                    <div
                      key={chunk.chunk_id}
                      className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5 text-xs"
                    >
                      <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
                        <span className="font-mono text-indigo-300">
                          {chunk.filename} (p. {chunk.page_number})
                        </span>
                        <span>
                          status={chunk.status} · score={chunk.score.toFixed(4)}
                        </span>
                      </div>
                      <p className="line-clamp-3 text-slate-300">
                        {chunk.text}
                      </p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
