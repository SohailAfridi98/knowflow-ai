import { useCallback, useEffect, useState } from "react";
import { RefreshCw, ScrollText } from "lucide-react";
import { apiClient, ApiError } from "../api/client";
import { AVAILABLE_ROLES, type AuditLogEntry } from "../api/types";

interface AuditLogsViewProps {
  defaultWorkspaceId: string;
  refreshTrigger: number;
}

export function AuditLogsView({
  defaultWorkspaceId,
  refreshTrigger,
}: AuditLogsViewProps) {
  const [roleFilter, setRoleFilter] = useState<string>("ALL");
  const [workspaceFilter, setWorkspaceFilter] = useState(defaultWorkspaceId);
  const [limit, setLimit] = useState(50);
  const [logs, setLogs] = useState<AuditLogEntry[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchLogs = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await apiClient.listAuditLogs({
        userRole: roleFilter,
        workspaceId: workspaceFilter,
        limit,
      });
      setLogs(response.logs);
    } catch (err) {
      setError(
        err instanceof ApiError ? err.message : "Failed to load audit logs."
      );
    } finally {
      setLoading(false);
    }
  }, [roleFilter, workspaceFilter, limit]);

  useEffect(() => {
    void fetchLogs();
  }, [fetchLogs, refreshTrigger]);

  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <label className="block">
              <span className="mb-1 block text-xs text-slate-400">
                User Role
              </span>
              <select
                value={roleFilter}
                onChange={(e) => setRoleFilter(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
              >
                <option value="ALL">All Roles</option>
                {AVAILABLE_ROLES.map((r) => (
                  <option key={r} value={r}>
                    {r}
                  </option>
                ))}
              </select>
            </label>

            <label className="block">
              <span className="mb-1 block text-xs text-slate-400">
                Workspace
              </span>
              <input
                type="text"
                value={workspaceFilter}
                onChange={(e) => setWorkspaceFilter(e.target.value)}
                placeholder="All workspaces"
                className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100 placeholder:text-slate-600 focus:border-indigo-500 focus:outline-none"
              />
            </label>

            <label className="block">
              <span className="mb-1 block text-xs text-slate-400">Limit</span>
              <input
                type="number"
                min={5}
                max={200}
                value={limit}
                onChange={(e) =>
                  setLimit(
                    Math.max(5, Math.min(200, Number(e.target.value) || 50))
                  )
                }
                className="w-20 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
              />
            </label>
          </div>

          <button
            type="button"
            onClick={() => void fetchLogs()}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-slate-600 hover:text-white disabled:opacity-50"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`}
            />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      <div className="rounded-xl border border-slate-800 bg-slate-900/70">
        <div className="flex items-center justify-between border-b border-slate-800 px-4 py-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-white">
            <ScrollText className="h-4 w-4 text-indigo-400" />
            <span>Query Audit Trail ({logs.length})</span>
          </div>
          <span className="text-xs text-slate-500">Ordered newest-first</span>
        </div>

        {logs.length === 0 ? (
          <div className="p-6 text-center text-xs text-slate-400">
            No audit logs match the current filters.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-slate-950/60 text-[11px] uppercase text-slate-400">
                <tr>
                  <th className="px-4 py-2.5">Timestamp</th>
                  <th className="px-3 py-2.5">Role</th>
                  <th className="px-3 py-2.5">Workspace</th>
                  <th className="px-3 py-2.5">Question</th>
                  <th className="px-3 py-2.5">Route</th>
                  <th className="px-3 py-2.5 text-right">Conflicts</th>
                  <th className="px-3 py-2.5">Abstained</th>
                  <th className="px-4 py-2.5 text-right">Latency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80 text-slate-200">
                {logs.map((entry) => (
                  <tr
                    key={entry.id}
                    className="transition hover:bg-slate-800/30"
                  >
                    <td className="whitespace-nowrap px-4 py-2.5 font-mono text-[11px] text-slate-400">
                      {new Date(entry.timestamp).toLocaleString()}
                    </td>
                    <td className="whitespace-nowrap px-3 py-2.5">
                      <span className="rounded bg-indigo-500/15 px-2 py-0.5 font-medium text-indigo-200">
                        {entry.user_role}
                      </span>
                    </td>
                    <td className="whitespace-nowrap px-3 py-2.5 font-mono text-[11px] text-slate-300">
                      {entry.workspace_id}
                    </td>
                    <td className="max-w-md truncate px-3 py-2.5 text-slate-100">
                      {entry.question}
                    </td>
                    <td className="whitespace-nowrap px-3 py-2.5 font-mono text-[11px] text-slate-300">
                      {entry.route_taken}
                    </td>
                    <td className="whitespace-nowrap px-3 py-2.5 text-right">
                      {entry.conflict_count > 0 ? (
                        <span className="rounded-full bg-amber-500/20 px-2 py-0.5 font-semibold text-amber-300">
                          {entry.conflict_count}
                        </span>
                      ) : (
                        <span className="text-slate-500">0</span>
                      )}
                    </td>
                    <td className="whitespace-nowrap px-3 py-2.5">
                      {entry.abstained ? (
                        <span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-[10px] font-semibold uppercase text-amber-300">
                          Yes
                        </span>
                      ) : (
                        <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold uppercase text-emerald-300">
                          No
                        </span>
                      )}
                    </td>
                    <td className="whitespace-nowrap px-4 py-2.5 text-right font-mono text-[11px] text-slate-300">
                      {entry.latency_ms.toFixed(1)} ms
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
