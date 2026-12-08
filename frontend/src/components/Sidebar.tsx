import {
  CheckCircle2,
  Database,
  FolderOpen,
  RefreshCw,
  Shield,
  WifiOff,
} from "lucide-react";
import { getApiBaseUrl } from "../api/client";
import {
  AVAILABLE_ROLES,
  type DocumentMetadata,
  type HealthResponse,
  type UserRole,
} from "../api/types";

interface SidebarProps {
  role: UserRole;
  workspaceId: string;
  health: HealthResponse | null;
  healthError: string | null;
  documents: DocumentMetadata[];
  loadingDocs: boolean;
  onRoleChange: (role: UserRole) => void;
  onWorkspaceChange: (workspaceId: string) => void;
  onRefreshAll: () => void;
  onOpenDocumentsTab: () => void;
}

export function Sidebar({
  role,
  workspaceId,
  health,
  healthError,
  documents,
  loadingDocs,
  onRoleChange,
  onWorkspaceChange,
  onRefreshAll,
  onOpenDocumentsTab,
}: SidebarProps) {
  const activeCount = documents.filter((d) => d.status === "active").length;
  const archivedCount = documents.length - activeCount;
  const totalChunks = documents.reduce((sum, doc) => sum + doc.chunk_count, 0);

  return (
    <aside className="flex w-full flex-col border-b border-slate-800 bg-slate-900/70 lg:h-full lg:w-72 lg:shrink-0 lg:border-b-0 lg:border-r">
      {/* Brand & API Health */}
      <div className="border-b border-slate-800 px-5 py-4">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-lg font-semibold tracking-tight text-white">
              KnowFlow AI
            </h1>
            <p className="text-xs text-slate-400">
              Enterprise Document Intelligence
            </p>
          </div>
          <button
            type="button"
            onClick={onRefreshAll}
            title="Refresh health and corpus summary"
            className="rounded-lg border border-slate-700 bg-slate-800/80 p-1.5 text-slate-300 transition hover:border-slate-600 hover:text-white"
          >
            <RefreshCw
              className={`h-4 w-4 ${loadingDocs ? "animate-spin" : ""}`}
            />
          </button>
        </div>

        <div className="mt-3 flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 text-xs">
          {health ? (
            <>
              <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
              <div className="min-w-0 flex-1">
                <span className="font-medium text-emerald-300">
                  API Online ({health.environment})
                </span>
                <p className="truncate text-[11px] text-slate-500">
                  {getApiBaseUrl() || "Same-origin (/api/v1)"}
                </p>
              </div>
            </>
          ) : (
            <>
              <WifiOff className="h-4 w-4 shrink-0 text-rose-400" />
              <div className="min-w-0 flex-1">
                <span className="font-medium text-rose-300">
                  Backend Unreachable
                </span>
                <p className="truncate text-[11px] text-slate-500">
                  {healthError || getApiBaseUrl()}
                </p>
              </div>
            </>
          )}
        </div>
      </div>

      {/* RBAC Context & Compact Corpus Summary */}
      <div className="flex-1 space-y-5 overflow-y-auto px-5 py-5">
        <section className="space-y-3">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
            <Shield className="h-3.5 w-3.5 text-indigo-400" />
            <span>RBAC Security Context</span>
          </div>

          <label className="block">
            <span className="mb-1 block text-xs text-slate-400">
              Active Role
            </span>
            <select
              value={role}
              onChange={(e) => onRoleChange(e.target.value as UserRole)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs font-medium text-slate-100 focus:border-indigo-500 focus:outline-none"
            >
              {AVAILABLE_ROLES.map((r) => (
                <option key={r} value={r}>
                  {r}
                </option>
              ))}
            </select>
          </label>

          <label className="block">
            <span className="mb-1 block text-xs text-slate-400">
              Workspace ID
            </span>
            <input
              type="text"
              value={workspaceId}
              onChange={(e) => onWorkspaceChange(e.target.value)}
              placeholder="default"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 placeholder:text-slate-600 focus:border-indigo-500 focus:outline-none"
            />
          </label>
        </section>

        <section className="space-y-3 border-t border-slate-800 pt-5">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
            <Database className="h-3.5 w-3.5 text-indigo-400" />
            <span>Corpus Summary</span>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
              <p className="text-[10px] uppercase text-slate-500">Documents</p>
              <p className="mt-1 text-lg font-semibold text-white">
                {documents.length}
              </p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3">
              <p className="text-[10px] uppercase text-slate-500">Chunks</p>
              <p className="mt-1 text-lg font-semibold text-white">
                {totalChunks}
              </p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
              <p className="text-[10px] uppercase text-slate-500">Active</p>
              <p className="mt-0.5 text-sm font-semibold text-emerald-300">
                {activeCount}
              </p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
              <p className="text-[10px] uppercase text-slate-500">Archived</p>
              <p className="mt-0.5 text-sm font-semibold text-amber-300">
                {archivedCount}
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onOpenDocumentsTab}
            className="flex w-full items-center justify-center gap-2 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs font-medium text-slate-200 transition hover:border-indigo-500/70 hover:text-indigo-200"
          >
            <FolderOpen className="h-3.5 w-3.5" />
            <span>Manage Documents</span>
          </button>
        </section>
      </div>
    </aside>
  );
}
