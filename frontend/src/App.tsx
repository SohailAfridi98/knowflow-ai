import { useCallback, useEffect, useState } from "react";
import { FolderOpen, MessageSquare, ScrollText, Shield } from "lucide-react";
import { apiClient, ApiError } from "./api/client";
import type { DocumentMetadata, HealthResponse, UserRole } from "./api/types";
import { AuditLogsView } from "./components/AuditLogsView";
import { ChatWorkspace } from "./components/ChatWorkspace";
import { DocumentsView } from "./components/DocumentsView";
import { Sidebar } from "./components/Sidebar";

type ActiveTab = "chat" | "documents" | "audit";

export function App() {
  const [role, setRole] = useState<UserRole>("Admin");
  const [workspaceId, setWorkspaceId] = useState("default");
  const [activeTab, setActiveTab] = useState<ActiveTab>("chat");

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [documents, setDocuments] = useState<DocumentMetadata[]>([]);
  const [loadingDocs, setLoadingDocs] = useState(false);
  const [auditRefreshCount, setAuditRefreshCount] = useState(0);

  const refreshBackendState = useCallback(async () => {
    try {
      const h = await apiClient.health();
      setHealth(h);
      setHealthError(null);
    } catch (err) {
      setHealth(null);
      setHealthError(
        err instanceof ApiError ? err.message : "Backend offline"
      );
    }

    setLoadingDocs(true);
    try {
      const resp = await apiClient.listDocuments(workspaceId || "default");
      setDocuments(resp.documents);
    } catch {
      setDocuments([]);
    } finally {
      setLoadingDocs(false);
    }
  }, [workspaceId]);

  useEffect(() => {
    void refreshBackendState();
  }, [refreshBackendState]);

  return (
    <div className="flex min-h-screen flex-col bg-slate-950 text-slate-100 lg:h-screen lg:flex-row lg:overflow-hidden">
      <Sidebar
        role={role}
        workspaceId={workspaceId}
        health={health}
        healthError={healthError}
        documents={documents}
        loadingDocs={loadingDocs}
        onRoleChange={setRole}
        onWorkspaceChange={setWorkspaceId}
        onRefreshAll={() => void refreshBackendState()}
        onOpenDocumentsTab={() => setActiveTab("documents")}
      />

      <main className="flex flex-1 flex-col overflow-hidden">
        {/* Top Workspace Header & Tab Switcher */}
        <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-slate-900/50 px-6 py-3.5">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setActiveTab("chat")}
              className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                activeTab === "chat"
                  ? "bg-indigo-600 text-white shadow"
                  : "text-slate-400 hover:bg-slate-800 hover:text-slate-100"
              }`}
            >
              <MessageSquare className="h-3.5 w-3.5" />
              <span>Intelligence Chat</span>
            </button>

            <button
              type="button"
              onClick={() => setActiveTab("documents")}
              className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                activeTab === "documents"
                  ? "bg-indigo-600 text-white shadow"
                  : "text-slate-400 hover:bg-slate-800 hover:text-slate-100"
              }`}
            >
              <FolderOpen className="h-3.5 w-3.5" />
              <span>Documents</span>
              <span
                className={`rounded-full px-1.5 py-0.5 text-[10px] ${
                  activeTab === "documents"
                    ? "bg-indigo-500/50 text-white"
                    : "bg-slate-800 text-slate-300"
                }`}
              >
                {documents.length}
              </span>
            </button>

            <button
              type="button"
              onClick={() => setActiveTab("audit")}
              className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                activeTab === "audit"
                  ? "bg-indigo-600 text-white shadow"
                  : "text-slate-400 hover:bg-slate-800 hover:text-slate-100"
              }`}
            >
              <ScrollText className="h-3.5 w-3.5" />
              <span>Audit Logs</span>
            </button>
          </div>

          <div className="flex items-center gap-2 rounded-full border border-slate-800 bg-slate-950 px-3 py-1 text-xs">
            <Shield className="h-3.5 w-3.5 text-indigo-400" />
            <span className="text-slate-400">Role:</span>
            <span className="font-semibold text-indigo-300">{role}</span>
            <span className="text-slate-600">|</span>
            <span className="text-slate-400">Workspace:</span>
            <span className="font-mono text-slate-200">
              {workspaceId || "default"}
            </span>
          </div>
        </header>

        {/* Active Tab Viewport */}
        <div className="flex-1 overflow-y-auto px-6 py-5">
          <div className="mx-auto max-w-6xl">
            {activeTab === "chat" ? (
              <ChatWorkspace
                role={role}
                workspaceId={workspaceId}
                onQueryCompleted={() =>
                  setAuditRefreshCount((prev) => prev + 1)
                }
              />
            ) : activeTab === "documents" ? (
              <DocumentsView
                role={role}
                workspaceId={workspaceId}
                documents={documents}
                loadingDocs={loadingDocs}
                onRefreshAll={() => void refreshBackendState()}
              />
            ) : (
              <AuditLogsView
                defaultWorkspaceId={workspaceId}
                refreshTrigger={auditRefreshCount}
              />
            )}
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;
