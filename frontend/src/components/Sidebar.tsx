import { useState, type FormEvent } from "react";
import {
  Archive,
  CheckCircle2,
  Database,
  FileText,
  RefreshCw,
  Shield,
  Trash2,
  Upload,
  WifiOff,
} from "lucide-react";
import { apiClient, ApiError, getApiBaseUrl } from "../api/client";
import {
  AVAILABLE_ROLES,
  type DocumentMetadata,
  type DocumentStatus,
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
}: SidebarProps) {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [version, setVersion] = useState("1.0");
  const [effectiveDate, setEffectiveDate] = useState("");
  const [status, setStatus] = useState<DocumentStatus>("active");
  const [allowedRoles, setAllowedRoles] = useState<UserRole[]>(["All"]);
  const [uploading, setUploading] = useState(false);
  const [uploadFeedback, setUploadFeedback] = useState<{
    kind: "success" | "error";
    text: string;
  } | null>(null);
  const [mutatingDocId, setMutatingDocId] = useState<string | null>(null);

  function toggleRoleTag(target: UserRole) {
    setAllowedRoles((prev) =>
      prev.includes(target)
        ? prev.length > 1
          ? prev.filter((item) => item !== target)
          : prev
        : [...prev, target]
    );
  }

  async function handleUpload(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!selectedFile) {
      setUploadFeedback({
        kind: "error",
        text: "Select a .pdf, .docx, or .txt file first.",
      });
      return;
    }

    setUploading(true);
    setUploadFeedback(null);
    try {
      const result = await apiClient.uploadDocument({
        file: selectedFile,
        workspaceId,
        allowedRoles,
        version,
        effectiveDate,
        status,
        role,
      });
      setUploadFeedback({
        kind: "success",
        text: `Indexed ${result.filename} (${result.chunk_count} chunks)`,
      });
      setSelectedFile(null);
      onRefreshAll();
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : "Upload failed.";
      setUploadFeedback({ kind: "error", text: msg });
    } finally {
      setUploading(false);
    }
  }

  async function handleToggleStatus(doc: DocumentMetadata) {
    const nextStatus: DocumentStatus =
      doc.status === "active" ? "archived" : "active";
    setMutatingDocId(doc.doc_id);
    try {
      await apiClient.updateDocumentStatus(doc.doc_id, nextStatus, {
        role,
        workspaceId,
      });
      onRefreshAll();
    } catch (err) {
      const msg =
        err instanceof ApiError ? err.message : "Status update failed.";
      setUploadFeedback({ kind: "error", text: msg });
    } finally {
      setMutatingDocId(null);
    }
  }

  async function handleDelete(doc: DocumentMetadata) {
    setMutatingDocId(doc.doc_id);
    try {
      await apiClient.deleteDocument(doc.doc_id, { role, workspaceId });
      onRefreshAll();
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : "Delete failed.";
      setUploadFeedback({ kind: "error", text: msg });
    } finally {
      setMutatingDocId(null);
    }
  }

  return (
    <aside className="flex h-full w-full flex-col border-r border-slate-800 bg-slate-900/70 lg:w-96 lg:shrink-0">
      {/* Brand & Backend Health */}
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
            title="Refresh health and registry"
            className="rounded-lg border border-slate-700 bg-slate-800/80 p-1.5 text-slate-300 transition hover:border-slate-600 hover:text-white"
          >
            <RefreshCw className="h-4 w-4" />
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
                  {getApiBaseUrl()}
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

      {/* Scrollable Sidebar Body */}
      <div className="flex-1 space-y-5 overflow-y-auto px-5 py-4">
        {/* RBAC Context */}
        <section className="space-y-3">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
            <Shield className="h-3.5 w-3.5 text-indigo-400" />
            <span>RBAC Security Context</span>
          </div>

          <div className="grid grid-cols-2 gap-2.5">
            <label className="block">
              <span className="mb-1 block text-xs text-slate-400">
                Active Role
              </span>
              <select
                value={role}
                onChange={(e) => onRoleChange(e.target.value as UserRole)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs font-medium text-slate-100 focus:border-indigo-500 focus:outline-none"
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
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 placeholder:text-slate-600 focus:border-indigo-500 focus:outline-none"
              />
            </label>
          </div>
        </section>

        {/* Document Uploader */}
        <section className="space-y-3 border-t border-slate-800 pt-4">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
            <Upload className="h-3.5 w-3.5 text-indigo-400" />
            <span>Upload Policy Document</span>
          </div>

          <form onSubmit={handleUpload} className="space-y-2.5">
            <label className="flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed border-slate-700 bg-slate-950/60 px-3 py-3 text-center transition hover:border-indigo-500/70">
              <FileText className="mb-1 h-4 w-4 text-slate-400" />
              <span className="max-w-full truncate text-xs font-medium text-slate-200">
                {selectedFile ? selectedFile.name : "Choose .pdf, .docx, or .txt"}
              </span>
              <input
                type="file"
                accept=".pdf,.docx,.txt"
                onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
                className="hidden"
              />
            </label>

            <div className="grid grid-cols-2 gap-2">
              <label className="block">
                <span className="mb-1 block text-[11px] text-slate-400">
                  Version
                </span>
                <input
                  type="text"
                  value={version}
                  onChange={(e) => setVersion(e.target.value)}
                  placeholder="2026.1"
                  className="w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
                />
              </label>

              <label className="block">
                <span className="mb-1 block text-[11px] text-slate-400">
                  Status
                </span>
                <select
                  value={status}
                  onChange={(e) => setStatus(e.target.value as DocumentStatus)}
                  className="w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
                >
                  <option value="active">active</option>
                  <option value="archived">archived</option>
                </select>
              </label>
            </div>

            <label className="block">
              <span className="mb-1 block text-[11px] text-slate-400">
                Effective Date (YYYY-MM-DD)
              </span>
              <input
                type="text"
                value={effectiveDate}
                onChange={(e) => setEffectiveDate(e.target.value)}
                placeholder="2026-01-01"
                className="w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-100 placeholder:text-slate-600 focus:border-indigo-500 focus:outline-none"
              />
            </label>

            <div>
              <span className="mb-1 block text-[11px] text-slate-400">
                Allowed Roles
              </span>
              <div className="flex flex-wrap gap-1.5">
                {AVAILABLE_ROLES.map((r) => {
                  const selected = allowedRoles.includes(r);
                  return (
                    <button
                      key={r}
                      type="button"
                      onClick={() => toggleRoleTag(r)}
                      className={`rounded-md border px-2 py-0.5 text-[11px] font-medium transition ${
                        selected
                          ? "border-indigo-500 bg-indigo-500/20 text-indigo-200"
                          : "border-slate-700 bg-slate-950 text-slate-400 hover:border-slate-600"
                      }`}
                    >
                      {r}
                    </button>
                  );
                })}
              </div>
            </div>

            <button
              type="submit"
              disabled={uploading || !selectedFile}
              className="flex w-full items-center justify-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Upload className="h-3.5 w-3.5" />
              <span>{uploading ? "Indexing..." : "Upload & Index"}</span>
            </button>

            {uploadFeedback && (
              <p
                className={`rounded-md px-2.5 py-1.5 text-xs ${
                  uploadFeedback.kind === "success"
                    ? "bg-emerald-500/15 text-emerald-300"
                    : "bg-rose-500/15 text-rose-300"
                }`}
              >
                {uploadFeedback.text}
              </p>
            )}
          </form>
        </section>

        {/* Document Registry */}
        <section className="space-y-2.5 border-t border-slate-800 pt-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
              <Database className="h-3.5 w-3.5 text-indigo-400" />
              <span>Registry ({documents.length})</span>
            </div>
            {loadingDocs && (
              <span className="text-[11px] text-slate-500">Syncing...</span>
            )}
          </div>

          {documents.length === 0 ? (
            <div className="rounded-lg border border-slate-800 bg-slate-950/50 p-3 text-xs text-slate-400">
              No documents indexed in workspace{" "}
              <span className="font-mono text-slate-200">
                {workspaceId || "default"}
              </span>
              . Upload a policy above to get started.
            </div>
          ) : (
            <div className="space-y-2">
              {documents.map((doc) => {
                const isBusy = mutatingDocId === doc.doc_id;
                const isActive = doc.status === "active";
                return (
                  <div
                    key={doc.doc_id}
                    className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <p className="truncate text-xs font-medium text-slate-100">
                          {doc.filename}
                        </p>
                        <p className="mt-0.5 text-[11px] text-slate-400">
                          v{doc.version}
                          {doc.effective_date ? ` · ${doc.effective_date}` : ""} ·{" "}
                          {doc.chunk_count} chunks
                        </p>
                      </div>
                      <span
                        className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${
                          isActive
                            ? "bg-emerald-500/15 text-emerald-300"
                            : "bg-amber-500/15 text-amber-300"
                        }`}
                      >
                        {doc.status}
                      </span>
                    </div>

                    <div className="mt-1.5 flex flex-wrap gap-1">
                      {doc.allowed_roles.map((r) => (
                        <span
                          key={r}
                          className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300"
                        >
                          {r}
                        </span>
                      ))}
                    </div>

                    <div className="mt-2.5 flex items-center gap-1.5">
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => handleToggleStatus(doc)}
                        className="flex flex-1 items-center justify-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] font-medium text-slate-200 transition hover:border-slate-500 disabled:opacity-50"
                      >
                        <Archive className="h-3 w-3" />
                        <span>Set {isActive ? "archived" : "active"}</span>
                      </button>
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => handleDelete(doc)}
                        title="Delete document"
                        className="rounded-md border border-rose-500/30 bg-rose-500/10 p-1 text-rose-300 transition hover:bg-rose-500/20 disabled:opacity-50"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      </div>
    </aside>
  );
}
