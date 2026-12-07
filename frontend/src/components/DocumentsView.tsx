import { useState, type FormEvent } from "react";
import {
  Archive,
  Database,
  FileText,
  RefreshCw,
  Trash2,
  Upload,
} from "lucide-react";
import { apiClient, ApiError } from "../api/client";
import {
  AVAILABLE_ROLES,
  type DocumentMetadata,
  type DocumentStatus,
  type UserRole,
} from "../api/types";

interface DocumentsViewProps {
  role: UserRole;
  workspaceId: string;
  documents: DocumentMetadata[];
  loadingDocs: boolean;
  onRefreshAll: () => void;
}

export function DocumentsView({
  role,
  workspaceId,
  documents,
  loadingDocs,
  onRefreshAll,
}: DocumentsViewProps) {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [version, setVersion] = useState("1.0");
  const [effectiveDate, setEffectiveDate] = useState("");
  const [status, setStatus] = useState<DocumentStatus>("active");
  const [allowedRoles, setAllowedRoles] = useState<UserRole[]>(["All"]);
  const [uploading, setUploading] = useState(false);
  const [feedback, setFeedback] = useState<{
    kind: "success" | "error";
    text: string;
  } | null>(null);
  const [mutatingDocId, setMutatingDocId] = useState<string | null>(null);
  const [statusFilter, setStatusFilter] = useState<"all" | DocumentStatus>(
    "all"
  );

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
      setFeedback({
        kind: "error",
        text: "Select a .pdf, .docx, or .txt file first.",
      });
      return;
    }

    setUploading(true);
    setFeedback(null);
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
      setFeedback({
        kind: "success",
        text: `Indexed ${result.filename} (${result.chunk_count} chunks, v${result.version}).`,
      });
      setSelectedFile(null);
      onRefreshAll();
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : "Upload failed.";
      setFeedback({ kind: "error", text: msg });
    } finally {
      setUploading(false);
    }
  }

  async function handleToggleStatus(doc: DocumentMetadata) {
    const nextStatus: DocumentStatus =
      doc.status === "active" ? "archived" : "active";
    setMutatingDocId(doc.doc_id);
    setFeedback(null);
    try {
      await apiClient.updateDocumentStatus(doc.doc_id, nextStatus, {
        role,
        workspaceId,
      });
      onRefreshAll();
    } catch (err) {
      const msg =
        err instanceof ApiError ? err.message : "Status update failed.";
      setFeedback({ kind: "error", text: msg });
    } finally {
      setMutatingDocId(null);
    }
  }

  async function handleDelete(doc: DocumentMetadata) {
    setMutatingDocId(doc.doc_id);
    setFeedback(null);
    try {
      await apiClient.deleteDocument(doc.doc_id, { role, workspaceId });
      setFeedback({
        kind: "success",
        text: `Deleted ${doc.filename} from SQLite and Qdrant.`,
      });
      onRefreshAll();
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : "Delete failed.";
      setFeedback({ kind: "error", text: msg });
    } finally {
      setMutatingDocId(null);
    }
  }

  const visibleDocuments =
    statusFilter === "all"
      ? documents
      : documents.filter((doc) => doc.status === statusFilter);

  return (
    <div className="grid gap-6 xl:grid-cols-12">
      {/* Document Uploader Card */}
      <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 xl:col-span-4">
        <div className="mb-4 flex items-center gap-2 text-sm font-semibold text-white">
          <Upload className="h-4 w-4 text-indigo-400" />
          <span>Upload Policy Document</span>
        </div>

        <form onSubmit={handleUpload} className="space-y-3.5">
          <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-slate-700 bg-slate-950/70 px-4 py-6 text-center transition hover:border-indigo-500/70">
            <FileText className="mb-2 h-6 w-6 text-indigo-400" />
            <span className="max-w-full truncate text-xs font-medium text-slate-100">
              {selectedFile
                ? selectedFile.name
                : "Click to choose .pdf, .docx, or .txt"}
            </span>
            <span className="mt-1 text-[11px] text-slate-500">
              Target workspace:{" "}
              <span className="font-mono text-slate-300">
                {workspaceId || "default"}
              </span>
            </span>
            <input
              type="file"
              accept=".pdf,.docx,.txt"
              onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
              className="hidden"
            />
          </label>

          <div className="grid grid-cols-2 gap-3">
            <label className="block">
              <span className="mb-1 block text-xs text-slate-400">Version</span>
              <input
                type="text"
                value={version}
                onChange={(e) => setVersion(e.target.value)}
                placeholder="2026.1"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
              />
            </label>

            <label className="block">
              <span className="mb-1 block text-xs text-slate-400">Status</span>
              <select
                value={status}
                onChange={(e) => setStatus(e.target.value as DocumentStatus)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
              >
                <option value="active">active</option>
                <option value="archived">archived</option>
              </select>
            </label>
          </div>

          <label className="block">
            <span className="mb-1 block text-xs text-slate-400">
              Effective Date (YYYY-MM-DD)
            </span>
            <input
              type="text"
              value={effectiveDate}
              onChange={(e) => setEffectiveDate(e.target.value)}
              placeholder="2026-01-01"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100 placeholder:text-slate-600 focus:border-indigo-500 focus:outline-none"
            />
          </label>

          <div>
            <span className="mb-1.5 block text-xs text-slate-400">
              Allowed Roles (RBAC Pre-Filter)
            </span>
            <div className="flex flex-wrap gap-1.5">
              {AVAILABLE_ROLES.map((r) => {
                const selected = allowedRoles.includes(r);
                return (
                  <button
                    key={r}
                    type="button"
                    onClick={() => toggleRoleTag(r)}
                    className={`rounded-md border px-2.5 py-1 text-xs font-medium transition ${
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
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Upload className="h-3.5 w-3.5" />
            <span>{uploading ? "Uploading & Indexing..." : "Upload & Index"}</span>
          </button>

          {feedback && (
            <p
              className={`rounded-lg px-3 py-2 text-xs ${
                feedback.kind === "success"
                  ? "border border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                  : "border border-rose-500/30 bg-rose-500/10 text-rose-300"
              }`}
            >
              {feedback.text}
            </p>
          )}
        </form>
      </section>

      {/* Document Registry Table */}
      <section className="rounded-xl border border-slate-800 bg-slate-900/70 xl:col-span-8">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 px-5 py-4">
          <div className="flex items-center gap-2 text-sm font-semibold text-white">
            <Database className="h-4 w-4 text-indigo-400" />
            <span>
              Document Registry —{" "}
              <span className="font-mono text-indigo-300">
                {workspaceId || "default"}
              </span>{" "}
              ({visibleDocuments.length})
            </span>
          </div>

          <div className="flex items-center gap-2">
            <select
              value={statusFilter}
              onChange={(e) =>
                setStatusFilter(e.target.value as "all" | DocumentStatus)
              }
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 focus:border-indigo-500 focus:outline-none"
            >
              <option value="all">All Statuses</option>
              <option value="active">Active Only</option>
              <option value="archived">Archived Only</option>
            </select>

            <button
              type="button"
              onClick={onRefreshAll}
              disabled={loadingDocs}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-slate-600 hover:text-white disabled:opacity-50"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${loadingDocs ? "animate-spin" : ""}`}
              />
              <span>Refresh</span>
            </button>
          </div>
        </div>

        {visibleDocuments.length === 0 ? (
          <div className="p-8 text-center text-xs text-slate-400">
            No documents found in workspace{" "}
            <span className="font-mono text-slate-200">
              {workspaceId || "default"}
            </span>
            . Upload a policy document on the left to populate the registry.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 bg-slate-950/60 text-[11px] uppercase text-slate-400">
                <tr>
                  <th className="px-5 py-2.5">Document</th>
                  <th className="px-3 py-2.5">Version / Date</th>
                  <th className="px-3 py-2.5">Allowed Roles</th>
                  <th className="px-3 py-2.5">Status</th>
                  <th className="px-3 py-2.5 text-right">Chunks</th>
                  <th className="px-5 py-2.5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80 text-slate-200">
                {visibleDocuments.map((doc) => {
                  const isBusy = mutatingDocId === doc.doc_id;
                  const isActive = doc.status === "active";
                  return (
                    <tr
                      key={doc.doc_id}
                      className="transition hover:bg-slate-800/30"
                    >
                      <td className="px-5 py-3">
                        <p className="font-medium text-white">{doc.filename}</p>
                        <p className="font-mono text-[10px] text-slate-500">
                          {doc.doc_id}
                        </p>
                      </td>
                      <td className="whitespace-nowrap px-3 py-3 text-slate-300">
                        <span className="font-mono">v{doc.version}</span>
                        <span className="block text-[11px] text-slate-500">
                          {doc.effective_date ?? "No effective date"}
                        </span>
                      </td>
                      <td className="px-3 py-3">
                        <div className="flex flex-wrap gap-1">
                          {doc.allowed_roles.map((r) => (
                            <span
                              key={r}
                              className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] font-medium text-slate-200"
                            >
                              {r}
                            </span>
                          ))}
                        </div>
                      </td>
                      <td className="whitespace-nowrap px-3 py-3">
                        <span
                          className={`rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${
                            isActive
                              ? "bg-emerald-500/15 text-emerald-300"
                              : "bg-amber-500/15 text-amber-300"
                          }`}
                        >
                          {doc.status}
                        </span>
                      </td>
                      <td className="whitespace-nowrap px-3 py-3 text-right font-mono text-slate-300">
                        {doc.chunk_count}
                      </td>
                      <td className="whitespace-nowrap px-5 py-3 text-right">
                        <div className="inline-flex items-center gap-1.5">
                          <button
                            type="button"
                            disabled={isBusy}
                            onClick={() => handleToggleStatus(doc)}
                            className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] font-medium text-slate-200 transition hover:border-slate-500 disabled:opacity-50"
                          >
                            <Archive className="h-3 w-3" />
                            <span>
                              Set {isActive ? "archived" : "active"}
                            </span>
                          </button>
                          <button
                            type="button"
                            disabled={isBusy}
                            onClick={() => handleDelete(doc)}
                            title="Delete document"
                            className="rounded-md border border-rose-500/30 bg-rose-500/10 p-1.5 text-rose-300 transition hover:bg-rose-500/20 disabled:opacity-50"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
