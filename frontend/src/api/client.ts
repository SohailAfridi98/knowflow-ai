import type {
  AgenticQueryResponse,
  AuditLogListResponse,
  BaselineQueryResponse,
  DeleteDocumentResponse,
  DocumentListResponse,
  DocumentMetadata,
  DocumentStatus,
  HealthResponse,
  IngestionResult,
  OutputFormat,
  RetrievalMode,
  UserRole,
} from "./types";

const DEFAULT_DEV_API_BASE_URL = "http://127.0.0.1:8000";

export class ApiError extends Error {
  readonly status: number | null;

  constructor(message: string, status: number | null = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export function resolveApiBaseUrl(
  configured: string | undefined,
  isProd: boolean
): string {
  if (configured === "") {
    return "";
  }
  if (typeof configured === "string" && configured.trim().length > 0) {
    return configured.trim().replace(/\/+$/, "");
  }
  return isProd ? "" : DEFAULT_DEV_API_BASE_URL;
}

export function getApiBaseUrl(): string {
  return resolveApiBaseUrl(
    import.meta.env.VITE_API_BASE_URL as string | undefined,
    Boolean(import.meta.env.PROD)
  );
}

interface RoleContext {
  role: UserRole;
  workspaceId: string;
}

async function parseErrorDetail(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (body && typeof body.detail === "string" && body.detail.trim()) {
      return body.detail;
    }
  } catch {
    // Ignore non-JSON body
  }
  return `Request failed with HTTP ${response.status}`;
}

async function requestJson<T>(
  path: string,
  options: RequestInit = {},
  context?: RoleContext
): Promise<T> {
  const baseUrl = getApiBaseUrl();
  const headers = new Headers(options.headers);

  if (context) {
    headers.set("X-User-Role", context.role);
    headers.set("X-Workspace-Id", context.workspaceId.trim() || "default");
  }

  let response: Response;
  const targetUrl = `${baseUrl}${path}`;
  try {
    response = await fetch(targetUrl, {
      ...options,
      headers,
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : "Network error";
    const originLabel = baseUrl || "same-origin";
    throw new ApiError(
      `Cannot reach KnowFlow API (${originLabel}): ${msg}`,
      null
    );
  }

  if (!response.ok) {
    const detail = await parseErrorDetail(response);
    throw new ApiError(detail, response.status);
  }

  return (await response.json()) as T;
}

export const apiClient = {
  health(): Promise<HealthResponse> {
    return requestJson<HealthResponse>("/health", { method: "GET" });
  },

  listDocuments(
    workspaceId?: string,
    status?: DocumentStatus
  ): Promise<DocumentListResponse> {
    const params = new URLSearchParams();
    if (workspaceId && workspaceId.trim()) {
      params.set("workspace_id", workspaceId.trim());
    }
    if (status) {
      params.set("status", status);
    }
    const qs = params.toString();
    return requestJson<DocumentListResponse>(
      `/api/v1/documents${qs ? `?${qs}` : ""}`,
      { method: "GET" }
    );
  },

  uploadDocument(input: {
    file: File;
    workspaceId: string;
    allowedRoles: UserRole[];
    version: string;
    effectiveDate?: string;
    status: DocumentStatus;
    role: UserRole;
  }): Promise<IngestionResult> {
    const form = new FormData();
    form.append("file", input.file);
    form.append("workspace_id", input.workspaceId.trim() || "default");
    form.append(
      "allowed_roles",
      input.allowedRoles.length > 0 ? input.allowedRoles.join(", ") : "All"
    );
    form.append("version", input.version.trim() || "1.0");
    form.append("status", input.status);
    if (input.effectiveDate && input.effectiveDate.trim()) {
      form.append("effective_date", input.effectiveDate.trim());
    }

    return requestJson<IngestionResult>(
      "/api/v1/documents/upload",
      {
        method: "POST",
        body: form,
      },
      { role: input.role, workspaceId: input.workspaceId }
    );
  },

  updateDocumentStatus(
    docId: string,
    status: DocumentStatus,
    context: RoleContext
  ): Promise<DocumentMetadata> {
    return requestJson<DocumentMetadata>(
      `/api/v1/documents/${encodeURIComponent(docId)}/status`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status }),
      },
      context
    );
  },

  deleteDocument(
    docId: string,
    context: RoleContext
  ): Promise<DeleteDocumentResponse> {
    return requestJson<DeleteDocumentResponse>(
      `/api/v1/documents/${encodeURIComponent(docId)}`,
      { method: "DELETE" },
      context
    );
  },

  queryAgent(input: {
    question: string;
    role: UserRole;
    workspaceId: string;
    includeArchived: boolean;
    outputFormat: OutputFormat;
    topK: number;
    maxRetries?: number;
  }): Promise<AgenticQueryResponse> {
    return requestJson<AgenticQueryResponse>(
      "/api/v1/agent/query",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: input.question,
          role: input.role,
          workspace_id: input.workspaceId.trim() || "default",
          include_archived: input.includeArchived,
          output_format: input.outputFormat,
          top_k: input.topK,
          max_retries: input.maxRetries ?? 2,
        }),
      },
      { role: input.role, workspaceId: input.workspaceId }
    );
  },

  queryBaseline(input: {
    question: string;
    role: UserRole;
    workspaceId: string;
    includeArchived: boolean;
    retrievalMode: RetrievalMode;
    topK: number;
  }): Promise<BaselineQueryResponse> {
    return requestJson<BaselineQueryResponse>(
      "/api/v1/query",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: input.question,
          role: input.role,
          workspace_id: input.workspaceId.trim() || "default",
          include_archived: input.includeArchived,
          retrieval_mode: input.retrievalMode,
          top_k: input.topK,
        }),
      },
      { role: input.role, workspaceId: input.workspaceId }
    );
  },

  listAuditLogs(filters: {
    userRole?: string;
    workspaceId?: string;
    limit?: number;
  }): Promise<AuditLogListResponse> {
    const params = new URLSearchParams();
    if (filters.userRole && filters.userRole !== "ALL") {
      params.set("user_role", filters.userRole);
    }
    if (filters.workspaceId && filters.workspaceId.trim()) {
      params.set("workspace_id", filters.workspaceId.trim());
    }
    if (filters.limit) {
      params.set("limit", String(filters.limit));
    }
    const qs = params.toString();
    return requestJson<AuditLogListResponse>(
      `/api/v1/audit-logs${qs ? `?${qs}` : ""}`,
      { method: "GET" }
    );
  },
};
