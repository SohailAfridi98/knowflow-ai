export type UserRole = "Admin" | "HR" | "Finance" | "Engineering" | "All";
export type DocumentStatus = "active" | "archived";
export type RetrievalMode = "dense" | "bm25" | "hybrid" | "hybrid_rerank";
export type QueryRoute =
  | "direct_lookup"
  | "multi_doc_compare"
  | "version_diff"
  | "abstain";
export type OutputFormat =
  | "narrative"
  | "comparison_matrix"
  | "version_changelog"
  | "compliance_checklist";

export const AVAILABLE_ROLES: readonly UserRole[] = [
  "Admin",
  "HR",
  "Finance",
  "Engineering",
  "All",
];

export const OUTPUT_FORMATS: readonly {
  value: OutputFormat;
  label: string;
}[] = [
  { value: "narrative", label: "Narrative" },
  { value: "comparison_matrix", label: "Comparison Matrix" },
  { value: "version_changelog", label: "Version Changelog" },
  { value: "compliance_checklist", label: "Compliance Checklist" },
];

export const RETRIEVAL_MODES: readonly {
  value: RetrievalMode;
  label: string;
}[] = [
  { value: "hybrid_rerank", label: "Hybrid + Rerank" },
  { value: "hybrid", label: "Hybrid (RRF)" },
  { value: "dense", label: "Dense Vector" },
  { value: "bm25", label: "BM25 Lexical" },
];

export interface HealthResponse {
  status: string;
  app_name: string;
  environment: string;
}

export interface DocumentMetadata {
  doc_id: string;
  filename: string;
  file_type: string;
  workspace_id: string;
  allowed_roles: string[];
  version: string;
  effective_date: string | null;
  status: DocumentStatus;
  chunk_count: number;
  page_count: number;
  created_at: string;
}

export interface DocumentListResponse {
  documents: DocumentMetadata[];
  total: number;
}

export interface IngestionResult {
  doc_id: string;
  filename: string;
  file_type: string;
  workspace_id: string;
  allowed_roles: string[];
  version: string;
  effective_date: string | null;
  status: DocumentStatus;
  chunk_count: number;
  page_count: number;
}

export interface DeleteDocumentResponse {
  doc_id: string;
  deleted: boolean;
  deleted_chunks: number;
}

export interface RetrievedChunk {
  chunk_id: string;
  doc_id: string;
  filename: string;
  page_number: number;
  section_heading: string | null;
  chunk_index: number;
  text: string;
  score: number;
  workspace_id: string;
  allowed_roles: string[];
  version: string;
  effective_date: string | null;
  status: string;
}

export interface Citation {
  filename: string;
  page_number: number;
  section_heading: string | null;
  chunk_id: string;
}

export interface ConflictItem {
  topic: string;
  doc_a: string;
  value_a: string;
  doc_b: string;
  value_b: string;
  authoritative_doc: string;
  resolution_reason: string;
}

export interface AgentTrace {
  route: QueryRoute;
  sub_queries: string[];
  retry_count: number;
  retrieval_mode: RetrievalMode;
  retrieved_chunk_count: number;
  verification_passed: boolean;
  latency_ms: number;
}

export interface ComparisonMatrixRow {
  topic: string;
  document: string;
  rule_value: string;
  effective_date: string | null;
  status: string;
  authoritative: boolean;
  citation: string;
}

export interface ComparisonMatrixPayload {
  format: "comparison_matrix";
  rows: ComparisonMatrixRow[];
}

export interface VersionChangeEntry {
  change_type: "added" | "modified" | "removed";
  topic: string;
  previous_rule: string | null;
  new_rule: string | null;
  citation: string;
}

export interface VersionChangelogPayload {
  format: "version_changelog";
  old_version: string;
  new_version: string;
  changes: VersionChangeEntry[];
}

export interface ComplianceChecklistItem {
  requirement: string;
  owner_role: string;
  deadline_or_frequency: string;
  source_citation: string;
}

export interface ComplianceChecklistPayload {
  format: "compliance_checklist";
  items: ComplianceChecklistItem[];
}

export type StructuredPayload =
  | ComparisonMatrixPayload
  | VersionChangelogPayload
  | ComplianceChecklistPayload;

export interface AgenticQueryResponse {
  answer: string;
  route: QueryRoute;
  output_format: OutputFormat;
  structured_payload: StructuredPayload | null;
  citations: Citation[];
  conflicts: ConflictItem[];
  authoritative_source: string | null;
  abstained: boolean;
  trace: AgentTrace;
  retrieved_chunks: RetrievedChunk[];
}

export interface BaselineQueryResponse {
  answer: string;
  citations: Citation[];
  retrieved_chunks: RetrievedChunk[];
  latency_ms: number;
  retrieval_mode: RetrievalMode;
}

export interface AuditLogEntry {
  id: number;
  timestamp: string;
  user_role: string;
  workspace_id: string;
  question: string;
  route_taken: string;
  retrieved_doc_ids: string[];
  abstained: boolean;
  conflict_count: number;
  latency_ms: number;
}

export interface AuditLogListResponse {
  logs: AuditLogEntry[];
  total: number;
}
