export type JobStatus = "queued" | "running" | "completed" | "failed";
export type RiskTier = "Safe" | "Caution" | "High Hallucination Risk";
export type Severity = "Critical" | "Warning" | "Info";
export type MeasurementScale =
  | "ID"
  | "Constant"
  | "HighNull"
  | "Datetime"
  | "Continuous"
  | "Discrete"
  | "Ordinal"
  | "Nominal"
  | "Text";

export interface SheetPreviewResponse {
  filename: string;
  sheet_names: string[];
}

export interface HealthResponse {
  status: "ok";
  version: string;
  engine_version: string;
}

export interface SampleDatasetInfo {
  name: string;
  title: string;
  category: "clean" | "trapped";
  default_target_col: string | null;
  description: string;
  expected_traps: string[];
}

export interface SampleListResponse {
  samples: SampleDatasetInfo[];
}

export interface JobSubmissionResponse {
  job_id: string;
  status: JobStatus;
  message: string;
}

export interface ColumnSchemaInfo {
  name: string;
  scale: string;
  dtype: string;
  non_null_count: number;
  null_count: number;
  null_pct: number;
  unique_count: number;
  unique_ratio: number;
  is_id_excluded: boolean;
  is_constant_or_sparse: boolean;
  was_currency_or_pct_cleaned: boolean;
  pii_types: string[];
  formula_injection_risk: boolean;
  skewness: number | null;
  outlier_pct: number | null;
  vif: number | null;
  vif_infinite: boolean;
}

export interface TrapItem {
  module_id: string;
  module_name: string;
  severity: Severity;
  penalty_points: number;
  title: string;
  summary: string;
  affected_columns: string[];
  evidence: Record<string, unknown>;
}

export interface IngestionMeta {
  source_type: string;
  original_rows: number;
  analyzed_rows: number;
  sampled: boolean;
  encoding: string | null;
  delimiter: string | null;
  sheet_name: string | null;
  available_sheets: string[];
  detected_header_row: number;
}

export interface PiiWarning {
  column: string;
  pii_types: string[];
}

export interface TruthReport {
  truth_score: number;
  risk_tier: RiskTier;
  execution_mode: "supervised" | "unsupervised";
  target_col: string | null;
  row_count: number;
  column_count: number;
  ingestion: IngestionMeta;
  columns: ColumnSchemaInfo[];
  trap_cards: TrapItem[];
  triggered_modules: string[];
  pii_warnings: PiiWarning[];
  remediation_code: string;
  remediation_ast_valid: boolean;
}

export interface JobStatusResponse {
  job_id: string;
  status: JobStatus;
  created_at: string;
  updated_at: string;
  error: string | null;
  report: TruthReport | null;
}

export interface ExplainResponse {
  job_id: string;
  provider: "groq" | "gemini" | "deterministic_fallback";
  summary: string;
  key_recommendations: string[];
  privacy_notice: string;
}

export interface ContinuousParadoxItem {
  type: "continuous_correlation_flip";
  x_col: string;
  y_col: string;
  confounder: string;
  global_r: number;
  global_p: number;
  reversal_ratio: number;
  subgroups: {
    subgroup: string;
    n: number;
    r: number;
    p_value: number;
    reversed: boolean;
  }[];
}

export interface BinaryParadoxItem {
  type: "binary_rate_reversal";
  treatment_col: string;
  outcome_col: string;
  confounder: string;
  level_a: string;
  level_b: string;
  global_rate_a: number;
  global_rate_b: number;
  global_gap: number;
  reversal_ratio: number;
  cmh_pooled_or: number | null;
  cmh_p_value: number | null;
  subgroups: {
    subgroup: string;
    n: number;
    rate_high: number;
    rate_low: number;
    gap: number;
    reversed: boolean;
  }[];
}

export type ParadoxItem = ContinuousParadoxItem | BinaryParadoxItem;
