"""Strict Pydantic v2 request/response schemas for the VeriStat FastAPI service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """Service health and version payload."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]
    version: str
    engine_version: str


class SampleDatasetInfo(BaseModel):
    """Metadata describing a built-in demo dataset."""

    model_config = ConfigDict(extra="forbid")

    name: str
    title: str
    category: Literal["clean", "trapped"]
    default_target_col: str | None
    description: str
    expected_traps: list[str]


class SampleListResponse(BaseModel):
    """Response listing available built-in demo datasets."""

    model_config = ConfigDict(extra="forbid")

    samples: list[SampleDatasetInfo]


class JobSubmissionResponse(BaseModel):
    """Response returned when an async audit job is queued."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    message: str


class ColumnProfileSchema(BaseModel):
    """Per-column semantic schema and statistical profile."""

    model_config = ConfigDict(extra="forbid")

    name: str
    scale: str
    dtype: str
    non_null_count: int
    null_count: int
    null_pct: float
    unique_count: int
    unique_ratio: float
    is_id_excluded: bool = False
    is_constant_or_sparse: bool = False
    was_currency_or_pct_cleaned: bool = False
    pii_types: list[str] = Field(default_factory=list)
    formula_injection_risk: bool = False
    skewness: float | None = None
    outlier_pct: float | None = None
    vif: float | None = None
    vif_infinite: bool = False


class TrapCardSchema(BaseModel):
    """Diagnostic statistical proof card emitted by modules M1-M6."""

    model_config = ConfigDict(extra="forbid")

    module_id: str
    module_name: str
    severity: Literal["Critical", "Warning", "Info"]
    penalty_points: int
    title: str
    summary: str
    affected_columns: list[str]
    evidence: dict[str, Any]


class IngestionMetaSchema(BaseModel):
    """Dataset ingestion metadata."""

    model_config = ConfigDict(extra="forbid")

    source_type: str
    original_rows: int
    analyzed_rows: int
    sampled: bool
    encoding: str | None = None
    delimiter: str | None = None
    sheet_name: str | None = None
    available_sheets: list[str] = Field(default_factory=list)
    detected_header_row: int = 0


class PiiWarningSchema(BaseModel):
    """Column-level PII detection warning without raw row values."""

    model_config = ConfigDict(extra="forbid")

    column: str
    pii_types: list[str]


class TruthReportSchema(BaseModel):
    """Complete deterministic VeriStat audit payload."""

    model_config = ConfigDict(extra="forbid")

    truth_score: int = Field(ge=0, le=100)
    risk_tier: Literal["Safe", "Caution", "High Hallucination Risk"]
    execution_mode: Literal["supervised", "unsupervised"]
    target_col: str | None = None
    row_count: int
    column_count: int
    ingestion: IngestionMetaSchema
    columns: list[ColumnProfileSchema]
    trap_cards: list[TrapCardSchema]
    triggered_modules: list[str]
    pii_warnings: list[PiiWarningSchema]
    remediation_code: str
    remediation_ast_valid: bool


class JobStatusResponse(BaseModel):
    """Async polling status response for a submitted audit job."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    created_at: str
    updated_at: str
    error: str | None = None
    report: TruthReportSchema | None = None


class ExplainResponse(BaseModel):
    """Plain-English executive summary generated from anonymized audit metrics."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    provider: Literal["groq", "gemini", "deterministic_fallback"]
    summary: str
    key_recommendations: list[str]
    privacy_notice: str


class SheetPreviewResponse(BaseModel):
    """Available worksheet names extracted from an Excel workbook."""

    model_config = ConfigDict(extra="forbid")

    filename: str
    sheet_names: list[str]
