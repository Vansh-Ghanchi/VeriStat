"""FastAPI backend service for VeriStat dynamic dataset auditing."""

from __future__ import annotations

import gc
import io
import json
import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Annotated, Any

import httpx
import openpyxl
from dotenv import load_dotenv
from fastapi import (
    APIRouter,
    BackgroundTasks,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.middleware.base import BaseHTTPMiddleware

from backend import __version__
from backend.job_store import JobStore
from backend.schemas import (
    ExplainResponse,
    HealthResponse,
    JobStatusResponse,
    JobSubmissionResponse,
    SampleDatasetInfo,
    SampleListResponse,
    SheetPreviewResponse,
)
from veristat_core import (
    BENCHMARK_SPECS,
    apply_remediation_code,
    get_benchmark_dataset,
    load_dataframe_from_bytes,
    profile_dataset,
    sanitize_csv_cell,
)
from veristat_core.codegen import verify_cleaned_dataframe

load_dotenv()

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
ALLOWED_EXTENSIONS = {".csv", ".tsv", ".xlsx", ".parquet"}
ALLOWED_MIME_TYPES_BY_EXT: dict[str, set[str]] = {
    ".csv": {"text/csv", "text/plain", "application/csv", "application/vnd.ms-excel", "application/octet-stream"},
    ".tsv": {"text/tab-separated-values", "text/plain", "text/csv", "application/octet-stream"},
    ".xlsx": {
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/vnd.ms-excel",
        "application/octet-stream",
    },
    ".parquet": {
        "application/vnd.apache.parquet",
        "application/parquet",
        "application/x-parquet",
        "application/octet-stream",
    },
}
DEMO_SAMPLE_ORDER = (
    "clean_saas_revenue",
    "trapped_simpson_marketing",
    "trapped_clinical_continuous_paradox",
    "trapped_fintech_leakage",
)
LLM_TIMEOUT_SECONDS = 5.0
SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _parse_allowed_origins() -> list[str]:
    raw = os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
    )
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000"]


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach security headers to every HTTP response."""

    async def dispatch(self, request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response


limiter = Limiter(key_func=get_remote_address)
job_store = JobStore()

app = FastAPI(
    title="VeriStat API",
    version=__version__,
    description="Dynamic Dataset Truth-Score & Hallucination Risk Profiler API",
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_allowed_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=[
        "Content-Disposition",
        "X-VeriStat-Original-Score",
        "X-VeriStat-Null-Count",
        "X-VeriStat-Clean-Shape",
    ],
)


# ---------------------------------------------------------------------------
# Background Workers
# ---------------------------------------------------------------------------


def _run_sample_job(job_id: str, sample_name: str, target_col: str | None) -> None:
    job_store.update_status(job_id, "running")
    try:
        df, spec = get_benchmark_dataset(sample_name)
        chosen_target = target_col if target_col is not None else spec.target_col
        report = profile_dataset(df, target_col=chosen_target)
        job_store.update_status(job_id, "completed", report=report.to_dict())
    except Exception as exc:
        job_store.update_status(job_id, "failed", error=str(exc))
    finally:
        gc.collect()


def _run_upload_job(
    job_id: str,
    safe_filename: str,
    raw_bytes: bytes,
    target_col: str | None,
    sheet_name: str | None,
) -> None:
    job_store.update_status(job_id, "running")
    try:
        with tempfile.TemporaryDirectory(prefix="veristat_upload_") as tmpdir:
            temp_path = Path(tmpdir) / safe_filename
            temp_path.write_bytes(raw_bytes)
            del raw_bytes
            report = profile_dataset(
                temp_path,
                target_col=target_col or None,
                sheet_name=sheet_name or None,
            )
            job_store.update_status(job_id, "completed", report=report.to_dict())
    except Exception as exc:
        job_store.update_status(job_id, "failed", error=str(exc))
    finally:
        gc.collect()


# ---------------------------------------------------------------------------
# Anonymized LLM Explainer & Deterministic Fallback
# ---------------------------------------------------------------------------


def _build_anonymized_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Extract strictly aggregated, schema-level metadata (never raw dataset rows)."""
    return {
        "truth_score": report.get("truth_score"),
        "risk_tier": report.get("risk_tier"),
        "execution_mode": report.get("execution_mode"),
        "target_col": report.get("target_col"),
        "row_count": report.get("row_count"),
        "column_count": report.get("column_count"),
        "triggered_modules": report.get("triggered_modules", []),
        "pii_columns": report.get("pii_warnings", []),
        "trap_cards": [
            {
                "module_id": card.get("module_id"),
                "severity": card.get("severity"),
                "penalty_points": card.get("penalty_points"),
                "title": card.get("title"),
                "summary": card.get("summary"),
                "affected_columns": card.get("affected_columns", []),
            }
            for card in report.get("trap_cards", [])
        ],
        "schema_overview": [
            {
                "name": col.get("name"),
                "scale": col.get("scale"),
                "null_pct": col.get("null_pct"),
                "vif": col.get("vif"),
                "vif_infinite": col.get("vif_infinite"),
            }
            for col in report.get("columns", [])[:30]
        ],
    }


def _deterministic_fallback_explanation(job_id: str, report: dict[str, Any]) -> ExplainResponse:
    score = report.get("truth_score", 0)
    tier = report.get("risk_tier", "Unknown")
    rows = report.get("row_count", 0)
    cols = report.get("column_count", 0)
    traps = report.get("trap_cards", [])
    pii_warnings = report.get("pii_warnings", [])

    if not traps and not pii_warnings:
        summary = (
            f"This dataset ({rows} rows, {cols} columns) achieved a Truth-Score of {score}/100 ({tier}). "
            "No statistically significant structural traps, missingness biases, leakage, or paradoxes were detected."
        )
        recommendations = [
            "Dataset passed all six statistical integrity checks and is safe for BI dashboards or model training.",
        ]
    else:
        trap_titles = "; ".join(f"{t['module_id']}: {t['title']}" for t in traps) if traps else "None"
        summary = (
            f"This dataset ({rows} rows, {cols} columns) scored {score}/100 ({tier}). "
            f"Detected structural findings: {trap_titles}."
        )
        recommendations = [t["summary"] for t in traps[:4]]
        if pii_warnings:
            pii_cols = ", ".join(p["column"] for p in pii_warnings)
            recommendations.append(f"Mask or drop detected PII columns before downstream sharing: {pii_cols}.")
        if report.get("remediation_ast_valid"):
            recommendations.append("Apply the auto-generated, AST-validated Pandas remediation script before modeling.")

    return ExplainResponse(
        job_id=job_id,
        provider="deterministic_fallback",
        summary=summary,
        key_recommendations=recommendations,
        privacy_notice="Only anonymized schema-level metrics were evaluated; raw rows never leave the server.",
    )


def _call_groq_explainer(api_key: str, anonymized: dict[str, Any]) -> tuple[str, list[str]]:
    prompt = (
        "You are a principal data scientist explaining a dataset quality audit to stakeholders. "
        "Return strict JSON with keys 'summary' (2-3 plain-English sentences) and "
        "'key_recommendations' (array of 2-4 concise action bullets). "
        f"Audit JSON:\n{json.dumps(anonymized)}"
    )
    preferred = os.getenv("GROQ_MODEL", "").strip()
    candidate_models = [
        m
        for m in (preferred, "openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b")
        if m
    ]
    with httpx.Client(timeout=LLM_TIMEOUT_SECONDS) as client:
        last_exc: Exception | None = None
        for model_id in candidate_models:
            try:
                resp = client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={
                        "model": model_id,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.2,
                        "response_format": {"type": "json_object"},
                    },
                )
                if getattr(resp, "status_code", 200) == 404:
                    continue
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                parsed = json.loads(content)
                summary = str(parsed["summary"]).strip()
                recs = [
                    str(item).strip()
                    for item in parsed.get("key_recommendations", [])
                    if str(item).strip()
                ]
                if not summary:
                    raise ValueError("Empty summary from Groq")
                return summary, recs
            except httpx.TimeoutException:
                raise
            except Exception as exc:
                last_exc = exc
                continue
        if last_exc is not None:
            raise last_exc
        raise ValueError("No available Groq model succeeded")


def _call_gemini_explainer(api_key: str, anonymized: dict[str, Any]) -> tuple[str, list[str]]:
    prompt = (
        "You are a principal data scientist explaining a dataset quality audit to stakeholders. "
        "Return strict JSON with keys 'summary' (2-3 plain-English sentences) and "
        "'key_recommendations' (array of 2-4 concise action bullets). "
        f"Audit JSON:\n{json.dumps(anonymized)}"
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"
    with httpx.Client(timeout=LLM_TIMEOUT_SECONDS) as client:
        resp = client.post(
            url,
            headers={"Content-Type": "application/json"},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
            },
        )
        resp.raise_for_status()
        text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(text)
        summary = str(parsed["summary"]).strip()
        recs = [str(item).strip() for item in parsed.get("key_recommendations", []) if str(item).strip()]
        if not summary:
            raise ValueError("Empty summary from Gemini")
        return summary, recs


# ---------------------------------------------------------------------------
# Upload Validation Helpers & API Routes (/api/* + root /health alias)
# ---------------------------------------------------------------------------

api_router = APIRouter(prefix="/api")


def _validate_upload_metadata(
    filename: str | None,
    content_type: str | None,
    allowed_extensions: set[str] = ALLOWED_EXTENSIONS,
) -> tuple[str, str]:
    orig_name = Path(filename or "").name
    suffix = Path(orig_name).suffix.lower()
    if not orig_name or suffix not in allowed_extensions:
        allowed_str = ", ".join(sorted(allowed_extensions))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{suffix or 'none'}'. Allowed: {allowed_str}",
        )
    mime = (content_type or "").split(";")[0].strip().lower()
    if mime and mime not in ALLOWED_MIME_TYPES_BY_EXT[suffix]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported or mismatched MIME content-type '{mime}' for '{suffix}'.",
        )
    safe_name = SAFE_FILENAME_RE.sub("_", orig_name) or f"upload{suffix}"
    return safe_name, suffix


async def _read_upload_bytes_limited(file: UploadFile) -> bytes:
    chunks: list[bytes] = []
    total_bytes = 0
    chunk_size = 1024 * 1024  # 1 MB chunks
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > MAX_UPLOAD_BYTES:
            await file.close()
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail="File exceeds the 25 MB upload limit.",
            )
        chunks.append(chunk)
    await file.close()

    if total_bytes == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    raw_bytes = b"".join(chunks)
    del chunks
    return raw_bytes


@app.get("/health", response_model=HealthResponse)
@api_router.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    """Return service health and engine version."""
    return HealthResponse(status="ok", version=__version__, engine_version=__version__)


@api_router.get("/samples", response_model=SampleListResponse)
def get_samples() -> SampleListResponse:
    """List the 4 built-in demo datasets with descriptions and default target columns."""
    samples = []
    for name in DEMO_SAMPLE_ORDER:
        spec = BENCHMARK_SPECS[name]
        samples.append(
            SampleDatasetInfo(
                name=spec.name,
                title=spec.title,
                category=spec.category,  # type: ignore[arg-type]
                default_target_col=spec.target_col,
                description=spec.description,
                expected_traps=list(spec.expected_traps),
            )
        )
    return SampleListResponse(samples=samples)


@api_router.post(
    "/analyze/sample/{sample_name}",
    response_model=JobSubmissionResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
@limiter.limit("10/minute")
def analyze_sample(
    request: Request,
    sample_name: str,
    background_tasks: BackgroundTasks,
    target_col: str | None = None,
) -> JobSubmissionResponse:
    """Queue an asynchronous audit on one of the built-in benchmark datasets."""
    if sample_name not in BENCHMARK_SPECS:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown sample dataset '{sample_name}'.",
        )
    clean_target = (target_col or "").strip() or None
    job_id = str(uuid.uuid4())
    job_store.create_job(job_id)
    background_tasks.add_task(_run_sample_job, job_id, sample_name, clean_target)
    return JobSubmissionResponse(
        job_id=job_id,
        status="queued",
        message=f"Sample dataset '{sample_name}' queued for statistical audit.",
    )


@api_router.post("/preview-sheets", response_model=SheetPreviewResponse)
@limiter.limit("20/minute")
async def preview_excel_sheets(
    request: Request,
    file: Annotated[UploadFile, File(...)],
) -> SheetPreviewResponse:
    """Extract sheet names from an uploaded .xlsx workbook in read_only=True mode."""
    safe_name, _ = _validate_upload_metadata(
        file.filename,
        file.content_type,
        allowed_extensions={".xlsx"},
    )
    raw_bytes = await _read_upload_bytes_limited(file)
    try:
        with tempfile.TemporaryDirectory(prefix="veristat_sheets_") as tmpdir:
            temp_path = Path(tmpdir) / safe_name
            temp_path.write_bytes(raw_bytes)
            del raw_bytes
            wb = openpyxl.load_workbook(temp_path, read_only=True, data_only=True)
            try:
                sheets = list(wb.sheetnames)
            finally:
                wb.close()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unable to read Excel workbook sheets: {exc}",
        ) from exc
    finally:
        gc.collect()
    return SheetPreviewResponse(filename=safe_name, sheet_names=sheets)


@api_router.post(
    "/analyze",
    response_model=JobSubmissionResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
@limiter.limit("10/minute")
async def analyze_upload(
    request: Request,
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File(...)],
    target_col: Annotated[str | None, Form()] = None,
    sheet_name: Annotated[str | None, Form()] = None,
) -> JobSubmissionResponse:
    """Validate upload (<= 25 MB, extension + MIME) and queue ephemeral zero-retention audit."""
    safe_name, _ = _validate_upload_metadata(file.filename, file.content_type)
    raw_bytes = await _read_upload_bytes_limited(file)

    clean_target = (target_col or "").strip() or None
    clean_sheet = (sheet_name or "").strip() or None

    job_id = str(uuid.uuid4())
    job_store.create_job(job_id)
    background_tasks.add_task(
        _run_upload_job,
        job_id,
        safe_name,
        raw_bytes,
        clean_target,
        clean_sheet,
    )
    return JobSubmissionResponse(
        job_id=job_id,
        status="queued",
        message="Dataset uploaded and queued for zero-retention statistical audit.",
    )


@api_router.post("/clean")
@limiter.limit("10/minute")
async def clean_and_download_csv(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    target_col: Annotated[str | None, Form()] = None,
    sheet_name: Annotated[str | None, Form()] = None,
) -> StreamingResponse:
    """Audit and clean the full uploaded dataset strictly in memory and stream a safe CSV."""
    safe_name, suffix = _validate_upload_metadata(file.filename, file.content_type)
    raw_bytes = await _read_upload_bytes_limited(file)

    clean_target = (target_col or "").strip() or None
    clean_sheet = (sheet_name or "").strip() or None

    df_full = None
    cleaned_df = None
    csv_buf = None
    try:
        df_full, _ = load_dataframe_from_bytes(
            raw_bytes,
            ext=suffix,
            sheet_name=clean_sheet,
            target_col=clean_target,
            max_rows=None,
        )
        del raw_bytes
        raw_bytes = b""

        report = profile_dataset(
            df_full,
            target_col=clean_target,
            source_type=suffix.lstrip("."),
        )
        cleaned_df = apply_remediation_code(
            df_full,
            report.remediation_code,
            target_col=clean_target,
            report=report,
        )
        verify_cleaned_dataframe(
            cleaned_df,
            source_df=df_full,
            report=report,
            target_col=clean_target,
            is_holdout=False,
        )

        for col in cleaned_df.columns:
            series = cleaned_df[col]
            if series.dtype.kind not in {"i", "u", "f", "b", "M"}:
                cleaned_df[col] = series.map(sanitize_csv_cell)

        csv_buf = io.BytesIO()
        cleaned_df.to_csv(csv_buf, index=False, encoding="utf-8")
        csv_bytes = csv_buf.getvalue()
        sanitized_stem = SAFE_FILENAME_RE.sub("_", Path(safe_name).stem) or "dataset"
        headers = {
            "Content-Disposition": f'attachment; filename="cleaned_{sanitized_stem}.csv"',
            "X-VeriStat-Original-Score": str(report.truth_score),
            "X-VeriStat-Null-Count": "0",
            "X-VeriStat-Clean-Shape": f"{cleaned_df.shape[0]}x{cleaned_df.shape[1]}",
        }
        return StreamingResponse(
            iter([csv_bytes]),
            media_type="text/csv; charset=utf-8",
            headers=headers,
        )
    except HTTPException:
        raise
    except RuntimeError:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to clean dataset: {exc}",
        ) from exc
    finally:
        del raw_bytes, df_full, cleaned_df, csv_buf
        gc.collect()


@api_router.get("/status/{job_id}", response_model=JobStatusResponse)
def get_job_status(job_id: str) -> JobStatusResponse:
    """Poll job lifecycle status and retrieve the TruthReport once completed."""
    record = job_store.get_job(job_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found or expired.")
    return JobStatusResponse(**record)


@api_router.post("/explain/{job_id}", response_model=ExplainResponse)
def explain_job(job_id: str) -> ExplainResponse:
    """Return a plain-English summary from anonymized audit metrics with deterministic fallback."""
    record = job_store.get_job(job_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found or expired.")
    if record["status"] in {"queued", "running"}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Audit job is still running; retry once completed.",
        )
    if record["status"] == "failed" or not record["report"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=record.get("error") or "Audit job failed; no report available.",
        )

    report = record["report"]
    anonymized = _build_anonymized_summary(report)

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        try:
            summary, recs = _call_groq_explainer(groq_key, anonymized)
            return ExplainResponse(
                job_id=job_id,
                provider="groq",
                summary=summary,
                key_recommendations=recs,
                privacy_notice="Only anonymized schema-level metrics were sent to Groq; raw rows never left the server.",
            )
        except Exception:
            pass

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        try:
            summary, recs = _call_gemini_explainer(gemini_key, anonymized)
            return ExplainResponse(
                job_id=job_id,
                provider="gemini",
                summary=summary,
                key_recommendations=recs,
                privacy_notice="Only anonymized schema-level metrics were sent to Gemini; raw rows never left the server.",
            )
        except Exception:
            pass

    return _deterministic_fallback_explanation(job_id, report)


app.include_router(api_router)
