"""VeriStat Core Statistical Engine: Ingestion, Schema/PII Inference, M1-M6 Traps, Truth-Score & AST Codegen."""

from __future__ import annotations

import csv
import gc
import io
import math
import re
import warnings
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd
import polars as pl
from charset_normalizer import from_bytes
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.preprocessing import RobustScaler
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.outliers_influence import variance_inflation_factor

from veristat_core.codegen import generate_remediation_code

# ---------------------------------------------------------------------------
# Constants & Regex Patterns
# ---------------------------------------------------------------------------

MAX_SAMPLE_ROWS = 100_000
MAX_VIF_FEATURES = 30
MIN_SUBGROUP_N = 30
MIN_SUBGROUP_CARDINALITY = 2
MAX_SUBGROUP_CARDINALITY = 15

ID_NAME_RE = re.compile(
    r"(?:^id$|_id$|uuid|guid|pincode|zip_?code|postal|phone|mobile|ssn|pan_?no|aadhaar|card_?no|account_?no)",
    re.IGNORECASE,
)
CURRENCY_PCT_RE = re.compile(r"^\s*[$€£₹¥]?\s*[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*%?\s*$")
CURRENCY_STRIP_RE = re.compile(r"[$€£₹¥,\s%]")
CURRENCY_SYMBOL_RE = re.compile(r"[$€£₹¥%]")

PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone": re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\d)"),
    "pan": re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
    "aadhaar": re.compile(r"\b[2-9]\d{3}\s?\d{4}\s?\d{4}\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
}

FORMULA_INJECTION_RE = re.compile(r"^\s*[=@]")
SIGNED_NON_NUMERIC_RE = re.compile(r"^\s*[+-]")
DIRTY_NULL_TOKENS = {
    "na",
    "n/a",
    "null",
    "none",
    "nan",
    "?",
    "",
    "-",
    "--",
    "unknown",
    "missing",
    "undefined",
    "nil",
}

MODULE_PENALTIES = {
    "M1": (5, 10),
    "M2": (15, 15),
    "M3": (20, 20),
    "M4": (15, 20),
    "M5": (8, 8),
    "M6": (5, 5),
}

ORDINAL_LABEL_GROUPS: tuple[tuple[str, ...], ...] = (
    ("very low", "low", "medium", "high", "very high"),
    ("low", "med", "high"),
    ("poor", "fair", "good", "very good", "excellent"),
    ("bronze", "silver", "gold", "platinum"),
    ("entry", "junior", "mid", "senior", "lead", "principal"),
    ("xs", "s", "m", "l", "xl", "xxl"),
    ("starter", "growth", "business", "enterprise"),
    ("basic", "standard", "premium", "enterprise"),
    ("mild", "moderate", "severe"),
)


# ---------------------------------------------------------------------------
# Data Models (JSON-safe)
# ---------------------------------------------------------------------------


@dataclass
class ColumnProfile:
    """Per-column schema, measurement scale, and diagnostic summary."""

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
    pii_types: list[str] = field(default_factory=list)
    formula_injection_risk: bool = False
    skewness: float | None = None
    outlier_pct: float | None = None
    vif: float | None = None
    vif_infinite: bool = False


@dataclass
class TrapCard:
    """Diagnostic proof card emitted by an analytical module."""

    module_id: str
    module_name: str
    severity: str  # "Critical" | "Warning" | "Info"
    penalty_points: int
    title: str
    summary: str
    affected_columns: list[str]
    evidence: dict[str, Any]


@dataclass
class IngestionMeta:
    """Metadata captured during dataset loading and sampling."""

    source_type: str
    original_rows: int
    analyzed_rows: int
    sampled: bool
    encoding: str | None = None
    delimiter: str | None = None
    sheet_name: str | None = None
    available_sheets: list[str] = field(default_factory=list)
    detected_header_row: int = 0


@dataclass
class TruthReport:
    """Complete deterministic VeriStat audit output."""

    truth_score: int
    risk_tier: str  # "Safe" | "Caution" | "High Hallucination Risk"
    execution_mode: str  # "supervised" | "unsupervised"
    target_col: str | None
    row_count: int
    column_count: int
    ingestion: IngestionMeta
    columns: list[ColumnProfile]
    trap_cards: list[TrapCard]
    triggered_modules: list[str]
    pii_warnings: list[dict[str, Any]]
    remediation_code: str
    remediation_ast_valid: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a fully JSON-serializable dictionary with native Python primitives."""
        return sanitize_numpy(asdict(self))


# ---------------------------------------------------------------------------
# JSON & Memory Safety Helpers
# ---------------------------------------------------------------------------


def sanitize_numpy(obj: Any) -> Any:
    """Recursively convert NumPy/Pandas scalars, arrays, and NaN/Inf to JSON-safe Python primitives."""
    if obj is None:
        return None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, np.ndarray):
        return [sanitize_numpy(item) for item in obj.tolist()]
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): sanitize_numpy(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_numpy(item) for item in obj]
    if pd.isna(obj) if not isinstance(obj, (str, bytes)) else False:
        return None
    return obj


def sanitize_csv_cell(value: Any) -> Any:
    """Prefix potentially dangerous spreadsheet formula strings to neutralize CSV formula injection."""
    if not isinstance(value, str):
        return value
    stripped = value.lstrip()
    if not stripped:
        return value
    if FORMULA_INJECTION_RE.match(stripped):
        return "'" + value
    if SIGNED_NON_NUMERIC_RE.match(stripped):
        try:
            float(stripped.replace(",", ""))
        except ValueError:
            return "'" + value
    return value


# ---------------------------------------------------------------------------
# Layer 1: Ingestion (CSV/TSV Sniffer, Read-Only Excel, Parquet, Stratified Sampling)
# ---------------------------------------------------------------------------


def _detect_encoding(raw_bytes: bytes) -> str:
    match = from_bytes(raw_bytes[:65536]).best()
    if match and match.encoding:
        return match.encoding
    return "utf-8"


def _detect_delimiter(sample_text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(sample_text[:8192], delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        counts = {d: sample_text[:4096].count(d) for d in (",", ";", "\t", "|")}
        best = max(counts, key=counts.get)
        return best if counts[best] > 0 else ","


def _detect_excel_header_row(rows: list[tuple[Any, ...]]) -> int:
    """Pick the true header row via non-null cell density and string-label heuristics."""
    best_idx = 0
    best_score = -1.0
    for idx, row in enumerate(rows[:25]):
        non_null = [cell for cell in row if cell is not None and str(cell).strip() != ""]
        if len(non_null) < 2:
            continue
        str_ratio = sum(1 for cell in non_null if isinstance(cell, str)) / len(non_null)
        score = len(non_null) + 0.5 * str_ratio - 0.05 * idx
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx


def _stratified_sample_polars(
    df_pl: pl.DataFrame,
    max_rows: int,
    target_col: str | None,
    seed: int = 42,
) -> tuple[pl.DataFrame, bool]:
    """Downsample DataFrames larger than max_rows while preserving rare target strata."""
    n_rows = df_pl.height
    if n_rows <= max_rows:
        return df_pl, False

    if target_col and target_col in df_pl.columns:
        nunique = df_pl[target_col].n_unique()
        if 2 <= nunique <= 30:
            frac = max_rows / n_rows
            parts: list[pl.DataFrame] = []
            for (_,), group in df_pl.group_by(target_col, maintain_order=True):
                take_n = max(1, min(group.height, round(group.height * frac)))
                parts.append(group.sample(n=take_n, seed=seed))
            sampled = pl.concat(parts)
            if sampled.height > max_rows:
                sampled = sampled.sample(n=max_rows, seed=seed)
            return sampled, True

    return df_pl.sample(n=max_rows, seed=seed), True


def load_dataframe_from_bytes(
    raw_bytes: bytes,
    ext: str,
    sheet_name: str | None = None,
    target_col: str | None = None,
    max_rows: int | None = MAX_SAMPLE_ROWS,
) -> tuple[pd.DataFrame, IngestionMeta]:
    """Load CSV, TSV, Parquet, or Excel strictly in memory (zero disk writes)."""
    suffix = ext.lower() if ext.startswith(".") else f".{ext.lower()}"

    if suffix in {".csv", ".tsv", ".txt"}:
        encoding = _detect_encoding(raw_bytes)
        sample_text = raw_bytes[:16384].decode(encoding, errors="replace")
        delimiter = "\t" if suffix == ".tsv" else _detect_delimiter(sample_text)
        try:
            pl_df = pl.read_csv(
                io.BytesIO(raw_bytes),
                separator=delimiter,
                encoding="utf8" if encoding.lower().replace("-", "") == "utf8" else "utf8-lossy",
                ignore_errors=True,
                infer_schema_length=2000,
            )
            orig_n = pl_df.height
            if max_rows is not None and orig_n > max_rows:
                pl_df, was_sampled = _stratified_sample_polars(pl_df, max_rows, target_col)
            else:
                was_sampled = False
            df_pd = pl_df.to_pandas()
            del pl_df
        except (pl.exceptions.PolarsError, UnicodeDecodeError, ValueError, OSError):
            df_pd = pd.read_csv(
                io.BytesIO(raw_bytes),
                sep=delimiter,
                encoding=encoding,
                encoding_errors="replace",
            )
            orig_n = len(df_pd)
            was_sampled = False
            if max_rows is not None and orig_n > max_rows:
                df_pd = df_pd.sample(n=max_rows, random_state=42).reset_index(drop=True)
                was_sampled = True
        gc.collect()
        return df_pd, IngestionMeta(
            source_type=suffix.lstrip("."),
            original_rows=orig_n,
            analyzed_rows=len(df_pd),
            sampled=was_sampled,
            encoding=encoding,
            delimiter=delimiter,
        )

    if suffix == ".parquet":
        pl_df = pl.read_parquet(io.BytesIO(raw_bytes))
        orig_n = pl_df.height
        if max_rows is not None and orig_n > max_rows:
            pl_df, was_sampled = _stratified_sample_polars(pl_df, max_rows, target_col)
        else:
            was_sampled = False
        df_pd = pl_df.to_pandas()
        del pl_df
        gc.collect()
        return df_pd, IngestionMeta(
            source_type="parquet",
            original_rows=orig_n,
            analyzed_rows=len(df_pd),
            sampled=was_sampled,
        )

    if suffix == ".xlsx":
        wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
        try:
            sheets = list(wb.sheetnames)
            if not sheets:
                raise ValueError("Excel workbook contains no sheets.")
            selected_sheet = sheet_name if (sheet_name and sheet_name in sheets) else sheets[0]
            ws = wb[selected_sheet]
            preview_rows = []
            all_rows_iter = ws.iter_rows(values_only=True)
            for _ in range(25):
                try:
                    preview_rows.append(next(all_rows_iter))
                except StopIteration:
                    break

            header_idx = _detect_excel_header_row(preview_rows)
            header_raw = preview_rows[header_idx] if preview_rows else ()
            headers = [
                str(col).strip() if (col is not None and str(col).strip() != "") else f"col_{i}"
                for i, col in enumerate(header_raw)
            ]

            data_rows = list(preview_rows[header_idx + 1 :])
            for row in all_rows_iter:
                data_rows.append(row)

            cleaned_rows = [
                row[: len(headers)]
                for row in data_rows
                if any(cell is not None and str(cell).strip() != "" for cell in row)
            ]
            df_pd = pd.DataFrame(cleaned_rows, columns=headers)
        finally:
            wb.close()

        orig_n = len(df_pd)
        was_sampled = False
        if max_rows is not None and orig_n > max_rows:
            pl_df, was_sampled = _stratified_sample_polars(pl.from_pandas(df_pd), max_rows, target_col)
            df_pd = pl_df.to_pandas()
            del pl_df
        gc.collect()
        return df_pd, IngestionMeta(
            source_type="xlsx",
            original_rows=orig_n,
            analyzed_rows=len(df_pd),
            sampled=was_sampled,
            sheet_name=selected_sheet,
            available_sheets=sheets,
            detected_header_row=header_idx,
        )

    raise ValueError(f"Unsupported file format: '{suffix}'. Supported: .csv, .tsv, .xlsx, .parquet")


def load_dataframe(
    source: str | Path | pd.DataFrame | pl.DataFrame,
    sheet_name: str | None = None,
    target_col: str | None = None,
    max_rows: int | None = MAX_SAMPLE_ROWS,
) -> tuple[pd.DataFrame, IngestionMeta]:
    """Load CSV, Parquet, Excel (read_only=True), or in-memory DataFrames safely."""
    if isinstance(source, pd.DataFrame):
        orig_n = len(source)
        if max_rows is not None and orig_n > max_rows:
            pl_df, was_sampled = _stratified_sample_polars(pl.from_pandas(source), max_rows, target_col)
            out_df = pl_df.to_pandas()
            del pl_df
            gc.collect()
        else:
            out_df = source.copy()
            was_sampled = False
        return out_df, IngestionMeta(
            source_type="pandas_dataframe",
            original_rows=orig_n,
            analyzed_rows=len(out_df),
            sampled=was_sampled,
        )

    if isinstance(source, pl.DataFrame):
        orig_n = source.height
        if max_rows is not None and orig_n > max_rows:
            pl_df, was_sampled = _stratified_sample_polars(source, max_rows, target_col)
        else:
            pl_df, was_sampled = source, False
        out_df = pl_df.to_pandas()
        del pl_df
        gc.collect()
        return out_df, IngestionMeta(
            source_type="polars_dataframe",
            original_rows=orig_n,
            analyzed_rows=len(out_df),
            sampled=was_sampled,
        )

    path = Path(source)
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv", ".txt", ".parquet", ".xlsx"}:
        if suffix == ".xlsx":
            # Open file path directly via openpyxl read_only=True for file-path calls
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            try:
                sheets = list(wb.sheetnames)
                if not sheets:
                    raise ValueError("Excel workbook contains no sheets.")
                selected_sheet = sheet_name if (sheet_name and sheet_name in sheets) else sheets[0]
                ws = wb[selected_sheet]
                preview_rows = []
                all_rows_iter = ws.iter_rows(values_only=True)
                for _ in range(25):
                    try:
                        preview_rows.append(next(all_rows_iter))
                    except StopIteration:
                        break
                header_idx = _detect_excel_header_row(preview_rows)
                header_raw = preview_rows[header_idx] if preview_rows else ()
                headers = [
                    str(col).strip() if (col is not None and str(col).strip() != "") else f"col_{i}"
                    for i, col in enumerate(header_raw)
                ]
                data_rows = list(preview_rows[header_idx + 1 :])
                for row in all_rows_iter:
                    data_rows.append(row)
                cleaned_rows = [
                    row[: len(headers)]
                    for row in data_rows
                    if any(cell is not None and str(cell).strip() != "" for cell in row)
                ]
                df_pd = pd.DataFrame(cleaned_rows, columns=headers)
            finally:
                wb.close()
            orig_n = len(df_pd)
            was_sampled = False
            if max_rows is not None and orig_n > max_rows:
                pl_df, was_sampled = _stratified_sample_polars(pl.from_pandas(df_pd), max_rows, target_col)
                df_pd = pl_df.to_pandas()
                del pl_df
            gc.collect()
            return df_pd, IngestionMeta(
                source_type="xlsx",
                original_rows=orig_n,
                analyzed_rows=len(df_pd),
                sampled=was_sampled,
                sheet_name=selected_sheet,
                available_sheets=sheets,
                detected_header_row=header_idx,
            )
        raw_bytes = path.read_bytes()
        try:
            return load_dataframe_from_bytes(
                raw_bytes,
                ext=suffix,
                sheet_name=sheet_name,
                target_col=target_col,
                max_rows=max_rows,
            )
        finally:
            del raw_bytes
            gc.collect()

    raise ValueError(f"Unsupported file format: '{suffix}'. Supported: .csv, .tsv, .xlsx, .parquet")


# ---------------------------------------------------------------------------
# Layer 2: Semantic Schema, Currency/Date Cleaning, ID Filter & PII Scanner
# ---------------------------------------------------------------------------


def _normalize_dirty_nulls(series: pd.Series) -> pd.Series:
    """Strip whitespace and convert dirty null strings ('N/A', '?', 'null', '') to NaN."""
    if series.dtype != object and not pd.api.types.is_string_dtype(series):
        return series
    cleaned = [
        np.nan
        if (pd.isna(v) or str(v).strip().lower() in DIRTY_NULL_TOKENS)
        else str(v).strip()
        for v in series.tolist()
    ]
    return pd.Series(cleaned, index=series.index, dtype=object)


def _try_parse_numeric_strings(series: pd.Series) -> tuple[pd.Series, bool]:
    """Convert numeric-encoded string columns (e.g., after dirty-null normalization) to float/int."""
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return series, False
    non_null = series.dropna()
    if len(non_null) == 0:
        return series, False
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() >= 0.70 * len(non_null):
        valid = numeric.dropna()
        if series.isna().sum() == 0 and len(valid) > 0 and all(float(v).is_integer() for v in valid):
            return numeric.astype("int64"), True
        return numeric.astype(float), True
    return series, False


def _try_parse_currency_or_pct(series: pd.Series) -> tuple[pd.Series, bool]:
    """Convert string columns formatted like '$1,250.50' or '18.5%' to float64."""
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return series, False
    non_null_vals = [str(v).strip() for v in series.dropna().tolist()]
    if not non_null_vals:
        return series, False
    # Require currency symbol or % sign in at least 10% of non-null values
    symbol_hits = sum(1 for v in non_null_vals if CURRENCY_SYMBOL_RE.search(v))
    if symbol_hits / len(non_null_vals) < 0.10:
        return series, False
    matches = sum(1 for v in non_null_vals if CURRENCY_PCT_RE.match(v))
    if matches / len(non_null_vals) < 0.70:
        return series, False

    cleaned_vals = [
        CURRENCY_STRIP_RE.sub("", str(v).strip()) if pd.notna(v) else np.nan
        for v in series.tolist()
    ]
    numeric = pd.to_numeric(pd.Series(cleaned_vals, index=series.index), errors="coerce")
    if numeric.notna().sum() >= 0.70 * len(non_null_vals):
        return numeric.astype(float), True
    return series, False


def _try_parse_datetime(series: pd.Series) -> tuple[pd.Series, bool]:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series, True
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return series, False
    non_null_vals = [str(v).strip() for v in series.dropna().iloc[:200].tolist()]
    if not non_null_vals:
        return series, False
    # Avoid parsing pure numbers as epoch timestamps
    pure_num_ratio = sum(1 for v in non_null_vals if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", v)) / len(non_null_vals)
    if pure_num_ratio > 0.5:
        return series, False
    sep_ratio = sum(1 for v in non_null_vals if re.search(r"[-/:T]", v)) / len(non_null_vals)
    if sep_ratio < 0.7:
        return series, False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed_sample = pd.to_datetime(pd.Series(non_null_vals), errors="coerce")
    if parsed_sample.notna().mean() >= 0.70:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed_full = pd.to_datetime(series, errors="coerce")
        return parsed_full, True
    return series, False


def _scan_pii_and_formula_risk(series: pd.Series) -> tuple[list[str], bool]:
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return [], False
    sample_vals = [str(v) for v in series.dropna().iloc[:500].tolist()]
    if not sample_vals:
        return [], False
    joined_flags: list[str] = []
    for pii_name, pattern in PII_PATTERNS.items():
        hit_rate = sum(1 for v in sample_vals if pattern.search(v)) / len(sample_vals)
        if hit_rate >= 0.05:
            joined_flags.append(pii_name)
    formula_risk = any(bool(FORMULA_INJECTION_RE.match(v)) for v in sample_vals)
    return joined_flags, formula_risk


def _match_ordinal_group(unique_lower: set[str]) -> dict[str, int] | None:
    """Return a label->rank mapping if unique lowercase values match an ordered progression."""
    if len(unique_lower) < 2 or len(unique_lower) > 10:
        return None
    for group in ORDINAL_LABEL_GROUPS:
        if unique_lower.issubset(group):
            return {label: idx for idx, label in enumerate(group)}
    return None


def _get_ordinal_numeric_series(series: pd.Series) -> pd.Series | None:
    """Convert an integer or ordered-label Ordinal series into numeric ranks for rank/U tests."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    non_null_lower = {str(v).strip().lower() for v in series.dropna().tolist()}
    mapping = _match_ordinal_group(non_null_lower)
    if mapping is None:
        return None
    return series.map(lambda v: mapping.get(str(v).strip().lower()) if pd.notna(v) else np.nan)


def _infer_schema(
    df: pd.DataFrame,
    target_col: str | None,
) -> tuple[pd.DataFrame, list[ColumnProfile], list[dict[str, Any]]]:
    """Clean currency/datetime columns, classify measurement scales, filter IDs/constants, and scan PII."""
    work_df = df.copy()
    profiles: list[ColumnProfile] = []
    pii_warnings: list[dict[str, Any]] = []
    n_rows = len(work_df)

    for col in list(work_df.columns):
        s = _normalize_dirty_nulls(work_df[col])
        work_df[col] = s
        pii_types, formula_risk = _scan_pii_and_formula_risk(s)
        if pii_types:
            pii_warnings.append({"column": str(col), "pii_types": pii_types})

        cleaned_num = False
        is_dt = False
        s_num, cleaned_num = _try_parse_currency_or_pct(s)
        if cleaned_num:
            work_df[col] = s_num
            s = s_num
        else:
            s_plain_num, is_plain_num = _try_parse_numeric_strings(s)
            if is_plain_num:
                work_df[col] = s_plain_num
                s = s_plain_num
            else:
                s_dt, is_dt = _try_parse_datetime(s)
                if is_dt:
                    work_df[col] = s_dt
                    s = s_dt

        non_null_count = int(s.notna().sum())
        null_count = int(n_rows - non_null_count)
        null_pct = (null_count / n_rows) if n_rows > 0 else 0.0
        unique_count = int(s.nunique(dropna=True))
        unique_ratio = (unique_count / non_null_count) if non_null_count > 0 else 0.0

        is_target = target_col is not None and col == target_col
        is_constant_or_sparse = (unique_count <= 1) or (null_pct > 0.95)

        is_int_or_str = pd.api.types.is_integer_dtype(s) or pd.api.types.is_string_dtype(s) or s.dtype == object
        monotonic_int = False
        if pd.api.types.is_integer_dtype(s) and non_null_count >= 20:
            vals = s.dropna().to_numpy()
            if len(vals) >= 20 and np.all(np.diff(vals) == 1):
                monotonic_int = True

        is_id = False
        if not is_target and not is_constant_or_sparse and (
            (ID_NAME_RE.search(str(col)) and unique_ratio > 0.50)
            or (is_int_or_str and non_null_count >= 20 and unique_ratio > 0.95)
            or monotonic_int
        ):
            is_id = True

        # Measurement scale classification
        if is_id:
            scale = "ID"
        elif is_constant_or_sparse:
            scale = "HighNull" if null_pct > 0.95 else "Constant"
        elif is_dt or pd.api.types.is_datetime64_any_dtype(s):
            scale = "Datetime"
        elif pd.api.types.is_bool_dtype(s):
            scale = "Nominal"
        elif pd.api.types.is_numeric_dtype(s):
            non_null_vals = s.dropna()
            is_binary = set(non_null_vals.unique()).issubset({0, 1})
            all_whole = len(non_null_vals) > 0 and all(float(v).is_integer() for v in non_null_vals)
            if is_binary:
                scale = "Nominal"
            elif (
                all_whole
                and 3 <= unique_count <= 10
                and int(non_null_vals.min()) >= 0
                and int(non_null_vals.max()) <= 10
            ):
                scale = "Ordinal"
            elif all_whole and unique_count <= 20:
                scale = "Discrete"
            else:
                scale = "Continuous"
        else:
            avg_len = s.dropna().astype(str).str.len().mean() if non_null_count > 0 else 0.0
            unique_lower = {str(v).strip().lower() for v in s.dropna().tolist()} if non_null_count > 0 else set()
            if _match_ordinal_group(unique_lower) is not None:
                scale = "Ordinal"
            elif unique_count <= 30:
                scale = "Nominal"
            elif avg_len > 40:
                scale = "Text"
            else:
                scale = "Nominal"

        profiles.append(
            ColumnProfile(
                name=str(col),
                scale=scale,
                dtype=str(s.dtype),
                non_null_count=non_null_count,
                null_count=null_count,
                null_pct=round(null_pct * 100.0, 2),
                unique_count=unique_count,
                unique_ratio=round(unique_ratio, 4),
                is_id_excluded=is_id,
                is_constant_or_sparse=is_constant_or_sparse,
                was_currency_or_pct_cleaned=cleaned_num,
                pii_types=pii_types,
                formula_injection_risk=formula_risk,
            )
        )

    return work_df, profiles, pii_warnings


# ---------------------------------------------------------------------------
# Statistical Helpers
# ---------------------------------------------------------------------------


def _cramers_v(table: np.ndarray) -> float:
    """Compute Cramér's V from a contingency table safely."""
    total = table.sum()
    if total == 0:
        return 0.0
    min_dim = min(table.shape) - 1
    if min_dim <= 0:
        return 0.0
    chi2, _, _, _ = stats.chi2_contingency(table, correction=False)
    return float(math.sqrt(max(0.0, chi2 / (total * min_dim))))


def _cliffs_delta_from_u(u_stat: float, n1: int, n0: int) -> float:
    """Convert Mann-Whitney U statistic to Cliff's delta in [-1, 1]."""
    if n1 == 0 or n0 == 0:
        return 0.0
    return float((2.0 * u_stat) / (n1 * n0) - 1.0)


def _benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Adjust raw p-values using Benjamini-Hochberg FDR control."""
    m = len(p_values)
    if m == 0:
        return []
    arr = np.asarray(p_values, dtype=float)
    arr = np.clip(np.nan_to_num(arr, nan=1.0), 0.0, 1.0)
    adjusted = stats.false_discovery_control(arr, method="bh")
    return [float(x) for x in adjusted]


def _safe_pearson_r(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Compute Pearson correlation and p-value guarding against constant vectors."""
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return 0.0, 1.0
    r, p = stats.pearsonr(x, y)
    if math.isnan(r) or math.isnan(p):
        return 0.0, 1.0
    return float(r), float(p)


def _safe_spearman_r(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return 0.0
    r, _ = stats.spearmanr(x, y)
    return 0.0 if math.isnan(r) else float(r)


# ---------------------------------------------------------------------------
# Layer 3: Diagnostic Modules M1 - M6
# ---------------------------------------------------------------------------


def _run_m1_distributions(
    df: pd.DataFrame,
    profile_map: dict[str, ColumnProfile],
) -> tuple[list[TrapCard], list[str], list[str]]:
    """[M1] Tukey IQR Outliers, Fisher-Pearson Skewness, and Non-Zero/Non-One Imputation-Spike Detector."""
    outlier_cols: list[str] = []
    spike_cols: list[dict[str, Any]] = []
    outlier_details: list[dict[str, Any]] = []

    for col, prof in profile_map.items():
        if prof.is_id_excluded or prof.is_constant_or_sparse:
            continue
        if prof.scale not in {"Continuous", "Discrete"}:
            continue

        vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=float)
        if len(vals) < 10:
            continue

        # Binary {0, 1} check
        uniq = np.unique(vals)
        if len(uniq) <= 2 and set(uniq).issubset({0.0, 1.0}):
            continue

        # Skewness
        if np.std(vals) > 0:
            skew_val = float(stats.skew(vals, bias=False))
            prof.skewness = round(skew_val, 3)

        # Tukey IQR fence
        q1, q3 = np.percentile(vals, [25, 75])
        iqr = float(q3 - q1)
        if iqr > 0:
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            out_frac = float(np.mean((vals < lower) | (vals > upper)))
            prof.outlier_pct = round(out_frac * 100.0, 2)
            if out_frac > 0.15:
                outlier_cols.append(col)
                outlier_details.append({"column": col, "outlier_pct": round(out_frac * 100.0, 2)})
        else:
            prof.outlier_pct = 0.0

        # Non-zero / non-one imputation-spike detector
        # Guard: exclude 0 and 1 spikes AND guard low-cardinality integer scales (e.g., 1-5 Likert)
        s_vals = pd.Series(vals)
        vc = s_vals.value_counts()
        top_val = float(vc.index[0])
        top_frac = float(vc.iloc[0] / len(vals))

        is_zero_or_one = math.isclose(top_val, 0.0, abs_tol=1e-9) or math.isclose(top_val, 1.0, abs_tol=1e-9)
        is_binary_col = len(uniq) <= 2
        is_date_or_indicator_col = str(col).lower().endswith(
            ("_year", "_month", "_dayofweek", "_day", "_hour", "_is_missing", "_was_imputed")
        )
        is_discrete_likert = (len(uniq) < 10) and all(float(u).is_integer() for u in uniq)
        has_explicit_indicator = (
            f"{col}_was_imputed" in df.columns or f"{col}_is_missing" in df.columns
        )
        if (
            not is_zero_or_one
            and not is_binary_col
            and not is_date_or_indicator_col
            and not is_discrete_likert
            and not has_explicit_indicator
            and top_frac > 0.10
        ):
            mean_val = float(np.mean(vals))
            median_val = float(np.median(vals))
            matches_mean = abs(top_val - mean_val) <= 1e-3 or round(top_val, 3) == round(mean_val, 3)
            matches_median = abs(top_val - median_val) <= 1e-3 or round(top_val, 3) == round(median_val, 3)
            if matches_mean or matches_median:
                spike_cols.append(
                    {
                        "column": col,
                        "spike_value": round(top_val, 6),
                        "spike_pct": round(top_frac * 100.0, 2),
                        "sample_mean": round(mean_val, 6),
                        "sample_median": round(median_val, 6),
                        "matched_stat": "mean" if matches_mean else "median",
                    }
                )

    cards: list[TrapCard] = []
    if spike_cols or outlier_cols:
        penalty = 10 if spike_cols else 5
        affected = sorted({*(d["column"] for d in spike_cols), *outlier_cols})
        parts = []
        if spike_cols:
            parts.append(
                f"Detected synthetic mean/median imputation spikes in {', '.join(d['column'] for d in spike_cols)}."
            )
        if outlier_cols:
            parts.append(f"Detected >15% Tukey IQR outliers in {', '.join(outlier_cols)}.")
        cards.append(
            TrapCard(
                module_id="M1",
                module_name="Imputation & Outlier Audit",
                severity="Critical" if spike_cols else "Warning",
                penalty_points=penalty,
                title="Synthetic Imputation Spikes & Heavy Distribution Outliers",
                summary=" ".join(parts),
                affected_columns=affected,
                evidence={"imputation_spikes": spike_cols, "iqr_outliers": outlier_details},
            )
        )

    return cards, [d["column"] for d in spike_cols], outlier_cols


def _run_m2_missingness(
    df: pd.DataFrame,
    profile_map: dict[str, ColumnProfile],
    target_col: str | None = None,
) -> tuple[list[TrapCard], list[str], dict[str, list[str]]]:
    """[M2] Missingness Mechanism Classifier (MCAR vs MAR/MNAR) with BH-FDR + Effect Size Guards."""
    null_cols = [
        col
        for col, prof in profile_map.items()
        if not prof.is_id_excluded and not prof.is_constant_or_sparse and 2.0 <= prof.null_pct <= 60.0
    ]
    if not null_cols:
        return [], [], {}

    candidate_features = [
        col
        for col, prof in profile_map.items()
        if not prof.is_id_excluded
        and not prof.is_constant_or_sparse
        and not col.endswith(("_is_missing", "_was_imputed"))
        and prof.scale in {"Continuous", "Discrete", "Nominal", "Ordinal"}
    ]

    raw_tests: list[dict[str, Any]] = []
    for m_col in null_cols:
        null_mask = df[m_col].isna().to_numpy()
        n_miss = int(null_mask.sum())
        n_pres = int(len(null_mask) - n_miss)
        if n_miss < 5 or n_pres < 5:
            continue

        for feat in candidate_features:
            if feat == m_col:
                continue
            f_prof = profile_map[feat]
            ord_ranks = _get_ordinal_numeric_series(df[feat]) if f_prof.scale == "Ordinal" else None
            if f_prof.scale in {"Continuous", "Discrete"} or ord_ranks is not None:
                vals = ord_ranks if ord_ranks is not None else pd.to_numeric(df[feat], errors="coerce")
                valid = vals.notna().to_numpy()
                g_miss = vals.to_numpy()[valid & null_mask]
                g_pres = vals.to_numpy()[valid & ~null_mask]
                if len(g_miss) < 5 or len(g_pres) < 5:
                    continue
                if np.std(g_miss) == 0 and np.std(g_pres) == 0 and g_miss[0] == g_pres[0]:
                    continue
                u_stat, p_val = stats.mannwhitneyu(g_miss, g_pres, alternative="two-sided")
                delta = _cliffs_delta_from_u(float(u_stat), len(g_miss), len(g_pres))
                raw_tests.append(
                    {
                        "missing_col": m_col,
                        "related_col": feat,
                        "test": "Mann-Whitney U",
                        "raw_p": float(p_val),
                        "effect_metric": "cliffs_delta",
                        "effect_size": abs(delta),
                        "signed_effect": delta,
                    }
                )
            elif f_prof.scale in {"Nominal", "Ordinal"} and 2 <= f_prof.unique_count <= 30:
                valid = df[feat].notna().to_numpy()
                if valid.sum() < 20:
                    continue
                ct = pd.crosstab(null_mask[valid], df[feat].iloc[valid])
                if ct.shape[0] < 2 or ct.shape[1] < 2:
                    continue
                _, p_val, _, _ = stats.chi2_contingency(ct.to_numpy(), correction=False)
                v = _cramers_v(ct.to_numpy())
                raw_tests.append(
                    {
                        "missing_col": m_col,
                        "related_col": feat,
                        "test": "Pearson Chi-Square",
                        "raw_p": float(p_val),
                        "effect_metric": "cramers_v",
                        "effect_size": v,
                        "signed_effect": v,
                    }
                )

    if not raw_tests:
        return [], [], {}

    adj_pvals = _benjamini_hochberg([t["raw_p"] for t in raw_tests])
    significant_findings: list[dict[str, Any]] = []
    for test_res, fdr_p in zip(raw_tests, adj_pvals, strict=True):
        test_res["fdr_p"] = fdr_p
        # Mandatory Guardrail: BH-FDR p < 0.01 AND Cramér's V >= 0.15 / Cliff's |delta| >= 0.15
        if fdr_p < 0.01 and test_res["effect_size"] >= 0.15:
            significant_findings.append(test_res)

    if not significant_findings:
        return [], [], {}

    significant_findings.sort(key=lambda d: (d["fdr_p"], -d["effect_size"]))
    mar_cols = sorted({f["missing_col"] for f in significant_findings})
    mar_group_cols: dict[str, list[str]] = {}
    for m_col in mar_cols:
        m_prof = profile_map[m_col]
        if m_prof.scale not in {"Continuous", "Discrete"}:
            continue
        candidates: list[str] = []
        for finding in significant_findings:
            if finding["missing_col"] != m_col:
                continue
            rel_col = finding["related_col"]
            if rel_col == target_col:
                continue
            rel_prof = profile_map.get(rel_col)
            if (
                rel_prof is not None
                and rel_prof.scale in {"Nominal", "Ordinal"}
                and 2 <= rel_prof.unique_count <= 20
                and not rel_prof.pii_types
                and rel_col not in candidates
            ):
                candidates.append(rel_col)
        if candidates:
            mar_group_cols[m_col] = candidates

    top = significant_findings[0]
    card = TrapCard(
        module_id="M2",
        module_name="Missingness Mechanism Classifier",
        severity="Critical",
        penalty_points=15,
        title="Non-Random Missingness (MAR/MNAR) Detected",
        summary=(
            f"Null patterns in {', '.join(mar_cols)} strongly depend on other features "
            f"(top: '{top['missing_col']}' vs '{top['related_col']}', FDR p={top['fdr_p']:.2e}, "
            f"{top['effect_metric']}={top['effect_size']:.3f}). Standard mean imputation will bias downstream models."
        ),
        affected_columns=mar_cols,
        evidence={"total_tests_run": len(raw_tests), "findings": significant_findings[:8]},
    )
    return [card], mar_cols, mar_group_cols


def _run_m3_simpsons_paradox(
    df: pd.DataFrame,
    profile_map: dict[str, ColumnProfile],
    target_col: str | None,
) -> list[TrapCard]:
    """[M3] Simpson's Paradox Radar: Continuous Correlation & Categorical-Binary Rate Reversals."""
    subgroup_dims = [
        col
        for col, prof in profile_map.items()
        if not prof.is_id_excluded
        and not prof.is_constant_or_sparse
        and prof.scale in {"Nominal", "Ordinal"}
        and MIN_SUBGROUP_CARDINALITY <= prof.unique_count <= MAX_SUBGROUP_CARDINALITY
        and col != target_col
    ]
    if not subgroup_dims:
        return []

    numeric_cols = [
        col
        for col, prof in profile_map.items()
        if not prof.is_id_excluded and not prof.is_constant_or_sparse and prof.scale in {"Continuous", "Discrete"}
    ]
    binary_cols = [
        col
        for col, prof in profile_map.items()
        if not prof.is_id_excluded
        and not prof.is_constant_or_sparse
        and prof.unique_count == 2
        and pd.api.types.is_numeric_dtype(df[col])
        and set(df[col].dropna().unique()).issubset({0, 1})
    ]

    paradoxes: list[dict[str, Any]] = []

    # 1. Continuous Correlation Sign Flip
    if len(numeric_cols) >= 2:
        if target_col and target_col in numeric_cols:
            pairs = [(feat, target_col) for feat in numeric_cols if feat != target_col]
        else:
            # Top-8 variance numeric columns in Unsupervised Mode B to avoid O(N^2) explosion
            variances = {c: float(pd.to_numeric(df[c], errors="coerce").var()) for c in numeric_cols}
            top_num = sorted(numeric_cols, key=lambda c: variances.get(c, 0.0), reverse=True)[:8]
            pairs = [(top_num[i], top_num[j]) for i in range(len(top_num)) for j in range(i + 1, len(top_num))]

        for x_col, y_col in pairs:
            pair_df = df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(pair_df) < 60:
                continue
            r_glob, p_glob = _safe_pearson_r(pair_df[x_col].to_numpy(), pair_df[y_col].to_numpy())
            if abs(r_glob) <= 0.25 or p_glob >= 0.05:
                continue

            for z_col in subgroup_dims:
                if z_col in {x_col, y_col}:
                    continue
                sub_results = []
                reversed_count = 0
                for z_val, sub_df in df[[x_col, y_col, z_col]].dropna().groupby(z_col):
                    if len(sub_df) < MIN_SUBGROUP_N:
                        continue
                    x_sub = pd.to_numeric(sub_df[x_col], errors="coerce").to_numpy()
                    y_sub = pd.to_numeric(sub_df[y_col], errors="coerce").to_numpy()
                    r_sub, p_sub = _safe_pearson_r(x_sub, y_sub)
                    is_reversed = (r_sub * r_glob < 0) and (abs(r_sub) > 0.05)
                    if is_reversed:
                        reversed_count += 1
                    sub_results.append(
                        {
                            "subgroup": str(z_val),
                            "n": len(sub_df),
                            "r": round(r_sub, 4),
                            "p_value": round(p_sub, 6),
                            "reversed": is_reversed,
                        }
                    )
                if len(sub_results) >= 2 and (reversed_count / len(sub_results)) >= 0.70:
                    paradoxes.append(
                        {
                            "type": "continuous_correlation_flip",
                            "x_col": x_col,
                            "y_col": y_col,
                            "confounder": z_col,
                            "global_r": round(r_glob, 4),
                            "global_p": round(p_glob, 6),
                            "reversal_ratio": round(reversed_count / len(sub_results), 3),
                            "subgroups": sub_results,
                        }
                    )

    # 2. Categorical-Binary Conversion / Outcome Rate Reversal (Cochran-Mantel-Haenszel)
    target_binaries = [target_col] if (target_col and target_col in binary_cols) else binary_cols[:3]
    treatment_cats = [
        col
        for col, prof in profile_map.items()
        if not prof.is_id_excluded
        and not prof.is_constant_or_sparse
        and prof.scale in {"Nominal", "Ordinal"}
        and 2 <= prof.unique_count <= 6
        and col not in target_binaries
    ]

    for y_col in target_binaries:
        for t_col in treatment_cats:
            for z_col in subgroup_dims:
                if z_col in {t_col, y_col}:
                    continue
                sub_df_all = df[[t_col, y_col, z_col]].dropna()
                if len(sub_df_all) < 60:
                    continue

                rates = sub_df_all.groupby(t_col)[y_col].agg(["mean", "count"])
                valid_levels = rates[rates["count"] >= 15]
                if len(valid_levels) < 2:
                    continue

                # Compare highest vs lowest global conversion rate treatment levels
                level_high = valid_levels["mean"].idxmax()
                level_low = valid_levels["mean"].idxmin()
                global_gap = float(valid_levels.loc[level_high, "mean"] - valid_levels.loc[level_low, "mean"])
                if abs(global_gap) <= 0.10:
                    continue

                sub_rows = []
                reversed_count = 0
                cmh_tables: list[np.ndarray] = []
                for z_val, grp in sub_df_all.groupby(z_col):
                    if len(grp) < MIN_SUBGROUP_N:
                        continue
                    g_a = grp[grp[t_col] == level_high][y_col]
                    g_b = grp[grp[t_col] == level_low][y_col]
                    if len(g_a) < 5 or len(g_b) < 5:
                        continue
                    rate_a = float(g_a.mean())
                    rate_b = float(g_b.mean())
                    sub_gap = rate_a - rate_b
                    is_reversed = (sub_gap * global_gap < 0) and (abs(sub_gap) > 0.01)
                    if is_reversed:
                        reversed_count += 1

                    # 2x2 table for CMH stratified test
                    a1 = int((g_a == 1).sum())
                    a0 = int((g_a == 0).sum())
                    b1 = int((g_b == 1).sum())
                    b0 = int((g_b == 0).sum())
                    cmh_tables.append(np.array([[a1 + 0.5, a0 + 0.5], [b1 + 0.5, b0 + 0.5]]))

                    sub_rows.append(
                        {
                            "subgroup": str(z_val),
                            "n": len(grp),
                            "rate_high": round(rate_a, 4),
                            "rate_low": round(rate_b, 4),
                            "gap": round(sub_gap, 4),
                            "reversed": is_reversed,
                        }
                    )

                if len(sub_rows) >= 2 and (reversed_count / len(sub_rows)) >= 0.70:
                    cmh_or = None
                    cmh_p = None
                    try:
                        st = StratifiedTable(cmh_tables)
                        cmh_or = float(st.oddsratio_pooled)
                        cmh_p = float(st.test_null_odds().pvalue)
                    except (ValueError, ZeroDivisionError, ArithmeticError, RuntimeError, np.linalg.LinAlgError):
                        pass

                    paradoxes.append(
                        {
                            "type": "binary_rate_reversal",
                            "treatment_col": t_col,
                            "outcome_col": y_col,
                            "confounder": z_col,
                            "level_a": str(level_high),
                            "level_b": str(level_low),
                            "global_rate_a": round(float(valid_levels.loc[level_high, "mean"]), 4),
                            "global_rate_b": round(float(valid_levels.loc[level_low, "mean"]), 4),
                            "global_gap": round(global_gap, 4),
                            "reversal_ratio": round(reversed_count / len(sub_rows), 3),
                            "cmh_pooled_or": cmh_or,
                            "cmh_p_value": cmh_p,
                            "subgroups": sub_rows,
                        }
                    )

    if not paradoxes:
        return []

    affected = sorted(
        {
            col
            for p in paradoxes
            for col in (
                p.get("x_col"),
                p.get("y_col"),
                p.get("treatment_col"),
                p.get("outcome_col"),
                p.get("confounder"),
            )
            if col is not None
        }
    )
    lead = paradoxes[0]
    if lead["type"] == "continuous_correlation_flip":
        summary = (
            f"Global correlation between '{lead['x_col']}' and '{lead['y_col']}' is r={lead['global_r']:+.2f}, "
            f"but reverses inside {int(lead['reversal_ratio'] * 100)}% of '{lead['confounder']}' subgroups (n>=30)."
        )
    else:
        summary = (
            f"'{lead['treatment_col']}={lead['level_a']}' outperforms '{lead['level_b']}' on '{lead['outcome_col']}' "
            f"globally ({lead['global_gap']:+.1%}), yet reverses inside {int(lead['reversal_ratio'] * 100)}% of "
            f"'{lead['confounder']}' subgroups (n>=30)."
        )

    return [
        TrapCard(
            module_id="M3",
            module_name="Simpson's Paradox Radar",
            severity="Critical",
            penalty_points=20,
            title="Simpson's Paradox Trend Reversal Detected",
            summary=summary,
            affected_columns=affected,
            evidence={"paradoxes": paradoxes[:5]},
        )
    ]


def _run_m4_collinearity_and_leakage(
    df: pd.DataFrame,
    profile_map: dict[str, ColumnProfile],
    target_col: str | None,
    spike_cols: list[str] | None = None,
    anomaly_indices: list[int] | None = None,
) -> tuple[list[TrapCard], list[str], list[str], list[str]]:
    """[M4] Anomaly/Spike-Masked VIF Cluster Pruning, Linear + Non-Linear MI & Post-Event Null Leakage."""
    spike_set = set(spike_cols or [])
    orig_order = {col: idx for idx, col in enumerate(df.columns)}

    # 1. VIF on non-anomaly, non-spike complete/median-imputed top-30 variance features
    vif_candidates = [
        col
        for col, prof in profile_map.items()
        if not prof.is_id_excluded
        and not prof.is_constant_or_sparse
        and not col.endswith(("_is_missing", "_was_imputed"))
        and prof.scale in {"Continuous", "Discrete"}
        and col != target_col
    ]

    high_vif_cols: list[dict[str, Any]] = []
    vif_drop_cols: list[str] = []
    if len(vif_candidates) >= 2:
        vif_df = df[vif_candidates].apply(pd.to_numeric, errors="coerce")
        if anomaly_indices:
            clean_vif_df = vif_df.drop(index=anomaly_indices, errors="ignore")
            if len(clean_vif_df) >= 60:
                vif_df = clean_vif_df
        for s_col in spike_set:
            if s_col in vif_df.columns:
                mode_vals = vif_df[s_col].dropna().mode()
                if len(mode_vals) > 0:
                    vif_df.loc[vif_df[s_col] == float(mode_vals.iloc[0]), s_col] = np.nan

        trimmed_variances: dict[str, float] = {}
        extreme_distortion: dict[str, float] = {}
        for col_c in vif_df.columns:
            s_c = vif_df[col_c].dropna()
            if len(s_c) < 3:
                trimmed_variances[col_c] = 0.0
                extreme_distortion[col_c] = 0.0
                continue
            q05, q25, med_c, q75, q95 = np.percentile(s_c.to_numpy(dtype=float), [5, 25, 50, 75, 95])
            trimmed_variances[col_c] = float(s_c.clip(q05, q95).var())
            iqr_c = max(float(q75 - q25), 1e-9)
            extreme_distortion[col_c] = float(np.mean(np.abs(s_c.to_numpy(dtype=float) - med_c) > 10.0 * iqr_c))

        nonzero_cols = [c for c in vif_df.columns if trimmed_variances.get(c, 0.0) > 1e-12 or float(vif_df[c].var() or 0.0) > 1e-12]

        def _collinear_priority_key(col_name: str) -> tuple[float, int, float, int]:
            # (1) lowest missing + extreme-outlier rate, (2) highest 5th-95th trimmed variance, (3) earliest column order
            miss_plus_extreme = round((profile_map[col_name].null_pct / 100.0) + extreme_distortion.get(col_name, 0.0), 4)
            dist_score = int(col_name in spike_set) + int((profile_map[col_name].outlier_pct or 0.0) > 15.0)
            t_var = trimmed_variances.get(col_name, 0.0)
            var_bucket = -round(math.log1p(max(t_var, 0.0)) / 0.02)
            return (miss_plus_extreme, dist_score, var_bucket, orig_order.get(col_name, 9999))

        top_cols = sorted(nonzero_cols, key=_collinear_priority_key)[:MAX_VIF_FEATURES]

        if len(top_cols) >= 2:
            complete_vif = vif_df[top_cols].dropna()
            vif_eval_df = (
                complete_vif
                if len(complete_vif) >= 60
                else vif_df[top_cols].fillna(vif_df[top_cols].median(numeric_only=True))
            )

            def _compute_vif_map(cols_subset: list[str]) -> dict[str, float | None]:
                sub_df = vif_eval_df[cols_subset]
                X_mat = sub_df.to_numpy(dtype=float)
                stds = np.std(X_mat, axis=0)
                stds = np.where(stds == 0, 1.0, stds)
                X_scaled = (X_mat - np.mean(X_mat, axis=0)) / stds
                exog = np.column_stack([np.ones(X_scaled.shape[0]), X_scaled])
                out: dict[str, float | None] = {}
                for i_sub, cname in enumerate(cols_subset):
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            vv = float(variance_inflation_factor(exog, i_sub + 1))
                        out[cname] = None if (math.isinf(vv) or vv > 1e8) else (round(vv, 2) if not math.isnan(vv) else None)
                    except (np.linalg.LinAlgError, ZeroDivisionError, ValueError):
                        out[cname] = None
                return out

            init_vifs = _compute_vif_map(top_cols)
            recorded_vif_cols: set[str] = set()
            for cname in top_cols:
                vv = init_vifs.get(cname)
                if vv is None:
                    profile_map[cname].vif = None
                    profile_map[cname].vif_infinite = True
                    high_vif_cols.append({"column": cname, "vif": None, "vif_infinite": True})
                    recorded_vif_cols.add(cname)
                else:
                    profile_map[cname].vif = vv
                    if vv > 10.0:
                        high_vif_cols.append({"column": cname, "vif": vv, "vif_infinite": False})
                        recorded_vif_cols.add(cname)

            corr_abs_full = vif_df[top_cols].corr().abs()
            for i_col, c1 in enumerate(top_cols):
                for c2 in top_cols[i_col + 1 :]:
                    r_pair = corr_abs_full.loc[c1, c2]
                    if pd.notna(r_pair) and float(r_pair) > 0.9487:
                        pair_vif = round(1.0 / max(1e-9, 1.0 - float(r_pair) ** 2), 2)
                        for col_hit in (c1, c2):
                            if col_hit not in recorded_vif_cols:
                                profile_map[col_hit].vif = max(profile_map[col_hit].vif or 0.0, pair_vif)
                                high_vif_cols.append({"column": col_hit, "vif": pair_vif, "vif_infinite": False})
                                recorded_vif_cols.add(col_hit)

            # Backward iterative cluster pruning: keep #1 priority per cluster, drop redundant duplicates until VIF <= 10 & |r| <= 0.9487
            surviving = list(top_cols)
            while len(surviving) >= 2:
                sub_corr = vif_df[surviving].corr().abs()
                pair_hit_cols: set[str] = set()
                for i_s, c1 in enumerate(surviving):
                    for c2 in surviving[i_s + 1 :]:
                        rp = sub_corr.loc[c1, c2]
                        if pd.notna(rp) and float(rp) > 0.9487:
                            pair_hit_cols.add(c2)  # c2 always has worse priority than c1
                if pair_hit_cols:
                    worst = max(pair_hit_cols, key=lambda c: surviving.index(c))
                    vif_drop_cols.append(worst)
                    surviving.remove(worst)
                    continue
                cur_vifs = _compute_vif_map(surviving)
                ols_hits = [c for c in surviving if cur_vifs.get(c) is None or (cur_vifs[c] or 0.0) > 10.0]
                if not ols_hits:
                    break
                worst = ols_hits[-1]
                vif_drop_cols.append(worst)
                surviving.remove(worst)

    # Also check numeric Ordinal/Nominal feature pairs for |r| > 0.98 against all surviving non-indicator numeric columns
    all_num_feats = [
        col
        for col, prof in profile_map.items()
        if col != target_col
        and col not in vif_drop_cols
        and not prof.is_id_excluded
        and not prof.is_constant_or_sparse
        and not col.endswith(("_is_missing", "_was_imputed"))
        and pd.api.types.is_numeric_dtype(df[col])
    ]
    if len(all_num_feats) >= 2:
        num_corr = df[all_num_feats].apply(pd.to_numeric, errors="coerce").corr().abs()
        for i_n, c1 in enumerate(all_num_feats):
            if c1 in vif_drop_cols:
                continue
            for c2 in all_num_feats[i_n + 1 :]:
                if c2 in vif_drop_cols:
                    continue
                rv = num_corr.loc[c1, c2]
                if pd.notna(rv) and float(rv) > 0.98:
                    # Drop the one with higher null_pct or later column index
                    k1 = (round(profile_map[c1].null_pct, 2), orig_order.get(c1, 9999))
                    k2 = (round(profile_map[c2].null_pct, 2), orig_order.get(c2, 9999))
                    drop_c = c2 if k1 <= k2 else c1
                    vif_drop_cols.append(drop_c)
                    if all(item["column"] != drop_c for item in high_vif_cols):
                        high_vif_cols.append({"column": drop_c, "vif": round(1.0 / max(1e-9, 1.0 - float(rv) ** 2), 2), "vif_infinite": False})

    # 2. Target Leakage (Supervised Mode A)
    leakage_findings: list[dict[str, Any]] = []
    if target_col and target_col in df.columns:
        y_raw = df[target_col]
        valid_target = y_raw.notna()
        y_clean = y_raw[valid_target]
        is_discrete_target = (
            profile_map[target_col].scale in {"Nominal", "Ordinal"}
            or y_clean.nunique(dropna=True) <= 15
        )

        if len(y_clean) >= 20 and y_clean.nunique() >= 2:
            if is_discrete_target:
                y_codes, _ = pd.factorize(y_clean)
                probs = np.bincount(y_codes) / len(y_codes)
                target_entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
            else:
                y_num = pd.to_numeric(y_clean, errors="coerce").to_numpy(dtype=float)

            for col, prof in profile_map.items():
                if col == target_col or prof.is_id_excluded:
                    continue

                # 2a. Post-event null leakage (Null-Target Mirror Check + One-Sided Purity)
                if 0.02 <= (prof.null_pct / 100.0) <= 0.98 and is_discrete_target:
                    null_mask = df.loc[valid_target, col].isna().to_numpy()
                    ct = pd.crosstab(null_mask, y_clean)
                    if ct.shape[0] == 2 and ct.shape[1] >= 2:
                        v_null = _cramers_v(ct.to_numpy())
                        one_sided_leak = False
                        if False in ct.index and int(ct.loc[False].sum()) >= 20:
                            obs_row = ct.loc[False]
                            obs_total = float(obs_row.sum())
                            dom_cls = obs_row.idxmax()
                            purity = float(obs_row.loc[dom_cls] / obs_total)
                            base_rate = float((y_clean == dom_cls).mean())
                            if purity >= 0.95 and base_rate <= 0.80 and v_null >= 0.45:
                                one_sided_leak = True
                        if v_null >= 0.80 or one_sided_leak:
                            leakage_findings.append(
                                {
                                    "column": col,
                                    "leakage_type": "post_event_null_leakage",
                                    "cramers_v_null_mask": round(v_null, 4),
                                }
                            )
                            continue

                if prof.is_constant_or_sparse:
                    continue

                # 2b. Numeric feature linear + Mutual Information leakage
                if prof.scale in {"Continuous", "Discrete"}:
                    x_series = pd.to_numeric(df.loc[valid_target, col], errors="coerce")
                    mask = x_series.notna().to_numpy()
                    if is_discrete_target:
                        x_arr = x_series.to_numpy(dtype=float)[mask]
                        y_sub = y_codes[mask]
                        if len(x_arr) < 20:
                            continue
                        # Combined missingness + value Mutual Information catches partial post-event features
                        sentinel_val = float(np.min(x_arr)) - 1e6
                        x_full = x_series.fillna(sentinel_val).to_numpy(dtype=float)
                        mi_full = float(mutual_info_classif(x_full.reshape(-1, 1), y_codes, random_state=42)[0])
                        nmi_full = mi_full / max(target_entropy, 1e-9)
                        if len(np.unique(y_sub)) < 2:
                            if nmi_full > 0.70:
                                leakage_findings.append(
                                    {
                                        "column": col,
                                        "leakage_type": "post_event_mi_leakage",
                                        "mutual_info": round(mi_full, 4),
                                        "normalized_mi": round(nmi_full, 4),
                                    }
                                )
                            continue
                        r_p, _ = _safe_pearson_r(x_arr, y_sub.astype(float))
                        r_s = _safe_spearman_r(x_arr, y_sub.astype(float))
                        mi = float(mutual_info_classif(x_arr.reshape(-1, 1), y_sub, random_state=42)[0])
                        nmi = mi / max(target_entropy, 1e-9)
                        if abs(r_p) > 0.95 or abs(r_s) > 0.95 or nmi > 0.70 or nmi_full > 0.70:
                            leakage_findings.append(
                                {
                                    "column": col,
                                    "leakage_type": "linear_or_nonlinear_target_leakage",
                                    "pearson_r": round(r_p, 4),
                                    "spearman_r": round(r_s, 4),
                                    "mutual_info": round(max(mi, mi_full), 4),
                                    "normalized_mi": round(max(nmi, nmi_full), 4),
                                }
                            )
                    else:
                        mask = mask & ~np.isnan(y_num)
                        x_arr = x_series.to_numpy(dtype=float)[mask]
                        y_sub = y_num[mask]
                        if len(x_arr) < 20:
                            continue
                        r_p, _ = _safe_pearson_r(x_arr, y_sub)
                        r_s = _safe_spearman_r(x_arr, y_sub)
                        mi = float(mutual_info_regression(x_arr.reshape(-1, 1), y_sub, random_state=42)[0])
                        r_info = math.sqrt(max(0.0, 1.0 - math.exp(-2.0 * mi)))
                        if abs(r_p) > 0.95 or abs(r_s) > 0.95 or r_info > 0.92:
                            leakage_findings.append(
                                {
                                    "column": col,
                                    "leakage_type": "linear_or_nonlinear_target_leakage",
                                    "pearson_r": round(r_p, 4),
                                    "spearman_r": round(r_s, 4),
                                    "mutual_info": round(mi, 4),
                                    "linfoot_r_info": round(r_info, 4),
                                }
                            )

                # 2c. Ordinal / Categorical feature leakage (Spearman rank + MI + Cramér's V)
                elif prof.scale in {"Nominal", "Ordinal"} and prof.unique_count <= 30:
                    if prof.scale == "Ordinal":
                        ord_series = _get_ordinal_numeric_series(df.loc[valid_target, col])
                        if ord_series is not None:
                            mask_ord = ord_series.notna().to_numpy()
                            x_ord = ord_series.to_numpy(dtype=float)[mask_ord]
                            if is_discrete_target and len(x_ord) >= 20:
                                r_s = _safe_spearman_r(x_ord, y_codes[mask_ord].astype(float))
                                if abs(r_s) > 0.95:
                                    leakage_findings.append(
                                        {
                                            "column": col,
                                            "leakage_type": "ordinal_spearman_target_leakage",
                                            "spearman_r": round(r_s, 4),
                                        }
                                    )
                                    continue
                            elif not is_discrete_target and len(x_ord) >= 20:
                                mask_both = mask_ord & ~np.isnan(y_num)
                                if mask_both.sum() >= 20:
                                    r_s = _safe_spearman_r(
                                        ord_series.to_numpy(dtype=float)[mask_both], y_num[mask_both]
                                    )
                                    if abs(r_s) > 0.95:
                                        leakage_findings.append(
                                            {
                                                "column": col,
                                                "leakage_type": "ordinal_spearman_target_leakage",
                                                "spearman_r": round(r_s, 4),
                                            }
                                        )
                                        continue
                    if is_discrete_target:
                        ct = pd.crosstab(df.loc[valid_target, col], y_clean)
                        if ct.shape[0] >= 2 and ct.shape[1] >= 2:
                            v_cat = _cramers_v(ct.to_numpy())
                            if v_cat > 0.90:
                                leakage_findings.append(
                                    {
                                        "column": col,
                                        "leakage_type": "categorical_target_leakage",
                                        "cramers_v": round(v_cat, 4),
                                    }
                                )

    cards: list[TrapCard] = []
    if high_vif_cols or leakage_findings:
        penalty = 20 if leakage_findings else 15
        vif_names = [d["column"] for d in high_vif_cols]
        leak_names = [d["column"] for d in leakage_findings]
        affected = sorted({*vif_names, *leak_names})
        parts = []
        if leakage_findings:
            parts.append(f"Target leakage detected in {', '.join(leak_names)}.")
        if high_vif_cols:
            parts.append(f"Severe multicollinearity (VIF > 10 or Inf) in {', '.join(vif_names)}.")
        cards.append(
            TrapCard(
                module_id="M4",
                module_name="Collinearity & Target Leakage",
                severity="Critical" if leakage_findings else "Warning",
                penalty_points=penalty,
                title="Target Leakage & Severe Multicollinearity" if leakage_findings else "Severe Multicollinearity (VIF > 10)",
                summary=" ".join(parts),
                affected_columns=affected,
                evidence={"high_vif": high_vif_cols, "target_leakage": leakage_findings},
            )
        )

    return cards, vif_names if high_vif_cols else [], leak_names if leakage_findings else [], vif_drop_cols


def _run_m5_multivariate_anomalies(
    df: pd.DataFrame,
    profile_map: dict[str, ColumnProfile],
    target_col: str | None,
) -> tuple[list[TrapCard], list[int], list[str], float]:
    """[M5] Isolation Forest on RobustScaler numeric subspace + Top-5 Row Inspector."""
    num_cols = [
        col
        for col, prof in profile_map.items()
        if not prof.is_id_excluded
        and not prof.is_constant_or_sparse
        and prof.scale in {"Continuous", "Discrete"}
        and col != target_col
    ]
    if len(num_cols) < 2 or len(df) < 30:
        return [], [], [], 0.0

    num_df = df[num_cols].apply(pd.to_numeric, errors="coerce")
    num_df = num_df.fillna(num_df.median(numeric_only=True))
    # Drop zero-IQR/zero-std columns
    valid_cols = [c for c in num_df.columns if float(num_df[c].std()) > 1e-12]
    if len(valid_cols) < 2:
        return [], [], [], 0.0

    X = num_df[valid_cols].to_numpy(dtype=float)
    X_scaled = RobustScaler().fit_transform(X)

    iso = IsolationForest(contamination="auto", random_state=42)
    preds = iso.fit_predict(X_scaled)
    scores = iso.decision_function(X_scaled)

    # Regularized precision-matrix Mahalanobis distances to isolate genuine off-manifold anomalies
    cov = np.cov(X_scaled, rowvar=False) + 1e-4 * np.eye(X_scaled.shape[1])
    inv_cov = np.linalg.pinv(cov)
    centered = X_scaled - np.median(X_scaled, axis=0)
    prec_prod = centered @ inv_cov
    mahal_sq = np.sum(prec_prod * centered, axis=1)
    chi2_thresh = float(stats.chi2.ppf(0.9999, df=len(valid_cols)))

    extreme_mask = (preds == -1) & (mahal_sq > chi2_thresh)
    extreme_count = int(extreme_mask.sum())
    anomaly_frac = float(np.mean(preds == -1))
    min_extreme_rows = max(2, math.ceil(0.002 * len(df)))

    if extreme_count < min_extreme_rows:
        return [], [], [], 0.0

    # Prioritize rows confirmed by both IsolationForest and precision Mahalanobis distance
    extreme_order = np.argsort(np.where(extreme_mask, scores, 1.0))[:5]
    top_rows_info: list[dict[str, Any]] = []
    for pos in extreme_order:
        # Precision-weighted feature contribution catches bivariate correlation breaks (e.g., Age=19, Exp=15)
        contrib = np.abs(prec_prod[pos] * centered[pos]) + 0.25 * np.abs(centered[pos])
        top_feat_idx = np.argsort(contrib)[::-1][:3]
        top_rows_info.append(
            {
                "row_index": int(pos),
                "isolation_score": round(float(scores[pos]), 4),
                "mahalanobis_sq": round(float(mahal_sq[pos]), 2),
                "contributing_features": [valid_cols[j] for j in top_feat_idx],
            }
        )
    top5_indices = [r["row_index"] for r in top_rows_info]

    flagged_indices = [int(df.index[i]) for i in np.where(extreme_mask)[0]] or top5_indices
    top_contrib_cols = sorted(
        {feat for row in top_rows_info[:3] for feat in row["contributing_features"][:2]}
    )
    card = TrapCard(
        module_id="M5",
        module_name="Multivariate Row Anomaly Audit",
        severity="Warning",
        penalty_points=8,
        title="Multivariate Off-Manifold Row Anomalies Detected",
        summary=(
            f"Isolation Forest & precision distance flagged {extreme_count} severe multivariate row anomalies "
            f"(top rows: {top5_indices[:3]}; key drivers: {', '.join(top_contrib_cols)})."
        ),
        affected_columns=top_contrib_cols,
        evidence={
            "extreme_anomaly_count": extreme_count,
            "isolation_flagged_pct": round(anomaly_frac * 100.0, 2),
            "top_5_suspicious_rows": top_rows_info,
        },
    )
    return [card], flagged_indices, valid_cols, chi2_thresh


def _run_m6_sample_and_clt(
    df: pd.DataFrame,
    profile_map: dict[str, ColumnProfile],
    target_col: str | None,
) -> list[TrapCard]:
    """[M6] Subgroup Sample Power (CLT n < 30) & Target Class Imbalance (Shannon Entropy)."""
    small_subgroups: list[dict[str, Any]] = []
    for col, prof in profile_map.items():
        if prof.is_id_excluded or prof.is_constant_or_sparse or col == target_col:
            continue
        if prof.scale in {"Nominal", "Ordinal"} and 2 <= prof.unique_count <= 15:
            vc = df[col].dropna().value_counts()
            tiny = vc[(vc < MIN_SUBGROUP_N) & (vc.index.astype(str).str.strip().str.lower() != "other")]
            if len(tiny) > 0:
                small_subgroups.append(
                    {
                        "column": col,
                        "underpowered_categories": {str(k): int(v) for k, v in tiny.items()},
                    }
                )

    imbalance_info: dict[str, Any] | None = None
    if target_col and target_col in df.columns:
        y = df[target_col].dropna()
        if 2 <= y.nunique() <= 15 and len(y) > 0:
            counts = y.value_counts()
            probs = (counts / len(y)).to_numpy(dtype=float)
            min_prop = float(probs.min())
            entropy = float(-np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0))))
            max_entropy = math.log2(len(probs))
            norm_entropy = entropy / max_entropy if max_entropy > 0 else 1.0
            if min_prop < 0.05:
                imbalance_info = {
                    "target_col": target_col,
                    "minority_pct": round(min_prop * 100.0, 2),
                    "shannon_entropy": round(entropy, 4),
                    "normalized_entropy": round(norm_entropy, 4),
                }

    if not small_subgroups and imbalance_info is None:
        return []

    affected = sorted(
        {
            *(d["column"] for d in small_subgroups),
            *([target_col] if imbalance_info and target_col else []),
        }
    )
    parts = []
    if small_subgroups:
        parts.append(
            f"Subgroups with n < {MIN_SUBGROUP_N} (CLT instability) in {', '.join(d['column'] for d in small_subgroups)}."
        )
    if imbalance_info:
        parts.append(
            f"Severe minority class imbalance in '{target_col}' ({imbalance_info['minority_pct']:.2f}% < 5%)."
        )

    return [
        TrapCard(
            module_id="M6",
            module_name="Sample Power & Class Imbalance",
            severity="Warning",
            penalty_points=5,
            title="Insufficient Subgroup Power (CLT) or Severe Class Imbalance",
            summary=" ".join(parts),
            affected_columns=affected,
            evidence={"small_subgroups": small_subgroups, "class_imbalance": imbalance_info},
        )
    ]


# ---------------------------------------------------------------------------
# Public Entry Point: profile_dataset()
# ---------------------------------------------------------------------------


def profile_dataset(
    source: str | Path | pd.DataFrame | pl.DataFrame,
    target_col: str | None = None,
    sheet_name: str | None = None,
    max_rows: int = MAX_SAMPLE_ROWS,
    source_type: str | None = None,
) -> TruthReport:
    """Execute the full VeriStat 4-layer statistical audit and return a TruthReport."""
    df_raw: pd.DataFrame | None = None
    df_work: pd.DataFrame | None = None
    try:
        df_raw, ingestion_meta = load_dataframe(
            source,
            sheet_name=sheet_name,
            target_col=target_col,
            max_rows=max_rows,
        )
        if source_type:
            ingestion_meta.source_type = source_type.lstrip(".")

        active_target = target_col if (target_col and target_col in df_raw.columns) else None
        mode = "supervised" if active_target else "unsupervised"

        df_work, col_profiles, pii_warnings = _infer_schema(df_raw, active_target)
        profile_map = {p.name: p for p in col_profiles}

        # Execute Modules M1 - M6 (run M5 before M4 so multivariate outliers don't mask VIF collinearity)
        m1_cards, spike_cols, outlier_cols = _run_m1_distributions(df_work, profile_map)
        m2_cards, mar_cols, mar_group_cols = _run_m2_missingness(
            df_work, profile_map, active_target
        )
        m3_cards = _run_m3_simpsons_paradox(df_work, profile_map, active_target)
        m5_cards, anomaly_indices, m5_cols, m5_chi2_thresh = _run_m5_multivariate_anomalies(
            df_work, profile_map, active_target
        )
        m4_cards, high_vif_cols, leakage_cols, vif_drop_cols = _run_m4_collinearity_and_leakage(
            df_work,
            profile_map,
            active_target,
            spike_cols=spike_cols,
            anomaly_indices=anomaly_indices,
        )
        m6_cards = _run_m6_sample_and_clt(df_work, profile_map, active_target)

        all_cards = [*m1_cards, *m2_cards, *m3_cards, *m4_cards, *m5_cards, *m6_cards]
        total_penalty = sum(card.penalty_points for card in all_cards)
        truth_score = max(0, min(100, 100 - total_penalty))

        if truth_score >= 85:
            risk_tier = "Safe"
        elif truth_score >= 60:
            risk_tier = "Caution"
        else:
            risk_tier = "High Hallucination Risk"

        remediation_code, ast_valid = generate_remediation_code(
            profile_map=profile_map,
            spike_cols=spike_cols,
            outlier_cols=outlier_cols,
            mar_cols=mar_cols,
            high_vif_cols=high_vif_cols,
            leakage_cols=leakage_cols,
            anomaly_indices=anomaly_indices,
            target_col=active_target,
            mar_group_cols=mar_group_cols,
            m5_cols=m5_cols,
            m5_chi2_thresh=m5_chi2_thresh,
            is_sampled=ingestion_meta.sampled,
            vif_drop_cols=vif_drop_cols,
        )

        return TruthReport(
            truth_score=truth_score,
            risk_tier=risk_tier,
            execution_mode=mode,
            target_col=active_target,
            row_count=len(df_work),
            column_count=len(df_work.columns),
            ingestion=ingestion_meta,
            columns=col_profiles,
            trap_cards=all_cards,
            triggered_modules=sorted({c.module_id for c in all_cards}),
            pii_warnings=pii_warnings,
            remediation_code=remediation_code,
            remediation_ast_valid=ast_valid,
        )
    finally:
        del df_raw, df_work
        gc.collect()
