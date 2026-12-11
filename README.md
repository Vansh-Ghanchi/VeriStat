---
title: VeriStat
emoji: 🛡️
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# VeriStat — Dynamic Dataset Truth-Score & Hallucination Risk Profiler

**VeriStat** is an automated **Pre-Flight Statistical Immune System** for Business Intelligence dashboards, Machine Learning pipelines, and Tabular AI agents (Text-to-SQL / CSV-Chat).

Before any CSV, Excel workbook, or Parquet dataset enters downstream analytics or model training, VeriStat executes a deterministic 4-layer statistical audit and produces:
1. **A Deterministic Truth-Score (`0–100`)** categorized into **Safe** (`85–100`), **Caution** (`60–84`), and **High Hallucination Risk** (`< 60`).
2. **Mathematical Proof Cards** backed by Benjamini-Hochberg FDR adjustments, practical effect sizes, Cochran-Mantel-Haenszel subgroup checks, Mutual Information, and VIF diagnostics.
3. **AST-Validated Pandas Remediation Scripts** (`ast.parse()` verified) tailored to the exact columns flagged during the audit.

---

## Why VeriStat? (The Problem)

Traditional data profilers summarize surface metrics (row counts, means, null percentages) while missing silent structural traps that cause models and AI assistants to hallucinate:
- **Simpson's Paradox:** Aggregated metrics show a positive trend while every underlying subgroup (`n >= 30`) reverses direction.
- **Non-Random Missingness (MAR / MNAR):** Selective omission silently biases downstream averages and regression weights.
- **Synthetic Imputation Artifacts:** Pre-processed datasets hide constant mean/median fills that compress variance while mimicking legitimate distributions.
- **Non-Linear Target Leakage & Severe Multicollinearity:** Features encoding post-outcome signals (zero linear correlation, high Mutual Information) or `VIF > 10` inflate offline validation and fail in production.

---

## System Architecture

```mermaid
flowchart TD
    A["Client Upload (.csv, .tsv, .xlsx, .parquet) or 1-Click Benchmark"] --> B["Layer 1: FastAPI + Zero-Retention Ephemeral Sandbox (25 MB cap, 10/min rate limit)"]
    B --> C["Layer 1b: Encoding/Delimiter Sniffer, Read-Only Excel Header Detector, 100k Stratified Sampler"]
    C --> D["Layer 2: Semantic Schema, Currency/Date Parser, ID Exclusion & PII Regex Scanner"]
    D --> E["Layer 3: 6-Module Statistical & ML Trap Engine (M1-M6)"]
    E --> F["Layer 4: Penalty-Weighted Truth-Score (0-100), sanitize_numpy() & ast.parse() Codegen"]
    F --> G["React + Recharts + TanStack Table Dashboard & Client-Side jsPDF Audit Certificate"]
    F -. "Anonymized Schema Metrics Only (No Raw Rows)" .-> H["Optional Plain-English Explainer (Groq / Gemini + Deterministic Fallback)"]
```

### 6-Module Statistical Engine (`veristat_core/engine.py`)

| Module | Diagnostic Focus | Mathematical Rules & Guardrails | Penalty |
| :--- | :--- | :--- | :---: |
| **M1** | Imputation & Outlier Audit | Tukey IQR fences (`> 15%` outliers), Fisher-Pearson skewness, and non-zero/non-one mode-concentration spike matching mean/median to $\ge 3$ decimals (excludes `0`, `1`, and low-cardinality discrete scales). | `-5` to `-10` |
| **M2** | Missingness Mechanism Classifier | Pearson Chi-Square & Mann-Whitney U on `2%–60%` null masks with **Benjamini-Hochberg FDR** (`fdr_p < 0.01`) and practical effect-size thresholds (`Cramér's V >= 0.15` or `Cliff's \|delta\| >= 0.15`). | `-15` |
| **M3** | Simpson's Paradox Radar | Continuous Pearson correlation flips (`\|r_global\| > 0.25`) and binary/categorical conversion-rate reversals (`\|global_gap\| > 0.10`, Cochran-Mantel-Haenszel test) across `>= 70%` of valid subgroups (`n >= 30`, `2 <= k <= 15`). | `-20` |
| **M4** | Collinearity & Target Leakage | Median-imputed top-30 variance `VIF` (`> 10` or `Inf`), Pearson/Spearman + **Mutual Information** (`mutual_info_classif` / `mutual_info_regression`) non-linear leakage, categorical leakage, and post-event null-target mirror checks. | `-15` to `-20` |
| **M5** | Multivariate Row Anomalies | `IsolationForest(contamination='auto')` on `RobustScaler` numeric subspace confirmed by regularized precision-matrix Mahalanobis ($\chi^2_{0.9999}$) + top-5 suspicious row attribution. | `-8` |
| **M6** | Sample Power & Class Imbalance | Subgroup Central Limit Theorem stability (`n < 30`) and minority target class imbalance (`< 5%`) with Shannon entropy. | `-5` |

---

## Competitive Landscape Comparison

| Capability | **VeriStat** | `ydata-profiling` | Great Expectations | Cleanlab | Evidently AI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Zero-configuration single-dataset audit | **Yes** | Yes | No (manual rules) | No (needs trained model) | Baseline vs. current |
| Simpson's Paradox reversal detection (`M3`) | **Yes** | No | No | No | No |
| MCAR vs. MAR/MNAR + BH-FDR + effect size (`M2`) | **Yes** | No | No | No | Drift only |
| Non-linear Mutual Info & post-event null leakage (`M4`) | **Yes** | Linear corr only | No | No | No |
| Synthetic non-zero imputation spike guard (`M1`) | **Yes** | No | Manual | No | No |
| Unified `0–100` Truth-Score + `ast.parse()` fix script | **Yes** | No | No | Label quality only | No |

---

## Quickstart (Local Development)

### 1. Backend (`FastAPI` + `veristat_core`)

```bash
# From repository root (Python 3.11+ recommended)
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Run linter and 66-test suite
python -m ruff check .
python -m pytest

# Start API server
uvicorn backend.main:app --reload --port 8000
```

### Key Backend Endpoints (`/api/*`)
- `GET /health` & `GET /api/health` — Service health & engine version
- `GET /api/samples` — List 4 built-in benchmark datasets (`clean` & `trapped`)
- `POST /api/preview-sheets` — Read-only `.xlsx` worksheet name extractor
- `POST /api/analyze` & `POST /api/analyze/sample/{sample_name}` — Queue async ephemeral statistical audit (`<= 25 MB`, `10/min` rate limit)
- `GET /api/status/{job_id}` — Poll async `TruthReport` status
- `POST /api/clean` — Zero-retention in-memory `clean_dataset(df)` execution streaming a leak-free, zero-NaN ML-ready CSV (`cleaned_<filename>.csv`)
- `POST /api/explain/{job_id}` — Anonymized schema-only plain-English summary (Groq / Gemini + deterministic fallback)

### 2. Frontend (`React` + `Vite` + `TypeScript`)

```bash
cd frontend
cp .env.example .env
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. Use any of the 4 built-in benchmark datasets in one click or drag-and-drop a `.csv`, `.tsv`, `.xlsx`, or `.parquet` file.

---

## Zero-Cost Cloud Deployment Guide

### Backend on Hugging Face Spaces (Docker — 16 GB RAM Free Tier)
1. Create a new **Docker** Space on Hugging Face Spaces (blank template).
2. Push this repository (or connect GitHub); Hugging Face Spaces will automatically read the root [`Dockerfile`](./Dockerfile) and `README.md` YAML metadata (`sdk: docker`, `app_port: 7860`).
3. Configure Space **Variables / Secrets**:
   - `ALLOWED_ORIGINS`: `https://your-veristat-app.vercel.app`
   - Optional AI summary keys: `GROQ_API_KEY` or `GEMINI_API_KEY` (only anonymized schema metrics are sent; never raw rows).

### Frontend on Vercel (Hobby Free Tier)
1. Import this repository in Vercel with **Root Directory** set to `frontend`.
2. [`frontend/vercel.json`](./frontend/vercel.json) automatically handles SPA client-side routing rewrites.
3. Add Environment Variable in Vercel:
   - `VITE_API_BASE_URL`: `https://<your-hf-space>.hf.space`
4. Deploy — the `ColdStartBanner` automatically handles Hugging Face Space spin-up checks via `GET /health`.
