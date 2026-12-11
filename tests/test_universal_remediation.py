"""Exhaustive multi-domain verification suite for VeriStat universal ML remediation."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import backend.main as backend_main
from backend.job_store import JobStore
from veristat_core import apply_remediation_code, profile_dataset
from veristat_core.codegen import verify_cleaned_dataframe


@pytest.fixture(autouse=True)
def _isolated_state(tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch):
    test_store = JobStore(db_path=tmp_path / "universal_jobs.db", ttl_seconds=60)  # type: ignore[operator]
    monkeypatch.setattr(backend_main, "job_store", test_store)
    backend_main.limiter._storage.reset()
    yield


@pytest.fixture()
def client() -> TestClient:
    return TestClient(backend_main.app)


def _assert_ml_ready_and_clean(
    cleaned_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    target_col: str | None,
    forbidden_cols: list[str],
    primary_col: str,
    dup_col: str,
    mar_col: str,
    group_col: str,
    group_hi: str,
    group_lo: str,
) -> None:
    assert int(cleaned_df.isna().sum().sum()) == 0
    raw_dupes = int(raw_df.duplicated().sum())
    if raw_dupes > 0:
        assert len(cleaned_df) <= len(raw_df) - raw_dupes

    for col in forbidden_cols:
        assert col not in cleaned_df.columns
        assert f"{col}_is_missing" not in cleaned_df.columns

    # Collinear *_dup dropped while primary feature retained
    assert primary_col in cleaned_df.columns
    assert dup_col not in cleaned_df.columns

    # Verify subgroup-conditioned median imputation produced distinct subgroup medians
    if f"{mar_col}_is_missing" in cleaned_df.columns and group_col in cleaned_df.columns:
        hi_vals = cleaned_df.loc[
            (cleaned_df[f"{mar_col}_is_missing"] == 1) & (cleaned_df[group_col] == group_hi),
            mar_col,
        ]
        lo_vals = cleaned_df.loc[
            (cleaned_df[f"{mar_col}_is_missing"] == 1) & (cleaned_df[group_col] == group_lo),
            mar_col,
        ]
        assert len(hi_vals) >= 5 and len(lo_vals) >= 5
        assert abs(float(hi_vals.median()) - float(lo_vals.median())) > 0.25 * max(
            abs(float(hi_vals.median())), abs(float(lo_vals.median())), 1.0
        )

    if target_col:
        assert target_col in cleaned_df.columns
        X = pd.get_dummies(cleaned_df.drop(columns=[target_col]), drop_first=True)
        y = cleaned_df[target_col]
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)
        RandomForestClassifier(n_estimators=20, random_state=42).fit(X, y)


def _build_fintech_df(seed: int = 101, n: int = 620) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    risk_tier = rng.choice(["Prime", "Standard", "Subprime"], size=n, p=[0.40, 0.35, 0.25]).astype(object)
    risk_tier[:12] = "UltraVIP"

    income = np.where(
        risk_tier == "Prime",
        rng.normal(140_000.0, 8000.0, size=n),
        np.where(risk_tier == "Standard", rng.normal(80_000.0, 5000.0, size=n), rng.normal(38_000.0, 3000.0, size=n)),
    )
    mar_mask = rng.random(n) < np.where(risk_tier == "Prime", 0.40, np.where(risk_tier == "Subprime", 0.35, 0.05))
    income_strs = np.where(
        mar_mask,
        rng.choice(["undefined", "nil", "--", "N/A"], size=n),
        [f"${v:,.2f}" for v in np.round(income, 2)],
    )

    loan_amt = np.round(rng.normal(25_000.0, 4500.0, size=n).clip(2000, None), 2)
    loan_amt_dup = np.round(loan_amt + rng.normal(0.0, 15.0, size=n), 2)
    # Inject 999999 anomalies into *_dup + M5 rows
    loan_amt[-8:] = -150.0
    loan_amt_dup[-8:] = 999_999.0

    leak_signal = rng.normal(0.0, 1.0, size=n)
    defaulted = (np.abs(leak_signal) > 1.25).astype(int)

    dates = pd.date_range("2024-06-01", periods=n, freq="D").astype(str).to_numpy(dtype=object)
    dates[20:30] = "--"

    sparse_col = np.array([None] * n, dtype=object)
    sparse_col[:8] = "legacy"

    df = pd.DataFrame(
        {
            "loan_id": [f"LN-{i:05d}" for i in range(n)],
            "applicant_email": [f"client{i}@bank.org" for i in range(n)],
            "const_currency": ["USD"] * n,
            "legacy_code": sparse_col,
            "risk_tier": risk_tier,
            "origination_date": dates,
            "annual_income": income_strs,
            "interest_rate": [f"{v:.2f}%" for v in rng.uniform(4.5, 22.0, size=n)],
            "loan_amt": loan_amt,
            "loan_amt_dup": loan_amt_dup,
            "post_default_signal": np.round(leak_signal, 5),
            "defaulted": defaulted,
        }
    )
    return pd.concat([df, df.iloc[:4]], ignore_index=True)


def _build_ecommerce_df(seed: int = 202, n: int = 640) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    category = rng.choice(["Electronics", "Fashion", "Home"], size=n, p=[0.40, 0.35, 0.25]).astype(object)
    category[:10] = "Collectibles"

    price = np.where(
        category == "Electronics",
        rng.normal(450.0, 25.0, size=n),
        np.where(category == "Home", rng.normal(210.0, 18.0, size=n), rng.normal(55.0, 6.0, size=n)),
    )
    miss = rng.random(n) < np.where(category == "Electronics", 0.42, np.where(category == "Fashion", 0.35, 0.05))
    price_obs = np.where(miss, np.nan, np.round(price, 2))

    stock_qty = rng.integers(30, 350, size=n).astype(float)
    warehouse_stock_dup = np.round(stock_qty + rng.normal(0.0, 1.5, size=n), 2)
    stock_qty[-10:] = -250.0
    warehouse_stock_dup[-10:] = 999_999.0

    tenure_days = rng.normal(180.0, 30.0, size=n)
    sp_idx = rng.choice(n, size=100, replace=False)
    keep = np.ones(n, dtype=bool)
    keep[sp_idx] = False
    tenure_days[sp_idx] = float(np.mean(tenure_days[keep]))

    bestseller = rng.binomial(1, 0.40, size=n)
    warranty_bonus = np.where(bestseller == 1, np.round(rng.normal(60.0, 6.0, size=n), 2), np.nan)
    dates = pd.date_range("2024-09-01", periods=n, freq="D").astype(str).to_numpy(dtype=object)
    dates[10:20] = "nil"

    df = pd.DataFrame(
        {
            "product_id": [f"SKU-{i:05d}" for i in range(n)],
            "supplier_phone": [f"555-{200 + (i % 700):03d}-{1000 + i:04d}" for i in range(n)],
            "const_warehouse": ["WH-MAIN"] * n,
            "category": category,
            "listed_date": dates,
            "unit_price_usd": price_obs,
            "listing_age_days": np.round(tenure_days, 4),
            "stock_qty": stock_qty,
            "warehouse_stock_dup": warehouse_stock_dup,
            "post_sale_warranty_bonus": warranty_bonus,
            "is_bestseller": bestseller,
        }
    )
    return pd.concat([df, df.iloc[:5]], ignore_index=True)


def _build_healthcare_df(seed: int = 303, n: int = 620) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    severity = rng.choice(["Severe", "Moderate", "Mild"], size=n, p=[0.35, 0.35, 0.30]).astype(object)
    severity[:11] = "Experimental"

    lab_cost = np.where(
        severity == "Severe",
        rng.normal(12_000.0, 600.0, size=n),
        np.where(severity == "Moderate", rng.normal(4_000.0, 300.0, size=n), rng.normal(700.0, 90.0, size=n)),
    )
    miss = rng.random(n) < np.where(severity == "Severe", 0.42, np.where(severity == "Mild", 0.36, 0.05))
    lab_cost_obs = np.where(miss, np.nan, np.round(lab_cost, 2))

    dosage = np.round(rng.normal(120.0, 20.0, size=n).clip(10, None), 2)
    dosage_dup = np.round(dosage + rng.normal(0.0, 0.8, size=n), 2)
    dosage[-9:] = -500.0
    dosage_dup[-9:] = 999_999.0

    discharge_marker = rng.normal(0.0, 1.0, size=n)
    recovered = (np.abs(discharge_marker) > 1.2).astype(int)
    dates = pd.date_range("2024-03-01", periods=n, freq="D").astype(str).to_numpy(dtype=object)
    dates[5:15] = "undefined"

    high_null = np.array([None] * n, dtype=object)
    high_null[:5] = "old_icd"

    df = pd.DataFrame(
        {
            "patient_id": [f"PT-{i:05d}" for i in range(n)],
            "patient_ssn": [f"{200 + (i % 700):03d}-{15 + (i % 80):02d}-{1000 + i:04d}" for i in range(n)],
            "clinic_site": ["Site-A"] * n,
            "archived_note": high_null,
            "severity": severity,
            "admit_date": dates,
            "lab_cost": lab_cost_obs,
            "dosage": dosage,
            "dosage_dup": dosage_dup,
            "post_recovery_marker": np.round(discharge_marker, 5),
            "recovered": recovered,
        }
    )
    return pd.concat([df, df.iloc[:3]], ignore_index=True)


def _build_hr_df(seed: int = 404, n: int = 620) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dept = rng.choice(["Engineering", "Sales", "Support"], size=n, p=[0.40, 0.35, 0.25]).astype(object)
    dept[:12] = "Board"

    prior_bonus = np.where(
        dept == "Engineering",
        rng.normal(24_000.0, 1800.0, size=n),
        np.where(dept == "Sales", rng.normal(15_000.0, 1200.0, size=n), rng.normal(5_000.0, 600.0, size=n)),
    )
    miss = rng.random(n) < np.where(dept == "Engineering", 0.45, np.where(dept == "Support", 0.35, 0.05))
    prior_bonus_obs = np.where(miss, np.nan, np.round(prior_bonus, 2))

    base_salary = np.round(rng.normal(95_000.0, 12_000.0, size=n).clip(30_000, None), 2)
    base_salary_dup = np.round(base_salary + rng.normal(0.0, 50.0, size=n), 2)
    base_salary[-8:] = -10_000.0
    base_salary_dup[-8:] = 999_999.0

    attrition = rng.binomial(1, 0.30, size=n)
    exit_score = np.where(attrition == 1, np.round(rng.normal(9.2, 0.4, size=n), 2), np.round(rng.normal(2.1, 0.4, size=n), 2))

    dates = pd.date_range("2024-05-01", periods=n, freq="D").astype(str).to_numpy(dtype=object)
    dates[25:35] = "--"

    df = pd.DataFrame(
        {
            "emp_id": [f"EMP-{i:05d}" for i in range(n)],
            "work_email": [f"staff{i}@corp.io" for i in range(n)],
            "hq_country": ["USA"] * n,
            "dept": dept,
            "hire_date": dates,
            "prior_bonus": prior_bonus_obs,
            "base_salary": base_salary,
            "base_salary_dup": base_salary_dup,
            "exit_survey_score": exit_score,
            "attrition": attrition,
        }
    )
    return pd.concat([df, df.iloc[:4]], ignore_index=True)


DOMAIN_CASES = [
    pytest.param(
        _build_fintech_df,
        "defaulted",
        ["loan_id", "applicant_email", "const_currency", "legacy_code", "origination_date", "post_default_signal"],
        "loan_amt",
        "loan_amt_dup",
        "annual_income",
        "risk_tier",
        "Prime",
        "Subprime",
        id="fintech",
    ),
    pytest.param(
        _build_ecommerce_df,
        "is_bestseller",
        ["product_id", "supplier_phone", "const_warehouse", "listed_date", "post_sale_warranty_bonus"],
        "stock_qty",
        "warehouse_stock_dup",
        "unit_price_usd",
        "category",
        "Electronics",
        "Fashion",
        id="ecommerce",
    ),
    pytest.param(
        _build_healthcare_df,
        "recovered",
        ["patient_id", "patient_ssn", "clinic_site", "archived_note", "admit_date", "post_recovery_marker"],
        "dosage",
        "dosage_dup",
        "lab_cost",
        "severity",
        "Severe",
        "Mild",
        id="healthcare",
    ),
    pytest.param(
        _build_hr_df,
        "attrition",
        ["emp_id", "work_email", "hq_country", "hire_date", "exit_survey_score"],
        "base_salary",
        "base_salary_dup",
        "prior_bonus",
        "dept",
        "Engineering",
        "Support",
        id="hr",
    ),
]


class TestUniversalRemediation:
    """Prove dataset-agnostic remediation across 4 domains in Supervised, Unsupervised & Holdout modes."""

    @pytest.mark.parametrize(
        "builder,target_col,forbidden_cols,primary_col,dup_col,mar_col,group_col,group_hi,group_lo",
        DOMAIN_CASES,
    )
    def test_supervised_api_clean_and_ml_training(
        self,
        client: TestClient,
        builder,
        target_col: str,
        forbidden_cols: list[str],
        primary_col: str,
        dup_col: str,
        mar_col: str,
        group_col: str,
        group_hi: str,
        group_lo: str,
    ):
        raw_df = builder()
        csv_bytes = raw_df.to_csv(index=False).encode("utf-8")

        resp = client.post(
            "/api/clean",
            files={"file": ("domain.csv", csv_bytes, "text/csv")},
            data={"target_col": f" {target_col} "},
        )
        assert resp.status_code == 200
        assert resp.headers["x-veristat-null-count"] == "0"

        cleaned_df = pd.read_csv(io.BytesIO(resp.content))
        _assert_ml_ready_and_clean(
            cleaned_df=cleaned_df,
            raw_df=raw_df,
            target_col=target_col,
            forbidden_cols=forbidden_cols,
            primary_col=primary_col,
            dup_col=dup_col,
            mar_col=mar_col,
            group_col=group_col,
            group_hi=group_hi,
            group_lo=group_lo,
        )
        assert "Other" in cleaned_df[group_col].unique()

    @pytest.mark.parametrize(
        "builder,target_col,forbidden_cols,primary_col,dup_col,mar_col,group_col,group_hi,group_lo",
        DOMAIN_CASES,
    )
    def test_unsupervised_and_reference_df_isolation(
        self,
        builder,
        target_col: str,
        forbidden_cols: list[str],
        primary_col: str,
        dup_col: str,
        mar_col: str,
        group_col: str,
        group_hi: str,
        group_lo: str,
    ):
        raw_df = builder()
        # Drop target & target-leaker to simulate pure General BI Unsupervised mode
        unsup_df = raw_df.drop(columns=[target_col, forbidden_cols[-1]])
        report_unsup = profile_dataset(unsup_df, target_col=None)
        cleaned_unsup = apply_remediation_code(
            unsup_df,
            report_unsup.remediation_code,
            target_col=None,
            report=report_unsup,
        )
        assert int(cleaned_unsup.isna().sum().sum()) == 0
        assert primary_col in cleaned_unsup.columns
        assert dup_col not in cleaned_unsup.columns
        for col in forbidden_cols[:-1]:
            assert col not in cleaned_unsup.columns

        # Verify train/test reference_df fit/transform isolation in supervised mode
        train_df = raw_df.iloc[:450].copy()
        test_df = raw_df.iloc[450:610].copy()
        report_sup = profile_dataset(train_df, target_col=target_col)
        cleaned_test = apply_remediation_code(
            test_df,
            report_sup.remediation_code,
            target_col=target_col,
            report=report_sup,
            reference_df=train_df,
        )
        assert len(cleaned_test) == len(test_df)
        assert int(cleaned_test.isna().sum().sum()) == 0
        assert dup_col not in cleaned_test.columns
        assert forbidden_cols[-1] not in cleaned_test.columns

    def test_runtime_self_verification_gate_raises_loudly_on_violations(self):
        raw_df = pd.DataFrame(
            {
                "user_email": [f"u{i}@test.com" for i in range(40)],
                "feat_a": np.linspace(1.0, 40.0, 40),
                "feat_b": np.linspace(1.0, 40.0, 40) * 2.0,
                "target": [0, 1] * 20,
            }
        )
        # 1. Residual NaN raises RuntimeError
        bad_nan = pd.DataFrame({"feat_a": [1.0, np.nan], "target": [0, 1]})
        with pytest.raises(RuntimeError, match="residual NaNs"):
            verify_cleaned_dataframe(bad_nan, target_col="target")

        # 2. Surviving collinear pair |r| > 0.985 raises RuntimeError
        with pytest.raises(RuntimeError, match="collinear pair"):
            verify_cleaned_dataframe(
                raw_df[["feat_a", "feat_b", "target"]],
                source_df=raw_df,
                target_col="target",
            )

        # 3. Surviving PII/leakage column flagged by report raises RuntimeError
        rep = profile_dataset(raw_df, target_col="target")
        with pytest.raises(RuntimeError, match="toxic/leaking/PII"):
            verify_cleaned_dataframe(
                raw_df[["user_email", "feat_a", "target"]],
                source_df=raw_df,
                report=rep,
                target_col="target",
            )

        # 4. Target column accidentally dropped raises RuntimeError
        with pytest.raises(RuntimeError, match="unexpectedly dropped"):
            verify_cleaned_dataframe(
                raw_df[["feat_a"]],
                source_df=raw_df,
                target_col="target",
            )
