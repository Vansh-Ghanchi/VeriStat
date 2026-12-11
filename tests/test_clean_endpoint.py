"""Tests for VeriStat v1.1 zero-retention POST /api/clean endpoint and AST code sandbox."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import backend.main as backend_main
from backend.job_store import JobStore
from veristat_core import apply_remediation_code, profile_dataset


@pytest.fixture(autouse=True)
def _isolated_clean_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate JobStore and reset rate limiter storage for every clean-endpoint test."""
    test_store = JobStore(db_path=tmp_path / "clean_test_jobs.db", ttl_seconds=60)
    monkeypatch.setattr(backend_main, "job_store", test_store)
    backend_main.limiter._storage.reset()
    yield


@pytest.fixture()
def client() -> TestClient:
    return TestClient(backend_main.app)


class TestCleanEndpointRoundTrip:
    """Verify full round-trip cleaning improves Truth-Score from <60 to >=85."""

    def test_clean_endpoint_round_trip_improves_score_to_safe(self, client: TestClient):
        rng = np.random.default_rng(42)
        n = 500

        # Non-linear target leakage (zero Pearson correlation, high MI)
        leak_signal = rng.normal(0.0, 1.0, size=n)
        target = (np.abs(leak_signal) > 1.28).astype(int)

        # Base feature + collinear duplicate (VIF = inf)
        base_val = rng.normal(100.0, 15.0, size=n)
        collinear_dup = 2.0 * base_val + 10.0

        # Non-zero mean imputation spike (20% exact sample mean)
        imp_col = rng.normal(240.5, 25.0, size=n)
        imp_idx = rng.choice(n, size=int(n * 0.20), replace=False)
        keep = np.ones(n, dtype=bool)
        keep[imp_idx] = False
        imp_col[imp_idx] = float(np.mean(imp_col[keep]))

        # Severe univariate IQR outliers (>20%)
        outlier_col = rng.normal(50.0, 4.0, size=n)
        out_idx = rng.choice(n, size=int(n * 0.22), replace=False)
        outlier_col[out_idx] = rng.uniform(150.0, 250.0, size=len(out_idx))

        # Currency formatted strings + formula injection sample (>=30 rows per category)
        currency_col = [f"${val:,.2f}" for val in rng.normal(300, 45, size=n)]
        notes = ["=CMD|'/C calc'!A0" if i < 35 else "normal_note" for i in range(n)]
        segment = rng.choice(["North", "South", "East"], size=n)

        # M2 MAR missingness (65% missing in East vs 4% elsewhere)
        mar_col = rng.normal(75.0, 10.0, size=n)
        mar_col[rng.random(n) < np.where(segment == "East", 0.65, 0.04)] = np.nan

        poisoned_df = pd.DataFrame(
            {
                "record_id": [f"REC-{i:04d}" for i in range(n)],
                "segment": segment,
                "leak_signal": np.round(leak_signal, 5),
                "base_val": np.round(base_val, 3),
                "collinear_dup": np.round(collinear_dup, 3),
                "imputed_metric": np.round(imp_col, 6),
                "outlier_metric": np.round(outlier_col, 2),
                "mar_metric": np.round(mar_col, 2),
                "revenue_str": currency_col,
                "notes": notes,
                "target": target,
            }
        )

        before_report = profile_dataset(poisoned_df, target_col="target")
        assert before_report.truth_score < 60
        assert before_report.risk_tier == "High Hallucination Risk"

        csv_bytes = poisoned_df.to_csv(index=False).encode("utf-8")
        before_temp = set(Path(tempfile.gettempdir()).glob("veristat_*"))

        resp = client.post(
            "/api/clean",
            files={"file": ("poisoned.csv", csv_bytes, "text/csv")},
            data={"target_col": "target"},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/csv")
        assert resp.headers["content-disposition"] == 'attachment; filename="cleaned_poisoned.csv"'
        assert int(resp.headers["x-veristat-original-score"]) == before_report.truth_score
        assert resp.headers["x-veristat-null-count"] == "0"
        assert "x" in resp.headers["x-veristat-clean-shape"]

        after_temp = set(Path(tempfile.gettempdir()).glob("veristat_*"))
        assert after_temp == before_temp

        cleaned_df = pd.read_csv(io.BytesIO(resp.content))
        assert len(cleaned_df) == n
        assert int(cleaned_df.isna().sum().sum()) == 0
        assert resp.headers["x-veristat-clean-shape"] == f"{cleaned_df.shape[0]}x{cleaned_df.shape[1]}"
        assert cleaned_df["notes"].iloc[0].startswith("'=CMD")
        assert "record_id" not in cleaned_df.columns
        assert "leak_signal" not in cleaned_df.columns
        assert pd.api.types.is_numeric_dtype(cleaned_df["revenue_str"])

        after_report = profile_dataset(cleaned_df, target_col="target")
        assert after_report.truth_score >= 85
        assert after_report.risk_tier == "Safe"

    def test_clean_endpoint_v12_zero_nan_ml_ready_and_sklearn_fit(self, client: TestClient):
        from sklearn.linear_model import LogisticRegression

        rng = np.random.default_rng(99)
        n = 400
        leak = rng.normal(0.0, 1.0, size=n)
        target = (np.abs(leak) > 1.25).astype(int)

        segment = rng.choice(["North", "South", "East"], size=n).astype(object)
        # Missing categorical values + dirty null strings
        segment[rng.random(n) < 0.12] = np.nan
        segment[5:15] = "N/A"
        segment[15:22] = "?"

        # Numeric column with MAR missingness + dirty "N/A" / "null" strings
        income_vals = np.round(rng.normal(75000, 14000, size=n), 2)
        income_strs = income_vals.astype(object)
        mar_mask = rng.random(n) < np.where(target == 1, 0.55, 0.05)
        income_strs[mar_mask] = "N/A"
        income_strs[0:4] = "null"

        # Non-zero mean imputation spike (20%)
        score_vals = rng.normal(310.25, 30.0, size=n)
        imp_idx = rng.choice(n, size=80, replace=False)
        keep = np.ones(n, dtype=bool)
        keep[imp_idx] = False
        score_vals[imp_idx] = float(np.mean(score_vals[keep]))

        # Integer discrete count with dirty "-" / empty strings
        visits = rng.integers(1, 15, size=n).astype(object)
        visits[30:40] = "-"

        # Datetime with missing values
        dates = pd.date_range("2025-01-01", periods=n, freq="D").astype(str).to_numpy(dtype=object)
        dates[50:60] = "N/A"

        # Currency column + PII column
        spend_str = [f"${v:,.2f}" for v in rng.normal(450, 80, size=n)]
        emails = [f"user{i}@example.com" for i in range(n)]

        dirty_df = pd.DataFrame(
            {
                "user_email": emails,
                "leak_signal": np.round(leak, 5),
                "segment": segment,
                "income": income_strs,
                "credit_score_raw": np.round(score_vals, 5),
                "visits": visits,
                "signup_date": dates,
                "spend": spend_str,
                "target": target,
            }
        )

        csv_bytes = dirty_df.to_csv(index=False).encode("utf-8")
        resp = client.post(
            "/api/clean",
            files={"file": ("dirty_ml.csv", csv_bytes, "text/csv")},
            data={"target_col": "target"},
        )
        assert resp.status_code == 200
        assert resp.headers["x-veristat-null-count"] == "0"

        cleaned_df = pd.read_csv(io.BytesIO(resp.content))
        assert resp.headers["x-veristat-clean-shape"] == f"{cleaned_df.shape[0]}x{cleaned_df.shape[1]}"
        # Zero NaN, null, or empty cells across the entire DataFrame
        assert int(cleaned_df.isna().sum().sum()) == 0
        assert "user_email" not in cleaned_df.columns
        assert "leak_signal" not in cleaned_df.columns
        assert "credit_score_raw_was_imputed" in cleaned_df.columns
        assert "income_is_missing" in cleaned_df.columns

        # Verify numeric columns are int64/float64 and scikit-learn model.fit(X, y) succeeds cleanly
        assert pd.api.types.is_float_dtype(cleaned_df["income"])
        assert pd.api.types.is_float_dtype(cleaned_df["spend"])
        assert pd.api.types.is_integer_dtype(cleaned_df["visits"])
        assert pd.api.types.is_integer_dtype(cleaned_df["target"])

        feature_cols = ["income", "credit_score_raw", "visits", "spend", "credit_score_raw_was_imputed", "income_is_missing"]
        X = cleaned_df[feature_cols]
        y = cleaned_df["target"]
        clf = LogisticRegression(max_iter=500)
        clf.fit(X, y)
        assert clf.coef_.shape == (1, len(feature_cols))

        # Re-audit cleaned CSV -> Safe (>= 85)
        after_report = profile_dataset(cleaned_df, target_col="target")
        assert after_report.truth_score >= 85
        assert after_report.risk_tier == "Safe"

    def test_clean_endpoint_preserves_full_rows_above_100k(self, client: TestClient):
        rng = np.random.default_rng(7)
        n = 101_000
        df = pd.DataFrame(
            {
                "segment": rng.choice(["A", "B", "C"], size=n),
                "value": rng.normal(50, 8, size=n),
                "metric_b": rng.normal(100, 10, size=n),
                "target": rng.binomial(1, 0.25, size=n),
            }
        )
        csv_bytes = df.to_csv(index=False).encode("utf-8")

        resp = client.post(
            "/api/clean",
            files={"file": ("large_101k.csv", csv_bytes, "text/csv")},
            data={"target_col": "target"},
        )
        assert resp.status_code == 200
        cleaned_df = pd.read_csv(io.BytesIO(resp.content))
        assert len(cleaned_df) == n

    def test_clean_endpoint_m2_subgroup_median_vs_global_median(self, client: TestClient):
        rng = np.random.default_rng(210)
        n = 600
        tiers = rng.choice(["Enterprise", "MidMarket", "SMB"], size=n, p=[0.35, 0.30, 0.35])
        # Distinct tier income distributions plus a strongly correlated continuous covariate
        base_income = np.where(
            tiers == "Enterprise",
            rng.normal(150_000.0, 4000.0, size=n),
            np.where(
                tiers == "MidMarket",
                rng.normal(95_000.0, 3500.0, size=n),
                rng.normal(50_000.0, 3000.0, size=n),
            ),
        )
        # Correlated continuous score (VIF < 10) so M2 also detects continuous Mann-Whitney significance
        spend_score = 0.01 * base_income + rng.normal(0.0, 280.0, size=n)

        # MAR missingness strongly driven by customer_tier
        miss_prob = np.where(tiers == "Enterprise", 0.45, np.where(tiers == "SMB", 0.35, 0.05))
        mar_mask = rng.random(n) < miss_prob
        income_obs = np.where(mar_mask, np.nan, np.round(base_income, 2))

        df = pd.DataFrame(
            {
                "customer_tier": tiers,
                "spend_score": np.round(spend_score, 2),
                "income": income_obs,
                "converted": rng.binomial(1, 0.35, size=n),
            }
        )
        flat_global_median = float(pd.Series(income_obs).median())

        csv_bytes = df.to_csv(index=False).encode("utf-8")
        resp = client.post(
            "/api/clean",
            files={"file": ("mar_subgroup.csv", csv_bytes, "text/csv")},
            data={"target_col": "converted"},
        )
        assert resp.status_code == 200

        cleaned_df = pd.read_csv(io.BytesIO(resp.content))
        assert int(cleaned_df.isna().sum().sum()) == 0
        assert "income_is_missing" in cleaned_df.columns

        ent_imputed = cleaned_df.loc[
            (cleaned_df["income_is_missing"] == 1) & (cleaned_df["customer_tier"] == "Enterprise"),
            "income",
        ]
        smb_imputed = cleaned_df.loc[
            (cleaned_df["income_is_missing"] == 1) & (cleaned_df["customer_tier"] == "SMB"),
            "income",
        ]
        assert len(ent_imputed) > 10 and len(smb_imputed) > 10

        ent_imp_med = float(ent_imputed.median())
        smb_imp_med = float(smb_imputed.median())
        assert ent_imp_med > 130_000.0
        assert smb_imp_med < 70_000.0
        assert ent_imp_med != smb_imp_med
        assert abs(ent_imp_med - flat_global_median) > 20_000.0
        assert abs(smb_imp_med - flat_global_median) > 20_000.0

    def test_clean_multidomain_ecommerce_end_to_end(self, client: TestClient):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression

        rng = np.random.default_rng(501)
        n = 620
        converted = rng.binomial(1, 0.35, size=n)

        # Low-cardinality shipping tier including a rare (<30) "Drone" category
        tiers = rng.choice(["Express", "Standard", "Priority"], size=n, p=[0.42, 0.43, 0.15])
        tiers[:12] = "Drone"

        order_val = np.where(
            tiers == "Express",
            rng.normal(280.0, 18.0, size=n),
            np.where(tiers == "Priority", rng.normal(175.0, 12.0, size=n), rng.normal(75.0, 8.0, size=n)),
        )
        miss_prob = np.where(tiers == "Express", 0.45, np.where(tiers == "Standard", 0.35, 0.05))
        mar_mask = rng.random(n) < miss_prob
        order_val_obs = np.where(mar_mask, np.nan, np.round(order_val, 2))

        dates = pd.date_range("2025-02-01", periods=n, freq="D").astype(str).to_numpy(dtype=object)
        dates[15:25] = "unknown"
        dates[25:32] = "missing"

        # Non-linear target leakage + pre-existing _is_missing leak column + currency + PII + ID
        leak_signal = rng.normal(0.0, 1.0, size=n)
        converted = (np.abs(leak_signal) > 1.15).astype(int)

        df = pd.DataFrame(
            {
                "order_id": [f"ORD-{i:05d}" for i in range(n)],
                "customer_phone": [f"555-{100 + (i % 899):03d}-{1000 + i:04d}" for i in range(n)],
                "order_date": dates,
                "shipping_tier": tiers,
                "discount_amt": [f"${v:,.2f}" for v in rng.uniform(5, 45, size=n)],
                "order_value": order_val_obs,
                "post_return_signal": np.round(leak_signal, 5),
                "converted": converted,
            }
        )
        # Append 5 exact duplicate rows to verify duplicate row removal preserves alignment
        df_with_dupes = pd.concat([df, df.iloc[:5]], ignore_index=True)

        report = profile_dataset(df_with_dupes, target_col="converted")
        cleaned = apply_remediation_code(df_with_dupes, report.remediation_code)

        assert int(cleaned.isna().sum().sum()) == 0
        assert len(cleaned) <= n
        assert "order_id" not in cleaned.columns
        assert "customer_phone" not in cleaned.columns
        assert "post_return_signal" not in cleaned.columns
        assert "post_return_signal_is_missing" not in cleaned.columns
        assert "order_date" not in cleaned.columns
        assert {"order_date_year", "order_date_month", "order_date_dayofweek"}.issubset(cleaned.columns)
        assert pd.api.types.is_numeric_dtype(cleaned["discount_amt"])
        assert "Drone" not in cleaned["shipping_tier"].unique()
        assert "Other" in cleaned["shipping_tier"].unique()

        # Verify distinct subgroup medians for Express vs Standard (not flat global median)
        flat_med = float(pd.Series(order_val_obs).median())
        exp_imp = float(
            cleaned.loc[(cleaned["order_value_is_missing"] == 1) & (cleaned["shipping_tier"] == "Express"), "order_value"].median()
        )
        std_imp = float(
            cleaned.loc[(cleaned["order_value_is_missing"] == 1) & (cleaned["shipping_tier"] == "Standard"), "order_value"].median()
        )
        assert exp_imp > 230.0 and std_imp < 105.0
        assert abs(exp_imp - flat_med) > 30.0 and abs(std_imp - flat_med) > 30.0

        # Verify reference_df fit/transform isolation on X_train / X_test split
        train_df = df.iloc[:450].copy()
        test_df = df.iloc[450:].copy()
        ns: dict = {}
        exec(report.remediation_code, ns)  # noqa: S102
        clean_fn = ns["clean_dataset"]
        test_cleaned = clean_fn(test_df, reference_df=train_df)
        assert len(test_cleaned) == len(test_df)
        assert int(test_cleaned.isna().sum().sum()) == 0

        # Fit LogisticRegression and RandomForestClassifier on encoded output
        X = pd.get_dummies(cleaned.drop(columns=["converted"]), drop_first=True)
        y = cleaned["converted"]
        LogisticRegression(max_iter=500).fit(X, y)
        RandomForestClassifier(n_estimators=20, random_state=42).fit(X, y)

        # Also verify via POST /api/clean endpoint
        csv_bytes = df_with_dupes.to_csv(index=False).encode("utf-8")
        resp = client.post(
            "/api/clean",
            files={"file": ("ecommerce_messy.csv", csv_bytes, "text/csv")},
            data={"target_col": "converted"},
        )
        assert resp.status_code == 200
        assert resp.headers["x-veristat-null-count"] == "0"
        api_df = pd.read_csv(io.BytesIO(resp.content))
        assert int(api_df.isna().sum().sum()) == 0

    def test_clean_multidomain_healthcare_end_to_end(self, client: TestClient):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression

        rng = np.random.default_rng(707)
        n = 600
        units = rng.choice(["ICU", "Ward", "Outpatient"], size=n, p=[0.35, 0.35, 0.30])
        costs = np.where(
            units == "ICU",
            rng.normal(18_000.0, 900.0, size=n),
            np.where(units == "Ward", rng.normal(4_500.0, 400.0, size=n), rng.normal(600.0, 80.0, size=n)),
        )
        mar_mask = rng.random(n) < np.where(units == "ICU", 0.45, np.where(units == "Outpatient", 0.35, 0.05))
        costs_obs = np.where(mar_mask, np.nan, np.round(costs, 2))
        cost_strs = [f"${v:,.2f}" if pd.notna(v) else "missing" for v in costs_obs]

        # M1 synthetic spike on biomarker
        biomarker = rng.normal(115.4, 12.0, size=n)
        spike_idx = rng.choice(n, size=110, replace=False)
        keep = np.ones(n, dtype=bool)
        keep[spike_idx] = False
        biomarker[spike_idx] = float(np.mean(biomarker[keep]))

        # Non-linear target leakage via biomarker/discharge signal
        discharge_code = rng.normal(0.0, 1.0, size=n)
        readmitted = (np.abs(discharge_code) > 1.25).astype(int)

        dates = pd.date_range("2025-01-01", periods=n, freq="12h").astype(str).to_numpy(dtype=object)
        dates[40:50] = "N/A"

        df = pd.DataFrame(
            {
                "patient_ssn": [f"{100 + (i % 899):03d}-{10 + (i % 89):02d}-{1000 + i:04d}" for i in range(n)],
                "admit_timestamp": dates,
                "care_unit": units,
                "treatment_cost": cost_strs,
                "biomarker_level": np.round(biomarker, 5),
                "post_discharge_bill": np.round(discharge_code, 5),
                "readmitted": readmitted,
            }
        )
        df_duped = pd.concat([df, df.iloc[:4]], ignore_index=True)

        csv_bytes = df_duped.to_csv(index=False).encode("utf-8")
        resp = client.post(
            "/api/clean",
            files={"file": ("healthcare_messy.csv", csv_bytes, "text/csv")},
            data={"target_col": "readmitted"},
        )
        assert resp.status_code == 200
        assert resp.headers["x-veristat-null-count"] == "0"
        assert "x" in resp.headers["x-veristat-clean-shape"]
        assert int(resp.headers["x-veristat-original-score"]) < 85

        cleaned = pd.read_csv(io.BytesIO(resp.content))
        assert int(cleaned.isna().sum().sum()) == 0
        assert "patient_ssn" not in cleaned.columns
        assert "post_discharge_bill" not in cleaned.columns
        assert "post_discharge_bill_is_missing" not in cleaned.columns
        assert "admit_timestamp" not in cleaned.columns
        assert {"admit_timestamp_year", "admit_timestamp_month", "admit_timestamp_dayofweek"}.issubset(cleaned.columns)
        assert "biomarker_level_was_imputed" in cleaned.columns
        assert "treatment_cost_is_missing" in cleaned.columns

        flat_cost_med = float(pd.Series(costs_obs).median())
        icu_med = float(
            cleaned.loc[(cleaned["treatment_cost_is_missing"] == 1) & (cleaned["care_unit"] == "ICU"), "treatment_cost"].median()
        )
        outpatient_med = float(
            cleaned.loc[(cleaned["treatment_cost_is_missing"] == 1) & (cleaned["care_unit"] == "Outpatient"), "treatment_cost"].median()
        )
        assert icu_med > 15_000.0 and outpatient_med < 1_000.0
        assert abs(icu_med - flat_cost_med) > 5_000.0

        # Verify LogisticRegression and RandomForestClassifier fit cleanly
        X = pd.get_dummies(cleaned.drop(columns=["readmitted"]), drop_first=True)
        y = cleaned["readmitted"]
        LogisticRegression(max_iter=2000).fit(X, y)
        RandomForestClassifier(n_estimators=20, random_state=42).fit(X, y)

    def test_clean_product_catalog_vif_with_m1_spike_and_partial_post_event_leakage(
        self, client: TestClient
    ):
        rng = np.random.default_rng(245)
        n = 800
        cats = rng.choice(
            ["Beauty_PersonalCare", "Electronics", "Fashion", "Home_Appliances", "Sports_Fitness"],
            size=n,
            p=[0.22, 0.22, 0.22, 0.18, 0.16],
        )
        cats[:15] = "Niche_Collectibles"  # <30 rows -> consolidated to Other

        prices = np.where(
            cats == "Electronics",
            rng.normal(420.0, 25.0, size=n),
            np.where(cats == "Home_Appliances", rng.normal(280.0, 20.0, size=n), rng.normal(55.0, 8.0, size=n)),
        )
        price_miss = rng.random(n) < np.where(cats == "Electronics", 0.35, 0.08)
        unit_price_obs = np.where(price_miss, np.nan, np.round(prices, 2))

        # Collinear stock pair where primary column ALSO has an 18% M1 synthetic mean spike
        true_stock = rng.integers(20, 400, size=n).astype(float)
        warehouse_stock_dup = np.round(true_stock + rng.normal(0.0, 1.5, size=n), 2)
        stock_spiked = true_stock.copy()
        sp_idx = rng.choice(n, size=int(0.18 * n), replace=False)
        keep = np.ones(n, dtype=bool)
        keep[sp_idx] = False
        stock_spiked[sp_idx] = float(np.mean(stock_spiked[keep]))

        # Target + one-sided partial post-event null leakage (missing for non-bestseller, 25% missing for bestseller)
        is_bestseller = rng.binomial(1, 0.45, size=n)
        warranty_bonus = np.where(
            is_bestseller == 1,
            np.where(rng.random(n) < 0.20, np.nan, np.round(rng.normal(45.0, 5.0, size=n), 2)),
            np.nan,
        )

        note_sparse = np.array([None] * n, dtype=object)
        note_sparse[:12] = "legacy"

        df = pd.DataFrame(
            {
                "product_id": [f"PRD-{i:05d}" for i in range(n)],
                "supplier_email": [f"vendor{i}@shop.com" for i in range(n)],
                "warehouse_region_code": ["GLOBAL"] * n,
                "deprecated_sku_note": note_sparse,
                "product_category": cats,
                "unit_price_usd": unit_price_obs,
                "stock_quantity": np.round(stock_spiked, 6),
                "warehouse_stock_dup": warehouse_stock_dup,
                "post_sale_warranty_bonus": warranty_bonus,
                "is_bestseller": is_bestseller,
            }
        )
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        resp = client.post(
            "/api/clean",
            files={"file": ("veristat_product_test.csv", csv_bytes, "text/csv")},
            data={"target_col": "is_bestseller"},
        )
        assert resp.status_code == 200
        assert resp.headers["x-veristat-null-count"] == "0"

        cleaned = pd.read_csv(io.BytesIO(resp.content))
        assert int(cleaned.isna().sum().sum()) == 0
        for forbidden in (
            "post_sale_warranty_bonus",
            "post_sale_warranty_bonus_is_missing",
            "supplier_email",
            "product_id",
            "warehouse_region_code",
            "deprecated_sku_note",
        ):
            assert forbidden not in cleaned.columns
        # Exactly one column of the collinear stock pair must remain (duplicate eliminated)
        assert ("stock_quantity" in cleaned.columns) ^ ("warehouse_stock_dup" in cleaned.columns)
        assert "Other" in cleaned["product_category"].unique()
        elec_imp = float(
            cleaned.loc[(cleaned["unit_price_usd_is_missing"] == 1) & (cleaned["product_category"] == "Electronics"), "unit_price_usd"].median()
        )
        assert elec_imp > 380.0

    def test_clean_endpoint_all_traps_mandatory_proof_gate(self, client: TestClient):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression

        rng = np.random.default_rng(909)
        n = 900

        # M3 Simpson's paradox + M6 <30 rare category
        segment = rng.choice(["Enterprise", "MidMarket", "SMB"], size=n, p=[0.40, 0.30, 0.30]).astype(object)
        promo = rng.choice(["HighPromo", "LowPromo"], size=n)
        conv_prob = np.where(
            segment == "Enterprise",
            np.where(promo == "HighPromo", 0.55, 0.70),
            np.where(promo == "HighPromo", 0.15, 0.30),
        )
        # Skew treatment prevalence so global aggregate reverses direction
        promo = np.where(
            (segment == "Enterprise") & (rng.random(n) < 0.80),
            "HighPromo",
            np.where((segment != "Enterprise") & (rng.random(n) < 0.80), "LowPromo", promo),
        )
        conv_prob = np.where(
            segment == "Enterprise",
            np.where(promo == "HighPromo", 0.55, 0.70),
            np.where(promo == "HighPromo", 0.15, 0.30),
        )
        converted = rng.binomial(1, conv_prob)
        # Inject rare (<30) M6 category in a separate categorical driver
        channel = rng.choice(["Web", "App", "Partner"], size=n, p=[0.45, 0.40, 0.15]).astype(object)
        channel[:14] = "PopUpBooth"

        # M2 MAR missingness on spend driven by segment (Enterprise ~450 vs SMB ~80 -> >50% median diff)
        spend = np.where(
            segment == "Enterprise",
            rng.normal(450.0, 25.0, size=n),
            np.where(segment == "MidMarket", rng.normal(220.0, 15.0, size=n), rng.normal(80.0, 10.0, size=n)),
        )
        mar_mask = rng.random(n) < np.where(segment == "Enterprise", 0.40, np.where(segment == "SMB", 0.35, 0.05))
        spend_obs = np.where(mar_mask, np.nan, np.round(spend, 2))

        # M1 spike column
        tenure_months = rng.normal(36.5, 6.0, size=n)
        sp_idx = rng.choice(n, size=140, replace=False)
        keep = np.ones(n, dtype=bool)
        keep[sp_idx] = False
        tenure_months[sp_idx] = float(np.mean(tenure_months[keep]))

        # M4 VIF > 10 duplicate + M5 impossible multivariate anomalies (-250 stock / 99999 dup)
        stock_qty = rng.integers(50, 350, size=n).astype(float)
        warehouse_stock_dup = np.round(0.95 * stock_qty + rng.normal(0.0, 1.0, size=n), 2)
        anomaly_rows = np.arange(n - 12, n)
        stock_qty[anomaly_rows] = -250.0
        warehouse_stock_dup[anomaly_rows] = 99999.0

        # M4 post-event null-mirroring target leakage
        post_event_bonus = np.where(converted == 1, np.round(rng.normal(75.0, 5.0, size=n), 2), np.nan)

        high_null = np.array([None] * n, dtype=object)
        high_null[:10] = "rare_note"

        df = pd.DataFrame(
            {
                "record_id": [f"ID-{i:05d}" for i in range(n)],
                "customer_email": [f"buyer{i}@example.com" for i in range(n)],
                "constant_region": ["US"] * n,
                "legacy_notes": high_null,
                "segment": segment,
                "promo": promo,
                "channel": channel,
                "spend": spend_obs,
                "tenure_months": np.round(tenure_months, 5),
                "stock_qty": stock_qty,
                "warehouse_stock_dup": warehouse_stock_dup,
                "post_event_bonus": post_event_bonus,
                "converted": converted,
            }
        )
        csv_bytes = df.to_csv(index=False).encode("utf-8")

        resp = client.post(
            "/api/clean",
            files={"file": ("all_traps_gate.csv", csv_bytes, "text/csv")},
            data={"target_col": "  converted  "},
        )
        assert resp.status_code == 200
        assert resp.headers["x-veristat-null-count"] == "0"

        cleaned_df = pd.read_csv(io.BytesIO(resp.content))

        # 1. Leakage col & *_is_missing dropped
        assert "post_event_bonus" not in cleaned_df.columns
        assert "post_event_bonus_is_missing" not in cleaned_df.columns
        # 2. PII, ID, Constant, HighNull dropped
        assert "customer_email" not in cleaned_df.columns
        assert "record_id" not in cleaned_df.columns
        assert "constant_region" not in cleaned_df.columns
        assert "legacy_notes" not in cleaned_df.columns
        # 3. VIF duplicate dropped (stock_qty retained, warehouse_stock_dup removed)
        assert "warehouse_stock_dup" not in cleaned_df.columns
        assert "stock_qty" in cleaned_df.columns
        # M5 impossible negative stock rows removed cleanly
        assert (cleaned_df["stock_qty"] < 0).sum() == 0
        assert len(cleaned_df) <= n - 12
        # 4. Zero NaNs
        assert cleaned_df.isna().sum().sum() == 0
        # 5. Subgroup imputed medians for distinct categories differ by > 50%
        ent_med = float(
            cleaned_df.loc[(cleaned_df["spend_is_missing"] == 1) & (cleaned_df["segment"] == "Enterprise"), "spend"].median()
        )
        smb_med = float(
            cleaned_df.loc[(cleaned_df["spend_is_missing"] == 1) & (cleaned_df["segment"] == "SMB"), "spend"].median()
        )
        assert ent_med > 1.5 * smb_med
        # 6. Rare category (<30) consolidated into "Other"
        assert "PopUpBooth" not in cleaned_df["channel"].unique()
        assert "Other" in cleaned_df["channel"].unique()
        # 7. LogisticRegression and RandomForestClassifier succeed on encoded output
        X = pd.get_dummies(cleaned_df.drop(columns=["converted"]), drop_first=True)
        y = cleaned_df["converted"]
        LogisticRegression(max_iter=2000).fit(X, y)
        RandomForestClassifier(n_estimators=20, random_state=42).fit(X, y)


class TestCleanEndpointSecurityAndSandbox:
    """Verify 25 MB limit, extension/MIME checks, rate limiting, and AST sandbox."""

    def test_clean_rejects_oversized_upload_413(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(backend_main, "MAX_UPLOAD_BYTES", 512)
        resp = client.post(
            "/api/clean",
            files={"file": ("big.csv", b"a,b\n" + b"1,2\n" * 200, "text/csv")},
        )
        assert resp.status_code == 413

    def test_clean_rejects_disallowed_extension_and_mime(self, client: TestClient):
        bad_ext = client.post(
            "/api/clean",
            files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
        )
        assert bad_ext.status_code == 400

        bad_mime = client.post(
            "/api/clean",
            files={"file": ("data.csv", b"a,b\n1,2\n", "application/json")},
        )
        assert bad_mime.status_code == 400

    def test_clean_enforces_rate_limit_10_per_minute(self, client: TestClient):
        csv_bytes = b"a,b\n1,2\n3,4\n5,6\n"
        statuses = []
        for _ in range(11):
            resp = client.post(
                "/api/clean",
                files={"file": ("small.csv", csv_bytes, "text/csv")},
            )
            statuses.append(resp.status_code)
        assert statuses[:10] == [200] * 10
        assert statuses[10] == 429

    def test_apply_remediation_code_rejects_unsafe_ast(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        with pytest.raises(ValueError, match="Disallowed import"):
            apply_remediation_code(df, "import os\ndef clean_dataset(df):\n    return df\n")

        with pytest.raises(ValueError, match="Disallowed builtin call"):
            apply_remediation_code(
                df,
                "import pandas as pd\ndef clean_dataset(df):\n    eval('1+1')\n    return df\n",
            )

        with pytest.raises(ValueError, match="AST syntax check"):
            apply_remediation_code(df, "def broken(:")

    def test_restricted_builtins_executes_valid_script_and_blocks_unsafe_runtime(self):
        from veristat_core.codegen import SAFE_BUILTINS

        assert "__import__" not in SAFE_BUILTINS
        assert "open" not in SAFE_BUILTINS
        assert "os" not in SAFE_BUILTINS

        rng = np.random.default_rng(15)
        df = pd.DataFrame(
            {
                "tier": rng.choice(["Low", "High"], size=80),
                "amount": np.where(rng.random(80) < 0.2, np.nan, rng.normal(50.0, 5.0, size=80)),
                "target": rng.binomial(1, 0.4, size=80),
            }
        )
        report = profile_dataset(df, target_col="target")
        cleaned = apply_remediation_code(df, report.remediation_code)
        assert int(cleaned.isna().sum().sum()) == 0

        # Verify AST + restricted SAFE_BUILTINS block __import__, open, and os
        with pytest.raises(ValueError, match="Disallowed import"):
            apply_remediation_code(
                df,
                "import os\ndef clean_dataset(df, reference_df=None):\n    return df\n",
            )
        with pytest.raises(ValueError, match="Disallowed builtin call"):
            apply_remediation_code(
                df,
                "import pandas as pd\ndef clean_dataset(df, reference_df=None):\n    return open('x')\n",
            )
        for forbidden_sym in ("__import__", "open", "os"):
            disallowed_ref = (
                "import pandas as pd\n"
                "def clean_dataset(df, reference_df=None):\n"
                f"    _x = {forbidden_sym}\n"
                "    return df\n"
            )
            with pytest.raises(NameError):
                apply_remediation_code(df, disallowed_ref)
