"""Comprehensive Phase 1 test suite for VeriStat statistical engine, guardrails, and benchmarks."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest

from veristat_core import (
    BENCHMARK_SPECS,
    get_benchmark_dataset,
    list_benchmarks,
    load_dataframe,
    profile_dataset,
    sanitize_numpy,
)


class TestBenchmarkSuite:
    """Validate precision & recall across all 10 reference datasets."""

    @pytest.mark.parametrize("spec", list_benchmarks(), ids=lambda s: s.name)
    def test_benchmark_score_and_trap_recall(self, spec):
        df, _ = get_benchmark_dataset(spec.name, seed=42)
        report = profile_dataset(df, target_col=spec.target_col)

        # JSON serialization must always succeed
        payload = json.dumps(report.to_dict(), allow_nan=False)
        assert len(payload) > 100
        assert report.remediation_ast_valid is True
        ast.parse(report.remediation_code)

        if spec.category == "clean":
            assert report.truth_score >= 85, (
                f"Clean benchmark '{spec.name}' scored {report.truth_score} (<85). "
                f"Triggered: {report.triggered_modules}"
            )
            assert report.triggered_modules == [], (
                f"Clean benchmark '{spec.name}' had false positives: {report.triggered_modules}"
            )
            assert report.risk_tier == "Safe"
        else:
            assert report.truth_score < 65, (
                f"Trapped benchmark '{spec.name}' scored {report.truth_score} (>=65). "
                f"Triggered: {report.triggered_modules}"
            )
            for expected_mod in spec.expected_traps:
                assert expected_mod in report.triggered_modules, (
                    f"Benchmark '{spec.name}' missed expected module {expected_mod}. "
                    f"Got: {report.triggered_modules}"
                )

    def test_overall_benchmark_gate_at_least_90_percent(self):
        passed = 0
        total = len(BENCHMARK_SPECS)
        for name, spec in BENCHMARK_SPECS.items():
            df, _ = get_benchmark_dataset(name, seed=42)
            report = profile_dataset(df, target_col=spec.target_col)
            score_ok = spec.min_expected_score <= report.truth_score <= spec.max_expected_score
            traps_ok = set(spec.expected_traps).issubset(set(report.triggered_modules))
            if score_ok and traps_ok:
                passed += 1
        assert passed / total >= 0.90


class TestStatisticalGuardrails:
    """Verify every mandatory statistical and runtime guardrail."""

    def test_m1_zero_and_one_spikes_never_trigger_false_imputation_alert(self):
        rng = np.random.default_rng(101)
        n = 500
        # Zero-heavy column (45% zeros) and one-heavy column (45% ones)
        zeros_col = np.where(rng.random(n) < 0.45, 0.0, rng.normal(25.0, 5.0, size=n))
        ones_col = np.where(rng.random(n) < 0.45, 1.0, rng.normal(50.0, 8.0, size=n))
        # Even if a zero-inflated column happens to have median==0.0, it must NOT trigger M1 spike
        zero_median_col = np.where(rng.random(n) < 0.55, 0.0, rng.uniform(1.0, 10.0, size=n))
        df = pd.DataFrame(
            {
                "zero_heavy": zeros_col,
                "one_heavy": ones_col,
                "zero_median": zero_median_col,
                "segment": rng.choice(["A", "B", "C"], size=n),
            }
        )
        report = profile_dataset(df)
        assert "M1" not in report.triggered_modules

    def test_m1_nonzero_mean_imputation_spike_triggers(self):
        rng = np.random.default_rng(7)
        n = 400
        vals = rng.normal(125.4321, 12.0, size=n)
        imp_idx = rng.choice(n, size=80, replace=False)
        keep = np.ones(n, dtype=bool)
        keep[imp_idx] = False
        vals[imp_idx] = float(np.mean(vals[keep]))
        df = pd.DataFrame({"metric": vals, "group": rng.choice(["G1", "G2"], size=n)})
        report = profile_dataset(df)
        assert "M1" in report.triggered_modules
        m1_card = next(c for c in report.trap_cards if c.module_id == "M1")
        assert len(m1_card.evidence["imputation_spikes"]) == 1

    def test_m2_fdr_and_effect_size_reject_random_mcar(self):
        rng = np.random.default_rng(2026)
        n = 600
        df = pd.DataFrame(
            {
                f"num_{i}": rng.normal(i * 10, 3, size=n)
                for i in range(6)
            }
        )
        df["cat_a"] = rng.choice(["X", "Y", "Z"], size=n)
        df["cat_b"] = rng.choice(["P", "Q"], size=n)
        # Inject purely random MCAR nulls into 3 columns
        for col in ["num_0", "num_1", "num_2"]:
            df.loc[rng.random(n) < 0.20, col] = np.nan

        report = profile_dataset(df)
        assert "M2" not in report.triggered_modules

    def test_m3_subgroup_minimum_n30_guard_prevents_false_paradox(self):
        rng = np.random.default_rng(55)
        # Each subgroup has only n=20 (< 30), so M3 MUST NOT trigger Simpson's Paradox
        rows = []
        for grp, x_base, y_base in [("S1", 10.0, 20.0), ("S2", 30.0, 40.0), ("S3", 50.0, 60.0)]:
            x = rng.normal(x_base, 2.0, size=20)
            y = y_base - 1.5 * (x - x_base) + rng.normal(0, 0.5, size=20)
            for xi, yi in zip(x, y, strict=True):
                rows.append({"group": grp, "x": xi, "y": yi})
        df = pd.DataFrame(rows)
        report = profile_dataset(df, target_col="y")
        assert "M3" not in report.triggered_modules

    def test_m4_nonlinear_regression_target_leakage_caught_by_mutual_info(self):
        rng = np.random.default_rng(99)
        n = 600
        # Symmetric x in [-3, 3] and y = x^2: Pearson r ~ 0, Spearman r ~ 0, yet MI is huge!
        x = rng.uniform(-3.0, 3.0, size=n)
        y = x**2 + rng.normal(0, 0.05, size=n)
        noise = rng.normal(0, 1, size=n)
        df = pd.DataFrame({"nonlinear_leak": x, "benign_feature": noise, "target_y": y})
        report = profile_dataset(df, target_col="target_y")
        assert "M4" in report.triggered_modules
        m4_card = next(c for c in report.trap_cards if c.module_id == "M4")
        leak_cols = [d["column"] for d in m4_card.evidence["target_leakage"]]
        assert "nonlinear_leak" in leak_cols

    def test_m4_infinite_vif_does_not_crash_and_serializes_cleanly(self):
        rng = np.random.default_rng(12)
        n = 300
        a = rng.normal(10, 2, size=n)
        b = rng.normal(20, 4, size=n)
        c = 3.0 * a - 1.5 * b  # Exact linear combination -> VIF = inf
        df = pd.DataFrame({"a": a, "b": b, "c": c, "cat": rng.choice(["A", "B"], size=n)})
        report = profile_dataset(df)
        assert "M4" in report.triggered_modules
        payload = report.to_dict()
        json.dumps(payload, allow_nan=False)
        c_prof = next(col for col in payload["columns"] if col["name"] == "c")
        assert c_prof["vif"] is None
        assert c_prof["vif_infinite"] is True


class TestRuntimeAndIOSafety:
    """Verify JSON sanitization, read-only Excel ingestion, CSV sniffing, and AST codegen."""

    def test_sanitize_numpy_handles_scalars_arrays_nan_inf(self):
        raw = {
            "i": np.int64(42),
            "f": np.float64(3.14),
            "nan_np": np.float64("nan"),
            "inf_py": float("inf"),
            "b": np.bool_(True),
            "arr": np.array([1, np.nan, 3]),
        }
        cleaned = sanitize_numpy(raw)
        assert type(cleaned["i"]) is int
        assert type(cleaned["f"]) is float
        assert cleaned["nan_np"] is None
        assert cleaned["inf_py"] is None
        assert type(cleaned["b"]) is bool
        assert cleaned["arr"] == [1.0, None, 3.0]
        json.dumps(cleaned, allow_nan=False)

    def test_excel_readonly_and_offset_header_multisheet(self, tmp_path: Path, monkeypatch):
        xlsx_path = tmp_path / "multisheet_offset.xlsx"
        wb = openpyxl.Workbook()
        ws1 = wb.active
        ws1.title = "Cover"
        ws1.append(["Empty cover sheet"])

        ws2 = wb.create_sheet("AuditData")
        ws2.append(["Quarterly Revenue Report — Confidential"])
        ws2.append([])
        ws2.append(["customer_id", "region", "spend", "converted"])
        rng = np.random.default_rng(42)
        for i in range(120):
            ws2.append([f"C-{i}", ["North", "South", "East"][i % 3], float(rng.normal(200, 30)), int(i % 2)])
        wb.save(xlsx_path)
        wb.close()

        observed_kwargs: list[dict] = []
        orig_load = openpyxl.load_workbook

        def spy_load_workbook(*args, **kwargs):
            observed_kwargs.append(kwargs)
            return orig_load(*args, **kwargs)

        monkeypatch.setattr(openpyxl, "load_workbook", spy_load_workbook)

        report = profile_dataset(xlsx_path, sheet_name="AuditData", target_col="converted")
        assert observed_kwargs and observed_kwargs[0].get("read_only") is True
        assert report.ingestion.sheet_name == "AuditData"
        assert "Cover" in report.ingestion.available_sheets
        assert report.ingestion.detected_header_row == 2
        assert report.row_count == 120

    def test_csv_semicolon_cp1252_sniffer(self, tmp_path: Path):
        csv_path = tmp_path / "euro_cp1252.csv"
        lines = ["order_id;region;amount;returned"]
        for i in range(100):
            lines.append(f"ORD-{i};Zurich;€{100 + i * 2}.50;{i % 2}")
        csv_path.write_bytes("\n".join(lines).encode("cp1252"))

        report = profile_dataset(csv_path, target_col="returned")
        assert report.ingestion.delimiter == ";"
        assert report.row_count == 100
        assert report.truth_score >= 85

    def test_ast_validated_codegen_with_special_column_names(self):
        rng = np.random.default_rng(11)
        n = 250
        base = rng.normal(100, 15, size=n)
        imp_idx = rng.choice(n, size=40, replace=False)
        keep = np.ones(n, dtype=bool)
        keep[imp_idx] = False
        base[imp_idx] = float(np.mean(base[keep]))

        df = pd.DataFrame(
            {
                "Gross 'Margin' ($)": base,
                'Discount % "Tier"': rng.choice(["A", "B", "C"], size=n),
                "Target (0/1)": rng.binomial(1, 0.3, size=n),
            }
        )
        report = profile_dataset(df, target_col="Target (0/1)")
        assert report.remediation_ast_valid is True
        ast.parse(report.remediation_code)

        # Execute the generated clean_dataset function to ensure zero runtime errors
        ns: dict = {}
        exec(report.remediation_code, ns)  # noqa: S102
        cleaned_df = ns["clean_dataset"](df)
        assert isinstance(cleaned_df, pd.DataFrame)
        assert len(cleaned_df) == n

    def test_remediation_round_trip_improves_truth_score(self):
        df, spec = get_benchmark_dataset("trapped_fintech_leakage", seed=42)
        before = profile_dataset(df, target_col=spec.target_col)
        ns: dict = {}
        exec(before.remediation_code, ns)  # noqa: S102
        cleaned_df = ns["clean_dataset"](df)
        after = profile_dataset(cleaned_df, target_col=spec.target_col)
        assert after.truth_score > before.truth_score

    def test_ordinal_scale_detection_and_mann_whitney_treatment(self):
        rng = np.random.default_rng(77)
        n = 300
        likert = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.1, 0.2, 0.3, 0.25, 0.15])
        quality = rng.choice(["Poor", "Fair", "Good", "Excellent"], size=n)
        tier = rng.choice(["Bronze", "Silver", "Gold", "Platinum"], size=n)
        # MAR missingness driven strongly by ordinal quality ("Poor" omits salary)
        salary = rng.normal(70000, 12000, size=n)
        mar_mask = rng.random(n) < np.where(np.isin(quality, ["Poor", "Fair"]), 0.65, 0.05)
        salary[mar_mask] = np.nan

        df = pd.DataFrame(
            {
                "likert_score": likert,
                "service_quality": quality,
                "loyalty_tier": tier,
                "salary": salary,
            }
        )
        report = profile_dataset(df)
        scales = {c.name: c.scale for c in report.columns}
        assert scales["likert_score"] == "Ordinal"
        assert scales["service_quality"] == "Ordinal"
        assert scales["loyalty_tier"] == "Ordinal"
        assert "M2" in report.triggered_modules
        m2_card = next(c for c in report.trap_cards if c.module_id == "M2")
        assert any(
            f["related_col"] == "service_quality" and f["test"] == "Mann-Whitney U"
            for f in m2_card.evidence["findings"]
        )

    def test_stratified_sampling_over_100k_rows_preserves_rare_classes(self):
        rng = np.random.default_rng(123)
        n = 105_000
        # 3% rare minority class (3,150 positives, 101,850 negatives)
        target = np.zeros(n, dtype=int)
        target[:3150] = 1
        rng.shuffle(target)

        df = pd.DataFrame(
            {
                "segment": rng.choice(["North", "South", "East"], size=n),
                "feature_a": rng.normal(50, 10, size=n),
                "target": target,
            }
        )
        sampled_df, meta = load_dataframe(df, target_col="target")
        assert meta.original_rows == 105_000
        assert meta.sampled is True
        assert meta.analyzed_rows <= 100_000
        assert len(sampled_df) == meta.analyzed_rows
        sampled_rate = float(sampled_df["target"].mean())
        assert abs(sampled_rate - 0.03) < 0.005

        report = profile_dataset(df, target_col="target")
        assert report.ingestion.original_rows == 105_000
        assert report.ingestion.sampled is True
        assert report.row_count <= 100_000
