"""Reference benchmark datasets (5 clean, 5 trapped/poisoned) for VeriStat validation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BenchmarkSpec:
    """Metadata and expected audit behavior for a benchmark dataset."""

    name: str
    title: str
    category: str  # "clean" or "trapped"
    target_col: str | None
    expected_traps: tuple[str, ...]
    min_expected_score: int
    max_expected_score: int
    is_flagship_demo: bool
    description: str
    builder: Callable[[int], pd.DataFrame]


def _make_clean_saas_revenue(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 600
    tiers = rng.choice(["Starter", "Growth", "Business", "Enterprise"], size=n, p=[0.25, 0.25, 0.25, 0.25])
    # Legitimate zero-inflated column (~38% exact 0.0) that must NOT trigger M1 imputation spike
    has_discount = rng.random(n) > 0.38
    discount_pct = np.where(has_discount, rng.uniform(0.05, 0.25, size=n), 0.0)
    base_mrr = np.where(tiers == "Enterprise", 2400.0, np.where(tiers == "Business", 900.0, 250.0))
    monthly_spend = np.clip(base_mrr + rng.normal(0, 120, size=n), 50.0, None)
    seats = rng.integers(2, 60, size=n)
    churn_prob = np.clip(0.30 - 0.00008 * monthly_spend, 0.08, 0.45)
    churned = rng.binomial(1, churn_prob)
    return pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:04d}" for i in range(n)],
            "zip_code": [f"{100000 + i}" for i in range(n)],
            "plan_tier": tiers,
            "discount_pct": np.round(discount_pct, 4),
            "monthly_spend": np.round(monthly_spend, 2),
            "seats": seats,
            "churned": churned,
        }
    )


def _make_clean_mcar_survey(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 600
    regions = rng.choice(["North", "South", "East", "West"], size=n, p=[0.25, 0.25, 0.25, 0.25])
    age = rng.normal(38, 10, size=n).clip(18, 75)
    annual_spend = rng.normal(2500, 600, size=n).clip(200, None)
    tenure_months = rng.integers(1, 72, size=n).astype(float)
    satisfaction = rng.normal(7.2, 1.1, size=n).clip(1.0, 10.0)

    # Purely uniform MCAR missingness (18%) across two columns
    mask_spend = rng.random(n) < 0.18
    mask_sat = rng.random(n) < 0.18
    annual_spend[mask_spend] = np.nan
    satisfaction[mask_sat] = np.nan

    return pd.DataFrame(
        {
            "respondent_id": np.arange(1000, 1000 + n),
            "region": regions,
            "age": np.round(age, 1),
            "annual_spend": np.round(annual_spend, 2),
            "tenure_months": tenure_months,
            "satisfaction": np.round(satisfaction, 2),
        }
    )


def _make_clean_currency_ecommerce(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 500
    categories = rng.choice(["Electronics", "Apparel", "Home"], size=n, p=[0.34, 0.33, 0.33])
    amounts = rng.normal(320, 85, size=n).clip(25.0, 900.0)
    tax_rates = rng.uniform(5.0, 18.0, size=n)
    shipping_days = rng.integers(1, 10, size=n)
    return_prob = np.clip(0.10 + 0.015 * shipping_days, 0.05, 0.40)
    returned = rng.binomial(1, return_prob)

    return pd.DataFrame(
        {
            "order_id": [f"ORD-{10000 + i}" for i in range(n)],
            "category": categories,
            "order_amount": [f"${val:,.2f}" for val in amounts],
            "tax_rate": [f"{val:.1f}%" for val in tax_rates],
            "shipping_days": shipping_days,
            "returned": returned,
        }
    )


def _make_clean_likert_hr(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 500
    departments = rng.choice(["Engineering", "Sales", "Support", "Operations"], size=n)
    # Discrete 1..5 Likert rating with mode=3 (~35%) and mean~3.0 — must NOT falsely trigger M1
    engagement = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.10, 0.22, 0.36, 0.22, 0.10])
    tenure_years = rng.uniform(0.5, 12.0, size=n)
    perf_score = rng.normal(76, 8, size=n).clip(40, 100)
    promo_prob = np.clip(0.05 + 0.003 * (perf_score - 50) + 0.02 * engagement, 0.05, 0.50)
    promoted = rng.binomial(1, promo_prob)

    return pd.DataFrame(
        {
            "employee_id": [f"EMP-{i:04d}" for i in range(n)],
            "department": departments,
            "engagement_rating": engagement,
            "tenure_years": np.round(tenure_years, 2),
            "performance_score": np.round(perf_score, 1),
            "promoted": promoted,
        }
    )


def _make_clean_balanced_credit(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 700
    emp_type = rng.choice(["Salaried", "Self-Employed", "Contract"], size=n, p=[0.5, 0.25, 0.25])
    annual_income = rng.normal(75000, 16000, size=n).clip(22000, 180000)
    debt_ratio = rng.uniform(0.05, 0.55, size=n)
    credit_util = np.clip(0.35 * debt_ratio + rng.normal(0.25, 0.08, size=n), 0.01, 0.99)
    default_prob = np.clip(0.10 + 0.45 * debt_ratio - 0.000001 * annual_income, 0.05, 0.65)
    defaulted = rng.binomial(1, default_prob)

    return pd.DataFrame(
        {
            "applicant_id": [f"APP-{i:05d}" for i in range(n)],
            "employment_type": emp_type,
            "annual_income": np.round(annual_income, 2),
            "debt_ratio": np.round(debt_ratio, 4),
            "credit_utilization": np.round(credit_util, 4),
            "defaulted": defaulted,
        }
    )


def _make_trapped_simpson_marketing(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Binary Simpson's Paradox:
    # Globally High discount converts ~58% vs Low discount ~41% (+17% gap),
    # yet inside every customer_tier (n=300 each) High discount REDUCES conversion by ~14%!
    rows: list[dict[str, object]] = []
    specs = [
        ("Enterprise", 40, 0.90, 260, 0.76),
        ("MidMarket", 150, 0.55, 150, 0.40),
        ("SMB", 260, 0.26, 40, 0.12),
    ]
    for tier, n_low, p_low, n_high, p_high in specs:
        for disc_label, count, prob in [("Low", n_low, p_low), ("High", n_high, p_high)]:
            convs = rng.binomial(1, prob, size=count)
            for c in convs:
                rows.append(
                    {
                        "customer_tier": tier,
                        "discount_tier": disc_label,
                        "converted": int(c),
                    }
                )
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(df)
    df.insert(0, "campaign_id", [f"CMP-{i:04d}" for i in range(n)])

    # M6 CLT small subgroup (<30 rows)
    regions = rng.choice(["NA", "EMEA", "LATAM"], size=n, p=[0.45, 0.35, 0.20]).astype(object)
    regions[:18] = "APAC-Micro"
    df["region"] = regions

    # M2 MAR missingness: lead_score missing 60% in SMB vs 5% in Enterprise
    lead_score = rng.normal(70, 12, size=n).clip(10, 100)
    mar_prob = np.where(df["customer_tier"] == "SMB", 0.60, 0.05)
    lead_score[rng.random(n) < mar_prob] = np.nan
    df["lead_score"] = np.round(lead_score, 2)

    # M1 IQR outliers (>18% extreme outliers)
    spend = rng.normal(500, 40, size=n)
    outlier_idx = rng.choice(n, size=int(n * 0.20), replace=False)
    spend[outlier_idx] = rng.uniform(1800, 3500, size=len(outlier_idx))
    df["campaign_spend"] = np.round(spend, 2)
    return df


def _make_trapped_clinical_continuous_paradox(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups = [("Mild", 20.0, 95.0), ("Moderate", 50.0, 120.0), ("Severe", 80.0, 145.0)]
    sev_list, dos_list, rec_list = [], [], []
    for label, dos_mean, rec_base in groups:
        dos = rng.normal(dos_mean, 4.0, size=200)
        rec = rec_base - 1.5 * (dos - dos_mean) + rng.normal(0, 2.0, size=200)
        sev_list.extend([label] * 200)
        dos_list.append(dos)
        rec_list.append(rec)

    dosage = np.concatenate(dos_list)
    recovery = np.concatenate(rec_list)
    n = len(dosage)

    # M1 Non-zero mean imputation spike (22% exact sample mean)
    biomarker_raw = rng.normal(142.375, 18.0, size=n)
    imp_idx = rng.choice(n, size=int(n * 0.22), replace=False)
    keep_mask = np.ones(n, dtype=bool)
    keep_mask[imp_idx] = False
    observed_mean = float(np.mean(biomarker_raw[keep_mask]))
    biomarker_raw[imp_idx] = observed_mean

    # M4 Collinearity (VIF > 10)
    dosage_adjusted = 2.0 * dosage + rng.normal(0, 0.05, size=n)

    # M5 Multivariate row anomalies (age vs years_condition)
    patient_age = rng.normal(48, 8, size=n).clip(24, 78)
    years_condition = np.clip(patient_age - 22.0 + rng.normal(0, 1.2, size=n), 0.5, 50.0)
    # Inject 15 impossible combinations (young age, huge years_condition)
    anom_idx = rng.choice(n, size=15, replace=False)
    patient_age[anom_idx] = 19.0
    years_condition[anom_idx] = 16.5

    return pd.DataFrame(
        {
            "patient_id": [f"PAT-{i:04d}" for i in range(n)],
            "severity_group": sev_list,
            "dosage_mg": np.round(dosage, 3),
            "dosage_adjusted": np.round(dosage_adjusted, 3),
            "biomarker_level": np.round(biomarker_raw, 6),
            "patient_age": np.round(patient_age, 1),
            "years_condition": np.round(years_condition, 1),
            "recovery_index": np.round(recovery, 3),
        }
    )


def _make_trapped_fintech_leakage(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 700
    # Non-linear target leakage with zero linear correlation:
    # is_fraud == 1 iff |signal| > 1.28 (symmetric around 0 -> Pearson r ~ 0, MI very high!)
    nonlinear_signal = rng.normal(0.0, 1.0, size=n)
    is_fraud = (np.abs(nonlinear_signal) > 1.28).astype(int)

    # Post-event null leakage: non-null ONLY when is_fraud == 1
    chargeback_days = np.where(is_fraud == 1, rng.integers(1, 30, size=n).astype(float), np.nan)

    # Severe multicollinearity (VIF > 10)
    net_income = rng.normal(60000, 14000, size=n).clip(15000, None)
    tax_withheld = 0.25 * net_income + rng.normal(0, 800, size=n)
    gross_income = net_income + tax_withheld + rng.normal(0, 5.0, size=n)

    # MAR missingness on credit_months
    credit_months = rng.normal(84, 24, size=n).clip(6, 240)
    mar_mask = rng.random(n) < np.where(is_fraud == 1, 0.65, 0.05)
    credit_months[mar_mask] = np.nan

    # M1 IQR outliers (>18%)
    tx_velocity = rng.normal(12, 2.5, size=n)
    out_idx = rng.choice(n, size=int(n * 0.20), replace=False)
    tx_velocity[out_idx] = rng.uniform(45, 95, size=len(out_idx))

    # M6 small subgroup (<30)
    channel = rng.choice(["Web", "Mobile", "Branch"], size=n, p=[0.50, 0.35, 0.15]).astype(object)
    channel[:16] = "CallCenter-VIP"

    return pd.DataFrame(
        {
            "tx_id": [f"TX-{i:05d}" for i in range(n)],
            "channel": channel,
            "nonlinear_risk_signal": np.round(nonlinear_signal, 5),
            "chargeback_delay_days": chargeback_days,
            "net_income": np.round(net_income, 2),
            "tax_withheld": np.round(tax_withheld, 2),
            "gross_income": np.round(gross_income, 2),
            "credit_months": np.round(credit_months, 1),
            "tx_velocity": np.round(tx_velocity, 2),
            "is_fraud": is_fraud,
        }
    )


def _make_trapped_hr_imputation_mar(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 600
    department = rng.choice(["R&D", "Sales", "Support"], size=n, p=[0.4, 0.35, 0.25]).astype(object)
    department[:18] = "Legal"  # M6 CLT < 30

    base_salary = rng.normal(90000, 15000, size=n).clip(40000, None)
    bonus_raw = rng.normal(14000, 4000, size=n).clip(1000, None)
    imp_idx = rng.choice(n, size=int(n * 0.20), replace=False)
    keep = np.ones(n, dtype=bool)
    keep[imp_idx] = False
    bonus_raw[imp_idx] = float(np.mean(bonus_raw[keep]))  # M1 non-zero mean imputation spike

    total_comp = base_salary + bonus_raw + rng.normal(0, 10.0, size=n)  # M4 VIF > 10

    # M2 MAR missingness: prior_salary missing 60% for Sales vs 5% for others
    prior_salary = rng.normal(78000, 12000, size=n)
    mar_prob = np.where(department == "Sales", 0.60, 0.05)
    prior_salary[rng.random(n) < mar_prob] = np.nan

    # M5 Multivariate anomalies
    age = rng.normal(40, 7, size=n).clip(23, 65)
    years_exp = np.clip(age - 22.0 + rng.normal(0, 1.0, size=n), 0.5, 42.0)
    anom = rng.choice(n, size=14, replace=False)
    age[anom] = 19.0
    years_exp[anom] = 15.0

    attrition = rng.binomial(1, 0.22, size=n)
    return pd.DataFrame(
        {
            "emp_id": [f"E-{i:04d}" for i in range(n)],
            "department": department,
            "base_salary": np.round(base_salary, 2),
            "bonus_usd": np.round(bonus_raw, 4),
            "total_comp": np.round(total_comp, 2),
            "prior_salary": np.round(prior_salary, 2),
            "age": np.round(age, 1),
            "years_experience": np.round(years_exp, 1),
            "attrition": attrition,
        }
    )


def _make_trapped_imbalanced_collinear(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 800
    machine_line = rng.choice(["Line_A", "Line_B", "Line_C"], size=n, p=[0.4, 0.35, 0.25])
    # M6 severe minority class (<5%): ~2.5%
    rare_failure = rng.binomial(1, 0.025, size=n)
    if rare_failure.sum() < 10:
        rare_failure[:16] = 1

    sensor_a = rng.normal(50, 8, size=n)
    sensor_b = rng.normal(30, 5, size=n)
    # Exact linear duplicate -> VIF = inf
    sensor_combo = 2.0 * sensor_a + 3.0 * sensor_b

    # Post-event null leakage
    failure_code = np.where(rare_failure == 1, rng.integers(100, 999, size=n).astype(float), np.nan)

    # M2 MAR missingness
    ambient_humidity = rng.normal(45, 7, size=n)
    mar_prob = np.where(machine_line == "Line_C", 0.55, 0.04)
    ambient_humidity[rng.random(n) < mar_prob] = np.nan

    # M1 IQR outliers (>18%)
    vibration_hz = rng.normal(120, 8, size=n)
    out_idx = rng.choice(n, size=int(n * 0.20), replace=False)
    vibration_hz[out_idx] = rng.uniform(220, 350, size=len(out_idx))

    return pd.DataFrame(
        {
            "reading_id": [f"RD-{i:05d}" for i in range(n)],
            "machine_line": machine_line,
            "sensor_a": np.round(sensor_a, 3),
            "sensor_b": np.round(sensor_b, 3),
            "sensor_combo": np.round(sensor_combo, 3),
            "failure_root_code": failure_code,
            "ambient_humidity": np.round(ambient_humidity, 2),
            "vibration_hz": np.round(vibration_hz, 2),
            "rare_failure": rare_failure,
        }
    )


BENCHMARK_SPECS: dict[str, BenchmarkSpec] = {
    "clean_saas_revenue": BenchmarkSpec(
        name="clean_saas_revenue",
        title="Clean SaaS Revenue (Zero-Inflated Discounts)",
        category="clean",
        target_col="churned",
        expected_traps=(),
        min_expected_score=85,
        max_expected_score=100,
        is_flagship_demo=False,
        description="Healthy SaaS subscription dataset with legitimate 38% zero-inflated discounts and unique customer/zip IDs.",
        builder=_make_clean_saas_revenue,
    ),
    "clean_mcar_survey": BenchmarkSpec(
        name="clean_mcar_survey",
        title="Clean Customer Survey (True MCAR Missingness)",
        category="clean",
        target_col=None,
        expected_traps=(),
        min_expected_score=85,
        max_expected_score=100,
        is_flagship_demo=False,
        description="Unsupervised BI survey with 18% purely random MCAR missingness that must pass BH-FDR without MAR false alarms.",
        builder=_make_clean_mcar_survey,
    ),
    "clean_currency_ecommerce": BenchmarkSpec(
        name="clean_currency_ecommerce",
        title="Clean E-Commerce Orders (Currency & Percentages)",
        category="clean",
        target_col="returned",
        expected_traps=(),
        min_expected_score=85,
        max_expected_score=100,
        is_flagship_demo=False,
        description="Formatted currency ($1,234.56) and percentage (18.5%) string columns with consistent subgroup behavior.",
        builder=_make_clean_currency_ecommerce,
    ),
    "clean_likert_hr": BenchmarkSpec(
        name="clean_likert_hr",
        title="Clean HR Likert Ratings",
        category="clean",
        target_col="promoted",
        expected_traps=(),
        min_expected_score=85,
        max_expected_score=100,
        is_flagship_demo=False,
        description="Discrete 1-5 Likert ratings where mode equals mean (~3) without synthetic imputation artifacts.",
        builder=_make_clean_likert_hr,
    ),
    "clean_balanced_credit": BenchmarkSpec(
        name="clean_balanced_credit",
        title="Clean Balanced Credit Risk",
        category="clean",
        target_col="defaulted",
        expected_traps=(),
        min_expected_score=85,
        max_expected_score=100,
        is_flagship_demo=False,
        description="Well-conditioned credit risk dataset with natural mild correlation (VIF < 2) and balanced classes.",
        builder=_make_clean_balanced_credit,
    ),
    "trapped_simpson_marketing": BenchmarkSpec(
        name="trapped_simpson_marketing",
        title="Marketing Funnel: Binary Simpson's Paradox + MAR",
        category="trapped",
        target_col="converted",
        expected_traps=("M1", "M2", "M3", "M6"),
        min_expected_score=0,
        max_expected_score=64,
        is_flagship_demo=True,
        description="Global discount rate boosts conversion (+17%), yet inside every customer tier it lowers conversion (-14%), plus MAR & small subgroup.",
        builder=_make_trapped_simpson_marketing,
    ),
    "trapped_clinical_continuous_paradox": BenchmarkSpec(
        name="trapped_clinical_continuous_paradox",
        title="Clinical Trial: Continuous Paradox + Imputation Spike",
        category="trapped",
        target_col="recovery_index",
        expected_traps=("M1", "M3", "M4", "M5"),
        min_expected_score=0,
        max_expected_score=64,
        is_flagship_demo=True,
        description="Continuous dosage correlation flips from +0.85 globally to -0.95 per severity group, plus mean imputation spike and impossible age/condition rows.",
        builder=_make_trapped_clinical_continuous_paradox,
    ),
    "trapped_fintech_leakage": BenchmarkSpec(
        name="trapped_fintech_leakage",
        title="FinTech Fraud: Non-Linear MI Leakage + Post-Event Nulls",
        category="trapped",
        target_col="is_fraud",
        expected_traps=("M1", "M2", "M4", "M6"),
        min_expected_score=0,
        max_expected_score=64,
        is_flagship_demo=True,
        description="Zero-Pearson non-linear target leakage caught by Mutual Information, post-event null leakage, VIF > 100, and MAR missingness.",
        builder=_make_trapped_fintech_leakage,
    ),
    "trapped_hr_imputation_mar": BenchmarkSpec(
        name="trapped_hr_imputation_mar",
        title="HR Attrition: Imputation Spike + MAR + Row Anomalies",
        category="trapped",
        target_col="attrition",
        expected_traps=("M1", "M2", "M4", "M5", "M6"),
        min_expected_score=0,
        max_expected_score=64,
        is_flagship_demo=False,
        description="Synthetic bonus mean-fill, department-dependent salary missingness, collinear total_comp, and Age=19/Experience=15 anomalies.",
        builder=_make_trapped_hr_imputation_mar,
    ),
    "trapped_imbalanced_collinear": BenchmarkSpec(
        name="trapped_imbalanced_collinear",
        title="IoT Telemetry: Exact VIF=Inf + Class Imbalance + MAR",
        category="trapped",
        target_col="rare_failure",
        expected_traps=("M1", "M2", "M4", "M6"),
        min_expected_score=0,
        max_expected_score=64,
        is_flagship_demo=False,
        description="Exact linear duplicate (VIF=inf), post-event null leakage, 2.5% minority class imbalance, MAR humidity nulls, and sensor outliers.",
        builder=_make_trapped_imbalanced_collinear,
    ),
}


def list_benchmarks() -> list[BenchmarkSpec]:
    """Return all registered benchmark dataset specifications."""
    return list(BENCHMARK_SPECS.values())


def get_benchmark_dataset(name: str, seed: int = 42) -> tuple[pd.DataFrame, BenchmarkSpec]:
    """Build and return a benchmark DataFrame alongside its specification."""
    if name not in BENCHMARK_SPECS:
        available = ", ".join(sorted(BENCHMARK_SPECS))
        raise KeyError(f"Unknown benchmark '{name}'. Available: {available}")
    spec = BENCHMARK_SPECS[name]
    return spec.builder(seed), spec
