"""VeriStat core statistical engine and benchmark datasets."""

from veristat_core.benchmarks import (
    BENCHMARK_SPECS,
    get_benchmark_dataset,
    list_benchmarks,
)
from veristat_core.codegen import apply_remediation_code
from veristat_core.engine import (
    TruthReport,
    load_dataframe,
    load_dataframe_from_bytes,
    profile_dataset,
    sanitize_csv_cell,
    sanitize_numpy,
)

__all__ = [
    "BENCHMARK_SPECS",
    "TruthReport",
    "apply_remediation_code",
    "get_benchmark_dataset",
    "list_benchmarks",
    "load_dataframe",
    "load_dataframe_from_bytes",
    "profile_dataset",
    "sanitize_csv_cell",
    "sanitize_numpy",
]
