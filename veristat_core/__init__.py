"""VeriStat core statistical engine and benchmark datasets."""

from veristat_core.benchmarks import (
    BENCHMARK_SPECS,
    get_benchmark_dataset,
    list_benchmarks,
)
from veristat_core.engine import (
    TruthReport,
    load_dataframe,
    profile_dataset,
    sanitize_numpy,
)

__all__ = [
    "BENCHMARK_SPECS",
    "TruthReport",
    "get_benchmark_dataset",
    "list_benchmarks",
    "load_dataframe",
    "profile_dataset",
    "sanitize_numpy",
]
