"""AST-validated Python remediation code generator, execution sandbox & runtime verifier."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from veristat_core.engine import ColumnProfile, TruthReport

ALLOWED_IMPORTS = {"numpy", "pandas"}
FORBIDDEN_CALL_NAMES = {"eval", "exec", "compile", "__import__", "open", "input", "breakpoint"}
FORBIDDEN_ATTR_NAMES = {"__globals__", "__builtins__", "__subclasses__", "__class__", "__dict__"}


SAFE_BUILTINS: dict[str, Any] = {
    "len": len,
    "float": float,
    "int": int,
    "str": str,
    "bool": bool,
    "min": min,
    "max": max,
    "sum": sum,
    "round": round,
    "abs": abs,
    "list": list,
    "dict": dict,
    "tuple": tuple,
    "set": set,
    "range": range,
    "enumerate": enumerate,
    "zip": zip,
    "isinstance": isinstance,
    "sorted": sorted,
    "ValueError": ValueError,
    "TypeError": TypeError,
}


def generate_remediation_code(
    profile_map: dict[str, ColumnProfile],
    spike_cols: list[str],
    outlier_cols: list[str],
    mar_cols: list[str],
    high_vif_cols: list[str],
    leakage_cols: list[str],
    anomaly_indices: list[int],
    target_col: str | None,
    mar_group_cols: dict[str, str | list[str]] | None = None,
    m5_cols: list[str] | None = None,
    m5_chi2_thresh: float = 0.0,
    is_sampled: bool = False,
    vif_drop_cols: list[str] | None = None,
) -> tuple[str, bool]:
    """Generate an AST-validated, leak-free, zero-NaN ML-ready Pandas remediation script."""
    lines: list[str] = [
        "import numpy as np",
        "import pandas as pd",
        "",
        "",
        "def clean_dataset(df: pd.DataFrame, reference_df: pd.DataFrame | None = None) -> pd.DataFrame:",
        '    """Auto-generated VeriStat universal leak-free, zero-NaN ML-ready remediation pipeline."""',
        "    df = df.copy()",
        "    if reference_df is None:",
        "        # 1. Exact duplicate row removal (applied before index reset to keep M5/target alignment)",
        "        df = df.drop_duplicates()",
        "        if int(df.duplicated().sum()) > 0:",
        "            raise ValueError('Exact deduplication failed to remove duplicate rows.')",
        "        _ref = df",
        "    else:",
        "        _ref = reference_df.copy()",
        "",
        "    # 2. Normalize hidden null tokens and whitespace across string/object columns",
        '    _dirty_nulls = {"na", "n/a", "null", "none", "nan", "?", "", "-", "--", "unknown", "missing", "undefined", "nil"}',
        "    for _frame in ([df] if reference_df is None else [df, _ref]):",
        "        for _col in _frame.columns:",
        "            if pd.api.types.is_object_dtype(_frame[_col]) or pd.api.types.is_string_dtype(_frame[_col]):",
        "                _s = _frame[_col].where(_frame[_col].isna(), _frame[_col].astype(str).str.strip())",
        "                _mask_dirty = _s.notna() & _s.astype(str).str.lower().isin(_dirty_nulls)",
        "                _frame[_col] = _s.where(~_mask_dirty, np.nan)",
        "",
    ]

    # Columns to drop unconditionally (IDs, PII, Constant, >95% null, target-leakers + flags, high-VIF duplicates)
    if vif_drop_cols is not None:
        vif_to_drop = list(vif_drop_cols)
    else:
        vif_to_drop = high_vif_cols[1:] if len(high_vif_cols) > 1 else high_vif_cols
    pii_cols = [c for c, p in profile_map.items() if p.pii_types]
    leak_flag_cols = [
        flag
        for c in leakage_cols
        for flag in (f"{c}_is_missing", f"{c}_was_imputed")
        if flag in profile_map
    ]
    drop_cols = sorted(
        {
            *(c for c, p in profile_map.items() if p.is_id_excluded or p.is_constant_or_sparse),
            *pii_cols,
            *leakage_cols,
            *leak_flag_cols,
            *vif_to_drop,
        }
    )
    if target_col and target_col in drop_cols:
        drop_cols.remove(target_col)
    drop_set = set(drop_cols)

    currency_cols = [
        c for c, p in profile_map.items() if p.was_currency_or_pct_cleaned and c not in drop_set and c != target_col
    ]
    numeric_cols = [
        c
        for c, p in profile_map.items()
        if c not in drop_set and c != target_col and p.scale in {"Continuous", "Discrete"}
    ]
    datetime_cols = [
        c for c, p in profile_map.items() if c not in drop_set and p.scale == "Datetime" and c != target_col
    ]

    # Step 3: Currency, Percentage, Numeric-String & Datetime Feature Extraction
    if currency_cols or numeric_cols or datetime_cols:
        lines.append("    # 3. Parse currency/percentage, numeric-string, and datetime columns")
        if currency_cols or numeric_cols:
            lines.append("    for _frame in ([df] if reference_df is None else [df, _ref]):")
            for col in currency_cols:
                lines.append(
                    f"        if {col!r} in _frame.columns and not pd.api.types.is_numeric_dtype(_frame[{col!r}]):"
                )
                lines.append(
                    f"            _frame[{col!r}] = pd.to_numeric(_frame[{col!r}].where(_frame[{col!r}].isna(), _frame[{col!r}].astype(str).str.replace(r'[$€£₹¥,\\s%]', '', regex=True)), errors='coerce')"
                )
            for col in numeric_cols:
                if col not in currency_cols:
                    lines.append(
                        f"        if {col!r} in _frame.columns and not pd.api.types.is_numeric_dtype(_frame[{col!r}]):"
                    )
                    lines.append(
                        f"            _frame[{col!r}] = pd.to_numeric(_frame[{col!r}], errors='coerce')"
                    )
        for col in datetime_cols:
            lines.append(f"    if {col!r} in df.columns:")
            if col in mar_cols:
                lines.append(
                    f"        df[{f'{col}_is_missing'!r}] = df[{col!r}].isna().astype('int64')"
                )
            lines.append(f"        _dt_df = pd.to_datetime(df[{col!r}], errors='coerce')")
            lines.append(
                f"        _dt_ref = _dt_df if (reference_df is None or {col!r} not in _ref.columns) else pd.to_datetime(_ref[{col!r}], errors='coerce')"
            )
            lines.append("        _med_dt = _dt_ref.dropna().median()")
            lines.append(
                "        _dt_fill = pd.Timestamp('1970-01-01') if pd.isna(_med_dt) else _med_dt"
            )
            lines.append("        _dt_df = _dt_df.fillna(_dt_fill)")
            lines.append(f"        df[{f'{col}_year'!r}] = _dt_df.dt.year.astype('int64')")
            lines.append(f"        df[{f'{col}_month'!r}] = _dt_df.dt.month.astype('int64')")
            lines.append(
                f"        df[{f'{col}_dayofweek'!r}] = _dt_df.dt.dayofweek.astype('int64')"
            )
            lines.append(f"        df = df.drop(columns=[{col!r}])")
            lines.append("        if reference_df is None:")
            lines.append("            _ref = df")
            lines.append(f"        elif {col!r} in _ref.columns:")
            lines.append("            _dt_ref_filled = _dt_ref.fillna(_dt_fill)")
            lines.append(
                f"            _ref[{f'{col}_year'!r}] = _dt_ref_filled.dt.year.astype('int64')"
            )
            lines.append(
                f"            _ref[{f'{col}_month'!r}] = _dt_ref_filled.dt.month.astype('int64')"
            )
            lines.append(
                f"            _ref[{f'{col}_dayofweek'!r}] = _dt_ref_filled.dt.dayofweek.astype('int64')"
            )
            lines.append(f"            _ref = _ref.drop(columns=[{col!r}])")
        lines.append("")

    # Step 3b: Remove M5 multivariate row anomalies before collinear columns are dropped
    if (m5_cols and len(m5_cols) >= 2 and m5_chi2_thresh > 0) or (anomaly_indices and not is_sampled):
        lines.append("    # 3b. Remove M5 off-manifold multivariate row anomalies before VIF column pruning")
        lines.append("    if reference_df is None:")
        if anomaly_indices and not is_sampled:
            lines.append(f"        _bad_idx = [i for i in {anomaly_indices!r} if i in df.index]")
            lines.append("        if _bad_idx:")
            lines.append("            df = df.drop(index=_bad_idx)")
        if m5_cols and len(m5_cols) >= 2 and m5_chi2_thresh > 0:
            lines.append(f"        _m5_cols = [c for c in {m5_cols!r} if c in df.columns]")
            lines.append("        if len(_m5_cols) >= 2 and len(df) >= 30:")
            lines.append("            _m5_df = df[_m5_cols].apply(pd.to_numeric, errors='coerce')")
            lines.append("            _m5_df = _m5_df.fillna(_m5_df.median(numeric_only=True))")
            lines.append("            _m5_x = _m5_df.to_numpy(dtype=float)")
            lines.append("            _m5_med = np.median(_m5_x, axis=0)")
            lines.append("            _m5_q25 = np.percentile(_m5_x, 25, axis=0)")
            lines.append("            _m5_q75 = np.percentile(_m5_x, 75, axis=0)")
            lines.append("            _m5_iqr = _m5_q75 - _m5_q25")
            lines.append("            _m5_std = np.std(_m5_x, axis=0)")
            lines.append("            _m5_scale = np.where(_m5_iqr > 1e-12, _m5_iqr, np.where(_m5_std > 1e-12, _m5_std, 1.0))")
            lines.append("            _m5_xs = (_m5_x - _m5_med) / _m5_scale")
            lines.append("            _m5_cov = np.cov(_m5_xs, rowvar=False) + 1e-4 * np.eye(_m5_xs.shape[1])")
            lines.append("            _m5_inv = np.linalg.pinv(_m5_cov)")
            lines.append("            _m5_mahal = np.sum((_m5_xs @ _m5_inv) * _m5_xs, axis=1)")
            lines.append(f"            _m5_keep = _m5_mahal <= {float(m5_chi2_thresh)!r}")
            lines.append("            if int(_m5_keep.sum()) >= max(30, int(0.90 * len(df))):")
            lines.append("                df = df.loc[_m5_keep]")
        lines.append("        _ref = df")
        lines.append("")

    # Step 4: Drop IDs, PII, constant/>95% null, leakage, and high-VIF columns
    if drop_cols:
        lines.append(
            "    # 4. Drop IDs, PII, constant/sparse (>95% null), target-leaking, and high-VIF columns"
        )
        lines.append(f"    cols_to_drop = [c for c in {drop_cols!r} if c in df.columns]")
        lines.append("    df = df.drop(columns=cols_to_drop)")
        lines.append("    if reference_df is None:")
        lines.append("        _ref = df")
        lines.append("    else:")
        lines.append("        _ref = _ref.drop(columns=[c for c in cols_to_drop if c in _ref.columns])")
        lines.append("")

    # Step 5: Restore synthetic spikes + add missingness indicator flags
    active_spikes = [c for c in spike_cols if c not in drop_set and c != target_col]
    active_mar = [
        c
        for c in mar_cols
        if c not in drop_set
        and c not in active_spikes
        and c not in datetime_cols
        and c != target_col
    ]
    if active_spikes or active_mar:
        lines.append(
            "    # 5. Restore synthetic imputation spikes to NaN and add missingness indicator flags"
        )
        for col in active_spikes:
            lines.append(f"    if {col!r} in df.columns:")
            lines.append(f"        _vals = pd.to_numeric(df[{col!r}], errors='coerce')")
            lines.append(
                f"        _ref_vals = _vals if (reference_df is None or {col!r} not in _ref.columns) else pd.to_numeric(_ref[{col!r}], errors='coerce')"
            )
            lines.append("        _mode = _ref_vals.mode()")
            lines.append("        if len(_mode) > 0:")
            lines.append("            _spike_val = float(_mode.iloc[0])")
            lines.append(
                f"            df[{f'{col}_was_imputed'!r}] = (_vals == _spike_val).astype('int64')"
            )
            lines.append(f"            df.loc[_vals == _spike_val, {col!r}] = np.nan")
            lines.append("            if reference_df is not None:")
            lines.append(f"                _ref.loc[_ref_vals == _spike_val, {col!r}] = np.nan")
        for col in active_mar:
            lines.append(f"    if {col!r} in df.columns:")
            lines.append(
                f"        df[{f'{col}_is_missing'!r}] = df[{col!r}].isna().astype('int64')"
            )
        lines.append("")

    # Step 6: Winsorize IQR outliers ([1st, 99th] percentile on _ref) & reset index
    active_outliers = [
        c for c in outlier_cols if c not in drop_set and c != target_col
    ]
    lines.append(
        "    # 6. Winsorize univariate IQR outliers (1st-99th percentile on _ref) and reset index"
    )
    for col in active_outliers:
        lines.append(f"    if {col!r} in df.columns:")
        lines.append(f"        _s = pd.to_numeric(df[{col!r}], errors='coerce')")
        lines.append("        _uniq_vals = set(_s.dropna().unique().tolist())")
        lines.append("        if not _uniq_vals.issubset({0, 1, 0.0, 1.0}):")
        lines.append(
            f"            _r = _s if (reference_df is None or {col!r} not in _ref.columns) else pd.to_numeric(_ref[{col!r}], errors='coerce')"
        )
        lines.append("            _lo, _hi = _r.quantile([0.01, 0.99])")
        lines.append("            if pd.notna(_lo) and pd.notna(_hi):")
        lines.append(f"                df[{col!r}] = _s.clip(lower=_lo, upper=_hi)")
    lines.append("    if reference_df is None:")
    lines.append("        df = df.reset_index(drop=True)")
    lines.append("        _ref = df")
    lines.append("")

    # Step 7: Subgroup-Conditioned Imputation (M2), Rare-Category Consolidation & Zero-NaN Guarantee
    float_cols = [
        c
        for c, p in profile_map.items()
        if c not in drop_set and c != target_col and c not in datetime_cols and p.scale == "Continuous"
    ]
    int_cols = [
        c
        for c, p in profile_map.items()
        if c not in drop_set
        and c != target_col
        and c not in datetime_cols
        and (
            p.scale == "Discrete"
            or (
                p.scale in {"Nominal", "Ordinal"}
                and p.dtype.startswith(("int", "uint", "bool", "float"))
            )
        )
    ]
    cat_cols = [
        c
        for c, p in profile_map.items()
        if c not in drop_set
        and c != target_col
        and c not in float_cols
        and c not in int_cols
        and c not in datetime_cols
    ]

    valid_mar_groups: dict[str, str] = {}
    for num_col, raw_candidates in (mar_group_cols or {}).items():
        cand_list = [raw_candidates] if isinstance(raw_candidates, str) else list(raw_candidates)
        for cat_col in cand_list:
            if cat_col not in drop_set and cat_col != target_col and cat_col != num_col:
                valid_mar_groups[num_col] = cat_col
                break

    lines.append(
        "    # 7. Subgroup-conditioned M2 imputation, rare-category consolidation (<30 -> 'Other'), & zero-NaN sweep"
    )
    for col in float_cols:
        lines.append(f"    if {col!r} in df.columns:")
        lines.append(f"        _s = pd.to_numeric(df[{col!r}], errors='coerce')")
        lines.append(
            f"        _r = _s if (reference_df is None or {col!r} not in _ref.columns) else pd.to_numeric(_ref[{col!r}], errors='coerce')"
        )
        lines.append("        _med = _r.median()")
        lines.append("        _fill = 0.0 if pd.isna(_med) else float(_med)")
        grp_col = valid_mar_groups.get(col)
        if grp_col:
            lines.append(f"        if {grp_col!r} in df.columns and {grp_col!r} in _ref.columns:")
            lines.append(f"            _grp_map = _r.groupby(_ref[{grp_col!r}]).median()")
            lines.append(
                f"            _grp_keys = pd.Series(df[{grp_col!r}].to_numpy(), index=df.index)"
            )
            lines.append("            _s = _s.fillna(_grp_keys.map(_grp_map))")
        lines.append(f"        df[{col!r}] = _s.fillna(_fill).astype('float64')")

    for col in int_cols:
        lines.append(f"    if {col!r} in df.columns:")
        lines.append(f"        _s = pd.to_numeric(df[{col!r}], errors='coerce')")
        lines.append(
            f"        _r = _s if (reference_df is None or {col!r} not in _ref.columns) else pd.to_numeric(_ref[{col!r}], errors='coerce')"
        )
        lines.append("        _med = _r.median()")
        lines.append("        _fill = 0 if pd.isna(_med) else int(round(float(_med)))")
        grp_col = valid_mar_groups.get(col)
        if grp_col:
            lines.append(f"        if {grp_col!r} in df.columns and {grp_col!r} in _ref.columns:")
            lines.append(f"            _grp_map = _r.groupby(_ref[{grp_col!r}]).median()")
            lines.append(
                f"            _grp_keys = pd.Series(df[{grp_col!r}].to_numpy(), index=df.index)"
            )
            lines.append("            _s = _s.fillna(_grp_keys.map(_grp_map))")
        lines.append(f"        df[{col!r}] = _s.fillna(_fill).round().astype('int64')")

    for col in cat_cols:
        lines.append(f"    if {col!r} in df.columns:")
        lines.append(
            f"        _r_cat = df[{col!r}] if (reference_df is None or {col!r} not in _ref.columns) else _ref[{col!r}]"
        )
        if profile_map[col].scale in {"Nominal", "Ordinal"}:
            lines.append("        if len(_ref) >= 500:")
            lines.append("            _vc_cat = _r_cat.dropna().astype(str).value_counts()")
            lines.append("            _keep_cats = set(_vc_cat[_vc_cat >= 30].index.tolist())")
            lines.append("            if len(_keep_cats) > 0:")
            lines.append(f"                _non_null_cat = df[{col!r}].notna()")
            lines.append(
                f"                df.loc[_non_null_cat & ~df[{col!r}].astype(str).isin(_keep_cats), {col!r}] = 'Other'"
            )
        lines.append("        _mode = _r_cat.dropna().mode()")
        lines.append("        _fill = str(_mode.iloc[0]) if len(_mode) > 0 else 'Unknown'")
        lines.append(f"        df[{col!r}] = df[{col!r}].fillna(_fill).astype(str)")

    lines.extend(
        [
            "    for _col in df.columns:",
            "        if df[_col].isna().any():",
            "            _r_any = df[_col] if (reference_df is None or _col not in _ref.columns) else _ref[_col]",
            "            if pd.api.types.is_numeric_dtype(df[_col]):",
            "                _med = pd.to_numeric(_r_any, errors='coerce').median()",
            "                df[_col] = df[_col].fillna(0 if pd.isna(_med) else _med)",
            "            elif pd.api.types.is_datetime64_any_dtype(df[_col]):",
            "                df[_col] = df[_col].fillna(pd.Timestamp('1970-01-01'))",
            "            else:",
            "                _mode_any = _r_any.dropna().mode()",
            "                _fill_any = str(_mode_any.iloc[0]) if len(_mode_any) > 0 else 'Unknown'",
            "                df[_col] = df[_col].fillna(_fill_any).astype(str)",
            "",
            "    return df",
        ]
    )

    code = "\n".join(lines) + "\n"

    try:
        validate_remediation_ast(code)
        ast_valid = True
    except ValueError:
        ast_valid = False
        code = "def clean_dataset(df, reference_df=None):\n    return df.copy()\n"
        validate_remediation_ast(code)
    return code, ast_valid


def validate_remediation_ast(code: str) -> ast.Module:
    """Parse and security-validate a generated Python remediation script."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ValueError(f"Remediation script failed AST syntax check: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg not in ALLOWED_IMPORTS:
                    raise ValueError(f"Disallowed import in remediation script: '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            root_pkg = (node.module or "").split(".")[0]
            if root_pkg not in ALLOWED_IMPORTS:
                raise ValueError(f"Disallowed from-import in remediation script: '{node.module}'")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALL_NAMES:
                raise ValueError(f"Disallowed builtin call in remediation script: '{node.func.id}'")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTR_NAMES:
            raise ValueError(f"Disallowed dunder attribute access: '{node.attr}'")

    return tree


def _strip_allowed_imports(tree: ast.Module) -> tuple[ast.Module, dict[str, Any]]:
    """Remove validated numpy/pandas top-level import nodes so exec needs no __import__ builtin."""
    bindings: dict[str, Any] = {"np": np, "pd": pd}
    new_body: list[ast.stmt] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                root_pkg = alias.name.split(".")[0]
                target_mod = np if root_pkg == "numpy" else pd
                bindings[alias.asname or root_pkg] = target_mod
        else:
            new_body.append(stmt)
    stripped_tree = ast.Module(body=new_body, type_ignores=getattr(tree, "type_ignores", []))
    ast.fix_missing_locations(stripped_tree)
    return stripped_tree, bindings


def verify_cleaned_dataframe(
    cleaned_df: pd.DataFrame,
    source_df: pd.DataFrame | None = None,
    report: TruthReport | None = None,
    target_col: str | None = None,
    is_holdout: bool = False,
) -> None:
    """Hard post-condition self-verification gate before returning any cleaned dataset."""
    na_counts = cleaned_df.isna().sum()
    if int(na_counts.sum()) > 0:
        bad_nulls = {str(k): int(v) for k, v in na_counts[na_counts > 0].items()}
        raise RuntimeError(f"Runtime self-verification failed: residual NaNs found in {bad_nulls}")

    if source_df is not None and not is_holdout:
        raw_dupes = int(source_df.duplicated().sum())
        if raw_dupes > 0 and len(cleaned_df) > (len(source_df) - raw_dupes):
            raise RuntimeError(
                f"Runtime self-verification failed: {raw_dupes} exact duplicate rows were not removed."
            )

    if report is not None:
        forbidden: list[str] = []
        for col_prof in report.columns:
            if col_prof.name == target_col:
                continue
            if col_prof.is_id_excluded or col_prof.is_constant_or_sparse or col_prof.pii_types:
                forbidden.append(col_prof.name)
        for card in report.trap_cards:
            if card.module_id == "M4":
                for leak in card.evidence.get("target_leakage", []):
                    lcol = str(leak["column"])
                    if lcol != target_col:
                        forbidden.extend([lcol, f"{lcol}_is_missing", f"{lcol}_was_imputed"])
        surviving_bad = [c for c in dict.fromkeys(forbidden) if c in cleaned_df.columns]
        if surviving_bad:
            raise RuntimeError(
                f"Runtime self-verification failed: toxic/leaking/PII columns survived cleanup: {surviving_bad}"
            )

    if len(cleaned_df) >= 20:
        num_feats = [
            c
            for c in cleaned_df.columns
            if c != target_col
            and not str(c).endswith(("_is_missing", "_was_imputed"))
            and pd.api.types.is_numeric_dtype(cleaned_df[c])
            and not pd.api.types.is_bool_dtype(cleaned_df[c])
        ]
        # Verify no surviving non-date numeric feature collapsed to Constant (exclude _year for single-year spans)
        for col in num_feats:
            if not str(col).endswith("_year") and cleaned_df[col].nunique(dropna=True) <= 1:
                raise RuntimeError(
                    f"Runtime self-verification failed: constant column '{col}' survived cleanup."
                )
        non_const_num = [c for c in num_feats if float(cleaned_df[c].std() or 0.0) > 1e-12]
        if len(non_const_num) >= 2:
            corr_mat = cleaned_df[non_const_num].corr().abs()
            for idx_a, col_a in enumerate(non_const_num):
                for col_b in non_const_num[idx_a + 1 :]:
                    r_val = corr_mat.loc[col_a, col_b]
                    if pd.notna(r_val) and float(r_val) > 0.985:
                        raise RuntimeError(
                            f"Runtime self-verification failed: collinear pair ('{col_a}', '{col_b}') has |r|={float(r_val):.4f} > 0.985."
                        )

    if target_col and source_df is not None and target_col in source_df.columns:
        if target_col not in cleaned_df.columns:
            raise RuntimeError(
                f"Runtime self-verification failed: target column '{target_col}' was unexpectedly dropped."
            )
        src_is_num = pd.api.types.is_numeric_dtype(source_df[target_col])
        dst_is_num = pd.api.types.is_numeric_dtype(cleaned_df[target_col])
        if src_is_num != dst_is_num:
            raise RuntimeError(
                f"Runtime self-verification failed: target column '{target_col}' dtype compatibility changed."
            )
        src_classes = set(source_df[target_col].dropna().unique().tolist())
        dst_classes = set(cleaned_df[target_col].unique().tolist())
        if len(src_classes) <= 20 and not dst_classes.issubset(src_classes):
            raise RuntimeError(
                f"Runtime self-verification failed: target column '{target_col}' classes altered ({dst_classes} vs {src_classes})."
            )


def apply_remediation_code(
    df: pd.DataFrame,
    code: str,
    target_col: str | None = None,
    report: TruthReport | None = None,
    reference_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Execute AST-validated clean_dataset(df, reference_df) inside SAFE_BUILTINS and verify post-conditions."""
    tree = validate_remediation_ast(code)
    stripped_tree, mod_bindings = _strip_allowed_imports(tree)
    compiled = compile(stripped_tree, filename="<veristat_remediation>", mode="exec")

    exec_globals: dict[str, Any] = {"__builtins__": SAFE_BUILTINS, **mod_bindings}
    local_ns: dict[str, Any] = {}
    exec(compiled, exec_globals, local_ns)  # noqa: S102

    clean_fn = local_ns.get("clean_dataset")
    if not callable(clean_fn):
        raise ValueError("Remediation script did not define a callable 'clean_dataset' function.")

    cleaned = clean_fn(df, reference_df=reference_df)
    if not isinstance(cleaned, pd.DataFrame):
        raise ValueError("Remediation function 'clean_dataset' must return a pandas DataFrame.")

    verify_cleaned_dataframe(
        cleaned,
        source_df=df,
        report=report,
        target_col=target_col,
        is_holdout=(reference_df is not None),
    )
    return cleaned
