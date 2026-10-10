"""
Aventra Shield - Financial Dataset Discovery and Audit Engine
Module: geneda-ai.backend.geneda.profiling.financial_audit

This module performs deterministic, non-destructive exploratory data analysis,
integrity audits, financial constraint validation, and manifest generation
for tabular/financial time-series datasets.
"""

import os
import json
import hashlib
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
import numpy as np
import pandas as pd


def compute_file_hash(filepath: Union[str, Path]) -> str:
    """Compute SHA-256 hash of a file for immutability verification."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            sha256.update(chunk)
    return sha256.hexdigest()


def audit_financial_dataset(filepath: Union[str, Path]) -> Dict[str, Any]:
    """
    Perform a complete, rigorous statistical and domain integrity audit
    on a financial CSV dataset without modifying the source file.
    """
    filepath = Path(filepath).resolve()
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset file not found at: {filepath}")

    file_size_bytes = filepath.stat().st_size
    file_size_mb = file_size_bytes / (1024 * 1024)
    file_sha256 = compute_file_hash(filepath)

    # Load raw dataframe
    df = pd.read_csv(filepath)
    row_count, col_count = df.shape
    memory_usage_mb = float(df.memory_usage(deep=True).sum()) / (1024 * 1024)

    # 1. Schema & Missing Values
    columns_info = {}
    missing_total = int(df.isnull().sum().sum())
    missing_by_col = {}

    for col in df.columns:
        series = df[col]
        n_missing = int(series.isnull().sum())
        missing_pct = (n_missing / row_count * 100) if row_count > 0 else 0.0
        missing_by_col[col] = {"count": n_missing, "percentage": round(missing_pct, 4)}
        columns_info[col] = {
            "name": col,
            "pandas_dtype": str(series.dtype),
            "missing_count": n_missing,
            "missing_percentage": round(missing_pct, 4),
            "unique_count": int(series.nunique(dropna=True)),
        }

    # 2. Duplicate Checks
    exact_duplicates = int(df.duplicated().sum())

    # 3. Temporal / Date Audit
    date_col = None
    for candidate in ["Date", "date", "timestamp", "Timestamp", "datetime", "Datetime"]:
        if candidate in df.columns:
            date_col = candidate
            break

    temporal_audit = {}
    if date_col:
        date_series = pd.to_datetime(df[date_col], errors="coerce")
        invalid_dates = int(date_series.isnull().sum() - df[date_col].isnull().sum())
        date_duplicates = int(df[date_col].duplicated().sum())
        
        # Check chronological ordering
        is_sorted_asc = bool(date_series.is_monotonic_increasing)
        is_strictly_increasing = bool((date_series.diff().dt.total_seconds().dropna() > 0).all())

        min_date = str(date_series.min().date()) if not pd.isna(date_series.min()) else None
        max_date = str(date_series.max().date()) if not pd.isna(date_series.max()) else None
        total_span_days = int((date_series.max() - date_series.min()).days) if min_date and max_date else None

        temporal_audit = {
            "date_column": date_col,
            "min_date": min_date,
            "max_date": max_date,
            "total_span_days": total_span_days,
            "invalid_date_count": invalid_dates,
            "duplicate_dates_count": date_duplicates,
            "is_chronologically_sorted": is_sorted_asc,
            "is_strictly_increasing": is_strictly_increasing,
        }

    # 4. Numerical Profiling
    numerical_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    numerical_stats = {}

    for col in numerical_cols:
        s = df[col].dropna()
        if len(s) == 0:
            continue
        
        q01, q05, q25, q50, q75, q95, q99 = [
            float(np.quantile(s, q)) for q in [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
        ]
        zeros = int((s == 0).sum())
        negatives = int((s < 0).sum())
        infinites = int(np.isinf(s).sum())
        std_val = float(s.std()) if len(s) > 1 else 0.0
        skew_val = float(s.skew()) if len(s) > 2 else 0.0
        kurt_val = float(s.kurtosis()) if len(s) > 3 else 0.0

        numerical_stats[col] = {
            "min": float(s.min()),
            "max": float(s.max()),
            "mean": float(s.mean()),
            "median": float(s.median()),
            "std": std_val,
            "skewness": skew_val,
            "kurtosis": kurt_val,
            "quantiles": {
                "p01": q01, "p05": q05, "p25": q25, "p50": q50,
                "p75": q75, "p95": q95, "p99": q99
            },
            "zero_count": zeros,
            "negative_count": negatives,
            "infinite_count": infinites,
        }

    # 5. OHLC Integrity Checks
    ohlc_cols = {"open": None, "high": None, "low": None, "close": None, "volume": None}
    for c in df.columns:
        c_lower = c.lower().replace(" ", "").replace("_", "")
        if c_lower in ["open"]:
            ohlc_cols["open"] = c
        elif c_lower in ["high"]:
            ohlc_cols["high"] = c
        elif c_lower in ["low"]:
            ohlc_cols["low"] = c
        elif c_lower in ["close"]:
            ohlc_cols["close"] = c
        elif c_lower in ["volume", "vol"]:
            ohlc_cols["volume"] = c

    ohlc_audit = {"has_standard_ohlc": False, "violations": {}}
    if all([ohlc_cols["open"], ohlc_cols["high"], ohlc_cols["low"], ohlc_cols["close"]]):
        O = df[ohlc_cols["open"]]
        H = df[ohlc_cols["high"]]
        L = df[ohlc_cols["low"]]
        C = df[ohlc_cols["close"]]

        # Financial invariants:
        # 1. Low <= Open
        # 2. Low <= Close
        # 3. High >= Open
        # 4. High >= Close
        # 5. Low <= High
        # 6. Prices > 0
        v_low_gt_open = int((L > O).sum())
        v_low_gt_close = int((L > C).sum())
        v_high_lt_open = int((H < O).sum())
        v_high_lt_close = int((H < C).sum())
        v_low_gt_high = int((L > H).sum())
        v_non_positive_prices = int(((O <= 0) | (H <= 0) | (L <= 0) | (C <= 0)).sum())

        v_negative_volume = 0
        if ohlc_cols["volume"]:
            v_negative_volume = int((df[ohlc_cols["volume"]] < 0).sum())

        total_violations = (
            v_low_gt_open + v_low_gt_close + v_high_lt_open +
            v_high_lt_close + v_low_gt_high + v_non_positive_prices + v_negative_volume
        )

        ohlc_audit = {
            "has_standard_ohlc": True,
            "detected_columns": ohlc_cols,
            "total_constraint_violations": total_violations,
            "violations": {
                "low_greater_than_open": v_low_gt_open,
                "low_greater_than_close": v_low_gt_close,
                "high_less_than_open": v_high_lt_open,
                "high_less_than_close": v_high_lt_close,
                "low_greater_than_high": v_low_gt_high,
                "non_positive_prices": v_non_positive_prices,
                "negative_volume": v_negative_volume,
            },
            "validity_percentage": round((1.0 - (total_violations / (row_count * 6))) * 100, 4) if row_count > 0 else 100.0,
        }

    # 6. In-memory Financial Feature Profiling (Derived without modifying raw data)
    financial_metrics = {}
    if ohlc_cols["close"] and date_col:
        # Sort by date for proper time-series calculations
        df_sorted = df.copy()
        df_sorted["_dt"] = pd.to_datetime(df_sorted[date_col])
        df_sorted = df_sorted.sort_values("_dt").reset_index(drop=True)

        close_s = df_sorted[ohlc_cols["close"]]
        daily_return = close_s.pct_change().dropna()
        log_return = np.log(close_s / close_s.shift(1)).dropna()

        hl_range = (df_sorted[ohlc_cols["high"]] - df_sorted[ohlc_cols["low"]])
        hl_range_pct = (hl_range / df_sorted[ohlc_cols["open"]]).dropna()

        oc_range = (df_sorted[ohlc_cols["close"]] - df_sorted[ohlc_cols["open"]]).abs()
        oc_range_pct = (oc_range / df_sorted[ohlc_cols["open"]]).dropna()

        # 20-day rolling volatility (annualized)
        rolling_20d_vol = (log_return.rolling(window=20).std() * np.sqrt(252)).dropna()

        financial_metrics = {
            "daily_return": {
                "mean": float(daily_return.mean()),
                "median": float(daily_return.median()),
                "std": float(daily_return.std()),
                "min": float(daily_return.min()),
                "max": float(daily_return.max()),
                "skewness": float(daily_return.skew()),
                "kurtosis": float(daily_return.kurtosis()),
            },
            "log_return": {
                "mean": float(log_return.mean()),
                "std": float(log_return.std()),
                "min": float(log_return.min()),
                "max": float(log_return.max()),
            },
            "intraday_hl_spread_pct": {
                "mean": float(hl_range_pct.mean()),
                "median": float(hl_range_pct.median()),
                "max": float(hl_range_pct.max()),
            },
            "intraday_oc_spread_pct": {
                "mean": float(oc_range_pct.mean()),
                "median": float(oc_range_pct.median()),
                "max": float(oc_range_pct.max()),
            },
            "annualized_20d_volatility": {
                "mean": float(rolling_20d_vol.mean()) if len(rolling_20d_vol) > 0 else 0.0,
                "median": float(rolling_20d_vol.median()) if len(rolling_20d_vol) > 0 else 0.0,
                "min": float(rolling_20d_vol.min()) if len(rolling_20d_vol) > 0 else 0.0,
                "max": float(rolling_20d_vol.max()) if len(rolling_20d_vol) > 0 else 0.0,
                "latest": float(rolling_20d_vol.iloc[-1]) if len(rolling_20d_vol) > 0 else 0.0,
            }
        }

        if ohlc_cols["volume"]:
            vol_s = df_sorted[ohlc_cols["volume"]]
            vol_change = vol_s.pct_change().dropna()
            # filter infinite pct change in case volume was 0
            vol_change_clean = vol_change[~np.isinf(vol_change)]
            financial_metrics["volume_change"] = {
                "mean": float(vol_change_clean.mean()) if len(vol_change_clean) > 0 else 0.0,
                "median": float(vol_change_clean.median()) if len(vol_change_clean) > 0 else 0.0,
                "std": float(vol_change_clean.std()) if len(vol_change_clean) > 0 else 0.0,
            }

    # 7. Outlier & Data Quality Anomaly Detection
    quality_concerns = []
    if exact_duplicates > 0:
        quality_concerns.append(f"Found {exact_duplicates} exact duplicate rows.")
    if temporal_audit.get("duplicate_dates_count", 0) > 0:
        quality_concerns.append(f"Found {temporal_audit['duplicate_dates_count']} duplicate dates in primary key.")
    if not temporal_audit.get("is_chronologically_sorted", True):
        quality_concerns.append("Dataset is not strictly sorted in chronological order.")
    if ohlc_audit.get("total_constraint_violations", 0) > 0:
        quality_concerns.append(f"Found {ohlc_audit['total_constraint_violations']} OHLC domain invariant violations.")
    if missing_total > 0:
        quality_concerns.append(f"Found {missing_total} missing values across columns.")

    # Check for extreme single-day returns (> 30% or < -30%)
    if financial_metrics and "daily_return" in financial_metrics:
        ret_min = financial_metrics["daily_return"]["min"]
        ret_max = financial_metrics["daily_return"]["max"]
        if ret_min < -0.30 or ret_max > 0.30:
            quality_concerns.append(
                f"Extreme single-day return jumps detected (Min: {ret_min*100:.2f}%, Max: {ret_max*100:.2f}%). Check for stock splits or market anomalies."
            )

    return {
        "file_name": filepath.name,
        "file_path": str(filepath),
        "file_size_bytes": file_size_bytes,
        "file_size_mb": round(file_size_mb, 4),
        "file_sha256": file_sha256,
        "row_count": row_count,
        "column_count": col_count,
        "memory_usage_mb": round(memory_usage_mb, 4),
        "columns": columns_info,
        "missing_summary": {
            "total_missing": missing_total,
            "by_column": missing_by_col,
        },
        "duplicate_summary": {
            "exact_row_duplicates": exact_duplicates,
        },
        "temporal_audit": temporal_audit,
        "numerical_stats": numerical_stats,
        "ohlc_audit": ohlc_audit,
        "derived_financial_metrics": financial_metrics,
        "quality_concerns": quality_concerns,
    }


def audit_collection(file_paths: List[Union[str, Path]]) -> Dict[str, Any]:
    """Audit a list of dataset files and compare schemas."""
    results = {}
    schemas = {}
    for p in file_paths:
        res = audit_financial_dataset(p)
        results[res["file_name"]] = res
        cols = tuple(res["columns"].keys())
        schemas.setdefault(cols, []).append(res["file_name"])

    return {
        "total_files_audited": len(results),
        "distinct_schemas_count": len(schemas),
        "schema_groupings": {str(k): v for k, v in schemas.items()},
        "datasets": results,
    }


def save_manifest(audit_data: Dict[str, Any], output_path: Union[str, Path]) -> None:
    """Save machine-readable manifest JSON."""
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(audit_data, f, indent=2)


def generate_markdown_report(audit_dict: Dict[str, Any], output_path: Union[str, Path]) -> None:
    """Generate comprehensive human-readable Markdown audit report."""
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Single dataset vs collection
    if "datasets" in audit_dict:
        datasets = audit_dict["datasets"]
    else:
        datasets = {audit_dict["file_name"]: audit_dict}

    lines = [
        "# Aventra Shield — Financial Dataset Discovery and Audit Report",
        "",
        f"**Generated:** `2026-09-06`  ",
        f"**Audited Files Count:** `{len(datasets)}`  ",
        "",
        "---",
        "",
    ]

    for fname, data in datasets.items():
        lines.extend([
            f"## Dataset: `{fname}`",
            "",
            "### 1. File Metadata & Overview",
            f"- **File Path:** `{data['file_path']}`",
            f"- **File Size:** `{data['file_size_mb']:.4f} MB` ({data['file_size_bytes']:,} bytes)",
            f"- **SHA-256 Hash:** `{data['file_sha256']}`",
            f"- **Total Rows:** `{data['row_count']:,}`",
            f"- **Total Columns:** `{data['column_count']}`",
            f"- **Memory Footprint:** `{data['memory_usage_mb']:.4f} MB`",
            f"- **Exact Duplicate Rows:** `{data['duplicate_summary']['exact_row_duplicates']}`",
            "",
            "### 2. Temporal & Date Characteristics",
        ])

        temp = data.get("temporal_audit", {})
        if temp:
            lines.extend([
                f"- **Date Column:** `{temp.get('date_column')}`",
                f"- **Date Range:** `{temp.get('min_date')}` to `{temp.get('max_date')}` ({temp.get('total_span_days')} calendar days)",
                f"- **Chronologically Sorted (Ascending):** `{'✓ Yes' if temp.get('is_chronologically_sorted') else '✗ No'}`",
                f"- **Strictly Increasing (No duplicate dates):** `{'✓ Yes' if temp.get('is_strictly_increasing') else '✗ No'}`",
                f"- **Duplicate Dates Count:** `{temp.get('duplicate_dates_count')}`",
                f"- **Invalid / Unparseable Dates:** `{temp.get('invalid_date_count')}`",
            ])
        else:
            lines.append("- *No date/temporal column identified.*")

        lines.extend([
            "",
            "### 3. Column Schema & Missing Values",
            "",
            "| Column Name | Pandas Dtype | Missing Count | Missing % | Unique Count |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ])
        for col, col_info in data["columns"].items():
            lines.append(
                f"| `{col}` | `{col_info['pandas_dtype']}` | `{col_info['missing_count']}` | `{col_info['missing_percentage']:.2f}%` | `{col_info['unique_count']:,}` |"
            )

        lines.extend([
            "",
            "### 4. Numerical Column Statistics",
            "",
            "| Column | Min | Max | Mean | Median | Std Dev | Skewness | Kurtosis | Zeroes | Negatives |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for col, stat in data["numerical_stats"].items():
            lines.append(
                f"| `{col}` | {stat['min']:.4f} | {stat['max']:.4f} | {stat['mean']:.4f} | {stat['median']:.4f} | {stat['std']:.4f} | {stat['skewness']:.2f} | {stat['kurtosis']:.2f} | {stat['zero_count']} | {stat['negative_count']} |"
            )

        lines.extend([
            "",
            "### 5. OHLC Invariant Integrity Audit",
        ])
        ohlc = data.get("ohlc_audit", {})
        if ohlc.get("has_standard_ohlc"):
            viols = ohlc["violations"]
            lines.extend([
                f"- **Overall OHLC Validity Rate:** `{ohlc.get('validity_percentage', 100.0):.4f}%`",
                f"- **Total Invariant Violations:** `{ohlc.get('total_constraint_violations', 0)}`",
                f"  - `Low > Open`: `{viols.get('low_greater_than_open', 0)}`",
                f"  - `Low > Close`: `{viols.get('low_greater_than_close', 0)}`",
                f"  - `High < Open`: `{viols.get('high_less_than_open', 0)}`",
                f"  - `High < Close`: `{viols.get('high_less_than_close', 0)}`",
                f"  - `Low > High`: `{viols.get('low_greater_than_high', 0)}`",
                f"  - `Non-Positive Prices (<= 0)`: `{viols.get('non_positive_prices', 0)}`",
                f"  - `Negative Volume (< 0)`: `{viols.get('negative_volume', 0)}`",
            ])
        else:
            lines.append("- *Standard OHLC columns not detected.*")

        lines.extend([
            "",
            "### 6. Derived Financial Dynamics & Volatility",
        ])
        fin = data.get("derived_financial_metrics", {})
        if fin:
            dr = fin.get("daily_return", {})
            vol = fin.get("annualized_20d_volatility", {})
            hl = fin.get("intraday_hl_spread_pct", {})
            lines.extend([
                f"- **Daily Return Distribution:**",
                f"  - Mean: `{dr.get('mean', 0)*100:.4f}%` | Median: `{dr.get('median', 0)*100:.4f}%` | Std: `{dr.get('std', 0)*100:.4f}%`",
                f"  - Min Daily Return: `{dr.get('min', 0)*100:.2f}%` | Max Daily Return: `{dr.get('max', 0)*100:.2f}%`",
                f"  - Return Skewness: `{dr.get('skewness', 0):.2f}` | Kurtosis: `{dr.get('kurtosis', 0):.2f}`",
                f"- **20-Day Annualized Volatility:**",
                f"  - Mean Volatility: `{vol.get('mean', 0)*100:.2f}%` | Median: `{vol.get('median', 0)*100:.2f}%`",
                f"  - Min / Max Volatility: `{vol.get('min', 0)*100:.2f}%` / `{vol.get('max', 0)*100:.2f}%`",
                f"- **Intraday High-Low Spread (% of Open):**",
                f"  - Mean Spread: `{hl.get('mean', 0)*100:.2f}%` | Max Spread: `{hl.get('max', 0)*100:.2f}%`",
            ])

        lines.extend([
            "",
            "### 7. Quality Alerts & Observations",
        ])
        if data.get("quality_concerns"):
            for concern in data["quality_concerns"]:
                lines.append(f"- ⚠️ **Alert:** {concern}")
        else:
            lines.append("- ✅ **Clean:** No critical schema, duplicate, or domain violations identified.")

        lines.extend(["", "---", ""])

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
