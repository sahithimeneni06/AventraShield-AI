"""
Aventra Shield - Financial Preprocessing, Representation & Non-Leakage Splitting Engine
Module: geneda-ai.backend.geneda.ingestion.financial_preprocessor

This module implements scale-invariant financial representation, chronological non-leakage
splitting, sliding-window dataset construction for Qwen LLM fine-tuning, and deterministic
OHLCV reconstruction.
"""

import os
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Union
import numpy as np
import pandas as pd


def load_and_validate_raw_data(filepath: Union[str, Path]) -> pd.DataFrame:
    """Load raw stock CSV, sort chronologically, and validate initial structure."""
    filepath = Path(filepath).resolve()
    if not filepath.exists():
        raise FileNotFoundError(f"Raw data file not found: {filepath}")

    df = pd.read_csv(filepath)
    date_col = "Date" if "Date" in df.columns else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)

    # Standardize column naming if necessary
    required = ["Open", "High", "Low", "Close", "Volume"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required financial column: {col}")

    return df


def split_chronological(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Split time-series strictly chronologically to eliminate future-data leakage.
    Train: Earlier period (70%)
    Val: Middle period (15%)
    Test: Latest held-out period (15%)
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5, "Ratios must sum to 1.0"
    n_total = len(df)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_df = df.iloc[:n_train].copy().reset_index(drop=True)
    val_df = df.iloc[n_train : n_train + n_val].copy().reset_index(drop=True)
    test_df = df.iloc[n_train + n_val :].copy().reset_index(drop=True)

    # Strict non-leakage verification
    date_col = "Date"
    train_max_date = train_df[date_col].max()
    val_min_date = val_df[date_col].min()
    val_max_date = val_df[date_col].max()
    test_min_date = test_df[date_col].min()

    assert train_max_date < val_min_date, f"Leakage detected: Train max ({train_max_date}) >= Val min ({val_min_date})"
    assert val_max_date < test_min_date, f"Leakage detected: Val max ({val_max_date}) >= Test min ({test_min_date})"

    split_metadata = {
        "total_rows": n_total,
        "train": {
            "rows": len(train_df),
            "pct": round(len(train_df) / n_total * 100, 2),
            "start_date": str(train_df[date_col].min().date()),
            "end_date": str(train_df[date_col].max().date()),
        },
        "validation": {
            "rows": len(val_df),
            "pct": round(len(val_df) / n_total * 100, 2),
            "start_date": str(val_df[date_col].min().date()),
            "end_date": str(val_df[date_col].max().date()),
        },
        "test": {
            "rows": len(test_df),
            "pct": round(len(test_df) / n_total * 100, 2),
            "start_date": str(test_df[date_col].min().date()),
            "end_date": str(test_df[date_col].max().date()),
        },
        "leakage_test_passed": True,
    }

    return train_df, val_df, test_df, split_metadata


def compute_relative_financial_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute stationary, scale-invariant relative dynamics per bar.
    This resolves the 40-year price-scale growth and split artifact issue.
    """
    out = df.copy()

    # Previous close for overnight gap
    prev_close = out["Close"].shift(1)
    # First row fallback
    prev_close.iloc[0] = out["Open"].iloc[0]

    # Overnight gap return
    out["o_ret"] = ((out["Open"] - prev_close) / prev_close).round(5)
    # Intraday High excursion from Open (>= 0)
    out["h_ret"] = ((out["High"] - out["Open"]) / out["Open"]).round(5)
    # Intraday Low excursion from Open (<= 0)
    out["l_ret"] = ((out["Low"] - out["Open"]) / out["Open"]).round(5)
    # Intraday Close excursion from Open
    out["c_ret"] = ((out["Close"] - out["Open"]) / out["Open"]).round(5)

    # Volume normalized by 20-day rolling median/SMA baseline
    vol_sma20 = out["Volume"].rolling(window=20, min_periods=1).median()
    out["v_ratio"] = (out["Volume"] / vol_sma20.clip(lower=1.0)).round(4)
    out["vol_sma20"] = vol_sma20

    return out


def reconstruct_ohlcv_from_relative(
    anchor_close: float,
    anchor_vol_sma: float,
    relative_records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Deterministic mathematical reconstruction of absolute OHLCV bars from
    relative return tokens, with guaranteed OHLC invariant enforcement.
    """
    reconstructed = []
    current_prev_close = float(anchor_close)

    for rec in relative_records:
        o_ret = float(rec.get("o_ret", 0.0))
        h_ret = float(rec.get("h_ret", 0.0))
        l_ret = float(rec.get("l_ret", 0.0))
        c_ret = float(rec.get("c_ret", 0.0))
        v_ratio = float(rec.get("v_ratio", 1.0))

        # Reconstruct Open from previous Close
        open_price = current_prev_close * (1.0 + o_ret)
        if open_price <= 0:
            open_price = max(current_prev_close * 0.99, 0.01)

        # Intraday excursions
        close_price = open_price * (1.0 + c_ret)
        high_price = open_price * (1.0 + max(h_ret, 0.0, c_ret))
        low_price = open_price * (1.0 + min(l_ret, 0.0, c_ret))

        # Enforce OHLC constraints deterministically
        high_price = max(high_price, open_price, close_price)
        low_price = min(low_price, open_price, close_price)
        if low_price <= 0:
            low_price = open_price * 0.99
            high_price = max(high_price, open_price, close_price)

        volume = max(0, int(round(anchor_vol_sma * max(0.01, v_ratio))))

        bar = {
            "day": rec.get("day", len(reconstructed) + 1),
            "date": rec.get("date", None),
            "Open": round(open_price, 4),
            "High": round(high_price, 4),
            "Low": round(low_price, 4),
            "Close": round(close_price, 4),
            "Volume": volume,
        }
        reconstructed.append(bar)
        current_prev_close = close_price

    return reconstructed


def construct_sliding_windows(
    df: pd.DataFrame,
    context_size: int = 20,
    target_size: int = 5,
    stride: int = 1,
    ticker: str = "AAPL",
) -> List[Dict[str, Any]]:
    """
    Create structured instruction-tuning examples from sliding windows.
    Each example contains:
    - Context: T-20 to T-1 relative dynamics + Anchor State
    - Target: T to T+5 relative records (the ground truth continuation)
    """
    df_rel = compute_relative_financial_features(df)
    total_len = len(df_rel)
    window_total = context_size + target_size
    examples = []

    for i in range(0, total_len - window_total + 1, stride):
        ctx_df = df_rel.iloc[i : i + context_size]
        tgt_df = df_rel.iloc[i + context_size : i + window_total]

        anchor_date = str(ctx_df["Date"].iloc[-1].date())
        anchor_close = float(ctx_df["Close"].iloc[-1])
        anchor_vol_sma = float(ctx_df["vol_sma20"].iloc[-1])

        # Format context records
        ctx_records = []
        for idx, row in enumerate(ctx_df.itertuples()):
            ctx_records.append({
                "t": -(context_size - idx),
                "o_ret": float(row.o_ret),
                "h_ret": float(row.h_ret),
                "l_ret": float(row.l_ret),
                "c_ret": float(row.c_ret),
                "v_ratio": float(row.v_ratio),
            })

        # Format target records
        tgt_records = []
        for idx, row in enumerate(tgt_df.itertuples()):
            tgt_records.append({
                "day": idx + 1,
                "o_ret": float(row.o_ret),
                "h_ret": float(row.h_ret),
                "l_ret": float(row.l_ret),
                "c_ret": float(row.c_ret),
                "v_ratio": float(row.v_ratio),
            })

        # Structured prompt format for Qwen Fine-Tuning
        system_prompt = (
            "You are Aventra Shield's high-fidelity financial synthetic data engine. "
            "Given historical scale-invariant market dynamics and an anchor state, "
            "generate the realistic next-step sequence of valid financial records in JSON format."
        )

        user_content = {
            "task": "generate_synthetic_continuation",
            "ticker": ticker,
            "anchor": {
                "date": anchor_date,
                "last_close": round(anchor_close, 4),
                "vol_baseline": round(anchor_vol_sma, 0),
            },
            "context_window_length": context_size,
            "target_window_length": target_size,
            "recent_context": ctx_records,
        }

        assistant_content = {
            "ticker": ticker,
            "target_continuation": tgt_records,
        }

        tgt_ohlcv = []
        for row in tgt_df.itertuples():
            tgt_ohlcv.append({
                "Date": str(row.Date.date()) if hasattr(row.Date, "date") else str(row.Date),
                "Open": float(row.Open),
                "High": float(row.High),
                "Low": float(row.Low),
                "Close": float(row.Close),
                "Volume": int(row.Volume),
            })

        example = {
            "id": f"{ticker}_{i:06d}",
            "anchor_date": anchor_date,
            "anchor_close": anchor_close,
            "anchor_vol_sma": anchor_vol_sma,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_content, separators=(",", ":"))},
                {"role": "assistant", "content": json.dumps(assistant_content, separators=(",", ":"))},
            ],
            "raw_context_dates": [str(d.date()) if hasattr(d, "date") else str(d) for d in ctx_df["Date"]],
            "raw_target_dates": [str(d.date()) if hasattr(d, "date") else str(d) for d in tgt_df["Date"]],
            "target_ground_truth_ohlcv": tgt_ohlcv,
        }
        examples.append(example)

    return examples


def save_jsonl(data: List[Dict[str, Any]], filepath: Union[str, Path]) -> None:
    """Save dataset examples in JSONL format."""
    filepath = Path(filepath).resolve()
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")
