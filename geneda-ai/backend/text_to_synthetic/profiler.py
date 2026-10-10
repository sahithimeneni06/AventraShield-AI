import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
import logging

logger = logging.getLogger(__name__)

class DatasetProfile:
    def __init__(self, df: pd.DataFrame, dataset_name: str = "reference"):
        self.dataset_name = dataset_name
        self.row_count = len(df)
        self.columns = list(df.columns)
        self.dtypes = {col: str(df[col].dtype) for col in self.columns}
        self.missingness = self._compute_missingness(df)
        self.cardinality = self._compute_cardinality(df)
        self.numeric_stats = self._compute_numeric_stats(df)
        self.categorical_stats = self._compute_categorical_stats(df)
        self.temporal_stats = self._compute_temporal_stats(df)

    def _compute_missingness(self, df: pd.DataFrame) -> Dict[str, float]:
        return (df.isnull().sum() / len(df)).to_dict()

    def _compute_cardinality(self, df: pd.DataFrame) -> Dict[str, int]:
        return {col: df[col].nunique(dropna=False) for col in df.columns}

    def _compute_numeric_stats(self, df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        stats = {}
        for col in df.select_dtypes(include=[np.number]).columns:
            series = df[col].dropna()
            if len(series) > 0:
                stats[col] = {
                    "min": float(series.min()),
                    "max": float(series.max()),
                    "mean": float(series.mean()),
                    "std": float(series.std()) if len(series) > 1 else 0.0,
                    "p25": float(series.quantile(0.25)),
                    "p50": float(series.median()),
                    "p75": float(series.quantile(0.75)),
                    "p90": float(series.quantile(0.90)),
                    "p95": float(series.quantile(0.95)),
                    "p99": float(series.quantile(0.99))
                }
        return stats

    def _compute_categorical_stats(self, df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        stats = {}
        for col in df.select_dtypes(exclude=[np.number, 'datetime64']).columns:
            series = df[col].dropna()
            if len(series) > 0:
                value_counts = series.value_counts(normalize=True).to_dict()
                # To keep it manageable, keep top 100
                top_counts = {str(k): float(v) for k, v in list(value_counts.items())[:100]}
                stats[col] = top_counts
        return stats

    def _compute_temporal_stats(self, df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        stats = {}
        for col in df.select_dtypes(include=['datetime64']).columns:
            series = df[col].dropna()
            if len(series) > 0:
                stats[col] = {
                    "min": series.min().isoformat(),
                    "max": series.max().isoformat()
                }
        return stats

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "row_count": self.row_count,
            "columns": self.columns,
            "dtypes": self.dtypes,
            "missingness": self.missingness,
            "cardinality": self.cardinality,
            "numeric_stats": self.numeric_stats,
            "categorical_stats": self.categorical_stats,
            "temporal_stats": self.temporal_stats
        }

class ReferenceProfiler:
    @staticmethod
    def profile(df: pd.DataFrame, name: str = "reference") -> DatasetProfile:
        logger.info(f"[PROFILER] Profiling dataset '{name}' with {len(df)} rows and {len(df.columns)} columns.")
        return DatasetProfile(df, name)
