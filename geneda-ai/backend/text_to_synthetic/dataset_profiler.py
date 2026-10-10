import pandas as pd
import numpy as np
import logging
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

class DatasetProfiler:
    """
    Profiles a reference dataset to extract high-fidelity distributions,
    relationships, missingness, and cardinality.
    Used before Qwen planner to provide statistical context if needed,
    or just to validate the dataset.
    """
    
    def __init__(self, max_categories: int = 100):
        self.max_categories = max_categories

    def profile(self, df: pd.DataFrame) -> Dict[str, Any]:
        logger.info(f"[TEXT-SYNTHETIC][PROFILER] Profiling dataset with {df.shape[0]} rows and {df.shape[1]} columns.")
        profile = {
            "row_count": len(df),
            "columns": [],
            "correlations": {},
            "missingness": {}
        }
        
        # Profile columns
        for col in df.columns:
            col_info = {
                "name": col,
                "dtype": str(df[col].dtype),
                "unique_count": df[col].nunique(),
                "missing_count": int(df[col].isnull().sum()),
                "missing_rate": float(df[col].isnull().sum() / len(df))
            }
            profile["missingness"][col] = col_info["missing_rate"]
            
            if pd.api.types.is_numeric_dtype(df[col]):
                col_info["min"] = float(df[col].min()) if not df[col].isnull().all() else None
                col_info["max"] = float(df[col].max()) if not df[col].isnull().all() else None
                col_info["mean"] = float(df[col].mean()) if not df[col].isnull().all() else None
                col_info["std"] = float(df[col].std()) if not df[col].isnull().all() else None
            elif pd.api.types.is_categorical_dtype(df[col]) or pd.api.types.is_object_dtype(df[col]):
                if col_info["unique_count"] <= self.max_categories:
                    # Capture distribution
                    counts = df[col].value_counts(normalize=True).to_dict()
                    col_info["distribution"] = counts
            
            profile["columns"].append(col_info)
            
        # Pearson correlation for numerics
        numeric_df = df.select_dtypes(include=[np.number])
        if not numeric_df.empty and numeric_df.shape[1] > 1:
            corr_matrix = numeric_df.corr().to_dict()
            profile["correlations"] = corr_matrix
            
        return profile
