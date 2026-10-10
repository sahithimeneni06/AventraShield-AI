import pandas as pd
from typing import Any, Dict
import logging

from .base import BaseCandidateGenerator

logger = logging.getLogger(__name__)

class REaLTabFormerCandidate(BaseCandidateGenerator):
    def __init__(self, name: str = "REaLTabFormer"):
        super().__init__(name=name, is_deep_learning=True)

    def fit(self, df: pd.DataFrame, profile: Any = None) -> None:
        if df is None or len(df) == 0:
            raise ValueError("REFERENCE_DATA_REQUIRED: REaLTabFormer requires an actual reference dataset for training.")
            
        try:
            from realtabformer import REaLTabFormer
        except ImportError:
            raise RuntimeError("DEPENDENCY_ERROR: realtabformer is not installed. Please install via `pip install realtabformer`.")
        except Exception as e:
            raise RuntimeError(f"REALTABFORMER_INITIALIZATION_ERROR: Failed to initialize REaLTabFormer dependencies: {e}")
            
        logger.info(f"[{self.name}] Initializing REaLTabFormer.")
        
        try:
            self.model = REaLTabFormer(
                model_type="tabular",
                batch_size=8,
                epochs=3
            )
            
            logger.info(f"[{self.name}] Fitting on {len(df)} rows...")
            fit_df = df.copy()
            if len(fit_df) > 2000:
                logger.info(f"[{self.name}] Downsampling reference data from {len(fit_df)} to 2000 for fitting.")
                fit_df = fit_df.sample(n=2000, random_state=42)
                
            self.model.fit(fit_df)
            logger.info(f"[{self.name}] Fitting complete.")
        except Exception as exc:
            err_str = str(exc)
            if "out of memory" in err_str.lower() or "cuda" in err_str.lower():
                raise RuntimeError(f"REALTABFORMER_CUDA_OOM: Exceeded GPU memory: {exc}")
            raise RuntimeError(f"REALTABFORMER_TRAINING_FAILED: {exc}")

    def generate(self, row_count: int, seed: int = 42) -> pd.DataFrame:
        if not self.model:
            raise ValueError(f"[{self.name}] Model not fitted.")
            
        import torch
        if torch.cuda.is_available():
            torch.manual_seed(seed)
            
        logger.info(f"[{self.name}] Generating {row_count} rows...")
        synthetic_data = self.model.sample(n_samples=row_count)
        return synthetic_data
