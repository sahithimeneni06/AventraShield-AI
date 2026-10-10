import pandas as pd
import logging
from typing import Dict, Any, Optional
from .generator import SyntheticGenerator

logger = logging.getLogger(__name__)

class RealTabFormerGenerator(SyntheticGenerator):
    def __init__(self):
        self.model = None
        
    def _initialize(self):
        if self.model is None:
            try:
                from realtabformer import REaLTabFormer
                self.model = REaLTabFormer(
                    model_type="tabular",
                    epochs=3,
                    batch_size=2
                )
                logger.info("[TEXT-SYNTHETIC][REALTABFORMER] Initialized REaLTabFormer model.")
            except ImportError:
                logger.error("[TEXT-SYNTHETIC][REALTABFORMER] realtabformer package not installed!")
                raise ImportError("realtabformer is not installed. Please install it to use RealTabFormerGenerator.")

    def fit(self, reference_df: pd.DataFrame, schema: Optional[Dict[str, Any]] = None):
        self._initialize()
        logger.info(f"[TEXT-SYNTHETIC][REALTABFORMER] Fitting model on {len(reference_df)} rows.")
        self.model.fit(reference_df)
        logger.info("[TEXT-SYNTHETIC][REALTABFORMER] Fitting complete.")

    def generate(self, row_count: int) -> pd.DataFrame:
        self._initialize()
        if self.model is None or not hasattr(self.model, 'vocab'):
            raise RuntimeError("Model must be fitted before generating data.")
        logger.info(f"[TEXT-SYNTHETIC][REALTABFORMER] Generating {row_count} rows.")
        df = self.model.sample(n_samples=row_count)
        return df

    def generate_conditioned(self, conditions: Dict[str, Any], row_count: int) -> pd.DataFrame:
        raise NotImplementedError("Conditioned generation is not fully supported in REaLTabFormer wrapper yet.")

    def save(self, path: str):
        if self.model:
            self.model.save(path)
            logger.info(f"[TEXT-SYNTHETIC][REALTABFORMER] Model saved to {path}")

    def load(self, path: str):
        self._initialize()
        self.model = self.model.load(path)
        logger.info(f"[TEXT-SYNTHETIC][REALTABFORMER] Model loaded from {path}")
