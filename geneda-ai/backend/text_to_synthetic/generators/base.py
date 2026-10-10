import pandas as pd
from typing import Dict, Any, Optional
from abc import ABC, abstractmethod

class BaseCandidateGenerator(ABC):
    def __init__(self, name: str, is_deep_learning: bool = False):
        self.name = name
        self.is_deep_learning = is_deep_learning
        self.model = None

    @abstractmethod
    def fit(self, df: pd.DataFrame, profile: Any) -> None:
        """Fit the model to the reference dataset."""
        pass

    @abstractmethod
    def generate(self, row_count: int, seed: int = 42) -> pd.DataFrame:
        """Generate synthetic data."""
        pass

    def unload(self) -> None:
        """Unload the model to free VRAM if applicable."""
        if self.is_deep_learning and self.model:
            import torch
            import gc
            self.model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
