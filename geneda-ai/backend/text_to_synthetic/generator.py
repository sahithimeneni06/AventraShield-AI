from abc import ABC, abstractmethod
import pandas as pd
from typing import Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)

class SyntheticGenerator(ABC):
    """
    Authoritative interface for all text-to-synthetic tabular generators.
    """
    
    @abstractmethod
    def fit(self, reference_df: pd.DataFrame, schema: Optional[Dict[str, Any]] = None):
        """Fit the model on a reference dataframe."""
        pass
        
    @abstractmethod
    def generate(self, row_count: int) -> pd.DataFrame:
        """Generate synthetic rows."""
        pass
        
    @abstractmethod
    def generate_conditioned(self, conditions: Dict[str, Any], row_count: int) -> pd.DataFrame:
        """Generate rows based on specific conditions/schema constraints."""
        pass
        
    @abstractmethod
    def save(self, path: str):
        """Save the model/adapter."""
        pass
        
    @abstractmethod
    def load(self, path: str):
        """Load the model/adapter."""
        pass
