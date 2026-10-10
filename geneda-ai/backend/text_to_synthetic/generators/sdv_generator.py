import pandas as pd
from typing import Any, Dict, Optional
import logging

from .base import BaseCandidateGenerator

logger = logging.getLogger(__name__)

class SDVCandidate(BaseCandidateGenerator):
    def __init__(self, name: str, synthesizer_class):
        super().__init__(name=name, is_deep_learning=name in ("CTGAN", "TVAE"))
        self.synthesizer_class = synthesizer_class

    def fit(self, df: pd.DataFrame, spec: Optional[Any] = None, profile: Any = None) -> None:
        from sdv.metadata import SingleTableMetadata
        
        # Build metadata automatically
        logger.info(f"[{self.name}] Building metadata for {len(df)} rows, {len(df.columns)} columns.")
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(df)
        
        if spec is not None:
            for col_spec in spec.schema.columns:
                col = col_spec.name
                if col not in df.columns: continue
                
                # Assign types based on spec
                if col_spec.semantic_type == "categorical":
                    metadata.update_column(col, sdtype='categorical')
                elif col_spec.semantic_type in ("integer", "float", "numeric"):
                    metadata.update_column(col, sdtype='numerical')
                elif col_spec.semantic_type in ("date", "datetime", "timestamp"):
                    metadata.update_column(col, sdtype='datetime')
                elif col_spec.semantic_type == "boolean":
                    metadata.update_column(col, sdtype='boolean')
                
                # If it's a primary key, tell SDV
                if getattr(col_spec, "is_entity_key", False):
                    # We will NOT tell SDV it is an ID unless it's unique in the reference dataset
                    if df[col].nunique() == len(df):
                        metadata.update_column(col, sdtype='id')
                        try:
                            metadata.set_primary_key(col)
                        except:
                            pass
        
        # Log metadata properties for debugging
        metadata_dict = metadata.to_dict()
        logger.info(f"[{self.name}] SDV Metadata inferred:")
        for col_name, col_meta in metadata_dict.get('columns', {}).items():
            logger.info(f"  - {col_name}: {col_meta.get('sdtype')}")
        logger.info(f"[{self.name}] Primary Key: {metadata_dict.get('primary_key')}")
        
        logger.info(f"[{self.name}] FIT START (reference rows: {len(df)})")
        self.model = self.synthesizer_class(metadata)
        self.model.fit(df)
        logger.info(f"[{self.name}] FIT COMPLETE")

    def generate(self, row_count: int, seed: int = 42) -> pd.DataFrame:
        if not self.model:
            raise ValueError(f"[{self.name}] Model not fitted.")
        logger.info(f"[{self.name}] SAMPLE START (target rows: {row_count})")
        import numpy as np
        import random
        # Set seeds for reproducibility if possible
        np.random.seed(seed)
        random.seed(seed)
        import torch
        if torch.cuda.is_available():
            torch.manual_seed(seed)
            
        synthetic_data = self.model.sample(num_rows=row_count)
        logger.info(f"[{self.name}] SAMPLE COMPLETE (generated shape: {synthetic_data.shape})")
        return synthetic_data


def get_sdv_generators(include_deep: bool = False):
    """Return configured SDV generators."""
    from sdv.single_table import GaussianCopulaSynthesizer
    generators = [
        SDVCandidate("SDV_GaussianCopula", GaussianCopulaSynthesizer)
    ]
    if include_deep:
        try:
            from sdv.single_table import CTGANSynthesizer, TVAESynthesizer
            # Memory constrained environment, use smaller defaults if needed
            generators.extend([
                SDVCandidate("SDV_CTGAN", CTGANSynthesizer),
                SDVCandidate("SDV_TVAE", TVAESynthesizer)
            ])
        except ImportError:
            pass
    return generators
