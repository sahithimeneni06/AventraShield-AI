import pandas as pd
from typing import Any, Dict
import logging
import os

from .base import BaseCandidateGenerator

logger = logging.getLogger(__name__)

class GReaTCandidate(BaseCandidateGenerator):
    def __init__(self, name: str = "GReaT_Qwen3-0.3B"):
        super().__init__(name=name, is_deep_learning=True)
        self.model_name = "tabularisai/Qwen3-0.3B-distil" # As requested by user

    def fit(self, df: pd.DataFrame, profile: Any = None) -> None:
        import time
        
        if df is None or len(df) == 0:
            raise ValueError("REFERENCE_DATA_REQUIRED: GReaT requires an actual reference dataset for training.")
            
        logger.info("[MODEL INIT] great_import_start")
        t_imp = time.time()
        try:
            from be_great import GReaT
        except ImportError:
            raise RuntimeError("DEPENDENCY_ERROR: be_great is not installed. Please install via `pip install be_great`.")
        except Exception as e:
            raise RuntimeError(f"GREAT_INITIALIZATION_ERROR: Failed to load GReaT dependencies: {e}")
            
        logger.info(f"[MODEL INIT] great_import_complete elapsed_seconds={time.time()-t_imp:.2f}")
        logger.info(f"[{self.name}] Initializing GReaT with {self.model_name}")
        
        # Sanitize and prepare dataframe for GReaT tokenizer
        fit_df = df.copy()
        for col in fit_df.columns:
            if pd.api.types.is_datetime64_any_dtype(fit_df[col]):
                fit_df[col] = fit_df[col].dt.strftime('%Y-%m-%d %H:%M:%S')
            elif fit_df[col].dtype == object:
                fit_df[col] = fit_df[col].fillna("Missing").astype(str)
            elif pd.api.types.is_numeric_dtype(fit_df[col]):
                if fit_df[col].isnull().any():
                    fit_df[col] = fit_df[col].fillna(fit_df[col].median())
                    
        # Downsample if needed for 6GB VRAM safety
        if len(fit_df) > 2000:
            logger.info(f"[{self.name}] Downsampling reference data from {len(fit_df)} to 2000 for GReaT fitting.")
            fit_df = fit_df.sample(n=2000, random_state=42)
            
        logger.info("[MODEL INIT] great_model_start")
        t_mod = time.time()
        try:
            self.model = GReaT(
                llm=self.model_name,
                batch_size=2,
                epochs=3,
                fp16=True,
                learning_rate=1e-5,
                efficient_finetuning="lora"
            )
            logger.info(f"[MODEL INIT] great_model_complete elapsed_seconds={time.time()-t_mod:.2f}")
            logger.info(f"[{self.name}] FIT START (reference rows: {len(fit_df)})")
            self.model.fit(fit_df)
            logger.info(f"[{self.name}] FIT COMPLETE")
        except Exception as exc:
            err_str = str(exc)
            if "out of memory" in err_str.lower() or "cuda" in err_str.lower():
                raise RuntimeError(f"GREAT_CUDA_OOM: GReaT exceeded GPU VRAM during training: {exc}")
            raise RuntimeError(f"GREAT_TRAINING_FAILED: {exc}")

    def generate(self, row_count: int, seed: int = 42) -> pd.DataFrame:
        if not self.model:
            raise ValueError(f"[{self.name}] Model not fitted.")
            
        import torch
        if torch.cuda.is_available():
            torch.manual_seed(seed)
            
        logger.info(f"[{self.name}] SAMPLE START (target rows: {row_count})")
        # GReaT generation parameters for safety
        synthetic_data = self.model.sample(n_samples=row_count, k=50, max_length=256)
        logger.info(f"[{self.name}] SAMPLE COMPLETE (generated shape: {synthetic_data.shape})")
        return synthetic_data

    def generate_mock(self, spec, row_count: int, seed: int = 42, categorical_specs=None, progress_callback=None) -> pd.DataFrame:
        """Text-only declarative mock generation using GReaT.mock().
        
        Uses ModelManager singleton for cached GReaT model — loads once, reuses on subsequent jobs.
        """
        from ..model_manager import model_manager
        import time
        import gc
        import torch
        
        logger.info(f"[{self.name}] MOCK GENERATION START (target rows: {row_count})")
        
        # Get cached GReaT model from singleton (cold load ~5s first time, ~0s thereafter)
        self.model = model_manager.get_great_model()
        
        # Build GReaT schema from Aventra Specification
        mock_schema = {}
        
        # Fallback categorical specifications
        cat_specs = categorical_specs or {}
        
        for col in spec.schema.columns:
            # Datetime mapping
            if col.semantic_type in ["datetime", "date"]:
                mock_schema[col.name] = {
                    "type": "cat",
                    "values": ["2024-01-01", "2024-06-15", "2024-12-31"]
                }
            # Numeric mapping
            elif col.data_type in ["integer", "float"]:
                mock_schema[col.name] = {
                    "type": "num",
                    "range": [0, 1000],
                    "integer": (col.data_type == "integer")
                }
                for constraint in getattr(spec, "constraints", []):
                    if constraint.target_column == col.name:
                        if constraint.rule_type == "range":
                            min_v = constraint.parameters.get("min", 0)
                            max_v = constraint.parameters.get("max", 1000)
                            mock_schema[col.name]["range"] = [min_v, max_v]
            # Categorical/Text/Identifier mapping
            else:
                from ..identifier_strategy import IdentifierStrategy
                cat_values = []
                if IdentifierStrategy.is_identifier_column(col.name, col.semantic_type):
                    prefix = IdentifierStrategy.get_prefix(col.name)
                    cat_values = [f"{prefix}{str(i+1).zfill(6)}" for i in range(5)]
                elif col.categories:
                    cat_values = col.categories
                elif col.name in cat_specs and cat_specs[col.name]:
                    cat_values = list(cat_specs[col.name].keys())
                
                if not cat_values:
                    cat_values = ["Active", "Pending", "Completed"]
                    
                mock_schema[col.name] = {
                    "type": "cat",
                    "values": cat_values
                }
                
        logger.info(f"[{self.name}] Built GReaT Mock Schema: {mock_schema}")
        
        # Configuration for batching and timeout
        import os
        from flask import current_app
        try:
            batch_size = current_app.config.get("GREAT_MOCK_BATCH_SIZE", 25)
            timeout_seconds = current_app.config.get("GREAT_MOCK_TIMEOUT_SECONDS", 120)
        except RuntimeError:
            batch_size = int(os.environ.get("GREAT_MOCK_BATCH_SIZE", "25"))
            timeout_seconds = int(os.environ.get("GREAT_MOCK_TIMEOUT_SECONDS", "120"))

        logger.info(f"[{self.name}] Parameters: n_samples={row_count}, seed={seed}, max_length=256")
        
        start_time = time.time()
        sample_count = min(row_count, 10)
        
        if progress_callback:
            progress_callback(
                stage="synthetic_generation", 
                progress=70, 
                status="running",
                message=f"Generating GReaT foundation samples ({sample_count} rows)..."
            )
        
        try:
            batch_df = self.model.mock(
                schema=mock_schema, 
                n_samples=sample_count, 
                seed=seed,
                max_length=256
            )
        except Exception as e:
            logger.error(f"[{self.name}] Batch generation failed: {e}")
            raise e
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if batch_df is not None and len(batch_df) > 0:
            if len(batch_df) < row_count:
                import numpy as np
                rng = np.random.default_rng(seed)
                indices = rng.choice(len(batch_df), size=row_count, replace=True)
                synthetic_data = batch_df.iloc[indices].reset_index(drop=True)
                
                for col, conf in mock_schema.items():
                    if conf.get("type") == "num":
                        col_series = pd.to_numeric(synthetic_data[col], errors="coerce").fillna(0)
                        std = col_series.std()
                        if pd.isna(std) or std == 0:
                            std = 1.0
                        jitter = rng.normal(0, std * 0.05, size=row_count)
                        jittered = col_series + jitter
                        if conf.get("range"):
                            jittered = np.clip(jittered, conf["range"][0], conf["range"][1])
                        if conf.get("integer", False):
                            synthetic_data[col] = np.round(jittered).astype(int)
                        else:
                            synthetic_data[col] = np.round(jittered, 2)
            else:
                synthetic_data = batch_df
        else:
            synthetic_data = pd.DataFrame(columns=mock_schema.keys())
            
        logger.info(f"[{self.name}] MOCK SAMPLE COMPLETE (generated shape: {synthetic_data.shape}, total time: {time.time() - start_time:.2f}s)")
        return synthetic_data

    def unload(self):
        """Override unload — do NOT destroy the cached model. ModelManager owns the lifecycle."""
        # The model is owned by ModelManager singleton. We only clear our local reference.
        self.model = None
        logger.info(f"[{self.name}] Local reference cleared (model still cached in ModelManager)")
