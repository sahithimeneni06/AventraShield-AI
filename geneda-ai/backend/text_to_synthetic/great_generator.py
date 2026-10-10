import pandas as pd
import torch
import logging
from typing import Dict, Any, Optional
from flask import current_app
from be_great import GReaT
from .generator import SyntheticGenerator
from .model_manager import model_manager, clear_cuda_cache

logger = logging.getLogger(__name__)

class GreatGenerator(SyntheticGenerator):
    def __init__(self):
        self.model = None
        self.model_name = None
        self.device = None
        
    def _initialize(self):
        if self.model is None:
            self.model_name, self.device = model_manager.get_generator_config()
            
            # Ensure planner is unloaded to free up VRAM
            model_manager.unload_planner()
            
            epochs = current_app.config.get('TEXT_SYNTHETIC_EPOCHS', 3)
            batch_size = current_app.config.get('TEXT_SYNTHETIC_BATCH_SIZE', 2)
            
            # Adjust batch size dynamically based on current VRAM
            batch_size = model_manager.check_memory_and_adjust_batch_size(batch_size)
            
            logger.info(f"[TEXT-SYNTHETIC][GREAT] Loading {self.model_name} on {self.device} (batch: {batch_size})")
            
            # Initialize GReaT
            self.model = GReaT(
                llm=self.model_name,
                batch_size=batch_size,
                epochs=epochs,
                fp16=(self.device == "cuda"),
                efficient_finetuning="lora"
            )
            model_manager.generator_model = self.model
            
    def fit(self, reference_df: pd.DataFrame, schema: Optional[Dict[str, Any]] = None):
        self._initialize()
        logger.info(f"[TEXT-SYNTHETIC][GREAT] Fitting model on {len(reference_df)} rows.")
        try:
            # Check GReaT params
            self.model.fit(reference_df)
            logger.info("[TEXT-SYNTHETIC][GREAT] Fitting complete.")
        except torch.cuda.OutOfMemoryError as e:
            logger.error("[TEXT-SYNTHETIC][GREAT] CUDA OOM during fit!")
            clear_cuda_cache()
            # Attempt recovery by reducing batch size to 1 if it wasn't already
            if self.model.batch_size > 1:
                logger.warning("[TEXT-SYNTHETIC][GREAT] Retrying fit with batch_size=1...")
                self.model.batch_size = 1
                self.model.fit(reference_df)
            else:
                raise e

    def generate(self, row_count: int) -> pd.DataFrame:
        self._initialize()
        max_length = current_app.config.get('TEXT_SYNTHETIC_GENERATOR_MAX_TOKENS', 256)
        logger.info(f"[TEXT-SYNTHETIC][GREAT] Generating {row_count} rows. (max_length={max_length})")
        try:
            df = self.model.sample(n_samples=row_count, max_length=max_length)
            return df
        except torch.cuda.OutOfMemoryError as e:
            logger.error("[TEXT-SYNTHETIC][GREAT] CUDA OOM during generation!")
            clear_cuda_cache()
            if self.model.batch_size > 1:
                logger.warning("[TEXT-SYNTHETIC][GREAT] Retrying generation with batch_size=1...")
                self.model.batch_size = 1
                return self.model.sample(n_samples=row_count, max_length=max_length)
            else:
                raise e

    def generate_conditioned(self, conditions: Dict[str, Any], row_count: int) -> pd.DataFrame:
        # GReaT doesn't natively support dict conditioned generation in `sample` easily without prepended text
        # but we can simulate it if needed or use its conditional prompting features
        raise NotImplementedError("Conditioned generation not fully implemented for GreatGenerator yet.")

    def save(self, path: str):
        if self.model:
            self.model.save(path)
            logger.info(f"[TEXT-SYNTHETIC][GREAT] Model saved to {path}")

    def load(self, path: str):
        self._initialize()
        # Note: loading a finetuned GReaT adapter
        logger.info(f"[TEXT-SYNTHETIC][GREAT] Loading adapter from {path}")
        self.model.load_finetuned(path)
