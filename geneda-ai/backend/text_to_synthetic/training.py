import os
import json
import logging
import pandas as pd
from datetime import datetime
from typing import Dict, Any, Tuple
from flask import current_app
from be_great import GReaT
from .model_manager import model_manager, clear_cuda_cache

logger = logging.getLogger(__name__)

class TabularTrainingPipeline:
    """
    Handles fine-tuning GReaT on reference datasets.
    Designed to fit within the 6GB VRAM limit using LoRA and aggressive memory management.
    """
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def prepare_dataset(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Splits dataset into train/test and prepares it.
        We ensure it isn't too large to blow up VRAM instantly.
        """
        # Take a sample if dataset is excessively large for 6GB VRAM training on a laptop
        max_rows = 10000 
        if len(df) > max_rows:
            logger.warning(f"[TEXT-SYNTHETIC][TRAIN] Dataset too large for laptop training. Sampling {max_rows} rows.")
            df = df.sample(max_rows, random_state=42)
            
        train_size = int(len(df) * 0.8)
        train_df = df.iloc[:train_size].copy()
        test_df = df.iloc[train_size:].copy()
        return train_df, test_df

    def train(self, df: pd.DataFrame, dataset_name: str) -> str:
        """
        Executes LoRA fine-tuning on the reference dataset.
        """
        train_df, test_df = self.prepare_dataset(df)
        
        model_name, device = model_manager.get_generator_config()
        
        # Free memory!
        model_manager.unload_planner()
        clear_cuda_cache()
        
        # Load hyperparams from config
        epochs = current_app.config.get('TEXT_SYNTHETIC_EPOCHS', 3)
        batch_size = current_app.config.get('TEXT_SYNTHETIC_BATCH_SIZE', 2)
        lr = current_app.config.get('TEXT_SYNTHETIC_LEARNING_RATE', 1e-5)
        
        batch_size = model_manager.check_memory_and_adjust_batch_size(batch_size)
        
        logger.info(f"[TEXT-SYNTHETIC][TRAIN] Starting fine-tuning for '{dataset_name}'")
        logger.info(f"Hyperparameters: model={model_name}, device={device}, batch_size={batch_size}, epochs={epochs}")
        
        model = GReaT(
            llm=model_name,
            batch_size=batch_size,
            epochs=epochs,
            fp16=(device == "cuda"),
            efficient_finetuning="lora"
        )
        
        try:
            # GReaT fit
            model.fit(train_df)
            
            # Save adapter
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(self.output_dir, f"{dataset_name}_adapter_{timestamp}")
            model.save(save_path)
            
            # Save metadata
            metadata = {
                "dataset_name": dataset_name,
                "base_model": model_name,
                "epochs": epochs,
                "batch_size": batch_size,
                "train_rows": len(train_df),
                "timestamp": timestamp
            }
            with open(os.path.join(save_path, "metadata.json"), "w") as f:
                json.dump(metadata, f, indent=4)
                
            logger.info(f"[TEXT-SYNTHETIC][TRAIN] Training complete. Saved to {save_path}")
            return save_path
            
        except Exception as e:
            logger.error(f"[TEXT-SYNTHETIC][TRAIN] Training failed: {e}")
            raise e
        finally:
            del model
            clear_cuda_cache()
