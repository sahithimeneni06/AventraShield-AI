import os
from datetime import timedelta

# Disable TensorFlow in HuggingFace to prevent local DLL crashes
os.environ['USE_TF'] = '0'
os.environ['USE_TORCH'] = '1'

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'super-secret-geneda-key'
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, 'data', 'projects')
    MAX_CONTENT_LENGTH = 100 * 1024 * 1024  # 100 MB limit
    
    # Text -> Synthetic Config (VRAM optimized)
    TEXT_SYNTHETIC_PLANNER_MODEL = os.environ.get('TEXT_SYNTHETIC_PLANNER_MODEL', 'Qwen/Qwen3-0.6B')
    TEXT_SYNTHETIC_GENERATOR_MODEL = os.environ.get('TEXT_SYNTHETIC_GENERATOR_MODEL', 'tabularisai/Qwen3-0.3B-distil')
    TEXT_SYNTHETIC_RELATIONAL_BACKEND = os.environ.get('TEXT_SYNTHETIC_RELATIONAL_BACKEND', 'realtabformer')
    TEXT_SYNTHETIC_DEVICE = os.environ.get('TEXT_SYNTHETIC_DEVICE', 'cuda')
    
    TEXT_SYNTHETIC_MAX_TOKENS = int(os.environ.get('TEXT_SYNTHETIC_MAX_TOKENS', 384))
    TEXT_SYNTHETIC_PLANNER_MAX_TOKENS = int(os.environ.get('TEXT_SYNTHETIC_PLANNER_MAX_TOKENS', 512))
    TEXT_SYNTHETIC_GENERATOR_MAX_TOKENS = int(os.environ.get('TEXT_SYNTHETIC_GENERATOR_MAX_TOKENS', 256))
    
    TEXT_SYNTHETIC_BATCH_SIZE = int(os.environ.get('TEXT_SYNTHETIC_BATCH_SIZE', 2))
    TEXT_SYNTHETIC_GRAD_ACCUMULATION = int(os.environ.get('TEXT_SYNTHETIC_GRAD_ACCUMULATION', 8))
    TEXT_SYNTHETIC_EPOCHS = int(os.environ.get('TEXT_SYNTHETIC_EPOCHS', 3))
    TEXT_SYNTHETIC_LEARNING_RATE = float(os.environ.get('TEXT_SYNTHETIC_LEARNING_RATE', 0.00001))
    
    TEXT_SYNTHETIC_MAX_SEQUENCE_LENGTH = int(os.environ.get('TEXT_SYNTHETIC_MAX_SEQUENCE_LENGTH', 256))
    TEXT_SYNTHETIC_LORA_R = int(os.environ.get('TEXT_SYNTHETIC_LORA_R', 8))
    TEXT_SYNTHETIC_LORA_ALPHA = int(os.environ.get('TEXT_SYNTHETIC_LORA_ALPHA', 16))
    TEXT_SYNTHETIC_LORA_DROPOUT = float(os.environ.get('TEXT_SYNTHETIC_LORA_DROPOUT', 0.1))
    
    TEXT_SYNTHETIC_MAX_REFINEMENT_ITERATIONS = int(os.environ.get('TEXT_SYNTHETIC_MAX_REFINEMENT_ITERATIONS', 3))
    TEXT_SYNTHETIC_MIN_RELEASE_SCORE = float(os.environ.get('TEXT_SYNTHETIC_RELEASE_THRESHOLD', 0.85))
    
    # Model Lifecycle
    MODEL_PRELOAD = os.environ.get('MODEL_PRELOAD', 'false').lower() in ('true', '1', 'yes')
    MODEL_INIT_TIMEOUT_SECONDS = int(os.environ.get('MODEL_INIT_TIMEOUT_SECONDS', 120))

    @staticmethod
    def init_app(app):
        os.makedirs(app.config['DATA_DIR'], exist_ok=True)
