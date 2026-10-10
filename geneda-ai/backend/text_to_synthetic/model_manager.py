import os
import threading
import logging
import time
from typing import Tuple, Any, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# VRAM Helpers
# ---------------------------------------------------------------------------

def clear_cuda_cache():
    try:
        import torch
        if torch.cuda.is_available():
            logger.info("[TEXT-SYNTHETIC][MANAGER] Clearing CUDA cache...")
            torch.cuda.empty_cache()
    except Exception:
        pass

def log_vram_usage():
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            total_mem = props.total_memory / (1024**3)
            allocated_mem = torch.cuda.memory_allocated(0) / (1024**3)
            reserved_mem = torch.cuda.memory_reserved(0) / (1024**3)
            free_mem = total_mem - reserved_mem
            logger.info(
                f"[GPU MEMORY] device={torch.cuda.get_device_name(0)} "
                f"Total: {total_mem:.2f}GB | Allocated: {allocated_mem:.2f}GB | "
                f"Reserved: {reserved_mem:.2f}GB | Free: {free_mem:.2f}GB"
            )
        else:
            logger.info("[GPU MEMORY] CUDA not available — running on CPU")
    except Exception:
        pass


def _check_hf_cache(model_name: str) -> bool:
    """Check whether a HuggingFace model is already downloaded locally."""
    try:
        from huggingface_hub import try_to_load_from_cache
        result = try_to_load_from_cache(model_name, "config.json")
        cached = result is not None and not isinstance(result, type(None))
        return cached
    except Exception:
        return False


# ---------------------------------------------------------------------------
# ModelManager — Process-Level Singleton
# ---------------------------------------------------------------------------

class ModelManager:
    """
    Authoritative singleton for all model lifecycle management.

    Rules:
    - Planner model + tokenizer are loaded ONCE and cached for the process.
    - GReaT model is loaded lazily and cached for reuse.
    - All production code accesses models through get_planner_model() / get_great_model().
    - No other code should call AutoModelForCausalLM.from_pretrained() or GReaT().
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(ModelManager, cls).__new__(cls)
                cls._instance._init()
            return cls._instance

    def _init(self):
        self._planner_lock = threading.Lock()
        self._great_lock = threading.Lock()

        # Planner state
        self.planner_model = None
        self.planner_tokenizer = None
        self.planner_device = None
        self.planner_model_name = None
        self._planner_load_time = None  # seconds of last load

        # GReaT state
        self.great_model = None
        self.great_model_name = None
        self._great_load_time = None

        # Generator config
        self.generator_model_name = None
        self.generator_device = None

    # ------------------------------------------------------------------
    # Planner Model
    # ------------------------------------------------------------------

    def get_planner_model(self, timeout_seconds: int = 120) -> Tuple[Any, Any, str]:
        """
        Return (tokenizer, model, device).
        First call cold-loads; subsequent calls return cached instance in ~0s.
        """
        t_entry = time.time()

        with self._planner_lock:
            if self.planner_model is not None:
                # WARM HIT
                elapsed = time.time() - t_entry
                logger.info(
                    f"[MODEL] component=planner cold=false time={elapsed:.3f}s "
                    f"instance_id={id(self.planner_model)}"
                )
                return self.planner_tokenizer, self.planner_model, self.planner_device

            # COLD LOAD
            logger.info("[MODEL] component=planner cold=true — starting cold load")

            # Ensure GReaT is unloaded to avoid OOM on 6GB VRAM
            self._unload_great_unsafe()

            t0 = time.time()

            # Resolve model name
            model_name = os.environ.get('TEXT_SYNTHETIC_PLANNER_MODEL', 'Qwen/Qwen2.5-0.5B-Instruct')
            try:
                from flask import current_app
                if current_app:
                    model_name = current_app.config.get('TEXT_SYNTHETIC_PLANNER_MODEL', model_name)
            except RuntimeError:
                pass
            self.planner_model_name = model_name

            # Check HF cache
            cached = _check_hf_cache(model_name)
            logger.info(
                f"[MODEL] model_name={model_name} "
                f"cached={cached} download_required={not cached}"
            )

            # Detect device
            import torch
            device_env = os.environ.get('TEXT_SYNTHETIC_DEVICE', 'cuda')
            cuda_avail = torch.cuda.is_available()
            self.planner_device = device_env if cuda_avail else "cpu"
            dtype = torch.float16 if self.planner_device == "cuda" else torch.float32

            logger.info(
                f"[MODEL] cuda_available={cuda_avail} "
                f"device={self.planner_device} dtype={dtype}"
            )
            log_vram_usage()

            # Load tokenizer
            t_tok = time.time()
            self.planner_tokenizer = AutoTokenizer.from_pretrained(
                model_name, trust_remote_code=True
            )
            tok_elapsed = time.time() - t_tok
            logger.info(f"[MODEL] component=tokenizer cold=true time={tok_elapsed:.2f}s")

            # Load model
            t_mod = time.time()
            if self.planner_device == "cuda":
                self.planner_model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=dtype,
                    device_map="auto",
                    trust_remote_code=True
                )
            else:
                self.planner_model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=dtype,
                    low_cpu_mem_usage=True,
                    trust_remote_code=True
                )
                self.planner_model = self.planner_model.to(self.planner_device)

            self.planner_model.eval()
            mod_elapsed = time.time() - t_mod
            logger.info(f"[MODEL] component=planner_weights cold=true time={mod_elapsed:.2f}s")

            total_elapsed = time.time() - t0
            self._planner_load_time = total_elapsed
            logger.info(
                f"[MODEL] Planner ({model_name}) initialized on {self.planner_device} "
                f"in {total_elapsed:.2f}s instance_id={id(self.planner_model)}"
            )
            log_vram_usage()

        return self.planner_tokenizer, self.planner_model, self.planner_device

    # ------------------------------------------------------------------
    # GReaT Model (Lazy)
    # ------------------------------------------------------------------

    def get_great_model(self):
        """
        Return a cached GReaT model instance.
        First call cold-loads; subsequent calls return cached instance in ~0s.
        """
        t_entry = time.time()

        with self._great_lock:
            if self.great_model is not None:
                elapsed = time.time() - t_entry
                logger.info(
                    f"[MODEL] component=great cold=false time={elapsed:.3f}s "
                    f"instance_id={id(self.great_model)}"
                )
                return self.great_model

            # COLD LOAD
            logger.info("[MODEL] component=great cold=true — starting cold load")

            t0 = time.time()

            try:
                from be_great import GReaT
            except ImportError:
                raise RuntimeError("be_great is not installed. Run `pip install be_great`.")

            model_name = os.environ.get(
                'TEXT_SYNTHETIC_GENERATOR_MODEL',
                'tabularisai/Qwen3-0.3B-distil'
            )
            try:
                from flask import current_app
                if current_app:
                    model_name = current_app.config.get('TEXT_SYNTHETIC_GENERATOR_MODEL', model_name)
            except RuntimeError:
                pass

            self.great_model_name = model_name

            cached = _check_hf_cache(model_name)
            logger.info(
                f"[MODEL] great model_name={model_name} "
                f"cached={cached} download_required={not cached}"
            )

            self.great_model = GReaT(
                llm=model_name,
                batch_size=2,
                fp16=True
            )

            total_elapsed = time.time() - t0
            self._great_load_time = total_elapsed
            logger.info(
                f"[MODEL] GReaT ({model_name}) initialized "
                f"in {total_elapsed:.2f}s instance_id={id(self.great_model)}"
            )

            return self.great_model

    # ------------------------------------------------------------------
    # Unload helpers
    # ------------------------------------------------------------------

    def unload_planner(self):
        with self._planner_lock:
            if self.planner_model is not None:
                logger.info("[TEXT-SYNTHETIC][MANAGER] Unloading Planner Model from VRAM.")
                del self.planner_model
                self.planner_model = None
                self.planner_tokenizer = None
                self._planner_load_time = None
                clear_cuda_cache()

    def unload_great(self):
        with self._great_lock:
            self._unload_great_unsafe()

    def _unload_great_unsafe(self):
        """Unload GReaT without acquiring the lock (caller must hold it or know it's safe)."""
        if self.great_model is not None:
            logger.info("[TEXT-SYNTHETIC][MANAGER] Unloading GReaT Model from VRAM.")
            del self.great_model
            self.great_model = None
            self._great_load_time = None
            clear_cuda_cache()

    # ------------------------------------------------------------------
    # Status / Readiness
    # ------------------------------------------------------------------

    def is_planner_loaded(self) -> bool:
        """Whether the planner model is currently in memory."""
        return self.planner_model is not None

    def is_great_loaded(self) -> bool:
        """Whether the GReaT model is currently in memory."""
        return self.great_model is not None

    def is_planner_ready(self) -> bool:
        """Whether the planner dependencies are importable."""
        try:
            import transformers
            import torch
            return True
        except ImportError:
            return False

    def is_great_ready(self) -> bool:
        """Whether the GReaT library is importable."""
        try:
            import be_great
            return True
        except ImportError:
            return False

    def is_sdv_ready(self) -> bool:
        try:
            import sdv
            return True
        except ImportError:
            return False

    def is_realtabformer_ready(self) -> bool:
        try:
            import realtabformer
            return True
        except ImportError:
            return False

    def check_memory_and_adjust_batch_size(self, requested_batch_size: int) -> int:
        try:
            import torch
            if not torch.cuda.is_available():
                return requested_batch_size
            props = torch.cuda.get_device_properties(0)
            total_mem = props.total_memory / (1024**3)
            log_vram_usage()
            if total_mem < 7.0:
                if requested_batch_size > 2:
                    logger.warning(
                        f"[MEMORY] 6GB VRAM detected. Lowering batch size "
                        f"from {requested_batch_size} to 2."
                    )
                    return 2
        except Exception:
            pass
        return requested_batch_size

    def get_generator_config(self) -> Tuple[str, str]:
        """Legacy helper — returns (model_name, device) for GReaT config."""
        if self.generator_model_name is None:
            self.generator_model_name = os.environ.get(
                'TEXT_SYNTHETIC_GENERATOR_MODEL',
                'tabularisai/Qwen3-0.3B-distil'
            )
            try:
                from flask import current_app
                if current_app:
                    self.generator_model_name = current_app.config.get(
                        'TEXT_SYNTHETIC_GENERATOR_MODEL', self.generator_model_name
                    )
            except RuntimeError:
                pass
            device_env = os.environ.get('TEXT_SYNTHETIC_DEVICE', 'cuda')
            try:
                import torch
                self.generator_device = device_env if torch.cuda.is_available() else "cpu"
            except Exception:
                self.generator_device = "cpu"
            logger.info(
                f"[TEXT-SYNTHETIC][MANAGER] Generator Config: "
                f"{self.generator_model_name} on {self.generator_device}"
            )
        return self.generator_model_name, self.generator_device

    def get_status(self) -> dict:
        """Return full diagnostic status for /ready endpoint."""
        import torch
        cuda_avail = torch.cuda.is_available() if hasattr(torch, 'cuda') else False
        device = "cpu"
        if cuda_avail:
            device = torch.cuda.get_device_name(0)

        return {
            "planner": {
                "available": self.is_planner_ready(),
                "loaded": self.is_planner_loaded(),
                "model": self.planner_model_name,
                "device": self.planner_device,
                "load_time_seconds": self._planner_load_time,
                "instance_id": id(self.planner_model) if self.planner_model else None,
            },
            "great": {
                "available": self.is_great_ready(),
                "loaded": self.is_great_loaded(),
                "model": self.great_model_name,
                "load_time_seconds": self._great_load_time,
                "instance_id": id(self.great_model) if self.great_model else None,
            },
            "cuda_available": cuda_avail,
            "device": device,
        }


# ---------------------------------------------------------------------------
# Module-level singleton & convenience accessors
# ---------------------------------------------------------------------------
model_manager = ModelManager()


def get_planner():
    return model_manager.get_planner_model()


def get_generator_config():
    return model_manager.get_generator_config()
