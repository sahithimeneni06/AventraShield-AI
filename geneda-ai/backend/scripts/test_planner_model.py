import os
import sys
import platform
import traceback

def main():
    print("="*60)
    print("STANDALONE MODEL INITIALIZATION TEST")
    print("="*60)

    # 1. Load .env
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    # Print basic environment info
    print(f"Python version: {platform.python_version()}")

    # Print HF Token presence
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    print(f"HF_TOKEN_PRESENT={'True' if hf_token else 'False'}")

    # Torch and CUDA
    try:
        import torch
        print(f"Torch version: {torch.__version__}")
        cuda_available = torch.cuda.is_available()
        print(f"CUDA: {'Available' if cuda_available else 'Not Available'}")
        
        device = "cpu"
        dtype = torch.float32
        
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            print(f"GPU: {gpu_name}")
            
            # Check VRAM
            props = torch.cuda.get_device_properties(0)
            total_vram_gb = props.total_memory / (1024**3)
            allocated_gb = torch.cuda.memory_allocated(0) / (1024**3)
            free_vram_gb = total_vram_gb - allocated_gb
            print(f"VRAM: {free_vram_gb:.2f} GB free of {total_vram_gb:.2f} GB total")
            
            if free_vram_gb < 2.0:
                print("CUDA has insufficient memory. Falling back to CPU.")
            else:
                device = "cuda"
                dtype = torch.float16
        else:
            print("GPU: None")
            print("VRAM: N/A")
            
    except Exception as e:
        print(f"Torch load FAILED: {e}")
        print("Exact file/line causing it:")
        traceback.print_exc()
        sys.exit(1)

    # Transformers
    try:
        import transformers
        print(f"Transformers version: {transformers.__version__}")
    except Exception as e:
        print(f"Transformers load FAILED: {e}")
        print("Exact file/line causing it:")
        traceback.print_exc()
        sys.exit(1)

    model_name = "Qwen/Qwen3-0.6B"
    print("-" * 60)
    print(f"Attempting to load {model_name} on {device}...")
    
    # Tokenizer
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_name, 
            token=hf_token if hf_token else None,
            trust_remote_code=True
        )
    except Exception as e:
        print(f"Qwen tokenizer load: FAIL")
        print("Exact file/line causing it:")
        traceback.print_exc()
        sys.exit(1)

    # Model
    try:
        if device == "cuda":
            model = transformers.AutoModelForCausalLM.from_pretrained(
                model_name,
                token=hf_token if hf_token else None,
                torch_dtype=dtype,
                device_map="auto",
                trust_remote_code=True
            )
        else:
            model = transformers.AutoModelForCausalLM.from_pretrained(
                model_name,
                token=hf_token if hf_token else None,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                trust_remote_code=True
            )
            model = model.to(device)
        print("Qwen load: PASS")
    except Exception as e:
        print(f"Qwen load: FAIL")
        print("Exact model initialization exception:")
        print(str(e))
        print("Exact file/line causing it:")
        traceback.print_exc()
        sys.exit(1)

    # Inference Test
    try:
        model.eval()
        input_text = "Hello, testing inference."
        inputs = tokenizer(input_text, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=128, 
                do_sample=False
            )
        
        result_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print("Qwen inference: PASS")
        print(f"Inference output: {result_text}")
    except Exception as e:
        print(f"Qwen inference: FAIL")
        print("Exact file/line causing it:")
        traceback.print_exc()
        sys.exit(1)
        
    print("="*60)
    print("ALL TESTS PASSED")
    print("="*60)

if __name__ == "__main__":
    main()
