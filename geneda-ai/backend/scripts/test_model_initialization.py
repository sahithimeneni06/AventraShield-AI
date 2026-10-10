import os
import sys

def main():
    print("========================================")
    print("MODEL INITIALIZATION HEALTH CHECK")
    print("========================================")
    
    hf_token = os.environ.get('HF_TOKEN')
    print(f"HF_TOKEN_PRESENT={bool(hf_token)}")
    
    try:
        import torch
        print(f"TORCH VERSION: {torch.__version__}")
        has_cuda = torch.cuda.is_available()
        print(f"CUDA AVAILABLE: {has_cuda}")
        
        if has_cuda:
            print(f"GPU NAME: {torch.cuda.get_device_name(0)}")
            props = torch.cuda.get_device_properties(0)
            print(f"TOTAL VRAM: {props.total_memory / (1024**3):.2f} GB")
            print(f"ALLOCATED VRAM: {torch.cuda.memory_allocated(0) / (1024**3):.2f} GB")
            print(f"RESERVED VRAM: {torch.cuda.memory_reserved(0) / (1024**3):.2f} GB")
            device = "cuda"
            dtype = torch.float16
        else:
            print("FALLING BACK TO CPU.")
            device = "cpu"
            dtype = torch.float32
    except Exception as e:
        print(f"FAILED TO LOAD TORCH: {e}")
        return

    try:
        import transformers
        from transformers import AutoTokenizer, AutoModelForCausalLM
        print(f"TRANSFORMERS VERSION: {transformers.__version__}")
    except Exception as e:
        print(f"FAILED TO LOAD TRANSFORMERS: {e}")
        return

    MODEL_NAME = "Qwen/Qwen3-0.6B"
    print(f"\nLoading tokenizer: {MODEL_NAME}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME, 
            trust_remote_code=True,
            token=hf_token if hf_token else None
        )
    except Exception as e:
        print(f"FAILED TO LOAD TOKENIZER: {e}")
        return
        
    print(f"Loading model: {MODEL_NAME}")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=dtype,
            device_map=device,
            trust_remote_code=True,
            token=hf_token if hf_token else None
        )
        print("MODEL LOAD SUCCESS")
    except Exception as e:
        print(f"FAILED TO LOAD MODEL: {e}")
        return

    print("\nRunning inference test...")
    prompt = "Return one JSON object describing a simple employee dataset. Include schema, relationships, constraints and distributions. JSON only."
    
    try:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
        input_len = inputs["input_ids"].shape[1]
        generated_tokens = outputs[0][input_len:]
        response = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        print("INFERENCE SUCCESS")
        print(f"RAW OUTPUT LENGTH: {len(generated_tokens)} tokens")
        print(f"RAW OUTPUT:\n{response}")
    except Exception as e:
        print(f"FAILED TO GENERATE: {e}")

if __name__ == "__main__":
    main()
