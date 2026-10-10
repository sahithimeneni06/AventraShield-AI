import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    logger.info(f"PyTorch version: {torch.__version__}")
    logger.info(f"Transformers version: {transformers.__version__}")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")

    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    logger.info(f"Loading tokenizer for {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    logger.info(f"Loading model {model_name}...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    
    if device == "cuda":
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto"
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            low_cpu_mem_usage=True
        )
        model = model.to(device)
    
    model.eval()
    logger.info("Model loaded successfully.")
    
    prompt = "Generate 10 simple employee records with employee_id, age and department."
    messages = [
        {"role": "system", "content": "You are a helpful data generation assistant."},
        {"role": "user", "content": prompt}
    ]
    
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(device)
    
    logger.info("Generating response...")
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=20)
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    logger.info("Generation successful:")
    logger.info(response)

if __name__ == "__main__":
    main()
