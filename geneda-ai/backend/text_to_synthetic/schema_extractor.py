import json
from .understanding import get_model, extract_json_object
from .models import UnderstandingSpec, DatasetSchema

def extract_dataset_schema(understanding: UnderstandingSpec) -> DatasetSchema:
    tokenizer, model, device = get_model()
    
    prompt = f"""
You are Aventra Shield's schema planner.

Based on the following dataset understanding,
define the exact tabular schema required for synthetic
data generation.

Return ONLY valid JSON.

Required structure:
{{
  "columns": [
    {{
      "name": "column_name",
      "semantic_type": "identifier|categorical|integer|float|date|time|datetime|boolean|text",
      "description": "description",
      "nullable": false,
      "categories": null,
      "min_value": null,
      "max_value": null
    }}
  ]
}}

Rules:
1. Include all columns explicitly requested by the user.
2. Do not invent unrelated columns.
3. Use semantic_type accurately.
4. Use categories only when categories are explicitly known or strongly implied.
5. Use min_value/max_value only when specified or clearly implied.
6. Identifiers should use semantic_type = "identifier".
7. Return JSON only.

Dataset understanding:
{json.dumps(understanding.model_dump(), indent=2)}
"""
    messages = [
        {"role": "system", "content": "You are a structured tabular-schema planning engine. Return JSON only."},
        {"role": "user", "content": prompt}
    ]
    
    try:
        formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except:
        formatted_prompt = f"<|im_start|>system\nYou are a structured tabular-schema planning engine. Return JSON only.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        
    inputs = tokenizer(formatted_prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    import torch
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=1024, temperature=0.1, do_sample=True)
        
    input_len = inputs["input_ids"].shape[1]
    generated_tokens = outputs[0][input_len:]
    response_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    
    parsed = extract_json_object(response_text)
    
    # Conflict resolution: if reason_for_visit is text but user asked for categorical behavior,
    # the schema engine handles it via the LLM response, but we can add post-processing here if needed.
    
    return DatasetSchema(**parsed)
