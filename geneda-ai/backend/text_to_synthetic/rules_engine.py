import json
from .understanding import get_model, extract_json_object
from .models import UnderstandingSpec, DatasetSchema, GenerationRules, ConstraintSpec, DistributionSpec

def extract_generation_rules(understanding: UnderstandingSpec, schema: DatasetSchema) -> GenerationRules:
    tokenizer, model, device = get_model()
    
    schema_json = json.dumps(schema.model_dump(), indent=2)
    understanding_json = json.dumps(understanding.model_dump(), indent=2)
    
    prompt = f"""
You are Aventra Shield's rules extractor.

Based on the schema and understanding, extract generation rules (constraints and distributions).
IMPORTANT: Use valid column names from the schema.

Temporal constraints must support string values like "2020-01-01" or "08:00" without forcing them to floats.

Return ONLY valid JSON.

Required structure:
{{
  "constraints": [
    {{
      "column": "valid_column_name",
      "constraint_type": "range|set|regex|format",
      "min_value": null,
      "max_value": null,
      "allowed_values": null
    }}
  ],
  "distributions": [
    {{
      "column": "valid_column_name",
      "distribution_type": "uniform|normal|categorical",
      "parameters": {{}}
    }}
  ]
}}

Schema:
{schema_json}

Understanding:
{understanding_json}
"""
    messages = [
        {"role": "system", "content": "You extract rules. Return JSON only."},
        {"role": "user", "content": prompt}
    ]
    
    try:
        formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except:
        formatted_prompt = f"<|im_start|>system\nYou extract rules. Return JSON only.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        
    inputs = tokenizer(formatted_prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    import torch
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=1024, temperature=0.1, do_sample=True)
        
    input_len = inputs["input_ids"].shape[1]
    generated_tokens = outputs[0][input_len:]
    response_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    
    parsed = extract_json_object(response_text)
    
    # Validation against schema
    valid_columns = {col.name for col in schema.columns}
    validated_constraints = []
    validated_distributions = []
    
    for c in parsed.get("constraints", []):
        if c.get("column") in valid_columns:
            validated_constraints.append(ConstraintSpec(**c))
            
    for d in parsed.get("distributions", []):
        if d.get("column") in valid_columns:
            validated_distributions.append(DistributionSpec(**d))
            
    return GenerationRules(constraints=validated_constraints, distributions=validated_distributions)
