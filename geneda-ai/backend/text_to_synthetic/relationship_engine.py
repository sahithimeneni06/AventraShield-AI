import json
from .understanding import get_model, extract_json_object
from .models import UnderstandingSpec, DatasetSchema, RelationshipGraph, RelationshipSpec

def extract_relationships(understanding: UnderstandingSpec, schema: DatasetSchema) -> RelationshipGraph:
    tokenizer, model, device = get_model()
    
    schema_json = json.dumps(schema.model_dump(), indent=2)
    understanding_json = json.dumps(understanding.model_dump(), indent=2)
    
    prompt = f"""
You are Aventra Shield's relationship extractor.

Based on the schema and understanding, extract relationships between the defined columns.
IMPORTANT: You MUST ONLY use valid column names from the provided schema. Do not invent columns.

Return ONLY valid JSON.

Required structure:
{{
  "relationships": [
    {{
      "source": "valid_column_name_from_schema",
      "target": "valid_column_name_from_schema",
      "type": "one-to-many|many-to-one|temporal-before|conditional|dependent",
      "description": "Short explanation"
    }}
  ]
}}

Schema:
{schema_json}

Understanding:
{understanding_json}
"""
    messages = [
        {"role": "system", "content": "You extract relationships. Return JSON only."},
        {"role": "user", "content": prompt}
    ]
    
    try:
        formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except:
        formatted_prompt = f"<|im_start|>system\nYou extract relationships. Return JSON only.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        
    inputs = tokenizer(formatted_prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    import torch
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=1024, temperature=0.1, do_sample=True)
        
    input_len = inputs["input_ids"].shape[1]
    generated_tokens = outputs[0][input_len:]
    response_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    
    parsed = extract_json_object(response_text)
    
    # CRITICAL VALIDATION: Remove invalid relationships (invented columns)
    valid_columns = {col.name for col in schema.columns}
    validated_relationships = []
    
    for rel in parsed.get("relationships", []):
        if rel.get("source") in valid_columns and rel.get("target") in valid_columns:
            validated_relationships.append(rel)
            
    return RelationshipGraph(relationships=[RelationshipSpec(**rel) for rel in validated_relationships])
