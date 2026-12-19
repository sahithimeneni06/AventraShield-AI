import logging
import torch
from .model_manager import get_planner
from .planner_parser import extract_planner_json, validate_planner_json, PlannerSpecification, PlannerInferenceError

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are Aventra Shield's dataset schema planner.

Convert the user's dataset request into exactly one JSON object.

Return JSON only.

Do not return:
- explanations
- reasoning
- markdown
- code fences
- examples
- comments
- instructions
- synthetic rows

Required keys:

dataset_name
columns
relationships
constraints
distributions

Every column must contain:
name
semantic_type
data_type

Example constraints:
[
  {
    "type": "unique",
    "key": ["order_id"]
  },
  {
    "type": "range",
    "column": "age",
    "minimum": 18,
    "maximum": 90
  }
]

Example relationships:
[
  {
    "type": "one_to_many",
    "key": "customer_id",
    "key_to": "order_id"
  }
]

If no relationships exist:
[]

If no constraints are explicitly given:
[]

If no distributions are explicitly given:
[]"""

def plan_dataset(prompt: str, row_count: int) -> PlannerSpecification:
    """
    Pure function to plan a dataset schema.
    No dependencies on Flask, SDV, or jobs.
    """
    try:
        tokenizer, model, device = get_planner()
    except Exception as e:
        raise PlannerInferenceError(f"Failed to load model/tokenizer: {e}")

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": prompt
        }
    ]
    
    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt"
    ).to(device)

    try:
        from flask import current_app
        max_new_tokens = current_app.config.get('TEXT_SYNTHETIC_PLANNER_MAX_TOKENS', 2048)
    except:
        max_new_tokens = 2048
    
    try:
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
    except Exception as e:
        raise PlannerInferenceError(f"Inference failed: {e}")

    prompt_tokens = inputs["input_ids"].shape[1]

    # CRITICAL DECODE FIX: only decode newly generated tokens
    generated_tokens = outputs[
        0,
        prompt_tokens:
    ]

    raw_output = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()
    
    input_token_count = prompt_tokens
    output_token_count = len(generated_tokens)

    # Logging as required by user
    print("\n================ RAW QWEN OUTPUT ================")
    print(raw_output)
    print("==================================================")
    print(f"input_token_count: {input_token_count}")
    print(f"output_token_count: {output_token_count}")
    print("repr:")
    print(repr(raw_output))
    
    # 9. JSON EXTRACTION
    parsed = extract_planner_json(raw_output)
    
    # 11. PRINT THE PARSED OBJECT
    print("\n================ PARSED JSON ================")
    import json
    print(json.dumps(parsed, indent=2))
    print("==============================================")
    
    # Validation
    specification = validate_planner_json(parsed)
    
    print("\n================ VALIDATION ==================")
    print("PASS")
    print("==============================================")
    print(f"dataset_name: {specification.dataset_name}")
    print(f"number_of_columns: {len(specification.columns)}")
    print(f"column_names: {[c.name for c in specification.columns]}")
    print(f"relationship_count: {len(specification.relationships)}")
    print(f"constraint_count: {len(specification.constraints)}")
    print(f"distribution_count: {len(specification.distributions)}")

    return specification

def plan_dataset_mock(prompt: str, row_count: int) -> PlannerSpecification:
    """
    Deterministic mock planner test to verify backend wiring.
    """
    from .planner_parser import PlannerColumn
    
    return PlannerSpecification(
        dataset_name="mock_dataset",
        columns=[
            PlannerColumn(name="id", semantic_type="identifier", data_type="string"),
            PlannerColumn(name="value", semantic_type="numeric", data_type="float")
        ],
        relationships=[],
        constraints=[],
        distributions=[]
    )
