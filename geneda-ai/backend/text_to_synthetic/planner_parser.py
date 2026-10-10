import json
import re
from pydantic import BaseModel, Field, ValidationError
from .planner_normalizer import normalize_constraint, normalize_relationship

class PlannerEmptyOutputError(Exception): pass
class PlannerJsonParseError(Exception): pass
class PlannerJsonTruncatedError(Exception): pass
class PlannerSchemaInvalidError(Exception): pass
class PlannerInferenceError(Exception): pass

from .models import PlannerSpecification, PlannerColumn


def extract_json_object(text: str) -> dict:
    """Extract a JSON object from raw LLM text output.
    
    Handles markdown code fences, <think> tags, and partial outputs.
    Used by understanding.py, schema_extractor.py, rules_engine.py,
    and relationship_engine.py.
    """
    if not text or not text.strip():
        return {}
    
    cleaned = text.strip()
    
    # Remove <think> tags
    cleaned = re.sub(r'<think>.*?</think>', '', cleaned, flags=re.DOTALL).strip()
    
    # Remove markdown code fences
    cleaned = re.sub(r'^```(?:json)?\s*', '', cleaned)
    cleaned = re.sub(r'\s*```$', '', cleaned)
    cleaned = cleaned.strip()
    
    if not cleaned:
        return {}
    
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Try raw_decode as fallback
        try:
            parsed, _ = json.JSONDecoder().raw_decode(cleaned)
            return parsed
        except json.JSONDecodeError:
            return {}

def extract_planner_json(raw_output: str) -> dict:
    if not raw_output or not raw_output.strip():
        raise PlannerEmptyOutputError("Planner returned empty output.")
        
    text = raw_output.strip()
    
    # Remove <think> tags if present
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
    
    # Remove markdown code fences if present
    text = re.sub(r'^```(?:json)?\s*', '', text)
    text = re.sub(r'\s*```$', '', text)
    text = text.strip()
    
    if not text:
        raise PlannerEmptyOutputError("Planner returned empty output after stripping tags.")
        
    try:
        parsed = json.loads(text)
        return parsed
    except json.JSONDecodeError as e:
        # Check for truncation mid-object or mid-array
        if text.count('{') > text.count('}') or text.count('[') > text.count(']'):
            raise PlannerJsonTruncatedError(f"JSON appears truncated: {e}")
        
        # Try raw decode as fallback
        try:
            parsed, _ = json.JSONDecoder().raw_decode(text)
            return parsed
        except json.JSONDecodeError:
            raise PlannerJsonParseError(f"Failed to parse JSON: {e}")

def validate_planner_json(parsed: dict) -> PlannerSpecification:
    # NORMALIZATION
    if isinstance(parsed, dict) and "columns" in parsed:
        if isinstance(parsed["columns"], list):
            for col in parsed["columns"]:
                if isinstance(col, dict):
                    # normalize type -> data_type
                    if "type" in col and "data_type" not in col:
                        col["data_type"] = col.pop("type")
                    # normalize semantic -> semantic_type
                    if "semantic" in col and "semantic_type" not in col:
                        col["semantic_type"] = col.pop("semantic")
        
        # normalize null lists and constraints/relationships
        for key in ["relationships", "constraints", "distributions"]:
            if key in parsed and parsed[key] is None:
                parsed[key] = []
                
        if "constraints" in parsed and isinstance(parsed["constraints"], list):
            parsed["constraints"] = [normalize_constraint(c) for c in parsed["constraints"]]
            
        if "relationships" in parsed and isinstance(parsed["relationships"], list):
            parsed["relationships"] = [normalize_relationship(r) for r in parsed["relationships"]]
                    
    try:
        return PlannerSpecification(**parsed)
    except ValidationError as e:
        raise PlannerSchemaInvalidError(f"Schema invalid: {e}")
