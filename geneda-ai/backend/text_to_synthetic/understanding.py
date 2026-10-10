import json
import re
import time
import hashlib
import threading
import logging
import os
from typing import List
from flask import current_app
from .models import DatasetSpecification, PlannerSpecification
from .model_manager import get_planner
from .planner import plan_dataset
from .planner_parser import extract_json_object

logger = logging.getLogger(__name__)

_plan_cache = {}
_cache_lock = threading.Lock()

def _get_cache_key(prompt: str, row_count: int) -> str:
    key_str = f"{prompt.strip().lower()}_{row_count}"
    return hashlib.md5(key_str.encode()).hexdigest()

def extract_requested_columns(user_request: str) -> list[str]:
    cols = []
    lines = user_request.split('\n')
    in_include_section = False
    for line in lines:
        line_strip = line.strip()
        lower_line = line_strip.lower()
        
        if any(p in lower_line for p in ("include:", "columns:", "fields:")):
            parts = re.split(r'(?i)include:|columns:|fields:', line_strip, maxsplit=1)
            content = parts[1].strip() if len(parts) > 1 else ""
            if content:
                for c in re.split(r'[;,]', content):
                    c_clean = c.strip().strip('`"\'*.')
                    if c_clean and ' ' not in c_clean and len(c_clean) > 1:
                        cols.append(c_clean)
            in_include_section = True
            continue
            
        if in_include_section:
            if line_strip.startswith(('-', '*', '+', '•', '1.', '2.', '3.')):
                c_clean = line_strip.lstrip('-*+•1234567890. ').strip('`"\'')
                if c_clean and ' ' not in c_clean and len(c_clean) > 1:
                    cols.append(c_clean)
            elif ',' in line_strip:
                for c in re.split(r'[;,]', line_strip):
                    c_clean = c.strip().strip('`"\'*.')
                    if c_clean and ' ' not in c_clean and len(c_clean) > 1:
                        cols.append(c_clean)
            elif len(line_strip.split()) == 1:
                c_clean = line_strip.strip('`"\'*.')
                if c_clean and len(c_clean) > 1:
                    cols.append(c_clean)
            else:
                if not line_strip or len(line_strip.split()) > 4:
                    in_include_section = False
                    
    seen = set()
    result = []
    for c in cols:
        if c.lower() not in seen:
            seen.add(c.lower())
            result.append(c)
            
    return result


def generate_dataset_specification(user_request: str, row_count: int) -> DatasetSpecification:
    cache_key = _get_cache_key(user_request, row_count)
    with _cache_lock:
        if cache_key in _plan_cache:
            logger.info("[TEXT-SYNTHETIC] Returning cached dataset specification")
            return _plan_cache[cache_key]
            
    # Safety pre-extraction
    requested_columns = extract_requested_columns(user_request)
    
    # Run active minimal planner
    parsed = plan_dataset(user_request, row_count)
    
    # Map minimal spec keys to rich Pydantic DatasetSpecification expected by downstream code
    from .planner_normalizer import normalize_planner_output
    
    spec_dict = {
        "understanding": {
            "dataset_type": "Structured Dataset",
            "domain": parsed.get("dataset_name", "Structured Dataset"),
            "description": f"Generated dataset for {parsed.get('dataset_name', 'dataset')}",
            "entities": [],
            "requirements": []
        },
        "schema": {
            "columns": [
                {
                    "name": col["name"],
                    "semantic_type": col["semantic_type"],
                    "data_type": col.get("data_type", "text"),
                    "description": f"Column {col['name']}",
                    "nullable": False,
                    "categories": []
                }
                for col in parsed.get("columns", [])
            ]
        },
        "relationships": parsed.get("relationships", []),
        "constraints": parsed.get("constraints", []),
        "distributions": parsed.get("distributions", [])
    }
    
    # Post-generation columns safety layer alignment
    planned_names = {col["name"].lower(): col["name"] for col in spec_dict["schema"]["columns"]}
    for req_col in requested_columns:
        if req_col.lower() not in planned_names:
            logger.info(f"[PLANNER SAFETY] Column '{req_col}' was requested but missing in planned schema. Appending deterministically.")
            sem_type = "text"
            d_type = "text"
            req_col_lower = req_col.lower()
            if req_col_lower == "id" or req_col_lower.endswith("_id"):
                sem_type = "identifier"
            elif any(x in req_col_lower for x in ("date", "time")):
                sem_type = "datetime"
                d_type = "datetime"
            elif any(x in req_col_lower for x in ("qty", "quantity", "count", "num", "amount", "salary", "age", "temp", "pressure")):
                sem_type = "integer"
                d_type = "integer"
            elif any(x in req_col_lower for x in ("price", "rate", "cost", "ratio", "score")):
                sem_type = "float"
                d_type = "float"
            elif any(x in req_col_lower for x in ("status", "level", "type", "class", "gender", "category")):
                sem_type = "categorical"
            elif any(x in req_col_lower for x in ("is_", "has_", "active", "enabled")):
                sem_type = "boolean"
                d_type = "boolean"
                
            spec_dict["schema"]["columns"].append({
                "name": req_col,
                "semantic_type": sem_type,
                "data_type": d_type,
                "description": f"User requested field: {req_col}",
                "nullable": False,
                "categories": []
            })
            
    # Apply standard normalization for downstream modules compatibility
    spec_dict = normalize_planner_output(spec_dict)
    
    # Validate final specification object
    spec = DatasetSpecification(**spec_dict)
    
    # Print formatted output for Step 17 / Acceptance
    print("UNDERSTANDING")
    print(f"Domain: {spec.understanding.domain}")
    print(f"Type: {spec.understanding.dataset_type}")
    print(f"Description: {spec.understanding.description}")
    print()
    print("COLUMNS")
    for col in spec.schema.columns:
        print(f"{col.name}")
    print()
    print("RELATIONSHIPS")
    for rel in spec.relationships:
        print(f"{rel.source} -> {rel.target} ({rel.type})")
    print()
    print("CONSTRAINTS")
    for con in spec.constraints:
        print(f"{con.column}: {con.type}")
    print()
    print("DISTRIBUTIONS")
    for dist in spec.distributions:
        print(f"{dist.column}: {dist.distribution_type}")
        
    # Also log the structured output
    logger.info("UNDERSTANDING\n" + f"Domain: {spec.understanding.domain}\nType: {spec.understanding.dataset_type}\nDescription: {spec.understanding.description}")
    col_summary = [c.name for c in spec.schema.columns]
    logger.info("COLUMNS\n" + "\n".join(col_summary))
    rel_summary = [f"{rel.source} -> {rel.target} ({rel.type})" for rel in spec.relationships]
    logger.info("RELATIONSHIPS\n" + "\n".join(rel_summary))
    con_summary = [f"{con.column}: {con.type}" for con in spec.constraints]
    logger.info("CONSTRAINTS\n" + "\n".join(con_summary))
    dist_summary = [f"{dist.column}: {dist.distribution_type}" for dist in spec.distributions]
    logger.info("DISTRIBUTIONS\n" + "\n".join(dist_summary))
    
    with _cache_lock:
        _plan_cache[cache_key] = spec
        
    return spec

