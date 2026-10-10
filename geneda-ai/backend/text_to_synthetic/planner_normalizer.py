from typing import Dict, Any

def normalize_constraint(raw: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize raw planner constraint dictionaries into canonical fields
    for ConstraintSpec, without losing semantics.
    """
    if not isinstance(raw, dict):
        return raw

    normalized = raw.copy()

    # Ensure "type" exists (fallback to constraint_type if it was used)
    if "type" not in normalized and "constraint_type" in normalized:
        normalized["type"] = normalized["constraint_type"]
        
    return normalized

def normalize_relationship(raw: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize raw planner relationship dictionaries into canonical fields
    for RelationshipSpec.
    """
    if not isinstance(raw, dict):
        return raw

    normalized = raw.copy()

    # Ensure "type" exists
    if "type" not in normalized and "relationship_type" in normalized:
        normalized["type"] = normalized.pop("relationship_type")

    return normalized


def normalize_planner_output(raw: dict) -> dict:
    """
    Normalize a raw planner output dictionary into canonical DatasetSpecification
    format. Handles missing keys, null values, and field name variations.
    
    Used by understanding.py and test_planner_normalizer.py.
    """
    if not isinstance(raw, dict):
        return raw

    normalized = raw.copy()

    # ---- Understanding ----
    if "understanding" not in normalized:
        normalized["understanding"] = {
            "dataset_type": "Structured Dataset",
            "domain": normalized.get("dataset_name", "unknown"),
            "description": "",
            "entities": [],
            "requirements": []
        }
    elif not isinstance(normalized["understanding"], dict):
        normalized["understanding"] = {
            "dataset_type": "Structured Dataset",
            "domain": "unknown",
            "description": "",
            "entities": [],
            "requirements": []
        }
    else:
        u = normalized["understanding"]
        u.setdefault("dataset_type", "Structured Dataset")
        u.setdefault("domain", "unknown")
        u.setdefault("description", "")
        u.setdefault("entities", [])
        u.setdefault("requirements", [])
        
        # Flatten entity dicts to strings
        if isinstance(u["entities"], list):
            flat_entities = []
            for e in u["entities"]:
                if isinstance(e, dict):
                    flat_entities.append(e.get("name", str(e)))
                else:
                    flat_entities.append(str(e))
            u["entities"] = flat_entities
        
        # Flatten requirement dicts to strings
        if isinstance(u["requirements"], list):
            flat_reqs = []
            for r in u["requirements"]:
                if isinstance(r, dict):
                    entity = r.get("entity", "")
                    cols = r.get("required_columns", [])
                    if entity and cols:
                        flat_reqs.append(f"Required columns for {entity}: {', '.join(cols)}")
                    else:
                        flat_reqs.append(str(r))
                else:
                    flat_reqs.append(str(r))
            u["requirements"] = flat_reqs

    # ---- Schema ----
    if "schema" not in normalized:
        normalized["schema"] = {"columns": []}
    elif not isinstance(normalized["schema"], dict):
        # schema might be a flat list
        if isinstance(normalized["schema"], list):
            normalized["schema"] = {"columns": normalized["schema"]}
        else:
            normalized["schema"] = {"columns": []}
    else:
        # Might be dict but missing "columns"
        if "columns" not in normalized["schema"]:
            normalized["schema"]["columns"] = []

    # ---- Normalize columns ----
    cols = normalized["schema"].get("columns", [])
    if isinstance(cols, list):
        for col in cols:
            if not isinstance(col, dict):
                continue
            # field_name / column_name -> name
            if "name" not in col:
                for alt in ["field_name", "column_name", "col_name", "field"]:
                    if alt in col:
                        col["name"] = col.pop(alt)
                        break
            # datatype / type -> data_type
            if "data_type" not in col:
                for alt in ["datatype", "type", "dtype"]:
                    if alt in col:
                        col["data_type"] = col.pop(alt)
                        break
            # semantic -> semantic_type
            if "semantic_type" not in col:
                for alt in ["semantic", "sem_type"]:
                    if alt in col:
                        col["semantic_type"] = col.pop(alt)
                        break
            # is_nullable / required -> nullable
            if "nullable" not in col:
                if "is_nullable" in col:
                    col["nullable"] = col.pop("is_nullable")
                elif "required" in col:
                    col["nullable"] = not col.pop("required")
                else:
                    col["nullable"] = False
            
            had_semantic = "semantic_type" in col
            col.setdefault("data_type", "text")
            
            # Map data_type aliases
            _dt_map = {"str": "string", "decimal": "float", "number": "float", 
                       "int": "integer", "bool": "boolean", "varchar": "string"}
            if col["data_type"] in _dt_map:
                col["data_type"] = _dt_map[col["data_type"]]

            if not had_semantic:
                if col["data_type"] in ("float", "integer", "numeric", "boolean", "datetime", "categorical"):
                    col["semantic_type"] = col["data_type"]
                else:
                    col["semantic_type"] = "text"
            
            col.setdefault("semantic_type", "text")
            col.setdefault("description", f"Column {col.get('name', 'unknown')}")
            col.setdefault("categories", [])
            
            # Auto-detect identifier columns from name
            col_name = col.get("name", "").lower()
            if col_name.endswith("_id") or col_name == "id":
                if col["semantic_type"] in ("text", "str", "string", "integer"):
                    col["semantic_type"] = "identifier"
            
            # Map semantic_type aliases 
            _st_map = {"str": "text", "string": "text", "decimal": "float",
                       "number": "numeric", "enum": "categorical"}
            if col["semantic_type"] in _st_map:
                col["semantic_type"] = _st_map[col["semantic_type"]]

    # ---- Handle alternative top-level keys ----
    # relations -> relationships
    if "relations" in normalized and "relationships" not in normalized:
        normalized["relationships"] = normalized.pop("relations")
    
    # rules.constraints -> constraints, rules.distributions -> distributions
    if "rules" in normalized and isinstance(normalized["rules"], dict):
        rules = normalized["rules"]
        if "constraints" in rules and "constraints" not in normalized:
            normalized["constraints"] = rules["constraints"]
        if "distributions" in rules and "distributions" not in normalized:
            normalized["distributions"] = rules["distributions"]

    # ---- Ensure lists default to empty, not null or wrong type ----
    for key in ["relationships", "constraints", "distributions"]:
        if key not in normalized or normalized[key] is None or not isinstance(normalized[key], list):
            normalized[key] = []

    # ---- Normalize relationships ----
    norm_rels = []
    for r in normalized.get("relationships", []):
        if not isinstance(r, dict):
            continue
        nr = r.copy()
        # from/to -> source/target
        if "source" not in nr and "from" in nr:
            nr["source"] = nr.pop("from")
        if "target" not in nr and "to" in nr:
            nr["target"] = nr.pop("to")
        # key/key_to -> source/target (planner format)
        if "source" not in nr and "key" in nr:
            nr["source"] = nr.pop("key")
        if "target" not in nr and "key_to" in nr:
            nr["target"] = nr.pop("key_to")
        # relationship_type -> type
        if "type" not in nr and "relationship_type" in nr:
            nr["type"] = nr.pop("relationship_type")
        # Normalize underscore variants
        if "type" in nr:
            nr["type"] = nr["type"].replace("_", "-")
        norm_rels.append(nr)
    normalized["relationships"] = norm_rels

    # ---- Normalize constraints ----
    norm_cons = []
    for c in normalized.get("constraints", []):
        if not isinstance(c, dict):
            continue
        nc = normalize_constraint(c)
        
        # Handle operator-based constraints
        operator = nc.get("operator", "")
        value = nc.get("value")
        
        if operator in (">=", "gte", "gt", ">"):
            nc["min_value"] = value
            nc.setdefault("constraint_type", "range")
            nc.setdefault("type", "range")
        elif operator in ("<=", "lte", "lt", "<"):
            nc["max_value"] = value
            nc.setdefault("constraint_type", "range")
            nc.setdefault("type", "range")
        elif operator in ("in", "one_of", "enum"):
            nc["allowed_values"] = value
            nc.setdefault("constraint_type", "range")
            nc.setdefault("type", "range")
        
        # min_max -> range with min_value/max_value
        ct = nc.get("type", nc.get("constraint_type", ""))
        if ct == "min_max":
            nc["constraint_type"] = "range"
            nc["type"] = "range"
            if "min" in nc and "min_value" not in nc:
                nc["min_value"] = nc.pop("min")
            if "max" in nc and "max_value" not in nc:
                nc["max_value"] = nc.pop("max")
        
        # Ensure constraint_type
        if "constraint_type" not in nc:
            nc["constraint_type"] = nc.get("type", "unknown")
            
        norm_cons.append(nc)
    normalized["constraints"] = norm_cons

    # ---- Normalize distributions ----
    norm_dists = []
    for d in normalized.get("distributions", []):
        if not isinstance(d, dict):
            continue
        nd = d.copy()
        # dist_type -> distribution_type
        if "distribution_type" not in nd and "dist_type" in nd:
            dt = nd.pop("dist_type")
            _dist_map = {"enum": "categorical", "uniform": "uniform", "normal": "normal"}
            nd["distribution_type"] = _dist_map.get(dt, dt)
        # params -> parameters
        if "parameters" not in nd and "params" in nd:
            nd["parameters"] = nd.pop("params")
        norm_dists.append(nd)
    normalized["distributions"] = norm_dists

    return normalized
