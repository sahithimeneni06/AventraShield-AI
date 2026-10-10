import re
import logging
from typing import List, Dict, Any, Tuple
from .models import DatasetSpecification, DatasetSchema, ColumnSpec, UnderstandingSpec

logger = logging.getLogger(__name__)

# Basic Semantic Map for synonyms (Optional/Expandable)
SEMANTIC_SYNONYMS = {
    "risklevel": "risk_level",
    "risk": "risk_level",
    "risk_score": "risk_level",
    "riskcategory": "risk_level",
    "transactionrisk": "risk_level",
    
    "customerid": "customer_id",
    "purchasedate": "purchase_date",
    "deliverytime": "delivery_time",
    "transactionid": "transaction_id",
    "accountid": "account_id",
    
    "patientid": "patient_id",
    "doctorid": "doctor_id",
    
    "productid": "product_id",
    "orderid": "order_id"
}

def normalize_column_name(name: str) -> str:
    """
    Normalizes a column name to canonical snake_case.
    RiskLevel -> risk_level
    riskLevel -> risk_level
    Risk-Level -> risk_level
    Risk Level -> risk_level
    RISK_LEVEL -> risk_level
    """
    if not name:
        return ""
        
    # Replace hyphens and spaces with underscores
    name_mod = re.sub(r'[-\s]', '_', name)
    
    # Insert underscores between lowercase and uppercase letters (camelCase / PascalCase)
    name_mod = re.sub(r'([a-z])([A-Z])', r'\1_\2', name_mod)
    
    # Convert to lowercase
    name_mod = name_mod.lower()
    
    # Replace multiple underscores with a single underscore
    name_mod = re.sub(r'_+', '_', name_mod)
    
    # Trim leading/trailing underscores
    name_mod = name_mod.strip('_')
    
    # Check for semantic mapping (no underscores format for lookup)
    lookup_key = name_mod.replace('_', '')
    if lookup_key in SEMANTIC_SYNONYMS:
        return SEMANTIC_SYNONYMS[lookup_key]
        
    return name_mod

def _normalize_constraints(constraints: List[Any], col_map: Dict[str, str]) -> List[Any]:
    norm_consts = []
    for c in constraints:
        c_dict = c if isinstance(c, dict) else c.model_dump()
        if "column" in c_dict and c_dict["column"] in col_map:
            c_dict["column"] = col_map[c_dict["column"]]
        if "key" in c_dict and isinstance(c_dict["key"], list):
            c_dict["key"] = [col_map.get(k, k) for k in c_dict["key"]]
        elif "key" in c_dict and isinstance(c_dict["key"], str) and c_dict["key"] in col_map:
            c_dict["key"] = col_map[c_dict["key"]]
        if "target" in c_dict and c_dict["target"] in col_map:
            c_dict["target"] = col_map[c_dict["target"]]
        norm_consts.append(c_dict)
    return norm_consts

def _normalize_relationships(relationships: List[Any], col_map: Dict[str, str]) -> List[Any]:
    norm_rels = []
    for r in relationships:
        r_dict = r if isinstance(r, dict) else r.model_dump()
        if "source" in r_dict and r_dict["source"] in col_map:
            r_dict["source"] = col_map[r_dict["source"]]
        if "target" in r_dict and r_dict["target"] in col_map:
            r_dict["target"] = col_map[r_dict["target"]]
        if "key" in r_dict and r_dict["key"] in col_map:
            r_dict["key"] = col_map[r_dict["key"]]
        norm_rels.append(r_dict)
    return norm_rels

def _normalize_distributions(distributions: List[Any], col_map: Dict[str, str]) -> List[Any]:
    norm_dists = []
    for d in distributions:
        d_dict = d if isinstance(d, dict) else d.model_dump()
        if "column" in d_dict and d_dict["column"] in col_map:
            d_dict["column"] = col_map[d_dict["column"]]
        norm_dists.append(d_dict)
    return norm_dists

def normalize_schema(spec: DatasetSpecification) -> Tuple[DatasetSpecification, Dict[str, str]]:
    """
    Normalizes a full dataset specification.
    Updates the schema columns, relationships, constraints, and distributions to use canonical names.
    Returns the normalized spec and a mapping from canonical_name -> original_name (for final export).
    """
    logger.info("Normalizing schema column names...")
    
    col_map_fwd = {} # original -> canonical
    col_map_bwd = {} # canonical -> original
    
    new_columns = []
    raw_names = []
    canonical_names = []
    
    for col in spec.schema.columns:
        canonical = normalize_column_name(col.name)
        
        # Prevent collisions if normalization maps two different original columns to the same canonical column
        idx = 1
        base_canonical = canonical
        while canonical in col_map_bwd and col_map_bwd[canonical] != col.name:
            canonical = f"{base_canonical}_{idx}"
            idx += 1
            
        col_map_fwd[col.name] = canonical
        col_map_bwd[canonical] = col.name
        
        new_col = col.model_copy()
        new_col.name = canonical # Set the active name to canonical
        new_col.canonical_name = canonical
        new_col.original_name = col.name # Save the original name
        new_columns.append(new_col)
        
        raw_names.append(col.name)
        canonical_names.append(canonical)
        
    logger.info(f"RAW COLUMNS: {raw_names}")
    logger.info(f"CANONICAL COLUMNS: {canonical_names}")
    
    # Create new schema
    new_schema = DatasetSchema(columns=new_columns)
    
    # Normalize dependencies
    new_constraints = _normalize_constraints(spec.constraints, col_map_fwd) if getattr(spec, "constraints", None) else []
    new_relationships = _normalize_relationships(spec.relationships, col_map_fwd) if getattr(spec, "relationships", None) else []
    new_distributions = _normalize_distributions(spec.distributions, col_map_fwd) if getattr(spec, "distributions", None) else []
    
    # Create normalized spec using dict to bypass validation issues on raw models
    norm_spec = DatasetSpecification(
        understanding=spec.understanding.model_dump(),
        schema=new_schema.model_dump(),
        relationships=new_relationships,
        constraints=new_constraints,
        distributions=new_distributions
    )
    
    return norm_spec, col_map_bwd
