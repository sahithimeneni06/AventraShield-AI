import os
import time
import pandas as pd
import numpy as np
from datetime import datetime

# Simple in-memory cache to prevent repeatedly retraining for same project if needed, 
# but usually generation is a heavy job. We'll cache by project_id just in case.
MODEL_CACHE = {}

def select_refinement_strategy(privacy_risk, quality_score, weak_regions, relationship_score=1.0):
    if privacy_risk > 0.05:
        return "increase_noise"
    elif relationship_score < 0.8:
        return "targeted_relationship_regeneration"
    elif quality_score < 0.8:
        return "targeted_regeneration"
    else:
        return "minor_adjustments"

def safe_sample(series, n, replace=True):
    if len(series) == 0:
        return pd.Series([np.nan] * n)
    return series.sample(n=n, replace=replace).reset_index(drop=True)

def generate_initial_synthetic(df, num_rows=None, project_id=None, logger=None):
    if num_rows is None:
        num_rows = len(df)
        
    start_time = time.time()
    
    if logger: logger("Step 2: Discovering empirical relationships in reference dataset...")
    from text_to_synthetic.relationship_discovery import RelationshipDiscoveryEngine
    from text_to_synthetic.generator_selector import GeneratorSelector
    from text_to_synthetic.statistical_generator import generate_statistical_dataset
    from text_to_synthetic.constraint_engine import ConstraintEngine
    from text_to_synthetic.models import GeneratorContext, ColumnSpec, GenerationRules, RelationshipGraph, DatasetSchema, DatasetSpecification
    
    rel_graph = RelationshipDiscoveryEngine.discover_relationships(df)
    if logger: logger(f"Step 2: Discovered {len(rel_graph.relationships)} relationships ({rel_graph.summary.get('high_strength_count', 0)} HIGH strength).")
    
    if logger: logger("Step 3: Selecting optimal synthesis architecture...")
    strategy = GeneratorSelector.evaluate_and_select(
        df=df,
        discovered_relationships=rel_graph
    )
    if logger: logger(f"Step 3: Selected Generator: {strategy.selected_primary}")
    
    # Build schema
    columns = []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            dt = "integer" if df[col].dtype in (np.int32, np.int64) else "float"
            columns.append(ColumnSpec(name=col, data_type=dt, semantic_type="numeric", min_value=float(df[col].min()), max_value=float(df[col].max())))
        else:
            is_id = col.endswith("_id") or col in ("id", "index") or df[col].nunique() == len(df)
            st = "identifier" if is_id else "categorical"
            cats = df[col].dropna().unique().tolist()
            columns.append(ColumnSpec(name=col, data_type="string", semantic_type=st, categories=cats, is_entity_key=is_id))
            
    from text_to_synthetic.models import GeneratorContext, ColumnSpec, GenerationRules, RelationshipGraph, DatasetSchema, DatasetSpecification, UnderstandingSpec
    
    schema = DatasetSchema(columns=columns)
    spec = DatasetSpecification(
        schema=schema, 
        constraints=[], 
        distributions=[],
        understanding=UnderstandingSpec(domain="Banking", entities=[])
    )
    
    ctx = GeneratorContext(
        schema={"columns": columns},
        generation_plan={"ordered_columns": [c.name for c in columns], "dependencies": {}},
        runtime_config={},
        relationship_graph=RelationshipGraph(relationships=[]),
        categorical_specs={},
        compiled_rules=GenerationRules(constraints=[], distributions=[], missingness=[], outliers=[]),
        random_seed=42
    )
    
    from text_to_synthetic.models import DependencyGraph
    dep_graph = DependencyGraph(dependencies=rel_graph.top_dependencies)
    
    if logger: logger(f"Step 4: Sampling {num_rows} relationship-aware synthetic rows...")
    synthetic_data = generate_statistical_dataset(
        context=ctx,
        row_count=num_rows,
        rng=np.random.default_rng(42),
        dependency_graph=dep_graph,
        reference_df=df
    )
    
    if logger: logger("Step 5: Validating and repairing business constraints...")
    synthetic_data, constraint_rep = ConstraintEngine.validate_and_repair(synthetic_data, spec, repair=True)
    
    if logger: logger(f"Step 5 completed in {time.time() - start_time:.2f}s")
    return synthetic_data
