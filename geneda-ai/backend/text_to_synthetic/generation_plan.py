from typing import List
from .models import GenerationPlan, RelationshipGraph, DatasetSchema
import networkx as nx

def build_generation_plan(schema: DatasetSchema, relationships: RelationshipGraph, rows: int, batch_size: int) -> GenerationPlan:
    # Build a dependency graph to determine the generation order
    # Node = column name, Edge = Target -> Source (meaning Target depends on Source)
    # Actually for "one-to-many" (e.g. patient -> appointments), patient must be generated first.
    # So edge is Source -> Target.
    
    G = nx.DiGraph()
    for col in schema.columns:
        G.add_node(col.name)
        
    for rel in relationships.relationships:
        if rel.source in G.nodes and rel.target in G.nodes:
            # target depends on source
            G.add_edge(rel.source, rel.target)
            
    try:
        order = list(nx.topological_sort(G))
    except nx.NetworkXUnfeasible:
        # Cycle detected, fallback to arbitrary order
        order = [col.name for col in schema.columns]
        
    batches = max(1, rows // batch_size + (1 if rows % batch_size > 0 else 0))
    
    return GenerationPlan(
        generation_order=order,
        batches=batches,
        rows_per_batch=batch_size
    )
