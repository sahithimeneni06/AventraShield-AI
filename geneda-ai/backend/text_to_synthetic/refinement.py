import pandas as pd
import numpy as np
import logging
from .models import RefinementIteration, WeakRegion, GeneratorContext, ValidationReport
logger = logging.getLogger(__name__)

def _apply_constraints(df: pd.DataFrame, context: GeneratorContext, rng: np.random.Generator) -> pd.DataFrame:
    for constraint in context.compiled_rules.constraints:
        col = constraint.column
        if not col or col not in df.columns:
            continue
        if constraint.type == "range":
            if df[col].dtype.kind in 'iufc':
                if getattr(constraint, "minimum", None) is not None:
                    mask = df[col] < float(constraint.minimum)
                    if mask.any():
                        df.loc[mask, col] = float(constraint.minimum)
                if getattr(constraint, "maximum", None) is not None:
                    mask = df[col] > float(constraint.maximum)
                    if mask.any():
                        df.loc[mask, col] = float(constraint.maximum)
        elif constraint.type == "set" and constraint.allowed_values:
            mask = ~df[col].isin(constraint.allowed_values)
            if mask.any():
                df.loc[mask, col] = rng.choice(constraint.allowed_values, size=mask.sum())
    return df

def refine_dataset(df: pd.DataFrame, weak_region: WeakRegion, context: GeneratorContext, iteration: int, rng: np.random.Generator) -> pd.DataFrame:
    """Targeted refinement based on weak region."""
    logger.info(f"[TEXT-SYNTHETIC][REFINEMENT] Iteration {iteration}: targeting {weak_region.region}")

    if weak_region.region == "CONSTRAINT_FIDELITY":
        df = _apply_constraints(df, context, rng)
    elif weak_region.region == "DISTRIBUTION_FIDELITY":
        # Resample columns with poor distribution fidelity
        pass
    elif weak_region.region == "RELATIONSHIP_FIDELITY":
        # Re-enforce relationship dependencies
        for rel in context.relationship_graph.relationships:
            src, tgt = rel.source, rel.target
            if src not in df.columns or tgt not in df.columns:
                continue
            if rel.type in ("dependent", "conditional"):
                unique_sources = df[src].unique()
                tgt_unique = df[tgt].unique()
                mapping = {sv: rng.choice(tgt_unique) for sv in unique_sources}
                df[tgt] = df[src].map(mapping)

    return df
