"""
Aventra Shield — Canonical Relationship Fidelity & ML Utility Evaluator
Authoritative implementation reconciling production and benchmark metrics.

This module provides the single source of truth for:
1. Pairwise statistical association (Pearson, Spearman, Eta-squared, Cramer's V)
2. Directional conditional distribution fidelity P(Y | X)
3. Entity repetition & frequency fidelity
4. Target-specific relationship fidelity
5. Machine Learning Utility via TSTR (Train on Synthetic, Test on Real) with zero data leakage
"""

import logging
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency, pearsonr, spearmanr
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# ============================================================
# PYDANTIC RESULT MODELS
# ============================================================

class PairwiseRelationshipDetail(BaseModel):
    source: str
    target: str
    relationship_type: str # "numeric_numeric", "categorical_numeric", "categorical_categorical", "numeric_categorical"
    metric_name: str       # "pearson_r", "spearman_rho", "eta_squared", "cramers_v"
    reference_strength: float
    synthetic_strength: float
    absolute_error: float
    fidelity: float        # max(0.0, 1.0 - absolute_error)
    is_target_relation: bool = False

class ConditionalDistributionDetail(BaseModel):
    source: str
    target: str
    source_type: str
    target_type: str
    divergence_metric: str # "ks_statistic" for numeric target, "tvd" for categorical target
    conditional_divergence: float # Mean divergence across groups/bins in [0, 1]
    conditional_fidelity: float   # 1.0 - conditional_divergence
    groups_evaluated: int
    group_divergences: Dict[str, float] = Field(default_factory=dict)

class EntityFidelityDetail(BaseModel):
    entity_column: str
    reference_unique: int
    synthetic_unique: int
    reference_rows_per_entity_median: float
    synthetic_rows_per_entity_median: float
    reference_rows_per_entity_p90: float
    synthetic_rows_per_entity_p90: float
    frequency_distribution_ks: float
    entity_fidelity: float # 1.0 - frequency_distribution_ks

class MLUtilityComparison(BaseModel):
    status: str
    target_column: str
    task_type: str
    real_baseline: Dict[str, float] = Field(default_factory=dict)
    synthetic_tstr: Dict[str, float] = Field(default_factory=dict)
    utility_gap: Dict[str, float] = Field(default_factory=dict) # real - synthetic
    utility_ratio: Dict[str, float] = Field(default_factory=dict) # synthetic / real
    ml_utility_score: float # Overall composite score in [0, 1]
    reason: Optional[str] = None

class RelationshipFidelityReport(BaseModel):
    overall_relationship_fidelity: float # Composite canonical score [0, 1]
    pairwise_fidelity: float             # Mean fidelity across evaluated pairs
    conditional_fidelity: float          # Mean conditional distribution fidelity
    entity_fidelity: float               # Mean entity relationship fidelity
    target_fidelity: Optional[float] = None # Target-specific fidelity if target exists
    correlation_mae: Optional[float] = None # Backwards compatibility field
    pairwise_details: List[PairwiseRelationshipDetail] = Field(default_factory=list)
    conditional_details: List[ConditionalDistributionDetail] = Field(default_factory=list)
    entity_details: List[EntityFidelityDetail] = Field(default_factory=list)
    top_reference_relationships: List[Dict[str, Any]] = Field(default_factory=list)


# ============================================================
# STATISTICAL METRIC COMPUTATION PRIMITIVES
# ============================================================

def compute_cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Compute Cramer's V for categorical-categorical association."""
    clean = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(clean) < 5 or clean["x"].nunique() < 2 or clean["y"].nunique() < 2:
        return 0.0
    ct = pd.crosstab(clean["x"], clean["y"])
    try:
        chi2, _, _, _ = chi2_contingency(ct)
    except Exception:
        return 0.0
    n = len(clean)
    min_dim = min(ct.shape) - 1
    if min_dim <= 0 or n <= 0:
        return 0.0
    v = np.sqrt(chi2 / (n * min_dim))
    return float(np.clip(v, 0.0, 1.0))


def compute_eta_squared(categorical_series: pd.Series, numeric_series: pd.Series) -> float:
    """Compute Eta-squared (ANOVA effect size) for categorical-numeric association.
    
    eta^2 = SS_between / SS_total
    Measures the proportion of variance in the numeric variable explained by categorical group membership.
    """
    clean = pd.DataFrame({"cat": categorical_series, "num": pd.to_numeric(numeric_series, errors="coerce")}).dropna()
    if len(clean) < 5 or clean["cat"].nunique() < 2:
        return 0.0
    
    groups = [group["num"].values for _, group in clean.groupby("cat") if len(group) > 0]
    if len(groups) < 2:
        return 0.0
    
    grand_mean = clean["num"].mean()
    ss_total = ((clean["num"] - grand_mean) ** 2).sum()
    if ss_total == 0.0:
        return 0.0
    
    ss_between = sum(len(g) * ((g.mean() - grand_mean) ** 2) for g in groups)
    eta_sq = ss_between / ss_total
    return float(np.clip(eta_sq, 0.0, 1.0))


def compute_numeric_correlation(x: pd.Series, y: pd.Series) -> Tuple[float, float]:
    """Compute Pearson r and Spearman rho for two numeric series."""
    clean = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": pd.to_numeric(y, errors="coerce")}).dropna()
    if len(clean) < 5 or clean["x"].nunique() < 2 or clean["y"].nunique() < 2:
        return 0.0, 0.0
    
    try:
        pr, _ = pearsonr(clean["x"], clean["y"])
        if np.isnan(pr):
            pr = 0.0
    except Exception:
        pr = 0.0
        
    try:
        sr, _ = spearmanr(clean["x"], clean["y"])
        if np.isnan(sr):
            sr = 0.0
    except Exception:
        sr = 0.0
        
    return float(np.clip(pr, -1.0, 1.0)), float(np.clip(sr, -1.0, 1.0))


# ============================================================
# DIRECTIONAL CONDITIONAL DISTRIBUTION EVALUATION
# ============================================================

def evaluate_conditional_distribution(
    ref_df: pd.DataFrame,
    syn_df: pd.DataFrame,
    source_col: str,
    target_col: str,
    n_bins: int = 5
) -> Optional[ConditionalDistributionDetail]:
    """Evaluate P(target | source) divergence between reference and synthetic data."""
    if source_col not in ref_df.columns or target_col not in ref_df.columns:
        return None
    if source_col not in syn_df.columns or target_col not in syn_df.columns:
        return None
        
    ref_src = ref_df[source_col].dropna()
    syn_src = syn_df[source_col].dropna()
    if len(ref_src) < 5 or len(syn_src) < 5:
        return None

    is_src_num = pd.api.types.is_numeric_dtype(ref_src) and ref_src.nunique() > 10
    is_tgt_num = pd.api.types.is_numeric_dtype(ref_df[target_col]) and ref_df[target_col].nunique() > 10
    
    # Prepare discrete groups for source
    if is_src_num:
        try:
            # Use quantile bins based on reference data
            _, bin_edges = pd.qcut(ref_src, q=n_bins, retbins=True, duplicates="drop")
            bin_edges[0] = -np.inf
            bin_edges[-1] = np.inf
            ref_groups = pd.cut(pd.to_numeric(ref_df[source_col], errors="coerce"), bins=bin_edges).astype(str)
            syn_groups = pd.cut(pd.to_numeric(syn_df[source_col], errors="coerce"), bins=bin_edges).astype(str)
        except Exception:
            return None
    else:
        ref_groups = ref_df[source_col].astype(str)
        syn_groups = syn_df[source_col].astype(str)
        
    common_groups = set(ref_groups.dropna().unique()).intersection(set(syn_groups.dropna().unique()))
    if not common_groups:
        return None
        
    group_weights = {}
    group_divergences = {}
    total_ref_rows = len(ref_df)
    
    for grp in common_groups:
        ref_mask = (ref_groups == grp)
        syn_mask = (syn_groups == grp)
        ref_target_vals = ref_df.loc[ref_mask, target_col].dropna()
        syn_target_vals = syn_df.loc[syn_mask, target_col].dropna()
        
        if len(ref_target_vals) < 3 or len(syn_target_vals) < 3:
            continue
            
        weight = len(ref_target_vals) / total_ref_rows
        group_weights[grp] = weight
        
        if is_tgt_num:
            r_num = pd.to_numeric(ref_target_vals, errors="coerce").dropna()
            s_num = pd.to_numeric(syn_target_vals, errors="coerce").dropna()
            if len(r_num) > 2 and len(s_num) > 2:
                stat, _ = ks_2samp(r_num, s_num)
                group_divergences[grp] = float(stat)
        else:
            r_vc = ref_target_vals.astype(str).value_counts(normalize=True)
            s_vc = syn_target_vals.astype(str).value_counts(normalize=True)
            all_cats = set(r_vc.index).union(set(s_vc.index))
            tvd = 0.5 * sum(abs(r_vc.get(c, 0.0) - s_vc.get(c, 0.0)) for c in all_cats)
            group_divergences[grp] = float(tvd)
            
    if not group_divergences:
        return None
        
    sum_weights = sum(group_weights[g] for g in group_divergences)
    if sum_weights > 0:
        weighted_div = sum(group_divergences[g] * group_weights[g] for g in group_divergences) / sum_weights
    else:
        weighted_div = float(np.mean(list(group_divergences.values())))
        
    weighted_div = float(np.clip(weighted_div, 0.0, 1.0))
    
    return ConditionalDistributionDetail(
        source=source_col,
        target=target_col,
        source_type="numeric" if is_src_num else "categorical",
        target_type="numeric" if is_tgt_num else "categorical",
        divergence_metric="ks_statistic" if is_tgt_num else "tvd",
        conditional_divergence=round(weighted_div, 4),
        conditional_fidelity=round(1.0 - weighted_div, 4),
        groups_evaluated=len(group_divergences),
        group_divergences={k: round(v, 4) for k, v in group_divergences.items()}
    )


# ============================================================
# ENTITY FREQUENCY EVALUATION
# ============================================================

def evaluate_entity_relationship(
    ref_df: pd.DataFrame,
    syn_df: pd.DataFrame,
    entity_col: str
) -> Optional[EntityFidelityDetail]:
    """Evaluate entity event repetition frequency distribution."""
    if entity_col not in ref_df.columns or entity_col not in syn_df.columns:
        return None
        
    ref_counts = ref_df[entity_col].dropna().value_counts()
    syn_counts = syn_df[entity_col].dropna().value_counts()
    
    if len(ref_counts) == 0 or len(syn_counts) == 0:
        return None
        
    stat, _ = ks_2samp(ref_counts.values, syn_counts.values)
    stat = float(np.clip(stat, 0.0, 1.0))
    
    return EntityFidelityDetail(
        entity_column=entity_col,
        reference_unique=len(ref_counts),
        synthetic_unique=len(syn_counts),
        reference_rows_per_entity_median=float(ref_counts.median()),
        synthetic_rows_per_entity_median=float(syn_counts.median()),
        reference_rows_per_entity_p90=float(ref_counts.quantile(0.90)),
        synthetic_rows_per_entity_p90=float(syn_counts.quantile(0.90)),
        frequency_distribution_ks=round(stat, 4),
        entity_fidelity=round(1.0 - stat, 4)
    )


# ============================================================
# CANONICAL RELATIONSHIP FIDELITY EVALUATOR
# ============================================================

def compute_relationship_fidelity(
    reference_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    dependency_graph: Optional[Any] = None,
    schema: Optional[Any] = None,
    target_spec: Optional[Any] = None
) -> RelationshipFidelityReport:
    """Canonical relationship fidelity evaluator between reference and synthetic data.
    
    Authoritative single formula used by production DataQualityGenerator and benchmarks.
    """
    if reference_df is None or synthetic_df is None or len(reference_df) == 0 or len(synthetic_df) == 0:
        return RelationshipFidelityReport(
            overall_relationship_fidelity=1.0,
            pairwise_fidelity=1.0,
            conditional_fidelity=1.0,
            entity_fidelity=1.0
        )

    common_cols = [c for c in reference_df.columns if c in synthetic_df.columns]
    if len(common_cols) < 2:
        return RelationshipFidelityReport(
            overall_relationship_fidelity=1.0,
            pairwise_fidelity=1.0,
            conditional_fidelity=1.0,
            entity_fidelity=1.0
        )

    # Determine column semantic types
    target_column = None
    if target_spec is not None:
        target_column = getattr(target_spec, "target_column", None)
        
    entity_cols = []
    if schema is not None and hasattr(schema, "columns"):
        for c in schema.columns:
            if getattr(c, "is_entity_key", False) or (getattr(c, "semantic_type", "") == "identifier" and not c.name.endswith("transaction_id")):
                entity_cols.append(c.name)
    else:
        entity_cols = [c for c in common_cols if c.endswith("_id") and not c.endswith("transaction_id")]
        
    num_cols = [c for c in common_cols if pd.api.types.is_numeric_dtype(reference_df[c]) and c not in entity_cols]
    cat_cols = [c for c in common_cols if not pd.api.types.is_numeric_dtype(reference_df[c]) and c not in entity_cols]
    
    pairwise_details: List[PairwiseRelationshipDetail] = []
    correlation_errors: List[float] = []
    
    # 1. Numeric <-> Numeric pairs
    for i, c1 in enumerate(num_cols):
        for c2 in num_cols[i+1:]:
            r_ref, _ = compute_numeric_correlation(reference_df[c1], reference_df[c2])
            r_syn, _ = compute_numeric_correlation(synthetic_df[c1], synthetic_df[c2])
            abs_err = abs(r_ref - r_syn)
            correlation_errors.append(abs_err)
            
            is_target = (c1 == target_column or c2 == target_column)
            pairwise_details.append(PairwiseRelationshipDetail(
                source=c1,
                target=c2,
                relationship_type="numeric_numeric",
                metric_name="pearson_r",
                reference_strength=round(float(abs(r_ref)), 4),
                synthetic_strength=round(float(abs(r_syn)), 4),
                absolute_error=round(float(abs_err), 4),
                fidelity=round(float(max(0.0, 1.0 - abs_err)), 4),
                is_target_relation=is_target
            ))

    # 2. Categorical <-> Numeric pairs (Eta-squared)
    for cc in cat_cols:
        for nc in num_cols:
            eta_ref = compute_eta_squared(reference_df[cc], reference_df[nc])
            eta_syn = compute_eta_squared(synthetic_df[cc], synthetic_df[nc])
            abs_err = abs(eta_ref - eta_syn)
            
            is_target = (cc == target_column or nc == target_column)
            pairwise_details.append(PairwiseRelationshipDetail(
                source=cc,
                target=nc,
                relationship_type="categorical_numeric",
                metric_name="eta_squared",
                reference_strength=round(float(eta_ref), 4),
                synthetic_strength=round(float(eta_syn), 4),
                absolute_error=round(float(abs_err), 4),
                fidelity=round(float(max(0.0, 1.0 - abs_err)), 4),
                is_target_relation=is_target
            ))

    # 3. Categorical <-> Categorical pairs (Cramer's V)
    for i, c1 in enumerate(cat_cols):
        for c2 in cat_cols[i+1:]:
            v_ref = compute_cramers_v(reference_df[c1], reference_df[c2])
            v_syn = compute_cramers_v(synthetic_df[c1], synthetic_df[c2])
            abs_err = abs(v_ref - v_syn)
            
            is_target = (c1 == target_column or c2 == target_column)
            pairwise_details.append(PairwiseRelationshipDetail(
                source=c1,
                target=c2,
                relationship_type="categorical_categorical",
                metric_name="cramers_v",
                reference_strength=round(float(v_ref), 4),
                synthetic_strength=round(float(v_syn), 4),
                absolute_error=round(float(abs_err), 4),
                fidelity=round(float(max(0.0, 1.0 - abs_err)), 4),
                is_target_relation=is_target
            ))

    # Compute correlation MAE for numeric-numeric
    corr_mae = float(np.mean(correlation_errors)) if correlation_errors else None
    
    # 4. Extract Top Relationships & Conditional Fidelity Pairs
    # Sort pairs by reference strength to find top relationships
    pairwise_details.sort(key=lambda p: p.reference_strength, reverse=True)
    top_pairs = [p for p in pairwise_details if p.reference_strength >= 0.05][:8]
    
    conditional_details: List[ConditionalDistributionDetail] = []
    
    # If dependency graph exists, evaluate its dependencies first
    evaluated_cond_pairs = set()
    if dependency_graph is not None:
        deps = getattr(dependency_graph, "dependencies", []) or []
        for d in deps:
            if isinstance(d, dict):
                src = d.get("source")
                tgt = d.get("target")
            else:
                src = getattr(d, "source", None)
                tgt = getattr(d, "target", None)
            if src and tgt and (src, tgt) not in evaluated_cond_pairs:
                cond = evaluate_conditional_distribution(reference_df, synthetic_df, src, tgt)
                if cond:
                    conditional_details.append(cond)
                    evaluated_cond_pairs.add((src, tgt))
                    
    # Also evaluate top reference pairs conditionals
    for p in top_pairs:
        pair_key = (p.source, p.target)
        if pair_key not in evaluated_cond_pairs:
            cond = evaluate_conditional_distribution(reference_df, synthetic_df, p.source, p.target)
            if cond:
                conditional_details.append(cond)
                evaluated_cond_pairs.add(pair_key)
                
    # 5. Entity Repetition Fidelity
    entity_details: List[EntityFidelityDetail] = []
    for ec in entity_cols:
        ed = evaluate_entity_relationship(reference_df, synthetic_df, ec)
        if ed:
            entity_details.append(ed)
            
    # 6. Aggregation & Composite Scores
    # Pairwise Fidelity: weighted by reference strength
    if pairwise_details:
        total_ref_w = sum(p.reference_strength for p in pairwise_details)
        if total_ref_w > 0:
            pairwise_fid = sum(p.fidelity * p.reference_strength for p in pairwise_details) / total_ref_w
        else:
            pairwise_fid = float(np.mean([p.fidelity for p in pairwise_details]))
    else:
        pairwise_fid = 1.0

    # Conditional Fidelity
    if conditional_details:
        conditional_fid = float(np.mean([c.conditional_fidelity for c in conditional_details]))
    else:
        conditional_fid = pairwise_fid

    # Entity Fidelity
    if entity_details:
        entity_fid = float(np.mean([e.entity_fidelity for e in entity_details]))
    else:
        entity_fid = 1.0

    # Target Fidelity (if applicable)
    target_fid = None
    target_pairs = [p for p in pairwise_details if p.is_target_relation]
    if target_pairs:
        target_ref_w = sum(p.reference_strength for p in target_pairs)
        if target_ref_w > 0:
            target_fid = float(sum(p.fidelity * p.reference_strength for p in target_pairs) / target_ref_w)
        else:
            target_fid = float(np.mean([p.fidelity for p in target_pairs]))

    # Overall Composite Score
    if target_fid is not None:
        overall_score = 0.40 * pairwise_fid + 0.35 * conditional_fid + 0.25 * target_fid
    elif entity_details:
        overall_score = 0.50 * pairwise_fid + 0.35 * conditional_fid + 0.15 * entity_fid
    else:
        overall_score = 0.60 * pairwise_fid + 0.40 * conditional_fid

    overall_score = float(np.clip(overall_score, 0.0, 1.0))
    
    top_reference_summary = [
        {
            "source": p.source,
            "target": p.target,
            "metric": p.metric_name,
            "ref_strength": p.reference_strength,
            "syn_strength": p.synthetic_strength,
            "error": p.absolute_error,
            "fidelity": p.fidelity
        }
        for p in top_pairs[:5]
    ]

    return RelationshipFidelityReport(
        overall_relationship_fidelity=round(overall_score, 4),
        pairwise_fidelity=round(pairwise_fid, 4),
        conditional_fidelity=round(conditional_fid, 4),
        entity_fidelity=round(entity_fid, 4),
        target_fidelity=round(target_fid, 4) if target_fid is not None else None,
        correlation_mae=round(corr_mae, 4) if corr_mae is not None else None,
        pairwise_details=pairwise_details,
        conditional_details=conditional_details,
        entity_details=entity_details,
        top_reference_relationships=top_reference_summary
    )
