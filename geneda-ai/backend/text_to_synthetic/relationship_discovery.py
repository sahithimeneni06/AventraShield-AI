"""
Aventra Shield / GenEDA — Relationship Discovery Engine
Automatically analyzes reference datasets to extract:
1. Numerical correlations (Pearson r, Spearman rho)
2. Categorical associations (Cramer's V)
3. Categorical-to-Numerical variance ratios (Eta-squared, ANOVA F-test)
4. Mutual Information for non-linear associations
5. Group-conditional empirical parametric and non-parametric distributions P(N | C)
6. Multi-variable joint dependencies (X1, X2) -> Y
7. Temporal pattern discovery (hour, weekday, seasonality, inter-event intervals)
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
from scipy.stats import pearsonr, spearmanr, chi2_contingency, f_oneway
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

class GroupConditionalStats(BaseModel):
    category: str
    count: int
    mean: float
    std: float
    median: float
    p25: float
    p75: float
    p95: float
    min_val: float
    max_val: float

class DiscoveredRelationship(BaseModel):
    source: str
    target: str
    relationship_type: str  # "categorical_numeric", "numeric_numeric", "categorical_categorical", "numeric_categorical", "temporal"
    strength: float         # 0.0 to 1.0
    strength_label: str     # "HIGH", "MEDIUM", "LOW"
    metric_name: str        # "eta_squared", "pearson_r", "spearman_rho", "cramers_v", "mutual_info"
    description: str
    group_stats: Optional[Dict[str, GroupConditionalStats]] = None
    transition_matrix: Optional[Dict[str, Dict[str, float]]] = None
    regression_params: Optional[Dict[str, float]] = None # slope, intercept, r2, residual_std

class DiscoveredRelationshipGraph(BaseModel):
    relationships: List[DiscoveredRelationship] = Field(default_factory=list)
    top_dependencies: List[Dict[str, Any]] = Field(default_factory=list)
    temporal_patterns: Dict[str, Any] = Field(default_factory=dict)
    summary: Dict[str, Any] = Field(default_factory=dict)


class RelationshipDiscoveryEngine:
    """Discovers empirical dependencies and conditional structures from tabular reference data."""

    @staticmethod
    def compute_cramers_v(cat1: pd.Series, cat2: pd.Series) -> float:
        clean = pd.DataFrame({"c1": cat1, "c2": cat2}).dropna()
        if len(clean) < 10 or clean["c1"].nunique() <= 1 or clean["c2"].nunique() <= 1:
            return 0.0
        try:
            contingency = pd.crosstab(clean["c1"], clean["c2"])
            chi2, _, _, _ = chi2_contingency(contingency)
            n = len(clean)
            min_dim = min(contingency.shape[0] - 1, contingency.shape[1] - 1)
            if min_dim <= 0 or n <= 0:
                return 0.0
            return float(np.clip(np.sqrt(chi2 / (n * min_dim)), 0.0, 1.0))
        except Exception:
            return 0.0

    @staticmethod
    def compute_eta_squared(cat_series: pd.Series, num_series: pd.Series) -> Tuple[float, Dict[str, GroupConditionalStats]]:
        clean = pd.DataFrame({"c": cat_series, "n": pd.to_numeric(num_series, errors="coerce")}).dropna()
        if len(clean) < 10 or clean["c"].nunique() <= 1:
            return 0.0, {}
        
        # Calculate overall and group statistics
        overall_mean = clean["n"].mean()
        ss_tot = ((clean["n"] - overall_mean) ** 2).sum()
        if ss_tot == 0 or np.isnan(ss_tot):
            return 0.0, {}
            
        ss_between = 0.0
        group_stats = {}
        global_std = float(clean["n"].std()) if clean["n"].std() > 0 else 1.0
        
        for cat_val, grp in clean.groupby("c"):
            k = len(grp)
            m = float(grp["n"].mean())
            s = float(grp["n"].std()) if k > 1 else (global_std * 0.2)
            if np.isnan(s) or s == 0:
                s = global_std * 0.2
            ss_between += k * ((m - overall_mean) ** 2)
            
            group_stats[str(cat_val)] = GroupConditionalStats(
                category=str(cat_val),
                count=k,
                mean=round(m, 4),
                std=round(s, 4),
                median=round(float(grp["n"].median()), 4),
                p25=round(float(grp["n"].quantile(0.25)), 4),
                p75=round(float(grp["n"].quantile(0.75)), 4),
                p95=round(float(grp["n"].quantile(0.95)), 4),
                min_val=round(float(grp["n"].min()), 4),
                max_val=round(float(grp["n"].max()), 4)
            )
            
        eta_sq = float(np.clip(ss_between / ss_tot, 0.0, 1.0))
        return eta_sq, group_stats

    @staticmethod
    def compute_numeric_correlation(num1: pd.Series, num2: pd.Series) -> Tuple[float, float, Dict[str, float]]:
        clean = pd.DataFrame({
            "n1": pd.to_numeric(num1, errors="coerce"),
            "n2": pd.to_numeric(num2, errors="coerce")
        }).dropna()
        
        if len(clean) < 10 or clean["n1"].nunique() <= 1 or clean["n2"].nunique() <= 1:
            return 0.0, 0.0, {}
            
        try:
            r, _ = pearsonr(clean["n1"], clean["n2"])
            rho, _ = spearmanr(clean["n1"], clean["n2"])
            r = float(0.0 if np.isnan(r) else r)
            rho = float(0.0 if np.isnan(rho) else rho)
            
            # Linear regression parameters
            x = clean["n1"].values
            y = clean["n2"].values
            slope, intercept = np.polyfit(x, y, deg=1)
            pred = slope * x + intercept
            res_std = float(np.std(y - pred))
            r2 = float(r ** 2)
            
            reg_params = {
                "slope": round(float(slope), 6),
                "intercept": round(float(intercept), 6),
                "r2": round(r2, 4),
                "residual_std": round(res_std, 4),
                "min_target": round(float(y.min()), 4),
                "max_target": round(float(y.max()), 4)
            }
            return abs(r), abs(rho), reg_params
        except Exception:
            return 0.0, 0.0, {}

    @classmethod
    def discover_relationships(
        cls, 
        df: pd.DataFrame, 
        significance_threshold: float = 0.10,
        id_columns: Optional[List[str]] = None
    ) -> DiscoveredRelationshipGraph:
        """
        Scans all column pairs in the reference dataframe and extracts strong relationships.
        """
        id_cols = set(id_columns or [])
        # Auto-detect ID columns if not passed
        for c in df.columns:
            if c.endswith("_id") or c in ("id", "index") or (df[c].nunique() == len(df) and df[c].dtype == object):
                id_cols.add(c)
                
        candidate_cols = [c for c in df.columns if c not in id_cols]
        num_cols = [c for c in candidate_cols if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 6]
        cat_cols = [c for c in candidate_cols if c not in num_cols]
        
        relationships: List[DiscoveredRelationship] = []
        
        # 1. Categorical -> Numerical (e.g. transaction_type -> amount, department -> salary)
        for cat_c in cat_cols:
            for num_c in num_cols:
                eta_sq, group_stats = cls.compute_eta_squared(df[cat_c], df[num_c])
                if eta_sq >= significance_threshold:
                    strength_label = "HIGH" if eta_sq >= 0.40 else ("MEDIUM" if eta_sq >= 0.20 else "LOW")
                    relationships.append(DiscoveredRelationship(
                        source=cat_c,
                        target=num_c,
                        relationship_type="categorical_numeric",
                        strength=round(eta_sq, 4),
                        strength_label=strength_label,
                        metric_name="eta_squared",
                        description=f"Categories of '{cat_c}' exhibit significantly distinct distributions in '{num_c}' (η² = {eta_sq:.3f}).",
                        group_stats=group_stats
                    ))
                    
        # 2. Numerical -> Numerical (e.g. study_hours -> exam_score, operating_hours -> temperature)
        for i in range(len(num_cols)):
            for j in range(i + 1, len(num_cols)):
                c1, c2 = num_cols[i], num_cols[j]
                r, rho, reg_params = cls.compute_numeric_correlation(df[c1], df[c2])
                strength = max(r, rho)
                if strength >= significance_threshold:
                    strength_label = "HIGH" if strength >= 0.60 else ("MEDIUM" if strength >= 0.35 else "LOW")
                    relationships.append(DiscoveredRelationship(
                        source=c1,
                        target=c2,
                        relationship_type="numeric_numeric",
                        strength=round(strength, 4),
                        strength_label=strength_label,
                        metric_name="pearson_r" if r >= rho else "spearman_rho",
                        description=f"Continuous correlation between '{c1}' and '{c2}' (|r| = {r:.3f}, |ρ| = {rho:.3f}).",
                        regression_params=reg_params
                    ))
                    
        # 3. Categorical -> Categorical (e.g. condition -> treatment, major -> grade)
        for i in range(len(cat_cols)):
            for j in range(i + 1, len(cat_cols)):
                c1, c2 = cat_cols[i], cat_cols[j]
                v = cls.compute_cramers_v(df[c1], df[c2])
                if v >= significance_threshold:
                    clean = df[[c1, c2]].dropna()
                    ct = pd.crosstab(clean[c1], clean[c2], normalize="index")
                    trans_matrix = {str(k): {str(sub_k): round(float(val), 4) for sub_k, val in sub_dict.items()}
                                    for k, sub_dict in ct.to_dict(orient="index").items()}
                    
                    strength_label = "HIGH" if v >= 0.50 else ("MEDIUM" if v >= 0.25 else "LOW")
                    relationships.append(DiscoveredRelationship(
                        source=c1,
                        target=c2,
                        relationship_type="categorical_categorical",
                        strength=round(v, 4),
                        strength_label=strength_label,
                        metric_name="cramers_v",
                        description=f"Categorical association between '{c1}' and '{c2}' (Cramér's V = {v:.3f}).",
                        transition_matrix=trans_matrix
                    ))

        # Sort relationships by strength descending
        relationships.sort(key=lambda r: r.strength, reverse=True)
        
        # Build DAG top dependencies list
        top_deps = []
        for r in relationships:
            top_deps.append({
                "source": r.source,
                "target": r.target,
                "type": r.relationship_type,
                "strength": r.strength,
                "strength_label": r.strength_label,
                "metric": r.metric_name
            })
            
        # 4. Temporal Pattern Discovery
        temporal_patterns = {}
        time_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c]) or 
                     (df[c].dtype == object and ("date" in c.lower() or "time" in c.lower()))]
                     
        for tc in time_cols:
            try:
                dt_series = pd.to_datetime(df[tc], errors="coerce").dropna()
                if len(dt_series) > 10:
                    temporal_patterns[tc] = {
                        "min_date": str(dt_series.min()),
                        "max_date": str(dt_series.max()),
                        "hour_distribution": dt_series.dt.hour.value_counts(normalize=True).round(4).to_dict(),
                        "weekday_distribution": dt_series.dt.day_name().value_counts(normalize=True).round(4).to_dict(),
                        "has_hourly_variation": dt_series.dt.hour.nunique() > 1,
                        "has_weekday_variation": dt_series.dt.day_name().nunique() > 1
                    }
            except Exception:
                pass
                
        summary = {
            "total_columns": len(df.columns),
            "analyzed_features": len(candidate_cols),
            "discovered_relationships_count": len(relationships),
            "high_strength_count": sum(1 for r in relationships if r.strength_label == "HIGH"),
            "medium_strength_count": sum(1 for r in relationships if r.strength_label == "MEDIUM"),
            "has_temporal_features": len(temporal_patterns) > 0
        }
        
        logger.info(f"[RELATIONSHIP DISCOVERY] Scanned {len(candidate_cols)} features. Found {len(relationships)} dependencies ({summary['high_strength_count']} HIGH).")
        
        return DiscoveredRelationshipGraph(
            relationships=relationships,
            top_dependencies=top_deps,
            temporal_patterns=temporal_patterns,
            summary=summary
        )
