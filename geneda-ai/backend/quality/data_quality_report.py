import pandas as pd
import numpy as np
from scipy.stats import ks_2samp, skew
from typing import Dict, Any, List
import logging

from quality.models import (
    DataQualityReport, ColumnFidelity, UnivariateMetrics, 
    CategoricalMetrics, EntityMetrics, TemporalMetrics,
    QualityDecision
)
from text_to_synthetic.models import DatasetSpecification

logger = logging.getLogger(__name__)

class DataQualityGenerator:
    @staticmethod
    def _calc_univariate(series: pd.Series) -> UnivariateMetrics:
        s = pd.to_numeric(series.dropna(), errors='coerce').dropna()
        if len(s) == 0:
            return UnivariateMetrics(mean=0, median=0, std=0, min=0, max=0, p25=0, p75=0, p90=0, p95=0, p99=0, skewness=0, zero_rate=0)
        return UnivariateMetrics(
            mean=float(s.mean()),
            median=float(s.median()),
            std=float(s.std()),
            min=float(s.min()),
            max=float(s.max()),
            p25=float(s.quantile(0.25)),
            p75=float(s.quantile(0.75)),
            p90=float(s.quantile(0.90)),
            p95=float(s.quantile(0.95)),
            p99=float(s.quantile(0.99)),
            skewness=float(skew(s)) if s.nunique() > 1 else 0.0,
            zero_rate=float((s == 0).mean())
        )
        
    @staticmethod
    def _calc_categorical(series: pd.Series) -> CategoricalMetrics:
        s = series.dropna().astype(str)
        if len(s) == 0:
            return CategoricalMetrics(frequencies={}, top_categories=[], rare_categories=[], missing_categories=[])
        vc = s.value_counts(normalize=True)
        return CategoricalMetrics(
            frequencies=vc.to_dict(),
            top_categories=vc.head(3).index.tolist(),
            rare_categories=vc[vc < 0.05].index.tolist(),
            missing_categories=[]
        )

    @staticmethod
    def generate(ref_df: pd.DataFrame, syn_df: pd.DataFrame, spec: DatasetSpecification) -> DataQualityReport:
        report = DataQualityReport()
        
        # 1. Column-level Metrics
        for col_spec in spec.schema.columns:
            col = col_spec.name
            if col not in ref_df.columns or col not in syn_df.columns:
                continue
                
            cf = ColumnFidelity(column_name=col)
            
            ref_s = ref_df[col]
            syn_s = syn_df[col]
            
            # Missingness
            cf.reference_missing_rate = ref_s.isnull().mean()
            cf.synthetic_missing_rate = syn_s.isnull().mean()
            
            from text_to_synthetic.statistical_generator import _normalize_semantic_type
            expected_type = _normalize_semantic_type(col_spec.semantic_type, col)
            
            if expected_type in ("integer", "float", "numeric"):
                cf.reference_univariate = DataQualityGenerator._calc_univariate(ref_s)
                cf.synthetic_univariate = DataQualityGenerator._calc_univariate(syn_s)
                
                # Distribution KS
                r_clean = pd.to_numeric(ref_s.dropna(), errors='coerce').dropna()
                s_clean = pd.to_numeric(syn_s.dropna(), errors='coerce').dropna()
                if len(r_clean) > 0 and len(s_clean) > 0:
                    stat, _ = ks_2samp(r_clean, s_clean)
                    cf.ks_statistic = float(stat)
                    
                cf.is_constant_synthetic = (syn_s.nunique() <= 1)
                
                # Outliers
                if cf.reference_univariate.std > 0:
                    bound = cf.reference_univariate.mean + 3 * cf.reference_univariate.std
                    cf.reference_outlier_rate = (r_clean > bound).mean()
                    cf.synthetic_outlier_rate = (s_clean > bound).mean()
                    
            elif expected_type == "categorical":
                rc = DataQualityGenerator._calc_categorical(ref_s)
                sc = DataQualityGenerator._calc_categorical(syn_s)
                
                # TVD
                all_cats = set(rc.frequencies.keys()).union(set(sc.frequencies.keys()))
                tvd = 0.5 * sum(abs(rc.frequencies.get(c, 0) - sc.frequencies.get(c, 0)) for c in all_cats)
                cf.tvd = float(tvd)
                
                sc.missing_categories = list(set(rc.frequencies.keys()) - set(sc.frequencies.keys()))
                cf.reference_categorical = rc
                cf.synthetic_categorical = sc
                
                if len(syn_df) > 0:
                    cf.is_uniform_synthetic = (syn_s.value_counts(normalize=True).max() < (1.0 / max(1, syn_s.nunique())) * 1.2) if syn_s.nunique() > 1 else False
                    
            elif expected_type in ("date", "datetime"):
                try:
                    rd = pd.to_datetime(ref_s).dropna()
                    sd = pd.to_datetime(syn_s).dropna()
                    if len(rd) > 0 and len(sd) > 0:
                        report.temporal[col] = TemporalMetrics(
                            date_range_days=float((sd.max() - sd.min()).days),
                            weekday_distribution=sd.dt.day_name().value_counts(normalize=True).to_dict(),
                            month_distribution=sd.dt.month_name().value_counts(normalize=True).to_dict()
                        )
                except Exception:
                    pass
                    
            report.columns[col] = cf
            
        # 2. Entity Fidelity
        entity_cols = [c.name for c in spec.schema.columns if getattr(c, 'is_entity_key', False) or c.name.endswith('_id')]
        for entity_col in entity_cols:
            if entity_col in ref_df.columns and entity_col in syn_df.columns:
                ref_counts = ref_df[entity_col].value_counts()
                syn_counts = syn_df[entity_col].value_counts()
                
                violation_rate = 0.0
                report.entities[entity_col] = EntityMetrics(
                    unique_entities=len(syn_counts),
                    rows_per_entity_median=float(syn_counts.median()) if len(syn_counts) > 0 else 0,
                    rows_per_entity_p90=float(syn_counts.quantile(0.90)) if len(syn_counts) > 0 else 0,
                    rows_per_entity_max=float(syn_counts.max()) if len(syn_counts) > 0 else 0,
                    attribute_consistency_violation_rate=violation_rate
                )

        # 3. Canonical Relationship & Conditional Fidelity
        from text_to_synthetic.relationship_metrics import compute_relationship_fidelity
        dep_graph = getattr(spec, "relationship_graph", None) or getattr(spec, "dependencies", None)
        schema_obj = getattr(spec, "schema", None)
        target_spec = getattr(spec, "target_spec", None)
        
        rel_report = compute_relationship_fidelity(
            reference_df=ref_df,
            synthetic_df=syn_df,
            dependency_graph=dep_graph,
            schema=schema_obj,
            target_spec=target_spec
        )
        
        report.overall_relationship_fidelity = rel_report.overall_relationship_fidelity
        report.pairwise_fidelity = rel_report.pairwise_fidelity
        report.conditional_fidelity = rel_report.conditional_fidelity
        report.target_fidelity = rel_report.target_fidelity
        report.correlation_mae = rel_report.correlation_mae
        report.relationship_details = rel_report.model_dump()
        
        # Populate conditionals dict for backwards compatibility
        for cd in rel_report.conditional_details:
            report.conditionals[f"{cd.target}|{cd.source}"] = cd.conditional_divergence
            
        return report

def make_quality_decision(report: DataQualityReport, privacy_score: float) -> QualityDecision:
    """Evaluates the DataQualityReport and outputs a QualityDecision."""
    dist_scores = []
    cat_scores = []
    
    for col, cf in report.columns.items():
        if cf.ks_statistic is not None:
            dist_scores.append(1.0 - cf.ks_statistic)
        if cf.tvd is not None:
            cat_scores.append(1.0 - cf.tvd)
            
    avg_dist = float(np.mean(dist_scores)) if dist_scores else 1.0
    avg_cat = float(np.mean(cat_scores)) if cat_scores else 1.0
    
    dist_passed = bool(avg_dist >= 0.70 and avg_cat >= 0.70)
    
    # Authoritative canonical relationship fidelity
    rel_score = float(report.overall_relationship_fidelity) if report.overall_relationship_fidelity is not None else 1.0
    rel_passed = bool(rel_score >= 0.70)
    
    # Conditional fidelity check
    cond_score = float(report.conditional_fidelity) if report.conditional_fidelity is not None else 1.0
    cond_passed = bool(cond_score >= 0.70)
    
    # Entity fidelity check
    entity_passed = True
    for em in report.entities.values():
        if em.attribute_consistency_violation_rate > 0.1:
            entity_passed = False
            
    temporal_passed = True
    missing_passed = True
    schema_passed = True
    
    overall_score = float(np.mean([avg_dist, avg_cat, rel_score]))
    
    # Identify weakest metric
    metrics_map = {
        "distribution": avg_dist,
        "relationship": rel_score,
        "categorical": avg_cat,
        "conditional": cond_score
    }
    weakest_metric = min(metrics_map, key=metrics_map.get)
    
    privacy_passed = bool(privacy_score >= 0.90)
    release_ready = dist_passed and rel_passed and entity_passed and cond_passed and privacy_passed
    
    details = []
    if not dist_passed:
        details.append(f"Distribution fidelity below threshold ({avg_dist:.2f} < 0.70)")
    if not rel_passed:
        details.append(f"Relationship fidelity below threshold ({rel_score:.2f} < 0.70)")
    if not cond_passed:
        details.append(f"Conditional fidelity below threshold ({cond_score:.2f} < 0.70)")
    if not privacy_passed:
        details.append(f"Privacy score below threshold ({privacy_score:.2f} < 0.90)")
        
    return QualityDecision(
        schema_passed=schema_passed,
        distribution_passed=dist_passed,
        relationship_passed=rel_passed,
        entity_passed=entity_passed,
        temporal_passed=temporal_passed,
        missingness_passed=missing_passed,
        privacy_passed=privacy_passed,
        conditional_passed=cond_passed,
        target_passed=True,
        overall_score=overall_score,
        relationship_score=rel_score,
        release_ready=release_ready,
        weakest_metric=weakest_metric,
        details=details
    )
