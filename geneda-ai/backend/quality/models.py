from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

class UnivariateMetrics(BaseModel):
    mean: float
    median: float
    std: float
    min: float
    max: float
    p25: float
    p75: float
    p90: float
    p95: float
    p99: float
    skewness: float
    zero_rate: float

class CategoricalMetrics(BaseModel):
    frequencies: Dict[str, float]
    top_categories: List[str]
    rare_categories: List[str]
    missing_categories: List[str]

class EntityMetrics(BaseModel):
    unique_entities: int
    rows_per_entity_median: float
    rows_per_entity_p90: float
    rows_per_entity_max: float
    attribute_consistency_violation_rate: float

class TemporalMetrics(BaseModel):
    date_range_days: float
    weekday_distribution: Dict[str, float]
    month_distribution: Dict[str, float]

class ColumnFidelity(BaseModel):
    column_name: str
    is_constant_synthetic: bool = False
    is_uniform_synthetic: bool = False
    
    # Distributions / Stats
    reference_univariate: Optional[UnivariateMetrics] = None
    synthetic_univariate: Optional[UnivariateMetrics] = None
    ks_statistic: Optional[float] = None
    
    reference_categorical: Optional[CategoricalMetrics] = None
    synthetic_categorical: Optional[CategoricalMetrics] = None
    tvd: Optional[float] = None
    
    reference_missing_rate: float = 0.0
    synthetic_missing_rate: float = 0.0
    
    reference_outlier_rate: float = 0.0
    synthetic_outlier_rate: float = 0.0

class DataQualityReport(BaseModel):
    columns: Dict[str, ColumnFidelity] = Field(default_factory=dict)
    entities: Dict[str, EntityMetrics] = Field(default_factory=dict)
    conditionals: Dict[str, float] = Field(default_factory=dict) # E.g., 'return_reason|status' -> TVD
    temporal: Dict[str, TemporalMetrics] = Field(default_factory=dict)
    correlation_mae: Optional[float] = None
    
    # Canonical Relationship Fidelity metrics
    overall_relationship_fidelity: Optional[float] = None
    pairwise_fidelity: Optional[float] = None
    conditional_fidelity: Optional[float] = None
    target_fidelity: Optional[float] = None
    relationship_details: Optional[Dict[str, Any]] = None

class QualityDecision(BaseModel):
    schema_passed: bool
    distribution_passed: bool
    relationship_passed: bool
    entity_passed: bool
    temporal_passed: bool
    missingness_passed: bool
    privacy_passed: bool
    conditional_passed: bool = True
    target_passed: bool = True
    
    overall_score: float
    relationship_score: float = 1.0
    release_ready: bool
    weakest_metric: Optional[str] = None
    
    details: List[str] = Field(default_factory=list)
