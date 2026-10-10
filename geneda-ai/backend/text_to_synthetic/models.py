from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional, Any, Dict, Union
import enum

class TaskType(str, enum.Enum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"

class TargetSpecification(BaseModel):
    target_column: str
    task_type: str = "classification"
    candidate_features: List[str] = Field(default_factory=list)
    expected_relationships: List[Dict[str, Any]] = Field(default_factory=list)

class DependencyGraph(BaseModel):
    dependencies: List[Dict[str, Any]] = Field(default_factory=list)

class MLUtilityScore(BaseModel):
    overall_score: float
    metrics: Dict[str, float]

class UnderstandingSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")
    dataset_type: str = ""
    domain: str = ""
    description: str = ""
    entities: List[str] = Field(default_factory=list)
    requirements: List[str] = Field(default_factory=list)

class ColumnSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str
    canonical_name: Optional[str] = None
    original_name: Optional[str] = None
    semantic_type: str = Field(description="Semantic type like identifier, name, date, categorical, numerical")
    data_type: str = Field(description="Underlying data type: string, integer, float, boolean, datetime")
    nullable: bool = False
    is_entity_key: bool = False
    is_entity_feature: bool = False
    categories: Optional[List[str]] = None
    min_value: Optional[Any] = None
    max_value: Optional[Any] = None

class DatasetSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")
    columns: List[ColumnSpec] = Field(..., min_length=1)

class RelationshipSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: str # e.g., "one_to_many", "many_to_one", "one_to_one", "dependent"
    source: Optional[str] = None
    target: Optional[str] = None
    key: Optional[str] = None
    key_to: Optional[str] = None
    description: str = ""
    conditional_probabilities: Optional[Dict[str, Any]] = None

class RelationshipGraph(BaseModel):
    model_config = ConfigDict(extra="ignore")
    relationships: List[RelationshipSpec] = Field(default_factory=list)

class ConstraintSpec(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)
    type: str = Field(default="range", alias="constraint_type") # "range", "set", "regex", "format", "unique", "composite_unique"
    column: Optional[str] = None
    key: Optional[Union[List[str], str]] = None
    key_to: Optional[str] = None
    value: Optional[Any] = None
    minimum: Optional[Union[float, int, str]] = None
    maximum: Optional[Union[float, int, str]] = None
    allowed_values: Optional[List[Any]] = None
    parameters: Dict[str, Any] = Field(default_factory=dict)

    @property
    def constraint_type(self) -> str:
        return self.type

    @property
    def min_value(self):
        return self.minimum

    @property
    def max_value(self):
        return self.maximum

class DistributionSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")
    column: str
    distribution_type: str # "uniform", "normal", "categorical"
    parameters: Dict[str, Any] = Field(default_factory=dict)

class MissingnessSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")
    column: str
    mechanism: str # "MCAR", "MAR"
    probability: float
    condition_on: Optional[str] = None

class OutlierSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")
    column: str
    probability: float
    strategy: str # "extreme_high", "extreme_low", "random"

class GenerationRules(BaseModel):
    model_config = ConfigDict(extra="ignore")
    constraints: List[ConstraintSpec] = Field(default_factory=list)
    distributions: List[DistributionSpec] = Field(default_factory=list)
    missingness: List[MissingnessSpec] = Field(default_factory=list)
    outliers: List[OutlierSpec] = Field(default_factory=list)

class GenerationPlan(BaseModel):
    model_config = ConfigDict(extra="ignore")
    generation_order: List[str] = Field(default_factory=list)
    batches: int = 1
    rows_per_batch: int = 1000

class DatasetSpecification(BaseModel):
    model_config = ConfigDict(extra="ignore")
    understanding: UnderstandingSpec
    schema: DatasetSchema
    relationships: List[RelationshipSpec] = Field(default_factory=list)
    constraints: List[ConstraintSpec] = Field(default_factory=list)
    distributions: List[DistributionSpec] = Field(default_factory=list)
    target_spec: Optional[TargetSpecification] = None
    relationship_graph: Optional[RelationshipGraph] = None

class GeneratorContext(BaseModel):
    model_config = ConfigDict(extra="ignore", arbitrary_types_allowed=True, populate_by_name=True)
    dataset_schema: DatasetSchema = Field(alias="schema")
    generation_plan: GenerationPlan
    runtime_config: Dict[str, Any]
    relationship_graph: RelationshipGraph
    categorical_specs: Dict[str, Any]
    compiled_rules: GenerationRules
    random_seed: int

class ValidationReport(BaseModel):
    model_config = ConfigDict(extra="ignore")
    structural_score: Optional[float] = None
    schema_score: Optional[float] = None
    missing_value_score: Optional[float] = None
    duplicate_score: Optional[float] = None
    constraint_score: Optional[float] = None
    distribution_score: Optional[float] = None
    relationship_score: Optional[float] = None
    temporal_score: Optional[float] = None
    overall_score: Optional[float] = None
    details: List[str] = Field(default_factory=list)

class PrivacyReport(BaseModel):
    model_config = ConfigDict(extra="ignore")
    privacy_score: Optional[float] = None
    risk_level: str
    details: List[str] = Field(default_factory=list)

class WeakRegion(BaseModel):
    model_config = ConfigDict(extra="ignore")
    region: str # e.g., "CONSTRAINT_FIDELITY", "DISTRIBUTION_FIDELITY"
    metric: str
    score: float
    priority: str # "high", "medium", "low"
    strategy: str
    affected_columns: List[str] = Field(default_factory=list)

class RefinementIteration(BaseModel):
    model_config = ConfigDict(extra="ignore")
    iteration: int
    weak_region: WeakRegion
    validation_report_before: ValidationReport
    validation_report_after: Optional[ValidationReport] = None
    success: bool = False

class GenerationResult(BaseModel):
    model_config = ConfigDict(extra="ignore")
    generation_id: str
    seed: int
    dataset_path: Optional[str] = None
    dataset_hash: Optional[str] = None
    status: str
    generator: str
    validation_report: Dict[str, Any]
    privacy_report: Dict[str, Any]
    refinement_history: List[Dict[str, Any]]
    candidate_results: List[Dict[str, Any]] = Field(default_factory=list)
    generation_time_seconds: float = 0.0
    schema: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    reason: str
    selection_reason: str = ""
    overall_score: float
    weakest_region: Optional[WeakRegion] = None
    iteration_count: int

class CandidateValidationResult(BaseModel):
    model_config = ConfigDict(extra="ignore")
    passed: bool
    error_code: Optional[str] = None
    details: Optional[str] = None

class JobStatus(BaseModel):
    model_config = ConfigDict(extra="ignore")
    job_id: str
    project_id: str
    status: str
    progress: int
    message: str
    error: Optional[str] = None
    stage: str = "queued" # queued, understanding, schema, relationships, rules, planning, generation, validation, weak-region-detection, refinement, release, completed, failed

class CandidateResult(BaseModel):
    model_config = ConfigDict(extra="allow")
    generator: str
    status: str = "running" # running, success, failed, skipped
    generation_time_seconds: Optional[float] = None
    fit_time_seconds: Optional[float] = None
    memory_mb: Optional[float] = None
    error_message: Optional[str] = None
    dataset_hash: Optional[str] = None
    dataset_path: Optional[str] = None
    fidelity_metrics: Optional[Dict[str, Any]] = None
    ml_utility_metrics: Optional[Dict[str, Any]] = None
    selection_reason: Optional[str] = None

class PlannerColumn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str = Field(..., min_length=1)
    semantic_type: str = Field(..., min_length=1)
    data_type: str = ""

class PlannerSpecification(BaseModel):
    model_config = ConfigDict(extra="ignore")
    dataset_name: str
    columns: List[PlannerColumn] = Field(..., min_length=1)
    relationships: List[RelationshipSpec] = Field(default_factory=list)
    constraints: List[ConstraintSpec] = Field(default_factory=list)
    distributions: List[DistributionSpec] = Field(default_factory=list)
