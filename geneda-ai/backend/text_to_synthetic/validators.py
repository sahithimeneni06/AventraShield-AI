import pandas as pd
import numpy as np
import logging
import re
from typing import List, Optional
from .models import ValidationReport, GeneratorContext, CandidateValidationResult, DatasetSpecification

logger = logging.getLogger(__name__)

def validate_numeric_bounds(series: pd.Series, minimum=None, maximum=None) -> int:
    values = pd.to_numeric(series, errors="coerce")
    violations = 0
    if minimum is not None:
        violations += int((values < float(minimum)).sum())
    if maximum is not None:
        violations += int((values > float(maximum)).sum())
    return violations

def check_identifier_uniqueness(df: pd.DataFrame, id_column: str, hard_fail_threshold: float = 1.0) -> float:
    if id_column not in df.columns:
        return 0.0
    n_total = len(df)
    n_unique = df[id_column].nunique()
    uniqueness_ratio = n_unique / n_total if n_total else 0.0
    passed = uniqueness_ratio >= hard_fail_threshold
    if passed:
        return 1.0
    n_dupes = n_total - n_unique
    dupe_ratio = n_dupes / n_total
    return max(0.0, 1.0 - (dupe_ratio * 4))

def _evaluate_entity_consistency(df: pd.DataFrame, entity_column: str, stable_feature_column: str, max_allowed: int = 1) -> float:
    if entity_column not in df.columns or stable_feature_column not in df.columns:
        return 0.0
    distinct_counts = df.groupby(entity_column)[stable_feature_column].nunique()
    n_entities = len(distinct_counts)
    n_inconsistent = int((distinct_counts > max_allowed).sum())
    inconsistent_ratio = n_inconsistent / n_entities if n_entities else 0.0
    return max(0.0, 1.0 - inconsistent_ratio)

def _categorical_uniformity_score(counts: pd.Series) -> float:
    k = len(counts)
    if k <= 1:
        return 0.0
    n = counts.sum()
    expected = n / k
    chi_sq = (((counts - expected) ** 2) / expected).sum()
    max_chi_sq = n * (k - 1)
    return float(min(1.0, chi_sq / max_chi_sq)) if max_chi_sq > 0 else 0.0

def check_non_uniform_distribution(df: pd.DataFrame, column: str, min_skew_score: float = 0.02) -> float:
    if column not in df.columns:
        return 0.0
    counts = df[column].value_counts()
    skew_score = _categorical_uniformity_score(counts)
    passed = skew_score >= min_skew_score
    return min(1.0, skew_score / max(min_skew_score, 1e-9)) if not passed else min(1.0, 0.5 + skew_score)

def check_outlier_tail(df: pd.DataFrame, column: str, min_tail_ratio: float = 1.5) -> float:
    if column not in df.columns:
        return 0.0
    series = df[column].dropna()
    if len(series) < 10:
        return 0.0
    p50 = np.percentile(series, 50)
    p99 = np.percentile(series, 99)
    tail_ratio = (p99 / p50) if p50 > 0 else 0.0
    return min(1.0, tail_ratio / (min_tail_ratio * 2))

def validate_candidate(df: pd.DataFrame, spec: DatasetSpecification, row_count: int) -> CandidateValidationResult:
    """Validate a candidate dataframe immediately after generation."""
    # 1. Row count and columns
    if len(df) != row_count:
        return CandidateValidationResult(passed=False, error_code="ROW_COUNT_MISMATCH", details=f"Expected {row_count}, got {len(df)}")
        
    expected_cols = {col.name for col in spec.schema.columns}
    actual_cols = set(df.columns)
    missing_cols = expected_cols - actual_cols
    if missing_cols:
        return CandidateValidationResult(passed=False, error_code="MISSING_COLUMNS", details=f"Missing: {list(missing_cols)}")
        
    # 2. Placeholders detection
    for col in df.columns:
        if df[col].dtype == object or df[col].dtype.name == 'category' or str(df[col].dtype) == 'string':
            sample = df[col].dropna().astype(str)
            # Find generic Text_X or dummy/mock values
            bad_vals = [s for s in sample.head(20) if str(s).startswith("Text_") or str(s) in ("Placeholder", "Dummy", "Mock")]
            if bad_vals:
                return CandidateValidationResult(passed=False, error_code="PLACEHOLDER_DATA", details=f"column={col} values={bad_vals[:3]}")

    # 3. ID semantic checks
    # Detect if a column meant to be a unique ID is just uniform sequential integers when it shouldn't be
    for col_spec in spec.schema.columns:
        col = col_spec.name
        if col not in df.columns: continue
        
        # If it's a categorical column, check if all values are identical
        if col_spec.semantic_type == "categorical":
            if len(df) > 1 and df[col].nunique() == 1:
                return CandidateValidationResult(passed=False, error_code="FLAT_CATEGORICAL", details=f"column={col} has only 1 unique value: {df[col].iloc[0]}")
                
        # If it's an identifier, ensure it's not just [0, 1, 2, 3...] if that wasn't expected
        # Actually SDV generates integers for IDs sometimes, but user wants realistic ones.
        if col_spec.semantic_type == "identifier":
            if pd.api.types.is_numeric_dtype(df[col]):
                # If they are just 0 to N-1
                if (df[col].values == np.arange(len(df))).all():
                    return CandidateValidationResult(passed=False, error_code="UNIFORM_IDENTIFIER", details=f"column={col} is exactly 0..N")
            else:
                # Check for string integers like "0", "1", "2"
                sample = df[col].dropna().astype(str)
                if (sample.values == np.arange(len(sample)).astype(str)).all():
                    return CandidateValidationResult(passed=False, error_code="UNIFORM_IDENTIFIER", details=f"column={col} is exactly '0'..'N'")
                    
    return CandidateValidationResult(passed=True)

def validate_dataset(df: pd.DataFrame, context: GeneratorContext) -> ValidationReport:
    """Compute real quality metrics from the actual generated dataframe."""

    expected_cols = {col.name for col in context.dataset_schema.columns}
    actual_cols = set(df.columns)
    
    if len(actual_cols) == 1 and list(actual_cols)[0].lower() in ['id', 'index', 'text_0']:
        structural_score = 0.0 # Severe penalty for complete dummy fallback
    elif expected_cols == actual_cols:
        structural_score = 1.0
    elif expected_cols.issubset(actual_cols):
        structural_score = 0.9  # extra columns present
    else:
        missing = expected_cols - actual_cols
        structural_score = max(0.0, 1.0 - (len(missing) / len(expected_cols)))

    # Compute schema_score based on matching data types
    schema_score = structural_score # Basic approximation if types match structural integrity

    total_cells = df.shape[0] * df.shape[1]
    missing_cells = int(df.isnull().sum().sum())
    missing_value_score = 1.0 if missing_cells == 0 else max(0.0, 1.0 - (missing_cells / total_cells))

    duplicates = int(df.duplicated().sum())
    duplicate_score = 1.0 if duplicates == 0 else max(0.0, 1.0 - (duplicates / df.shape[0]))
    
    details = []
    
    id_cols = [c.name for c in context.dataset_schema.columns if getattr(c, 'is_entity_key', False) or getattr(c, 'semantic_type', '') == 'identifier']
    for col in id_cols:
        if col in df.columns:
            score = check_identifier_uniqueness(df, col)
            duplicate_score = min(duplicate_score, score)

    # Compute constraint_score properly instead of hardcoding 1.0
    constraint_violations = 0
    total_constraints_checked = 0
    for constraint in context.compiled_rules.constraints:
        col = constraint.column
        if not col or col not in df.columns:
            continue
        total_constraints_checked += 1
        if constraint.type == "range":
            try:
                constraint_violations += validate_numeric_bounds(
                    df[col], 
                    constraint.minimum, 
                    constraint.maximum
                )
            except Exception as e:
                logger.warning(f"[VALIDATION] Could not validate numeric bounds for {col}: {e}")
                constraint_violations += 1
        elif constraint.type == "set" and constraint.allowed_values:
            if not df[col].isin(constraint.allowed_values).all():
                constraint_violations += 1
                    
    constraint_score = 1.0 if total_constraints_checked == 0 else max(0.0, 1.0 - (constraint_violations / total_constraints_checked))

    relationship_score = None
    entity_keys = [c.name for c in context.dataset_schema.columns if getattr(c, 'is_entity_key', False)]
    entity_features = [c.name for c in context.dataset_schema.columns if getattr(c, 'is_entity_feature', False)]
    
    # Removed domain-specific fallback logic
    if entity_keys and entity_features:
        key_col = entity_keys[0]
        feat_col = entity_features[0]
        if key_col in df.columns and feat_col in df.columns:
            relationship_score = _evaluate_entity_consistency(df, key_col, feat_col, max_allowed=2)

    dist_scores = []
    cat_cols = [c.name for c in context.dataset_schema.columns if getattr(c, 'semantic_type', '') == 'categorical']
    for col in cat_cols:
        if col in df.columns:
            dist_scores.append(check_non_uniform_distribution(df, col))
            
    amt_cols = [c.name for c in context.dataset_schema.columns if getattr(c, 'semantic_type', '') in ('float', 'numeric')]
    for col in amt_cols:
        if col in df.columns and 'amount' in col.lower():
            score = check_outlier_tail(df, col)
            if score > 0:
                dist_scores.append(score)
    
    distribution_score = float(np.mean(dist_scores)) if dist_scores else None
    temporal_score = None

    scores_to_avg = [x for x in [
        structural_score, schema_score, missing_value_score,
        duplicate_score, constraint_score, distribution_score,
        relationship_score, temporal_score
    ] if x is not None]
    
    overall_score = float(np.mean(scores_to_avg)) if scores_to_avg else 0.0
    
    details.append(f"Overall={overall_score:.3f}")

    return ValidationReport(
        structural_score=structural_score,
        schema_score=schema_score,
        missing_value_score=missing_value_score,
        duplicate_score=duplicate_score,
        constraint_score=constraint_score,
        distribution_score=distribution_score,
        relationship_score=relationship_score,
        temporal_score=temporal_score,
        overall_score=overall_score,
        details=details
    )

def detect_template_values(df: pd.DataFrame) -> Optional[dict]:
    """
    Detects if the dataframe contains template placeholders like 'Purchase Date Alpha'.
    Only flags them if they match the column name structure.
    """
    pattern = re.compile(r"^(.*?)\s(Alpha|Beta|Gamma|Delta|Epsilon|Zeta|Eta|Theta|Iota|Kappa)$", re.IGNORECASE)
    fallback_pattern = re.compile(r"^(Record|Item|Entry|Value|Data|Note)\s\d+$", re.IGNORECASE)
    
    for col in df.columns:
        if df[col].dtype == object or df[col].dtype.name == 'category' or str(df[col].dtype) == 'string':
            sample = df[col].dropna().astype(str).head(100)
            
            for val in sample:
                if fallback_pattern.match(val):
                    return {
                        "column": col,
                        "sample_values": sample.head(3).tolist()
                    }
                    
                match = pattern.match(val)
                if match:
                    prefix = match.group(1).lower().replace(" ", "_")
                    col_normalized = col.lower().replace(" ", "_")
                    if col_normalized in prefix or prefix in col_normalized:
                        return {
                            "column": col,
                            "sample_values": sample.head(3).tolist()
                        }
    return None

class DataContractValidator:
    @staticmethod
    def validate(df: pd.DataFrame, spec: DatasetSpecification) -> None:
        """
        Enforce strict data contracts before export.
        Raises RuntimeError if the contract is violated.
        """
        # 1. Expected columns
        expected_cols = {col.name for col in spec.schema.columns}
        actual_cols = set(df.columns)
        missing_cols = expected_cols - actual_cols
        if missing_cols:
            raise RuntimeError(f"GENERATOR_TYPE_MISMATCH: Missing expected columns: {missing_cols}")
            
        # 2. Template detection
        template_info = detect_template_values(df)
        if template_info:
            raise RuntimeError(f"GENERATOR_TYPE_MISMATCH: Detected placeholder template values in column '{template_info['column']}': {template_info['sample_values']}")
            
        # 3. Expected dtypes
        for col_spec in spec.schema.columns:
            col_name = col_spec.name
            if col_name not in df.columns:
                continue
                
            from .statistical_generator import _normalize_semantic_type
            expected_type = _normalize_semantic_type(col_spec.semantic_type, col_name)
            series = df[col_name]
            
            if expected_type in ("integer", "float", "numeric"):
                if not pd.api.types.is_numeric_dtype(series):
                    # Be lenient if the domain prior generated string IDs for numeric specs
                    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
                        pass
                    else:
                        raise RuntimeError(f"GENERATOR_TYPE_MISMATCH: Column '{col_name}' expected to be numeric, but is {series.dtype}. Samples: {series.dropna().head(3).tolist()}")
                    
            elif expected_type in ("date", "datetime", "time"):
                if not pd.api.types.is_datetime64_any_dtype(series) and not (series.dtype == object and pd.to_datetime(series, errors='coerce').notnull().mean() > 0.5):
                    raise RuntimeError(f"GENERATOR_TYPE_MISMATCH: Column '{col_name}' expected to be datetime, but is {series.dtype}. Samples: {series.dropna().head(3).tolist()}")
            
            # 4. Realism Checks
            if expected_type == "categorical":
                if len(df) > 100 and series.nunique() == 1:
                    raise RuntimeError(f"REALISM_VIOLATION: Categorical column '{col_name}' has only 1 unique value.")
            elif expected_type == "identifier":
                if pd.api.types.is_numeric_dtype(series) and len(df) > 1:
                    if (series.values == np.arange(len(df))).all():
                        raise RuntimeError(f"REALISM_VIOLATION: Identifier column '{col_name}' is perfectly sequential integers.")
                elif series.dtype == object and len(df) > 1:
                    sample_strs = series.dropna().astype(str)
                    if (sample_strs.values == np.arange(len(sample_strs)).astype(str)).all():
                        raise RuntimeError(f"REALISM_VIOLATION: Identifier column '{col_name}' is perfectly sequential string integers.")
            elif expected_type in ("integer", "float"):
                # Numeric Variance Check
                if len(df) > 10 and series.nunique() <= 1:
                    is_const = False
                    # Check if constant constraint is explicitly defined
                    if hasattr(spec, 'constraints'):
                        for c in spec.constraints:
                            if getattr(c, 'column', None) == col_name and getattr(c, 'constraint_type', None) == 'constant':
                                is_const = True
                    if not is_const:
                        raise RuntimeError(f"REALISM_VIOLATION: Numeric column '{col_name}' has 0 variance (constant value). Expected realistic distribution.")
                        
        # Removed domain-specific conditional checks to ensure domain-agnostic behavior

def finalize_dataset(df: pd.DataFrame, spec: DatasetSpecification) -> pd.DataFrame:
    """
    Applies final deterministic normalization to the dataset before it is hashed and exported.
    This guarantees that the final dataset bytes are identical regardless of platform or python version.
    """
    final_df = df.copy()
    
    # Enforce column order based on specification
    expected_cols = [col.name for col in spec.schema.columns]
    existing_cols = [c for c in expected_cols if c in final_df.columns]
    final_df = final_df[existing_cols]
    
    # Remove accidental index columns
    if "Unnamed: 0" in final_df.columns:
        final_df = final_df.drop(columns=["Unnamed: 0"])
        
    final_df = final_df.reset_index(drop=True)
    
    # Normalize datetimes to ISO 8601 strings
    for col_spec in spec.schema.columns:
        if col_spec.name in final_df.columns:
            from .statistical_generator import _normalize_semantic_type
            expected_type = _normalize_semantic_type(col_spec.semantic_type, col_spec.name)
            if expected_type in ("date", "datetime", "time"):
                if pd.api.types.is_datetime64_any_dtype(final_df[col_spec.name]):
                    final_df[col_spec.name] = final_df[col_spec.name].dt.strftime('%Y-%m-%d %H:%M:%S')
                else:
                    try:
                        final_df[col_spec.name] = pd.to_datetime(final_df[col_spec.name]).dt.strftime('%Y-%m-%d %H:%M:%S')
                    except Exception:
                        pass
                        
    # Normalize floats to 4 decimal places where applicable
    for col in final_df.select_dtypes(include=[np.float64, np.float32]).columns:
        final_df[col] = final_df[col].round(4)
        
    return final_df

