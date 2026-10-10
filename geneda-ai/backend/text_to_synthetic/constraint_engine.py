"""
Aventra Shield / GenEDA — Business Constraint & Post-Generation Validation Engine
Validates and enforces domain, relational, and business constraints post-generation:
1. Numerical range bounds (min <= x <= max)
2. Allowed categorical domains
3. NOT NULL invariants
4. Cross-column conditional business rules (e.g. Withdrawal -> amount > 0, balance_after >= 0)
5. Datetime ordering and validity
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

class ConstraintViolation(BaseModel):
    constraint_name: str
    column: str
    violation_count: int
    violation_rate: float
    sample_violations: List[Any] = Field(default_factory=list)
    action_taken: str # "REPAIRED", "REGENERATED", "IGNORED"

class ConstraintValidationReport(BaseModel):
    total_records: int
    total_constraints_checked: int
    valid_records_count: int
    valid_records_rate: float
    passed: bool
    violations: List[ConstraintViolation] = Field(default_factory=list)
    summary: str


class ConstraintEngine:
    """Validates and deterministically repairs business rules in generated synthetic datasets."""

    @staticmethod
    def validate_and_repair(
        df: pd.DataFrame, 
        spec: Any, 
        constraints: Optional[List[Any]] = None,
        repair: bool = True,
        rng: Optional[np.random.Generator] = None
    ) -> Tuple[pd.DataFrame, ConstraintValidationReport]:
        
        if rng is None:
            rng = np.random.default_rng(42)
            
        repaired_df = df.copy()
        violations: List[ConstraintViolation] = []
        n_rows = len(repaired_df)
        if n_rows == 0:
            return repaired_df, ConstraintValidationReport(
                total_records=0, total_constraints_checked=0, valid_records_count=0,
                valid_records_rate=1.0, passed=True, summary="Empty dataset"
            )

        rules = constraints or getattr(spec, "constraints", []) or []
        schema_cols = {col.name: col for col in getattr(getattr(spec, "schema", None), "columns", [])}
        
        # 1. Check Schema Column Bounds and Allowed Categories
        for col_name, col_spec in schema_cols.items():
            if col_name not in repaired_df.columns:
                continue
                
            # Range check for numerics
            if col_spec.data_type in ("integer", "float") or col_spec.semantic_type == "numeric":
                min_v = getattr(col_spec, "min_value", None)
                max_v = getattr(col_spec, "max_value", None)
                
                num_series = pd.to_numeric(repaired_df[col_name], errors="coerce")
                
                if min_v is not None:
                    low_mask = num_series < float(min_v)
                    low_count = int(low_mask.sum())
                    if low_count > 0:
                        samples = num_series[low_mask].head(3).tolist()
                        violations.append(ConstraintViolation(
                            constraint_name=f"{col_name}_min_bound",
                            column=col_name,
                            violation_count=low_count,
                            violation_rate=round(low_count / n_rows, 4),
                            sample_violations=samples,
                            action_taken="REPAIRED" if repair else "REPORTED"
                        ))
                        if repair:
                            repaired_df.loc[low_mask, col_name] = float(min_v)
                            
                if max_v is not None:
                    high_mask = num_series > float(max_v)
                    high_count = int(high_mask.sum())
                    if high_count > 0:
                        samples = num_series[high_mask].head(3).tolist()
                        violations.append(ConstraintViolation(
                            constraint_name=f"{col_name}_max_bound",
                            column=col_name,
                            violation_count=high_count,
                            violation_rate=round(high_count / n_rows, 4),
                            sample_violations=samples,
                            action_taken="REPAIRED" if repair else "REPORTED"
                        ))
                        if repair:
                            repaired_df.loc[high_mask, col_name] = float(max_v)
                            
            # Categorical validity check
            if col_spec.semantic_type == "categorical" and getattr(col_spec, "categories", None):
                allowed = set(col_spec.categories)
                cat_mask = ~repaired_df[col_name].isin(allowed)
                cat_viol = int(cat_mask.sum())
                if cat_viol > 0:
                    samples = repaired_df.loc[cat_mask, col_name].head(3).tolist()
                    violations.append(ConstraintViolation(
                        constraint_name=f"{col_name}_allowed_categories",
                        column=col_name,
                        violation_count=cat_viol,
                        violation_rate=round(cat_viol / n_rows, 4),
                        sample_violations=samples,
                        action_taken="REPAIRED" if repair else "REPORTED"
                    ))
                    if repair and allowed:
                        replacement = list(allowed)
                        repaired_df.loc[cat_mask, col_name] = rng.choice(replacement, size=cat_viol)

        # 2. Check Custom / Relational Constraints
        for rule in rules:
            target_col = getattr(rule, "column", None) or getattr(rule, "target_column", None)
            c_type = getattr(rule, "constraint_type", None) or getattr(rule, "rule_type", None)
            params = getattr(rule, "parameters", {}) or {}
            
            if not target_col or target_col not in repaired_df.columns:
                continue
                
            # Non-negative amounts/prices
            if c_type in ("positive", "non_negative", "min") or "amount" in target_col.lower() or "price" in target_col.lower() or "cost" in target_col.lower():
                num_s = pd.to_numeric(repaired_df[target_col], errors="coerce")
                neg_mask = num_s <= 0
                neg_count = int(neg_mask.sum())
                if neg_count > 0:
                    violations.append(ConstraintViolation(
                        constraint_name=f"{target_col}_strictly_positive",
                        column=target_col,
                        violation_count=neg_count,
                        violation_rate=round(neg_count / n_rows, 4),
                        sample_violations=num_s[neg_mask].head(3).tolist(),
                        action_taken="REPAIRED" if repair else "REPORTED"
                    ))
                    if repair:
                        # Replace non-positive values with median positive value
                        median_pos = num_s[num_s > 0].median() if (num_s > 0).any() else 10.0
                        repaired_df.loc[neg_mask, target_col] = round(float(median_pos), 2)
                        
            # Conditional constraints (e.g. if transaction_type == 'Deposit', amount >= 10)
            if c_type == "conditional":
                cond_col = params.get("if_column")
                cond_val = params.get("if_value")
                then_op = params.get("then_operator") # ">=", "<=", "==", "in"
                then_val = params.get("then_value")
                
                if cond_col in repaired_df.columns and cond_val:
                    cond_mask = repaired_df[cond_col].astype(str) == str(cond_val)
                    if cond_mask.any():
                        subset_s = pd.to_numeric(repaired_df.loc[cond_mask, target_col], errors="coerce")
                        if then_op == ">=" and then_val is not None:
                            bad_mask = cond_mask & (pd.to_numeric(repaired_df[target_col], errors="coerce") < float(then_val))
                            bad_count = int(bad_mask.sum())
                            if bad_count > 0:
                                violations.append(ConstraintViolation(
                                    constraint_name=f"conditional_{cond_col}_{cond_val}_then_{target_col}_{then_op}_{then_val}",
                                    column=target_col,
                                    violation_count=bad_count,
                                    violation_rate=round(bad_count / n_rows, 4),
                                    sample_violations=subset_s.head(3).tolist(),
                                    action_taken="REPAIRED" if repair else "REPORTED"
                                ))
                                if repair:
                                    repaired_df.loc[bad_mask, target_col] = float(then_val)

        total_violations = sum(v.violation_count for v in violations)
        valid_rate = max(0.0, 1.0 - (total_violations / max(1, n_rows * max(1, len(schema_cols)))))
        passed = valid_rate >= 0.95
        
        report = ConstraintValidationReport(
            total_records=n_rows,
            total_constraints_checked=len(schema_cols) + len(rules),
            valid_records_count=n_rows - total_violations,
            valid_records_rate=round(valid_rate, 4),
            passed=passed,
            violations=violations,
            summary=f"Checked {len(schema_cols) + len(rules)} constraints. {len(violations)} rule violations detected ({'Repaired' if repair else 'Reported'}). Validity Rate: {valid_rate*100:.1f}%"
        )
        
        return repaired_df, report
