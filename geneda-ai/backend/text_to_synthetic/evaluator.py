import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple
import logging

from quality.data_quality_report import DataQualityGenerator, make_quality_decision
from quality.models import DataQualityReport

logger = logging.getLogger(__name__)

class FidelityEvaluator:
    @staticmethod
    def evaluate(synthetic_df: pd.DataFrame, reference_df: pd.DataFrame = None, spec: Any = None) -> Dict[str, Any]:
        """
        Evaluate synthetic dataset against reference dataset using the robust Data Quality Report.
        """
        logger.info("Evaluating synthetic data fidelity (V2)...")
        import hashlib
        synth_hash = hashlib.sha256(pd.util.hash_pandas_object(synthetic_df, index=True).values).hexdigest()
        ref_hash = hashlib.sha256(pd.util.hash_pandas_object(reference_df, index=True).values).hexdigest() if reference_df is not None else "NONE"
        logger.info(f"evaluator.input_reference_hash={ref_hash}")
        logger.info(f"evaluator.input_synthetic_hash={synth_hash}")
        
        metrics = {
            "overall_score": None,
            "release_eligible": False,
            "weakest_metric": None,
            "report_details": None
        }
        
        if reference_df is not None and spec is not None:
            # Generate the detailed report
            report = DataQualityGenerator.generate(reference_df, synthetic_df, spec)
            
            # For privacy, keep the strict exact match check
            ref_str = set(reference_df.astype(str).sum(axis=1))
            syn_str = set(synthetic_df.astype(str).sum(axis=1))
            exact_matches = len(ref_str.intersection(syn_str))
            privacy_score = float(max(0.0, 1.0 - (exact_matches / max(len(synthetic_df), 1))))
            
            # Make the explicit quality decision
            decision = make_quality_decision(report, privacy_score)
            
            # Map back to old interface for pipeline compatibility, plus new canonical fields
            metrics["overall_score"] = decision.overall_score
            metrics["release_eligible"] = decision.release_ready
            metrics["weakest_metric"] = decision.weakest_metric
            metrics["privacy_score"] = privacy_score
            metrics["distribution_score"] = decision.distribution_passed
            metrics["relationship_score"] = decision.relationship_score
            metrics["relationship_passed"] = decision.relationship_passed
            metrics["conditional_fidelity"] = report.conditional_fidelity
            metrics["report_details"] = report.model_dump()
            metrics["decision_details"] = decision.model_dump()
        else:
            # TEXT-ONLY MODE: No learned distributions.
            metrics["structural_score"] = 1.0 
            
        return metrics
