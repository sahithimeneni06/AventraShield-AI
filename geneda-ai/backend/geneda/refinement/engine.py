import time
from datetime import datetime
from ..validation.privacy import evaluate_privacy
from ..validation.quality import evaluate_quality
from .schema import resolve_column_name, detect_semantic_columns, validate_columns_exist
import pandas as pd
import numpy as np

class RefinementEngine:
    def __init__(self, real_df, initial_synthetic_df, max_iterations=10, logger=None):
        self.real_df = real_df
        self.current_synthetic_df = initial_synthetic_df
        self.max_iterations = max_iterations
        self.logger = logger
        self.history = []
        
        self.logger("REFINEMENT STARTED")
        self.logger("Current best version: V0")
        
        start = time.time()
        self.baseline_quality = evaluate_quality(real_df, initial_synthetic_df)
        self.logger(f"Baseline quality evaluation completed in {time.time() - start:.2f}s")
        
        start = time.time()
        self.baseline_privacy = evaluate_privacy(real_df, initial_synthetic_df)
        self.logger(f"Baseline privacy evaluation completed in {time.time() - start:.2f}s")
        
        self.history.append({
            "version": 0,
            "quality": self.baseline_quality,
            "privacy": self.baseline_privacy,
            "timestamp": datetime.now().isoformat(),
            "status": "baseline"
        })
        
    def run_iteration(self, iteration):
        current_state = self.history[-1]
        
        start = time.time()
        self.logger("STEP 3 \u2014 DETECT WEAK REGIONS")
        
        # Schema Debug Logging
        self.logger("\nWEAK REGION DETECTION")
        self.logger(f"Available columns: {list(self.real_df.columns)}")
        
        semantic_map = detect_semantic_columns(self.real_df)
        self.logger("Resolved semantic columns:")
        for role, col in semantic_map.items():
            self.logger(f"  {role} -> {col}")
            
        all_expected = ['email', 'name', 'dob', 'phone', 'cnic']
        missing = [r for r in all_expected if r not in semantic_map]
        if missing:
            self.logger(f"Missing optional semantic columns: {missing}")
        self.logger("\n")
        
        weak_regions = []
        weakest_pair = None
        weakest_pair_score = 1.0
        
        pair_scores = current_state['quality'].get('pair_scores', {})
        for pair, score in pair_scores.items():
            if score < weakest_pair_score:
                weakest_pair_score = score
                weakest_pair = pair
                
        if weakest_pair and weakest_pair_score < 0.85:
            weak_regions.append(weakest_pair)
            
        if current_state['privacy']['exact_overlap_rate'] > 0.0:
            weak_regions.append("high_privacy_risk")
        if current_state['quality'].get('structural_score', 1.0) < 1.0:
            weak_regions.append("structural_error")
        self.logger(f"Weak region detection completed in {time.time() - start:.2f}s")
            
        self.logger("STEP 4 \u2014 SELECT TARGET")
        self.logger("STEP 5 \u2014 SELECT STRATEGY")
        from ..generation.synthesizer import select_refinement_strategy
        strategy = select_refinement_strategy(
            current_state['privacy']['exact_overlap_rate'],
            current_state['quality']['overall_score'],
            weak_regions,
            relationship_score=current_state['quality'].get('relationship_score', 1.0)
        )
        
        self.logger(f"Weak region: {weak_regions}")
        self.logger(f"Strategy: {strategy}")
        
        self.logger("STEP 6 \u2014 TARGETED REGENERATION")
        start = time.time()
        
        TARGET_REGENERATION_FRACTION = 0.15
        candidate_df = self.current_synthetic_df.copy()
        
        # Target regeneration: Resample 15% of rows
        num_rows_to_change = int(len(candidate_df) * TARGET_REGENERATION_FRACTION)
        if num_rows_to_change > 0:
            indices_to_change = np.random.choice(candidate_df.index, size=num_rows_to_change, replace=False)
            
            target_cols = []
            if weakest_pair and weakest_pair_score < 0.85:
                # Parse robustly using exact delimiter with spaces
                raw_cols = weakest_pair.split(" <-> ")
                
                # Resolve each column to guarantee it matches index exactly
                resolved_cols = []
                for rc in raw_cols:
                    resolved = resolve_column_name(self.real_df, [rc, rc.strip()])
                    if resolved:
                        resolved_cols.append(resolved)
                        
                target_cols = validate_columns_exist(self.real_df, resolved_cols)
                self.logger(f"Applying dependency-aware multivariate regeneration for {weakest_pair}...")
                self.logger(f"Resolved target columns: {target_cols}")
            else:
                # Target all categorical/relational columns
                target_cols = [c for c in candidate_df.columns if 'id' not in c.lower() and (self.real_df[c].dtype == 'object')]
                target_cols = validate_columns_exist(self.real_df, target_cols)
                self.logger("Applying general dependency-aware regeneration...")
                
                # Validate that the target_cols exist in candidate_df too!
                valid_target_cols = []
                for tc in target_cols:
                    if tc in candidate_df.columns:
                        valid_target_cols.append(tc)
                    else:
                        resolved_tc = resolve_column_name(candidate_df, [tc])
                        if resolved_tc:
                            valid_target_cols.append(resolved_tc)
                
                target_cols = valid_target_cols

            if len(target_cols) > 0:
                try:
                    # Sample blocks of dependent columns jointly from real dataset
                    joint_samples = self.real_df[target_cols].dropna().sample(n=num_rows_to_change, replace=True).values
                    candidate_df.loc[indices_to_change, target_cols] = joint_samples
                except Exception as e:
                    self.logger(f"Error during joint sampling: {e}. Falling back to independent.")
                    from ..generation.synthesizer import safe_sample
                    for col in target_cols:
                        candidate_df.loc[indices_to_change, col] = safe_sample(self.real_df[col].dropna(), num_rows_to_change).values
            else:
                # Fallback independent regeneration
                for col in candidate_df.columns:
                    if 'id' not in col.lower():
                        # Make sure col exists in real_df too
                        real_col = resolve_column_name(self.real_df, [col])
                        if real_col:
                            try:
                                from ..generation.synthesizer import safe_sample
                                candidate_df.loc[indices_to_change, col] = safe_sample(self.real_df[real_col].dropna(), num_rows_to_change).values
                            except Exception as e:
                                self.logger(f"Skipping independent sample for {col}: {e}")
        
        self.logger(f"TARGETED REGENERATION COMPLETE in {time.time() - start:.2f}s")
        
        self.logger("STEP 7 \u2014 STRUCTURAL VALIDATION")
        start = time.time()
        if len(candidate_df.columns) != len(self.real_df.columns):
            raise Exception("Structural validation failed: columns mismatch")
        self.logger(f"STRUCTURAL VALIDATION COMPLETE in {time.time() - start:.2f}s")
        
        self.logger("STEP 8 \u2014 QUALITY VALIDATION")
        self.logger("STEP 9 \u2014 RELATIONSHIP VALIDATION")
        start = time.time()
        new_quality = evaluate_quality(self.real_df, candidate_df)
        self.logger(f"QUALITY EVALUATION COMPLETE in {time.time() - start:.2f}s")
        
        self.logger("STEP 10 \u2014 PRIVACY VALIDATION")
        start = time.time()
        new_privacy = evaluate_privacy(self.real_df, candidate_df)
        self.logger(f"PRIVACY EVALUATION COMPLETE in {time.time() - start:.2f}s")
        
        # Acceptance logic
        self.logger("STEP 11 \u2014 ACCEPTANCE GATE")
        MINIMUM_IMPROVEMENT = 0.005
        accepted = False
        
        # Must be structurally sound
        if new_quality['structural_score'] == 1.0:
            # Must pass privacy (exact_overlap_rate == 0.0 ideally, or at least <= current if it was > 0)
            if new_privacy['exact_overlap_rate'] <= current_state['privacy']['exact_overlap_rate']:
                
                # Check if it improves the weakest pair or overall relationship score
                prev_weakest_score = weakest_pair_score
                new_weakest_score = new_quality.get('pair_scores', {}).get(weakest_pair, 0.0) if weakest_pair else 1.0
                
                if new_weakest_score >= prev_weakest_score + MINIMUM_IMPROVEMENT:
                    accepted = True
                elif new_quality['relationship_score'] >= current_state['quality']['relationship_score'] + MINIMUM_IMPROVEMENT:
                    accepted = True
                elif new_privacy['exact_overlap_rate'] < current_state['privacy']['exact_overlap_rate']:
                    accepted = True # Always accept privacy improvements
            
        decision = "ACCEPT" if accepted else "REJECT"
        self.logger(f"ACCEPTANCE DECISION: {decision}")
        
        if accepted:
            self.current_synthetic_df = candidate_df
        
        new_state = {
            "version": iteration,
            "quality": new_quality,
            "privacy": new_privacy,
            "strategy": strategy,
            "weak_region": weakest_pair if weakest_pair else "None",
            "timestamp": datetime.now().isoformat(),
            "status": "accepted" if accepted else "rejected"
        }
        
        self.history.append(new_state)
        
        self.logger("CONVERGENCE CHECK")
        converged = False
        if new_privacy['exact_overlap_rate'] == 0.0 and new_quality['overall_score'] >= 0.95:
            converged = True
            
        return new_state, converged
