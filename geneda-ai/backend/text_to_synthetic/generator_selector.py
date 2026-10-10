"""
Aventra Shield / GenEDA — Generator Selection Engine
Evaluates tabular dataset complexity, relational density, hardware resources, 
and user intent to select the optimal synthetic data generation strategy.
"""

import logging
import pandas as pd
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

class CandidateRank(BaseModel):
    generator_name: str
    score: float           # 0.0 to 1.0 match score
    suitability: str       # "OPTIMAL", "SUPPORTED", "FALLBACK", "UNSUPPORTED"
    rationale: str
    estimated_speed: str   # "FAST (<5s)", "MEDIUM (5-30s)", "HEAVY (1-5m)"
    memory_footprint: str  # "LOW (<500MB)", "MEDIUM (1-2GB)", "HIGH (4-8GB)"

class GeneratorSelectionStrategy(BaseModel):
    selected_primary: str
    fallback_chain: List[str]
    generation_mode: str   # "REFERENCE_DATA_MODE" or "SCHEMA_ONLY_MODE"
    candidate_rankings: List[CandidateRank]
    recommended_batch_size: int = 500
    requires_conditional_post_processing: bool = True
    dataset_summary: Dict[str, Any] = Field(default_factory=dict)


class GeneratorSelector:
    """Intelligently analyzes dataset profile and selects optimal synthesis architecture."""

    @staticmethod
    def evaluate_and_select(
        df: Optional[pd.DataFrame] = None,
        schema: Optional[Any] = None,
        user_request: str = "",
        discovered_relationships: Optional[Any] = None,
        requested_generator: Optional[str] = None,
        cuda_available: bool = False
    ) -> GeneratorSelectionStrategy:
        
        # 1. Determine Mode
        is_reference_mode = df is not None and len(df) > 0
        gen_mode = "REFERENCE_DATA_MODE" if is_reference_mode else "SCHEMA_ONLY_MODE"
        
        rankings: List[CandidateRank] = []
        
        if not is_reference_mode:
            # Schema-Only Mode
            rankings.append(CandidateRank(
                generator_name="Statistical_DomainPrior",
                score=0.95,
                suitability="OPTIMAL",
                rationale="No reference dataset provided. Specification-driven statistical prior generator with structured distribution rules is optimal.",
                estimated_speed="FAST (<5s)",
                memory_footprint="LOW (<500MB)"
            ))
            rankings.append(CandidateRank(
                generator_name="GReaT.mock",
                score=0.75,
                suitability="SUPPORTED",
                rationale="Text-only LLM-guided declarative mock generation.",
                estimated_speed="MEDIUM (5-30s)",
                memory_footprint="MEDIUM (1-2GB)"
            ))
            
            selected = requested_generator if requested_generator in ["GReaT.mock", "Statistical_DomainPrior"] else "Statistical_DomainPrior"
            fallback = ["Statistical_DomainPrior"] if selected == "GReaT.mock" else []
            
            return GeneratorSelectionStrategy(
                selected_primary=selected,
                fallback_chain=fallback,
                generation_mode=gen_mode,
                candidate_rankings=rankings,
                requires_conditional_post_processing=True,
                dataset_summary={"mode": "SCHEMA_ONLY", "prompt": user_request}
            )

        # 2. Reference-Data Mode Profiling
        n_rows, n_cols = len(df), len(df.columns)
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        cat_cols = [c for c in df.columns if c not in num_cols]
        cat_ratio = len(cat_cols) / max(1, n_cols)
        
        # Check relationship complexity
        n_deps = 0
        n_high_deps = 0
        if discovered_relationships:
            n_deps = getattr(discovered_relationships.summary, "discovered_relationships_count", 0) if hasattr(discovered_relationships, "summary") else len(getattr(discovered_relationships, "relationships", []))
            n_high_deps = getattr(discovered_relationships.summary, "high_strength_count", 0) if hasattr(discovered_relationships, "summary") else sum(1 for r in getattr(discovered_relationships, "relationships", []) if getattr(r, "strength_label", "") == "HIGH")
            
        has_temporal = any("date" in c.lower() or "time" in c.lower() for c in df.columns)
        
        # --- Candidate 1: Statistical_EmpiricalPrior (Hybrid Conditional) ---
        stat_score = 0.92
        if n_high_deps >= 1:
            stat_score += 0.06 # Strong fit for group-conditional distributions
        rankings.append(CandidateRank(
            generator_name="Statistical_EmpiricalPrior",
            score=min(0.98, stat_score),
            suitability="OPTIMAL",
            rationale=f"Empirical conditional group sampling accurately preserves P(N|C), P(C2|C1), and continuous regressions across {n_deps} discovered dependencies.",
            estimated_speed="FAST (<5s)",
            memory_footprint="LOW (<500MB)"
        ))
        
        # --- Candidate 2: SDV GaussianCopula ---
        copula_score = 0.85 if len(num_cols) > len(cat_cols) else 0.70
        rankings.append(CandidateRank(
            generator_name="SDV_GaussianCopula",
            score=copula_score,
            suitability="SUPPORTED" if copula_score >= 0.75 else "FALLBACK",
            rationale="Parametric Gaussian copula fitting. Highly effective for continuous multivariate covariance, moderate on non-linear categorical dependencies.",
            estimated_speed="FAST (<5s)",
            memory_footprint="LOW (<500MB)"
        ))
        
        # --- Candidate 3: SDV CTGAN / TVAE ---
        ctgan_score = 0.80 if n_rows >= 1000 and cuda_available else 0.65
        rankings.append(CandidateRank(
            generator_name="SDV_CTGAN",
            score=ctgan_score,
            suitability="SUPPORTED" if n_rows >= 500 else "FALLBACK",
            rationale="Deep generative adversarial network for mixed tabular data. Requires sufficient training epochs to avoid mode collapse on continuous conditionals.",
            estimated_speed="MEDIUM (5-30s)" if cuda_available else "HEAVY (1-5m)",
            memory_footprint="MEDIUM (1-2GB)"
        ))
        
        # --- Candidate 4: GReaT ---
        great_score = 0.78 if (cat_ratio >= 0.4 and n_cols <= 20 and cuda_available) else 0.55
        rankings.append(CandidateRank(
            generator_name="GReaT",
            score=great_score,
            suitability="SUPPORTED" if (cuda_available and n_cols <= 25) else "FALLBACK",
            rationale="Autoregressive language model tabular synthesis. Excellent semantic textual modeling, computationally intensive for wide tabular matrices.",
            estimated_speed="HEAVY (1-5m)",
            memory_footprint="HIGH (4-8GB)"
        ))

        # --- Candidate 5: REaLTabFormer ---
        realtab_score = 0.75 if has_temporal else 0.50
        rankings.append(CandidateRank(
            generator_name="REaLTabFormer",
            score=realtab_score,
            suitability="SUPPORTED" if has_temporal else "FALLBACK",
            rationale="Transformer-based relational and sequential tabular model.",
            estimated_speed="HEAVY (1-5m)",
            memory_footprint="HIGH (4-8GB)"
        ))

        # Sort rankings by score descending
        rankings.sort(key=lambda r: r.score, reverse=True)
        
        # Determine Primary and Fallback Chain
        if requested_generator and any(r.generator_name == requested_generator for r in rankings):
            selected_primary = requested_generator
        else:
            selected_primary = rankings[0].generator_name
            
        fallback_chain = [r.generator_name for r in rankings if r.generator_name != selected_primary and r.suitability in ("OPTIMAL", "SUPPORTED")]
        if "Statistical_EmpiricalPrior" not in fallback_chain and selected_primary != "Statistical_EmpiricalPrior":
            fallback_chain.append("Statistical_EmpiricalPrior")
            
        dataset_summary = {
            "rows": n_rows,
            "columns": n_cols,
            "numeric_columns": len(num_cols),
            "categorical_columns": len(cat_cols),
            "discovered_dependencies": n_deps,
            "high_strength_dependencies": n_high_deps,
            "has_temporal": has_temporal,
            "cuda_available": cuda_available
        }
        
        logger.info(f"[GENERATOR SELECTOR] Evaluated dataset ({n_rows}x{n_cols}). Selected Primary: {selected_primary} (Score: {rankings[0].score:.2f}). Fallbacks: {fallback_chain}")
        
        return GeneratorSelectionStrategy(
            selected_primary=selected_primary,
            fallback_chain=fallback_chain,
            generation_mode=gen_mode,
            candidate_rankings=rankings,
            recommended_batch_size=min(500, max(50, n_rows // 4)),
            requires_conditional_post_processing=True,
            dataset_summary=dataset_summary
        )
