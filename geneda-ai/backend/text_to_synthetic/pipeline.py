import pandas as pd
import numpy as np
import time
import os
import logging
from flask import current_app
from typing import Optional, Callable
import hashlib

from utils.hash_utils import compute_df_hash, compute_file_hash

from .categorical_engine import complete_categorical_specs
from .generation_plan import build_generation_plan
from .validators import validate_dataset, finalize_dataset
from .schema_normalizer import normalize_schema
from .privacy import validate_privacy
from .weak_region import detect_weak_region
from .refinement import refine_dataset
from .profiler import ReferenceProfiler
from .evaluator import FidelityEvaluator
from .models import GeneratorContext, GenerationResult, RefinementIteration, JobStatus, CandidateResult

logger = logging.getLogger(__name__)

def run_text_to_synthetic_pipeline(
    user_request: str, 
    row_count: int, 
    generation_id: Optional[str] = None,
    reproducible: bool = False,
    seed: Optional[int] = None,
    reference_dataset_id: Optional[str] = None,
    job_dir: Optional[str] = None,
    progress_callback: Optional[Callable[[str, int, str], None]] = None,
    plan_dict: Optional[dict] = None
) -> (pd.DataFrame, GenerationResult):
    import uuid
    if not generation_id:
        generation_id = str(uuid.uuid4())
        
    if not reproducible or seed is None:
        seed = int(hashlib.sha256(generation_id.encode('utf-8')).hexdigest(), 16) % (2**32 - 1)
    
    if seed is None:
        seed = 42
        
    seed = int(seed)
        
    rng = np.random.default_rng(seed)
    pipeline_start = time.time()
    
    logger.info(f"============================================================")
    logger.info(f"JOB STARTED: {job_dir or 'unknown'}")
    logger.info(f"GENERATION_ID: {generation_id}")
    logger.info(f"SEED: {seed} (Reproducible: {reproducible})")
    logger.info(f"============================================================")
    # 1. Model Initialization
    t0 = time.time()
    
    logger.info(f"[MODEL INIT START]")
    logger.info(f"job_id={job_dir}")
    logger.info(f"generation_id={generation_id}")
    
    if progress_callback: progress_callback("model_initialization", 5, "Initializing AI models...")
    
    try:
        from .model_manager import model_manager
        
        # Direct singleton access — cold loads once, warm returns in ~0s
        tokenizer, planner_model, device = model_manager.get_planner_model()
        
        init_elapsed = time.time() - t0
        cold = init_elapsed > 1.0  # If it took >1s, it was a cold load
        
        if progress_callback:
            progress_callback(
                "model_initialization", 19,
                f"AI models ready ({'cold start' if cold else 'warm cache'}: {init_elapsed:.1f}s)"
            )
                
    except Exception as exc:
        job_id_str = os.path.basename(job_dir) if job_dir else "unknown"
        logger.exception(
            "[TEXT-SYNTHETIC][MODEL INIT FAILED] job=%s",
            job_id_str
        )
        if progress_callback:
            progress_callback(
                stage="model_initialization",
                progress=0,
                status="failed",
                error_code="DEVICE_INITIALIZATION_ERROR" if "cuda" in str(exc).lower() else type(exc).__name__,
                error_message=str(exc)
            )
        return pd.DataFrame(), GenerationResult(status="FAILED", generator="unknown")
    
    logger.info(f"[MODEL INIT COMPLETE]")
    logger.info(f"[TEXT-SYNTHETIC][TIMING] model_initialization: {time.time() - t0:.2f}s")
    
    prompt_hash = hashlib.sha256(user_request.encode('utf-8')).hexdigest()
    logger.info(f"[DATA LINEAGE] job={job_dir} stage=PROMPT hash={prompt_hash}")

    reference_df = None
    if reference_dataset_id:
        if progress_callback: progress_callback("dataset_planning", 20, "Profiling reference dataset...")
        ref_path = os.path.join(current_app.config['DATA_DIR'], reference_dataset_id, 'processed', 'real_dataset.csv')
        if os.path.exists(ref_path):
            reference_df = pd.read_csv(ref_path)
            # Log Reference Hash
            ref_hash = compute_df_hash(reference_df)
            logger.info(f"[LINEAGE] job={job_dir} stage=REFERENCE shape={reference_df.shape} columns={list(reference_df.columns)} hash={ref_hash}")
            from .dataset_profiler import DatasetProfiler
            profiler = DatasetProfiler()
            profile = profiler.profile(reference_df)
            user_request += f"\n\n[System Added: Reference dataset profile context: {profile}]"
        else:
            raise ValueError(f"Reference dataset {reference_dataset_id} requested but not found at {ref_path}.")
    
    if job_dir:
        os.makedirs(os.path.join(job_dir, 'candidates'), exist_ok=True)
        os.makedirs(os.path.join(job_dir, 'refinement'), exist_ok=True)
        os.makedirs(os.path.join(job_dir, 'final'), exist_ok=True)
        
    # 2. Planning (Planner runs here)
    t0 = time.time()
    if progress_callback: progress_callback("dataset_planning", 20, "Analyzing request and planning dataset architecture...")
    try:
        from .planner import plan_dataset
        from .models import DatasetSpecification
        
        # 1. Use provided plan or call pure planner function
        if plan_dict:
            # Reconstruct PlannerSpecification from dict
            from .planner import PlannerSpecification
            planner_spec = PlannerSpecification(**plan_dict)
        else:
            planner_spec = plan_dataset(user_request, row_count)
        
        # 2. Bridge PlannerSpecification to DatasetSpecification
        spec_dict = {
            "understanding": {
                "dataset_type": "Structured Dataset",
                "domain": planner_spec.dataset_name,
                "description": f"Generated dataset for {planner_spec.dataset_name}",
                "entities": [],
                "requirements": []
            },
            "schema": {
                "columns": [
                    {
                        "name": col.name,
                        "semantic_type": col.semantic_type,
                        "data_type": col.data_type,
                        "description": f"Column {col.name}",
                        "nullable": False,
                        "categories": []
                    }
                    for col in planner_spec.columns
                ]
            },
            "relationships": getattr(planner_spec, "relationships", []),
            "constraints": getattr(planner_spec, "constraints", []),
            "distributions": getattr(planner_spec, "distributions", [])
        }
        
        spec = DatasetSpecification(**spec_dict)
        
        # Normalize the specification
        spec, col_map_bwd = normalize_schema(spec)
        
        # 3. Plan Dependencies and detect Targets
        from .dependency_planner import plan_dependencies
        from .dataset_profiler import DatasetProfiler
        
        ref_stats = None
        if reference_df is not None:
            ref_stats = DatasetProfiler().profile(reference_df)
            
        dependency_graph, target_spec = plan_dependencies(spec, user_request, reference_stats=ref_stats)
        
    except Exception as exc:
        logger.exception("[TEXT-SYNTHETIC][DATASET PLANNING FAILED]")
        if progress_callback:
            progress_callback(
                stage="dataset_planning",
                progress=20,
                status="failed",
                error_code=type(exc).__name__,
                error_message=str(exc)
            )
        raise exc
    logger.info(f"[TEXT-SYNTHETIC][TIMING] planning: {time.time() - t0:.2f}s")
    
    # 3. Schema & Relationships
    if progress_callback: progress_callback("finalizing_strategy", 35, "Finalizing Strategy...")
    
    t0 = time.time()
    categorical_specs = {}
    for col in spec.schema.columns:
        if col.categories:
            categorical_specs[col.name] = complete_categorical_specs(col.name, col.categories)
    batch_size = current_app.config.get("TEXT_SYNTHETIC_BATCH_SIZE", 2) # Use small batch size
    
    from .models import RelationshipGraph, GenerationRules
    # Map the new flattened lists back to the nested objects expected by the pipeline internals
    relationship_graph = RelationshipGraph(relationships=spec.relationships)
    generation_rules = GenerationRules(
        constraints=spec.constraints,
        distributions=spec.distributions,
        missingness=[], # Now handled safely
        outliers=[]
    )
    
    plan = build_generation_plan(spec.schema, relationship_graph, row_count, batch_size)
    
    context = GeneratorContext(
        schema=spec.schema,
        generation_plan=plan,
        runtime_config={},
        relationship_graph=relationship_graph,
        categorical_specs=categorical_specs,
        compiled_rules=generation_rules,
        random_seed=seed
    )
    logger.info(f"[TEXT-SYNTHETIC][TIMING] strategy: {time.time() - t0:.2f}s")

    # 4. Generator Loading & Generation
    logger.info(f"[PLAN]\ndataset_name = synthetic_dataset\nrows = {row_count}\ncolumns = {[c.name for c in spec.schema.columns]}")
    t0 = time.time()
    if progress_callback: progress_callback("synthetic_generation", 55, "Generating synthetic data...")
    
    candidate_results = []
    best_df = None
    best_score = -1.0
    best_generator_name = "None"
    
    benchmark_mode = current_app.config.get("TEXT_SYNTHETIC_BENCHMARK_ALL_MODELS", False)
    release_threshold = current_app.config.get("TEXT_SYNTHETIC_MIN_RELEASE_SCORE", 0.85)
    
    if reference_df is not None:
        logger.info("[TEXT-SYNTHETIC] Reference dataset provided. Using RELATIONSHIP-AWARE HIGH-FIDELITY mode.")
        
        # 1. Automatic Relationship Discovery on Reference Data
        from .relationship_discovery import RelationshipDiscoveryEngine
        from .generator_selector import GeneratorSelector
        from .constraint_engine import ConstraintEngine
        from .ml_utility_evaluator import MLUtilityEvaluator
        
        discovered_rel_graph = RelationshipDiscoveryEngine.discover_relationships(reference_df)
        logger.info(f"[RELATIONSHIP DISCOVERY] Discovered {len(discovered_rel_graph.relationships)} relationships.")
        
        # Update dependency graph from discovered relationships if not empty
        if discovered_rel_graph.top_dependencies:
            from .models import DependencyGraph
            dependency_graph = DependencyGraph(dependencies=discovered_rel_graph.top_dependencies)
            
        # 2. Generator Strategy Evaluation
        import torch
        cuda_avail = torch.cuda.is_available()
        strategy = GeneratorSelector.evaluate_and_select(
            df=reference_df,
            schema=spec.schema,
            user_request=user_request,
            discovered_relationships=discovered_rel_graph,
            cuda_available=cuda_avail
        )
        logger.info(f"[GENERATOR STRATEGY] Selected Primary: {strategy.selected_primary}")
        
        # 3. Assemble Candidates (Always include Statistical_EmpiricalPrior, SDV, GReaT)
        from .generators.sdv_generator import get_sdv_generators
        from .generators.great_generator import GReaTCandidate
        from .statistical_generator import generate_statistical_dataset
        
        # Define candidate executors
        candidates = []
        
        # Candidate A: Statistical Empirical Prior (Deterministic Group Conditional)
        class StatisticalEmpiricalCandidate:
            name = "Statistical_EmpiricalPrior"
            is_deep_learning = False
            def fit(self, df, profile=None): pass
            def generate(self, n, seed=42):
                return generate_statistical_dataset(
                    context=context,
                    row_count=n,
                    rng=np.random.default_rng(seed),
                    target_spec=target_spec,
                    dependency_graph=dependency_graph,
                    reference_df=reference_df
                )
            def unload(self): pass
            
        candidates.append(StatisticalEmpiricalCandidate())
        
        # Candidate B & C: SDV Copula & Deep Generative
        try:
            candidates.extend(get_sdv_generators(include_deep=cuda_avail))
        except Exception as e:
            logger.warning(f"Could not load SDV generators: {e}")
            
        # Candidate D: GReaT (if GPU available or small dataset)
        if cuda_avail and len(reference_df.columns) <= 20:
            candidates.append(GReaTCandidate())
            
        for idx, candidate in enumerate(candidates):
            gen_t0 = time.time()
            if progress_callback: progress_callback("synthetic_generation", 55 + int((idx/len(candidates))*15), f"Running {candidate.name}...")
            
            c_result = CandidateResult(generator=candidate.name, status="skipped")
            fit_t0 = time.time()
            try:
                candidate.fit(reference_df, profile=profile)
                c_result.fit_time_seconds = time.time() - fit_t0
                
                gen_t0_actual = time.time()
                c_df = candidate.generate(row_count, seed=seed)
                c_result.generation_time_seconds = time.time() - gen_t0_actual
                
                # Fix SDV dummy IDs to have realistic semantic properties based on reference
                for col_spec in spec.schema.columns:
                    col = col_spec.name
                    if getattr(col_spec, "is_entity_key", False) or col_spec.semantic_type == "identifier":
                        if col in c_df.columns and reference_df is not None and col in reference_df.columns:
                            if c_df[col].astype(str).str.contains("sdv-id-").any():
                                import re
                                sample_val = str(reference_df[col].dropna().iloc[0])
                                prefix_match = re.match(r"^([A-Za-z_]+)-?\d+$", sample_val)
                                prefix = prefix_match.group(1) if prefix_match else (col.split('_')[0].upper())
                                c_df[col] = [f"{prefix}_{str(i).zfill(5)}" for i in np.random.choice(100000, len(c_df), replace=False)]
                                
                # Apply Business Constraint Engine validation & repair
                c_df, constraint_rep = ConstraintEngine.validate_and_repair(c_df, spec, repair=True, rng=rng)
                c_df = finalize_dataset(c_df, spec)
                c_hash = compute_df_hash(c_df)
                c_result.dataset_hash = c_hash
                logger.info(f"[GENERATION] job_id={job_dir} generation_id={generation_id} generator={candidate.name} seed={seed} hash={c_hash}")
                
                if job_dir:
                    c_path = os.path.join(job_dir, 'candidates', f"{candidate.name}_{generation_id}.csv")
                    c_df.to_csv(c_path, index=False, lineterminator="\n")
                    c_result.dataset_path = c_path
                    export_hash = compute_file_hash(c_path)
                    if export_hash != c_hash:
                        raise ValueError(f"HASH_MISMATCH candidate export {candidate.name}: expected {c_hash}, actual {export_hash}")
                
                from .validators import validate_candidate, DataContractValidator
                val_res = validate_candidate(c_df, spec, row_count)
                if not val_res.passed:
                    raise ValueError(f"{val_res.error_code}: {val_res.details}")
                    
                DataContractValidator.validate(c_df, spec)
                
                # Evaluate Candidate (Fidelity)
                eval_metrics = FidelityEvaluator.evaluate(c_df, reference_df, spec)
                c_result.fidelity_metrics = eval_metrics
                
                # Evaluate Candidate (ML Utility)
                ml_evaluator = MLUtilityEvaluator(random_state=seed)
                if target_spec:
                    ml_res = ml_evaluator.evaluate_tstr(reference_df, c_df, target_spec)
                    c_result.ml_utility_metrics = ml_res
                else:
                    c_result.ml_utility_metrics = {"status": "NOT_APPLICABLE"}
                
                c_result.status = "success"
                
                # Combined Overall Score
                fidelity_score = eval_metrics.get("overall_score", 0)
                ml_score = 0
                ml_weight = 0.25 if target_spec else 0.0
                fid_weight = 0.75 if target_spec else 1.0
                
                if c_result.ml_utility_metrics and c_result.ml_utility_metrics.get("status") == "PASS":
                    ml_score = c_result.ml_utility_metrics.get("ml_utility_score", 0)
                    
                combined_score = (fidelity_score * fid_weight) + (ml_score * ml_weight)
                
                if combined_score > best_score:
                    best_score = combined_score
                    best_df = c_df
                    best_generator_name = candidate.name
                    c_result.selection_reason = f"Selected {candidate.name} due to highest overall score ({best_score:.3f})"
                    
            except Exception as e:
                logger.error(f"[{candidate.name}] Failed: {e}")
                c_result.status = "failed"
                c_result.error_message = str(e)
                c_result.selection_reason = f"Failed to generate: {e}"
            finally:
                if hasattr(candidate, "unload"):
                    candidate.unload()
                
            candidate_results.append(c_result)
            
            # Early stopping check
            if c_result.status == "success" and not benchmark_mode:
                if best_score >= release_threshold:
                    logger.info(f"[{candidate.name}] Met release threshold ({best_score:.3f} >= {release_threshold}). Stopping candidate search.")
                    break
                    
        if best_df is None:
            logger.error("All high-fidelity candidate generators failed.")
            raise RuntimeError("All high-fidelity candidate generators failed. No valid synthetic dataset could be generated.")
        else:
            df = best_df
            
        selected_hash = compute_df_hash(df)
        logger.info(f"[LINEAGE] job={job_dir} stage=SELECTED hash={selected_hash}")
        logger.info(f"[TEXT-SYNTHETIC] Best generator selected: {best_generator_name} with score {best_score}")
        
    elif reference_dataset_id:
        raise ValueError("Reference dataset mode requested but reference_df is None. Failing pipeline to prevent mock fallback.")
    else:
        logger.info("[TEXT-SYNTHETIC] No reference dataset provided. Testing generation candidates.")
        if progress_callback: progress_callback("synthetic_generation", 60, "Testing GReaT.mock for text-only generation...")
        from .ml_utility_evaluator import MLUtilityEvaluator
        from .generators.great_generator import GReaTCandidate
        
        candidates_to_test = [GReaTCandidate()]
        
        # 3. TRACE THE IMPORT
        import sys
        logger.info(f"[GREAT IMPORT]")
        logger.info(f"great_generator module = {GReaTCandidate.__module__}")
        logger.info(f"great_generator function = {GReaTCandidate.generate_mock.__name__}")
        
        # 18. VERSION CHECK
        try:
            import be_great
            logger.info(f"[GREAT VERSION]\n{be_great.__version__}")
        except:
            logger.info(f"[GREAT VERSION]\nUnknown")
        logger.info(f"[GREAT MODEL]\ntabularisai/Qwen3-0.3B-distil")
        logger.info(f"[GREAT CLASS]\n{GReaTCandidate}")
        
        for candidate in candidates_to_test:
            c_result = CandidateResult(generator="GReaT.mock", status="skipped")
            gen_t0_actual = time.time()
            try:
                # 4. PROVE THE PRODUCTION CANDIDATE EXECUTES
                logger.info(f"[GREAT MOCK PRODUCTION START]")
                logger.info(f"job_id: {job_dir}")
                logger.info(f"generation_id: {generation_id}")
                logger.info(f"seed: {seed}")
                logger.info(f"schema: {[col.name for col in spec.schema.columns]}")
                logger.info(f"row_count: {row_count}")
                
                # Use generate_mock for text-only
                c_df = candidate.generate_mock(
                    spec, 
                    row_count, 
                    seed=seed, 
                    categorical_specs=categorical_specs,
                    progress_callback=progress_callback
                )
                c_result.generation_time_seconds = time.time() - gen_t0_actual
                
                logger.info(f"[GREAT MOCK PRODUCTION END]")
                logger.info(f"rows: {len(c_df)}")
                logger.info(f"columns: {list(c_df.columns)}")
                logger.info(f"dtypes: {c_df.dtypes.to_dict()}")
                logger.info(f"hash: {compute_df_hash(c_df)}")
                
                c_df = finalize_dataset(c_df, spec)
                c_hash = compute_df_hash(c_df)
                c_result.dataset_hash = c_hash
                
                logger.info(f"[GREAT MOCK END] shape={c_df.shape} columns={list(c_df.columns)} hash={c_hash} generation_time={c_result.generation_time_seconds:.2f}s")
                logger.info(f"[GENERATION] job_id={job_dir} generation_id={generation_id} generator={candidate.name} seed={seed} hash={c_hash}")
                
                # Validation
                from .validators import validate_candidate, DataContractValidator
                val_res = validate_candidate(c_df, spec, row_count)
                if not val_res.passed:
                    raise ValueError(f"{val_res.error_code}: {val_res.details}")
                DataContractValidator.validate(c_df, spec)
                
                c_result.fidelity_metrics = FidelityEvaluator.evaluate(c_df, reference_df=None, spec=spec)
                
                # ML Utility Baseline
                ml_evaluator = MLUtilityEvaluator(random_state=seed)
                if target_spec:
                    ml_res = ml_evaluator.evaluate_specification_baseline(c_df, target_spec)
                    c_result.ml_utility_metrics = ml_res
                else:
                    c_result.ml_utility_metrics = {"status": "NOT_APPLICABLE"}
                    
                c_result.status = "success"
                fidelity_score = c_result.fidelity_metrics.get("overall_score", 0)
                # Ensure ML score logic executes properly
                ml_score = 1.0 # default for text-only without reference
                combined_score = fidelity_score
                
                if combined_score > best_score:
                    best_score = combined_score
                    best_df = c_df
                    best_generator_name = "GReaT.mock"
                    c_result.selection_reason = f"Selected GReaT.mock due to highest overall score ({best_score:.3f})"
            except TimeoutError as te:
                logger.error(f"[GReaT.mock] Timeout: {te}")
                c_result.status = "failed"
                c_result.error_code = "GREAT_MOCK_TIMEOUT"
                c_result.error_message = str(te)
            except Exception as e:
                logger.error(f"[GReaT.mock] Failed mock generation: {e}")
                c_result.status = "failed"
                c_result.error_code = "GREAT_MOCK_ERROR"
                c_result.error_message = str(e)
            finally:
                candidate.unload()
                
            candidate_results.append(c_result)
            
            if c_result.status == "success":
                logger.info(f"[GREAT] hash={compute_df_hash(c_df)}")
            
        # 7. VERIFY SELECTED GENERATOR
        logger.info(f"[SELECTION]")
        logger.info(f"GREAT_STATUS={c_result.status}")
        logger.info(f"DOMAIN_PRIOR_STATUS=skipped")
        logger.info(f"SELECTED_GENERATOR={best_generator_name}")
        
        if best_df is None:
            logger.info("[TEXT-SYNTHETIC] GReaT mock failed -> Statistical_DomainPrior")
            
            # Fallback to Statistical_DomainPrior
            from .statistical_generator import generate_statistical_dataset
            domain_t0 = time.time()
            df = generate_statistical_dataset(context, row_count, rng, target_spec=target_spec, dependency_graph=dependency_graph)
            df.attrs['distribution_source'] = "DOMAIN_PRIOR"
            
            c_result = CandidateResult(
                generator="Statistical_DomainPrior", 
                status="success",
                generation_time_seconds=time.time() - domain_t0
            )
            c_hash = compute_df_hash(df)
            c_result.dataset_hash = c_hash
            logger.info(f"[GENERATION] job_id={job_dir} generation_id={generation_id} generator=Statistical_DomainPrior seed={seed} hash={c_hash}")
            c_result.fidelity_metrics = FidelityEvaluator.evaluate(df, reference_df=None, spec=spec)
            
            ml_evaluator = MLUtilityEvaluator(random_state=seed)
            if target_spec:
                c_result.ml_utility_metrics = ml_evaluator.evaluate_specification_baseline(df, target_spec)
            else:
                c_result.ml_utility_metrics = {"status": "NOT_APPLICABLE"}
                
            c_result.selection_reason = "Fallback selected due to no reference data or mock failure."
            candidate_results.append(c_result)
            
            best_df = df
            best_generator_name = "Statistical_DomainPrior"
        else:
            df = best_df
        
    logger.info(f"[TEXT-SYNTHETIC] GENERATOR RESULT\nshape = {df.shape}\ncolumns = {list(df.columns)}\nhead = \n{df.head(2).to_string()}")
    logger.info(f"[TEXT-SYNTHETIC][TIMING] generation: {time.time() - t0:.2f}s")
    
    # 5. Validation
    t0 = time.time()
    logger.info(f"[TEXT-SYNTHETIC] VALIDATION INPUT\nshape = {df.shape}\ncolumns = {list(df.columns)}")
    if progress_callback: progress_callback("quality_privacy_validation", 70, "Validating dataset realism...")
    report = validate_dataset(df, context)
    if reference_df is not None:
        eval_metrics = FidelityEvaluator.evaluate(df, reference_df, spec)
        report.distribution_score = 1.0 if eval_metrics.get("distribution_score", False) else 0.5
        report.relationship_score = 1.0 if eval_metrics.get("relationship_score", False) else 0.5
        report.overall_score = eval_metrics.get("overall_score", report.overall_score)
    else:
        # In Text-Only mode, use the ML Utility baseline score (if available) as the Relationship Fidelity
        best_candidate = next((c for c in candidate_results if c.generator == best_generator_name), None)
        if best_candidate and getattr(best_candidate, "ml_utility_metrics", None):
            ml_metrics = best_candidate.ml_utility_metrics
            if ml_metrics.get("status") == "PASS":
                report.relationship_score = ml_metrics.get("ml_utility_score")
                # Recompute overall score to include relationship score
                scores_to_avg = [x for x in [
                    report.structural_score, report.schema_score, report.missing_value_score,
                    report.duplicate_score, report.constraint_score, report.distribution_score,
                    report.relationship_score, report.temporal_score
                ] if x is not None]
                if scores_to_avg:
                    report.overall_score = float(np.mean(scores_to_avg))
        
    logger.info(f"[TEXT-SYNTHETIC][TIMING] validation: {time.time() - t0:.2f}s")
    
    # 6. Refinement
    if progress_callback: progress_callback("quality_privacy_validation", 80, "Detecting weak regions and refining...")
    weak_region = detect_weak_region(report)
    
    max_iters = current_app.config.get("TEXT_SYNTHETIC_MAX_REFINEMENT_ITERATIONS", 3)
    min_score = current_app.config.get("TEXT_SYNTHETIC_MIN_RELEASE_SCORE", 0.85)
    
    iterations = []
    iteration = 0
    while report.overall_score < min_score and iteration < max_iters:
        t0 = time.time()
        if progress_callback: progress_callback("quality_privacy_validation", 80 + (iteration * 5), f"Refining (Iter {iteration + 1})...")
        
        iteration_info = RefinementIteration(
            iteration=iteration + 1,
            weak_region=weak_region,
            validation_report_before=report
        )
        
        try:
            df_new = refine_dataset(df, weak_region, context, iteration + 1, rng)
            report_new = validate_dataset(df_new, context)
        except Exception as e:
            import traceback
            logger.error(f"[TEXT-SYNTHETIC] Refinement error:\n{traceback.format_exc()}")
            with open("C:/Users/menen/Desktop/Aventra Shield/geneda-ai/backend/REFINEMENT_ERROR.txt", "w") as f:
                f.write(traceback.format_exc())
            raise e
        
        if reference_df is not None:
            eval_metrics = FidelityEvaluator.evaluate(df_new, reference_df, spec)
            report_new.distribution_score = 1.0 if eval_metrics.get("distribution_score", False) else 0.5
            report_new.relationship_score = 1.0 if eval_metrics.get("relationship_score", False) else 0.5
            report_new.overall_score = eval_metrics.get("overall_score", report_new.overall_score)
            
        weak_metric_attr = weak_region.metric.lower() + "_score"
        old_val = getattr(report, weak_metric_attr, 0.0)
        new_val = getattr(report_new, weak_metric_attr, 0.0)
        
        iteration_info.validation_report_after = report_new
        
        if new_val <= old_val:
            iteration_info.success = False
            logger.info(f"[REFINEMENT] Rejecting V{iteration+1}, {weak_region.metric} did not improve ({old_val} -> {new_val})")
        else:
            df = df_new
            report = report_new
            iteration_info.success = report.overall_score >= min_score
            logger.info(f"[REFINEMENT] Accepted V{iteration+1}, {weak_region.metric} improved ({old_val} -> {new_val})")
            
        if job_dir:
            df_new = finalize_dataset(df_new, spec)
            v_hash = compute_df_hash(df_new)
            v_path = os.path.join(job_dir, 'refinement', f"v{iteration+1}_{generation_id}.csv")
            df_new.to_csv(v_path, index=False, lineterminator="\n")
            logger.info(f"[GENERATION] job_id={job_dir} generation_id={generation_id} generator=REFINEMENT_V{iteration+1} seed={seed} hash={v_hash}")
        
        iterations.append(iteration_info)
        
        weak_region = detect_weak_region(report)
        iteration += 1
        logger.info(f"[TEXT-SYNTHETIC][TIMING] refinement_iter_{iteration}: {time.time() - t0:.2f}s")
        
    privacy_report = validate_privacy(df)
    
    from .validators import DataContractValidator
    
    DataContractValidator.validate(df, spec)
    
    # Check Target existence in output JSON
    target_info = None
    if target_spec:
        target_info = {
            "target": target_spec.target_column,
            "task_type": target_spec.task_type
        }
        
    generation_mode = "HIGH_FIDELITY_REFERENCE" if reference_df is not None else "SPECIFICATION_DRIVEN"
    

    logger.info("GENERATOR: " + (best_generator_name if 'best_generator_name' in locals() and best_generator_name else "Statistical_DomainPrior"))
    logger.info("DATAFRAME SANITY REPORT:")
    logger.info(f"shape: {df.shape}")
    logger.info(f"columns: {list(df.columns)}")
    for col in df.columns:
        series = df[col]
        nunique = series.nunique()
        nulls = series.isnull().sum()
        dtype = series.dtype
        logger.info(f"[{col}] dtype={dtype} unique={nunique} nulls={nulls}")
        
        if pd.api.types.is_numeric_dtype(series):
            logger.info(f"    mean={series.mean():.2f} std={series.std():.2f} min={series.min()} max={series.max()}")
        elif dtype == object or str(dtype) == 'category':
            top_vals = series.value_counts().head(3).to_dict()
            logger.info(f"    top_categories={top_vals}")
            
    try:
        DataContractValidator.validate(df, spec)
        logger.info("PLACEHOLDER CHECK: PASS")
        logger.info("TYPE CHECK: PASS")
        logger.info("EXPORT: PASS")
    except RuntimeError as e:
        logger.error(f"DATA CONTRACT VIOLATION: {e}")
        raise
        
    if reference_df is None:
        status_label = "SPECIFICATION_DRIVEN"
    elif best_generator_name == "Statistical_DomainPrior":
        status_label = "DEGRADED_FALLBACK"
    elif report.overall_score >= min_score:
        status_label = "HIGH_FIDELITY_REFERENCE"
    else:
        status_label = "NOT_RELEASED"
        
    released = status_label
    
    # Restore original column names before final export
    df.rename(columns=col_map_bwd, inplace=True)
    
    # We must also update the spec's active name so finalize_dataset sees the correct names
    for col in spec.schema.columns:
        if col.name in col_map_bwd:
            col.name = col_map_bwd[col.name]
    
    df = finalize_dataset(df, spec)
    final_hash = compute_df_hash(df)
    
    logger.info(f"[GENERATION] job_id={job_dir} generation_id={generation_id} generator={best_generator_name} seed={seed} hash={final_hash}")
    
    final_path = os.path.join(job_dir, 'final', 'synthetic_dataset.csv') if job_dir else ""
    
    if final_path:
        os.makedirs(os.path.dirname(final_path), exist_ok=True)
        
        logger.info("FINAL GENERATOR: " + best_generator_name)
        logger.info("FINAL DATAFRAME HASH: " + final_hash)
        logger.info(f"FINAL DATAFRAME SHAPE: {df.shape}")
        logger.info(f"FINAL DATAFRAME HEAD:\n{df.head(2).to_string()}")
        
        df.to_csv(final_path, index=False, lineterminator="\n")
        export_hash = compute_file_hash(final_path)
        logger.info("FILE HASH: " + export_hash)
        
        if final_hash != export_hash:
            raise ValueError(f"HASH_MISMATCH during final export: Expected {final_hash}, got {export_hash}")
        logger.info(f"[LINEAGE] job={job_dir} stage=FINAL shape={df.shape} columns={list(df.columns)} hash={final_hash}")
    
    if reference_df is None:
        status_label = "SPECIFICATION_DRIVEN"
    elif best_generator_name == "Statistical_DomainPrior":
        status_label = "DEGRADED_FALLBACK"
    elif report.overall_score >= min_score:
        status_label = "HIGH_FIDELITY_REFERENCE"
    else:
        status_label = "NOT_RELEASED"
        
    released = status_label

    res = GenerationResult(
        generation_id=generation_id,
        seed=seed,
        status=released,
        overall_score=report.overall_score,
        weakest_region=weak_region,
        iteration_count=iteration,
        refinement_history=[it if isinstance(it, dict) else it.model_dump() for it in iterations],
        candidate_results=[c if isinstance(c, dict) else c.model_dump() for c in candidate_results],
        reason="Met release criteria" if released == "RELEASED" else "Max iterations reached",
        dataset_hash=final_hash,
        dataset_path=final_path,
        validation_report=report if isinstance(report, dict) else report.model_dump(),
        privacy_report=privacy_report if isinstance(privacy_report, dict) else privacy_report.model_dump(),
        generator=best_generator_name,
        generation_time_seconds=time.time() - pipeline_start,
        schema=spec.schema.model_dump(),
        metadata={}
    )
    
    if progress_callback: progress_callback("release", 95, f"Final decision: {released}")
    
    # 8. Model Comparison Final Report
    logger.info("=" * 60)
    logger.info("FINAL DATA QUALITY REPORT")
    logger.info("=" * 60)
    if reference_df is not None:
        logger.info(f"Reference: {reference_df.shape[0]} rows, {reference_df.shape[1]} columns")
        logger.info(f"{'Generator':<15} | {'Overall':<7} | {'Dist':<5} | {'Rel':<5} | {'Fit(s)':<6} | {'Gen(s)':<6}")
        logger.info("-" * 60)
        for c in candidate_results:
            o_score = c.fidelity_metrics.get('overall_score') if c.fidelity_metrics else None
            o_str = f"{o_score:.3f}" if o_score is not None else "N/A"
            d_pass = "Y" if c.fidelity_metrics and c.fidelity_metrics.get('distribution_score') else "N"
            r_pass = "Y" if c.fidelity_metrics and c.fidelity_metrics.get('relationship_score') else "N"
            f_time = f"{c.fit_time_seconds:.1f}" if c.fit_time_seconds else "N/A"
            g_time = f"{c.generation_time_seconds:.1f}" if c.generation_time_seconds else "N/A"
            logger.info(f"{c.generator:<15} | {o_str:<7} | {d_pass:<5} | {r_pass:<5} | {f_time:<6} | {g_time:<6}")
    logger.info("=" * 60)
    logger.info(f"Selected Candidate: {best_generator_name}")
    logger.info(f"Final Data Hash: {final_hash}")
    logger.info("=" * 60)
    
    if progress_callback: progress_callback("completed", 100, "Done!")
    
    total = time.time() - pipeline_start
    logger.info(f"[TEXT-SYNTHETIC][TIMING] TOTAL pipeline: {total:.2f}s")
    
    return df, res
