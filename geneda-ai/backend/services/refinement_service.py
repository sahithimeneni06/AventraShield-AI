import os
import sys
import time
import json
import logging
from flask import current_app
from .project_service import update_project_state, update_job_status, get_project_metadata
from geneda.refinement.engine import RefinementEngine
import pandas as pd
from concurrent.futures import TimeoutError

logger = logging.getLogger(__name__)

def _background_refinement_task(app_config, job_id, project_id):
    base_dir = app_config['DATA_DIR']
    
    def local_log(msg):
        print(f"[REFINEMENT JOB {job_id}] {msg}", flush=True)
        
    def local_update_job(status, progress, message=None, err=None, custom_data=None):
        job_dir = os.path.join(base_dir, project_id, 'jobs')
        os.makedirs(job_dir, exist_ok=True)
        job_path = os.path.join(job_dir, f'{job_id}.json')
        job_data = {"job_id": job_id, "project_id": project_id, "type": "refinement"}
        if os.path.exists(job_path):
            try:
                with open(job_path, 'r') as f:
                    job_data = json.load(f)
            except: pass
        job_data["status"] = status
        job_data["progress"] = progress
        if message is not None: job_data["message"] = message
        if err is not None: job_data["error"] = err
        
        if custom_data:
            for k, v in custom_data.items():
                job_data[k] = v
                
        with open(job_path, 'w') as f:
            json.dump(job_data, f, indent=2)
                
    def local_update_state(state):
        md_path = os.path.join(base_dir, project_id, 'project.json')
        if os.path.exists(md_path):
            with open(md_path, 'r') as f:
                md = json.load(f)
            md['state'] = state
            with open(md_path, 'w') as f:
                json.dump(md, f, indent=2)

    try:
        local_log("REFINEMENT STARTED")
        local_update_job("running", 5, "Loading current best dataset...")
        
        if not project_id:
            raise Exception("Project ID missing")
            
        real_path = os.path.join(base_dir, project_id, 'processed', 'real_dataset.csv')
        synth_path = os.path.join(base_dir, project_id, 'synthetic', 'initial_synthetic.csv')
        
        local_log("STEP 1 \u2014 LOAD CURRENT BEST")
        if not os.path.exists(real_path):
            raise Exception("Real/reference dataset was not found")
        if not os.path.exists(synth_path):
            raise Exception("Current best synthetic dataset was not found")
            
        real_df = pd.read_csv(real_path)
        synth_df = pd.read_csv(synth_path)
        
        local_log(f"CURRENT BEST:\nversion = V0\npath = {synth_path}\nrows = {len(synth_df)}\ncolumns = {len(synth_df.columns)}")
        
        local_log("STEP 2 \u2014 LOAD VALIDATION RESULTS")
        reports_dir = os.path.join(base_dir, project_id, 'reports')
        if not os.path.exists(os.path.join(reports_dir, 'final_geneda_evaluation_report.json')):
            raise Exception("quality report missing")
        if not os.path.exists(os.path.join(reports_dir, 'privacy_validation_report.json')):
            raise Exception("privacy report missing")
            
        MAX_REFINEMENT_ITERATIONS = 10
        
        engine = RefinementEngine(
            real_df, 
            synth_df, 
            max_iterations=MAX_REFINEMENT_ITERATIONS, 
            logger=local_log
        )
        
        local_update_job("running", 10, "Refinement Engine Initialized. Starting loop...")
        
        for i in range(1, engine.max_iterations + 1):
            local_log(f"ITERATION {i}")
            
            local_update_job("running", 15, f"Iteration {i}: Profiling weak regions...", custom_data={
                "iteration": i, "current_step": "weak_region_detection", "current_best_version": i-1
            })
            
            state, converged = engine.run_iteration(i)
            
            local_update_job("running", 95, f"Iteration {i} complete. Acceptance: {state['status'].upper()}", custom_data={
                "current_step": "acceptance_decision",
                "strategy": state.get('strategy', ''),
                "weak_region": state.get('weak_region', '')
            })
            
            ref_dir = os.path.join(base_dir, project_id, 'refinement')
            os.makedirs(ref_dir, exist_ok=True)
            with open(os.path.join(ref_dir, f'candidate_v{i}_decision.json'), 'w') as f:
                json.dump(state, f, indent=2)
                
            if converged:
                local_log(f"Self-refinement converged at iteration {i}.")
                break
        
        local_log("STEP 12 \u2014 UPDATE CURRENT BEST")
        local_update_job("running", 98, "Saving final refined dataset...")
        history_path = os.path.join(base_dir, project_id, 'refinement', 'history.json')
        with open(history_path, 'w') as f:
            json.dump(engine.history, f, indent=2)
            
        final_synth_path = os.path.join(base_dir, project_id, 'final', 'geneda_synthetic_dataset.csv')
        os.makedirs(os.path.dirname(final_synth_path), exist_ok=True)
        engine.current_synthetic_df.to_csv(final_synth_path, index=False)
        engine.current_synthetic_df.to_csv(synth_path, index=False)
        
        best_version = next((h for h in reversed(engine.history) if h.get("status") in ["accepted", "baseline"]), None)
        if best_version:
            with open(os.path.join(reports_dir, 'final_geneda_evaluation_report.json'), 'w') as f:
                json.dump(best_version['quality'], f, indent=2)
            with open(os.path.join(reports_dir, 'privacy_validation_report.json'), 'w') as f:
                json.dump(best_version['privacy'], f, indent=2)
                
        local_log("STEP 13 \u2014 RELEASE RECHECK")
        local_update_job("completed", 100, "Refinement converged and completed successfully.")
        local_update_state("COMPLETED")
        
    except Exception as e:
        logger.exception("REFINEMENT FAILED")
        local_log(f"Refinement failed: {str(e)}")
        local_update_job(
            status="failed",
            progress=0,
            message="Refinement failed.",
            err={
                "code": "REFINEMENT_ERROR",
                "message": str(e)
            }
        )

def start_refinement(project_id):
    from .job_manager import job_manager
    import uuid
    import threading
    
    logger.info(f"STARTING REFINEMENT FOR PROJECT: {project_id}")
    
    app_config = {
        'DATA_DIR': current_app.config['DATA_DIR']
    }
    
    update_project_state(project_id, "REFINING")
    
    job_id = str(uuid.uuid4())
    update_job_status(project_id, job_id, "queued", 0, "Refinement job queued")
    
    def run_with_timeout():
        try:
            future = job_manager.executor.submit(
                _background_refinement_task, app_config, job_id, project_id
            )
            future.result(timeout=600) # 10 minutes max for refinement
        except TimeoutError:
            logger.error(f"Refinement Job {job_id} timed out.")
            from .project_service import update_job_status
            update_job_status(project_id, job_id, "failed", 0, message="Refinement exceeded the debug timeout.", error="REFINEMENT_TIMEOUT")
        except Exception as e:
            logger.error(f"Refinement Job {job_id} failed: {e}")
            from .project_service import update_job_status
            update_job_status(project_id, job_id, "failed", 0, message="Refinement failed.", error=str(e))

    t = threading.Thread(target=run_with_timeout)
    t.daemon = True
    t.start()
    
    return job_id

def get_refinement_history(project_id):
    base_dir = current_app.config['DATA_DIR']
    history_path = os.path.join(base_dir, project_id, 'refinement', 'history.json')
    if os.path.exists(history_path):
        with open(history_path, 'r') as f:
            return json.load(f)
    return []
