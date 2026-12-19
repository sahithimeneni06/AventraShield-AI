import os
import sys
import time
import json
import logging
from .project_service import update_job_status, update_project_state
from flask import current_app
from concurrent.futures import ProcessPoolExecutor, TimeoutError
# Create a local logger
logger = logging.getLogger(__name__)

def _background_generation_task(app_config, job_id, project_id, objective, rows, seed):
    # This runs in a separate process, so it receives config directly
    base_dir = app_config['DATA_DIR']
    
    import torch
    
    def local_log(msg):
        print(f"[JOB {job_id}] {msg}", flush=True)
        
    def local_update_job(jid, status, progress, message=None, err=None):
        job_dir = os.path.join(base_dir, project_id, 'jobs')
        os.makedirs(job_dir, exist_ok=True)
        job_path = os.path.join(job_dir, f'{jid}.json')
        job_data = {"job_id": jid, "project_id": project_id, "type": "generation"}
        if os.path.exists(job_path):
            try:
                with open(job_path, 'r') as f:
                    job_data = json.load(f)
            except: pass
        job_data["status"] = status
        job_data["progress"] = progress
        if message is not None: job_data["message"] = message
        if err is not None: job_data["error"] = err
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
        local_log("GENERATION JOB STARTED")
        local_log(f"Python version: {sys.version}")
        local_log(f"PyTorch version: {torch.__version__}")
        local_log(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            local_log(f"CUDA device: {torch.cuda.get_device_name(0)}")
        
        start_total = time.time()
        
        local_update_job(job_id, "running", 10, "GENERATION STEP 1: LOAD DATA")
        local_log("GENERATION STEP 1: LOAD DATA")
        
        step_start = time.time()
        processed_path = os.path.join(base_dir, project_id, 'processed', 'real_dataset.csv')
        import pandas as pd
        if not os.path.exists(processed_path):
            raise Exception("Real dataset not found")
        df = pd.read_csv(processed_path)
        local_log(f"Step 1 completed in {time.time() - step_start:.2f}s")
        
        local_update_job(job_id, "running", 25, "GENERATION STEP 2: PREPROCESS")
        local_log("GENERATION STEP 2: PREPROCESS (handled implicitly by SDV metadata)")
        
        local_update_job(job_id, "running", 45, "GENERATION STEP 3: LOAD SYNTHESIZER AND TRAIN")
        local_log("GENERATION STEP 3: LOAD SYNTHESIZER AND TRAIN")
        
        local_update_job(job_id, "running", 70, "GENERATION STEP 4: GENERATE")
        local_log("GENERATION STEP 4: GENERATE")
        
        def synth_logger(msg):
            local_log(msg)
            
        from geneda.generation.synthesizer import generate_initial_synthetic
        synth_df = generate_initial_synthetic(df, num_rows=rows, project_id=project_id, logger=synth_logger)
        
        local_update_job(job_id, "running", 90, "GENERATION STEP 5: VALIDATE")
        local_log("GENERATION STEP 5: VALIDATE (Basic schema check)")
        step_start = time.time()
        if len(synth_df.columns) != len(df.columns):
            raise Exception("Generated synthetic dataset schema mismatch")
        local_log(f"Step 5 completed in {time.time() - step_start:.2f}s")
        
        local_update_job(job_id, "running", 95, "GENERATION STEP 6: SAVE")
        local_log("GENERATION STEP 6: SAVE")
        step_start = time.time()
        
        synthetic_dir = os.path.join(base_dir, project_id, 'synthetic')
        os.makedirs(synthetic_dir, exist_ok=True)
        synth_path = os.path.join(synthetic_dir, 'initial_synthetic.csv')
        synth_df.to_csv(synth_path, index=False)
        
        # Also save final for immediate download compatibility
        final_dir = os.path.join(base_dir, project_id, 'final')
        os.makedirs(final_dir, exist_ok=True)
        final_path = os.path.join(final_dir, 'geneda_synthetic_dataset.csv')
        synth_df.to_csv(final_path, index=False, lineterminator="\n")
        synth_df.to_csv(os.path.join(final_dir, 'synthetic_dataset.csv'), index=False, lineterminator="\n")

        from utils.hash_utils import compute_file_hash
        dataset_hash = compute_file_hash(final_path)

        # Record exact created dataset lineage on project.json so validation & download use the same file
        md_path = os.path.join(base_dir, project_id, 'project.json')
        if os.path.exists(md_path):
            with open(md_path, 'r') as f:
                md = json.load(f)
            md['latest_job_id'] = job_id
            md['dataset_path'] = final_path
            md['dataset_hash'] = dataset_hash
            md['rows'] = int(len(synth_df))
            md['columns'] = int(len(synth_df.columns))
            md['state'] = "GENERATED"
            with open(md_path, 'w') as f:
                json.dump(md, f, indent=2)
        
        local_log(f"Step 6 completed in {time.time() - step_start:.2f}s (hash={dataset_hash})")
        
        local_update_job(job_id, "completed", 100, "Generation completed successfully.")
        local_update_state("GENERATED")
        local_log(f"Job completed successfully in {time.time() - start_total:.2f}s total time.")
        
    except Exception as e:
        local_log(f"Job failed with error: {str(e)}")
        local_update_job(job_id, "failed", 0, message="Failed", err=str(e))
        raise e

def start_generation(project_id, objective, rows, seed):
    from .job_manager import job_manager
    import uuid
    
    logger.info(f"GENERATION JOB CREATED: project={project_id}, objective={objective}, rows={rows}, seed={seed}")
    
    app_config = {
        'DATA_DIR': current_app.config['DATA_DIR']
    }
    
    update_project_state(project_id, "GENERATING")
    
    # We will submit this manually instead of relying on the general job_manager
    # to enforce a hard timeout logic inside the web process if we block, but background tasks 
    # should just run. The user wants the job to fail visibly. We'll add a timeout wrap in the executor.
    
    # Let's generate the job ID ourselves to return immediately
    job_id = str(uuid.uuid4())
    update_job_status(project_id, job_id, "queued", 0, "Job queued")
    
    logger.info(f"Assigned job_id {job_id}")
    
    # Let's use our own thread/process so we can impose a timeout if needed, 
    # or just rely on job_manager but we return the job_id we created.
    def run_with_timeout():
        try:
            future = job_manager.executor.submit(
                _background_generation_task, app_config, job_id, project_id, objective, rows, seed
            )
            # HARD TIMEOUT for debugging (e.g., 300 seconds)
            future.result(timeout=300)
        except TimeoutError:
            logger.error(f"Job {job_id} timed out.")
            from .project_service import update_job_status
            update_job_status(project_id, job_id, "failed", 0, message="Synthetic generation exceeded the debug timeout.", error="GENERATION_TIMEOUT")
        except Exception as e:
            logger.error(f"Job {job_id} failed: {e}")
            from .project_service import update_job_status
            update_job_status(project_id, job_id, "failed", 0, message="Generation failed.", error=str(e))

    # Spawn a daemon thread to monitor the future so we can return immediately
    import threading
    t = threading.Thread(target=run_with_timeout)
    t.daemon = True
    t.start()
    
    return job_id
