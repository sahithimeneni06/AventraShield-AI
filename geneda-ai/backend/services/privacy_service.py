import os
import sys
import time
import json
import uuid
import logging
import threading
import pandas as pd
from flask import current_app
from .project_service import update_project_state, update_job_status, resolve_project_dataset
from geneda.validation.privacy import evaluate_privacy, evaluate_synthetic_privacy
from utils.hash_utils import compute_file_hash
from concurrent.futures import TimeoutError

logger = logging.getLogger(__name__)


def _background_privacy_task(app_config, job_id, project_id, target_job_id=None):
    base_dir = app_config['DATA_DIR']
    
    def local_log(msg):
        print(f"[PRIVACY JOB {job_id}] {msg}", flush=True)
        
    def local_update_job(status, progress, message=None, err=None):
        job_dir = os.path.join(base_dir, project_id, 'jobs')
        os.makedirs(job_dir, exist_ok=True)
        job_path = os.path.join(job_dir, f'{job_id}.json')
        job_data = {"job_id": job_id, "project_id": project_id, "type": "privacy"}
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

    try:
        local_log("PRIVACY VALIDATION JOB STARTED")
        local_update_job("running", 10, "Loading generated dataset for privacy evaluation...")
        
        synth_path, _, resolved_job_id = resolve_project_dataset(base_dir, project_id, job_id=target_job_id)
        if not synth_path or not os.path.exists(synth_path):
            raise ValueError("Synthetic dataset not found")

        synth_hash = compute_file_hash(synth_path)
        synth_df = pd.read_csv(synth_path)
        local_log(f"Validating created dataset: path={synth_path} job_id={resolved_job_id} hash={synth_hash} shape={synth_df.shape}")

        real_path = os.path.join(base_dir, project_id, 'processed', 'real_dataset.csv')
        if not os.path.exists(real_path):
            local_update_job("running", 50, "Validating privacy directly on generated synthetic dataset...")
            privacy_metrics = evaluate_synthetic_privacy(synth_df)
            validation_mode = "self_validation"
        else:
            real_df = pd.read_csv(real_path)
            local_update_job("running", 45, "Calculating exact row overlap and privacy risks...")
            local_log("Calculating privacy metrics against reference dataset")
            privacy_metrics = evaluate_privacy(real_df, synth_df)
            validation_mode = "reference_comparison"

        privacy_metrics["validated_dataset_path"] = synth_path
        privacy_metrics["validated_dataset_hash"] = synth_hash
        privacy_metrics["validated_job_id"] = resolved_job_id
        privacy_metrics["rows"] = int(len(synth_df))
        privacy_metrics["columns"] = int(len(synth_df.columns))
        privacy_metrics["validation_mode"] = validation_mode
        
        local_update_job("running", 85, "Generating privacy report...")
        
        reports_dir = os.path.join(base_dir, project_id, 'reports')
        os.makedirs(reports_dir, exist_ok=True)
        report_path = os.path.join(reports_dir, 'privacy_validation_report.json')
        with open(report_path, 'w') as f:
            json.dump(privacy_metrics, f, indent=2)
            
        md_path = os.path.join(base_dir, project_id, 'project.json')
        if os.path.exists(md_path):
            with open(md_path, 'r') as f:
                md = json.load(f)
            if md.get('state') != 'COMPLETED':
                md['state'] = "PRIVACY_VALIDATED" if os.path.exists(real_path) else "COMPLETED"
            with open(md_path, 'w') as f:
                json.dump(md, f, indent=2)
        
        local_update_job("completed", 100, "Privacy validation completed successfully.")
        local_log("Job completed successfully.")
        
    except Exception as e:
        local_log(f"Job failed with error: {str(e)}")
        local_update_job("failed", 0, message="Failed to validate privacy", err=str(e))


def start_privacy_validation(project_id, target_job_id=None):
    logger.info(f"PRIVACY JOB CREATED: project={project_id} target_job_id={target_job_id}")
    
    app_config = {
        'DATA_DIR': current_app.config['DATA_DIR']
    }
    
    job_id = str(uuid.uuid4())
    update_job_status(project_id, job_id, "queued", 0, "Privacy validation job queued")
    
    def run_async():
        try:
            _background_privacy_task(app_config, job_id, project_id, target_job_id=target_job_id)
        except Exception as e:
            logger.error(f"Job {job_id} failed: {e}")
            from .project_service import update_job_status
            update_job_status(project_id, job_id, "failed", 0, message="Validation failed.", error=str(e))

    t = threading.Thread(target=run_async)
    t.daemon = True
    t.start()
    
    return job_id

def run_privacy_validation(project_id, target_job_id=None):
    # Retained for synchronous fallback or internal use
    base_dir = current_app.config['DATA_DIR']
    
    synth_path, _, resolved_job_id = resolve_project_dataset(base_dir, project_id, job_id=target_job_id)
    if not synth_path or not os.path.exists(synth_path):
        raise ValueError("Synthetic dataset not found")

    synth_hash = compute_file_hash(synth_path)
    synth_df = pd.read_csv(synth_path)

    real_path = os.path.join(base_dir, project_id, 'processed', 'real_dataset.csv')
    if not os.path.exists(real_path):
        privacy_metrics = evaluate_synthetic_privacy(synth_df)
        validation_mode = "self_validation"
    else:
        real_df = pd.read_csv(real_path)
        privacy_metrics = evaluate_privacy(real_df, synth_df)
        validation_mode = "reference_comparison"

    privacy_metrics["validated_dataset_path"] = synth_path
    privacy_metrics["validated_dataset_hash"] = synth_hash
    privacy_metrics["validated_job_id"] = resolved_job_id
    privacy_metrics["rows"] = int(len(synth_df))
    privacy_metrics["columns"] = int(len(synth_df.columns))
    privacy_metrics["validation_mode"] = validation_mode
    
    reports_dir = os.path.join(base_dir, project_id, 'reports')
    os.makedirs(reports_dir, exist_ok=True)
    report_path = os.path.join(reports_dir, 'privacy_validation_report.json')
    with open(report_path, 'w') as f:
        json.dump(privacy_metrics, f, indent=2)
        
    update_project_state(project_id, "PRIVACY_VALIDATED" if os.path.exists(real_path) else "COMPLETED")
    
    return privacy_metrics

def get_privacy_report(project_id):
    base_dir = current_app.config['DATA_DIR']
    report_path = os.path.join(base_dir, project_id, 'reports', 'privacy_validation_report.json')
    if os.path.exists(report_path):
        with open(report_path, 'r') as f:
            return json.load(f)
    return None

