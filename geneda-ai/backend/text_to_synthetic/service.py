import os
import json
import uuid
import time
import logging
from datetime import datetime
from flask import current_app
from .pipeline import run_text_to_synthetic_pipeline
from services.project_service import create_project_structure, update_job_status
from services.job_manager import job_manager

logger = logging.getLogger(__name__)

def _background_text_generation_task(app_config, job_id, user_request, rows, seed, reference_dataset_id=None, plan_dict=None):
    # This runs in a separate ProcessPool thread/process
    from flask import Flask
    import os
    os.environ['FLASK_ENV'] = 'production'  # Prevent reloading or dev server tricks
    app = Flask(__name__)
    app.config.update(app_config)
    
    with app.app_context():
        base_dir = app.config['DATA_DIR']
        project_id = f"txtsyn_{job_id}"
        
        # ---------------------------------------------------------
        # Safe Utilities (No current_app)
        # ---------------------------------------------------------
        def local_update_project_state(state):
            metadata_path = os.path.join(base_dir, project_id, 'project.json')
            if os.path.exists(metadata_path):
                try:
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                except:
                    metadata = {"project_id": project_id}
                metadata['state'] = state
                with open(metadata_path, 'w') as f:
                    json.dump(metadata, f, indent=2)

        def local_update_job(jid, stage, progress, message=None, err=None, status="running", error_code=None, error_message=None):
            job_dir = os.path.join(base_dir, project_id, 'jobs')
            os.makedirs(job_dir, exist_ok=True)
            job_path = os.path.join(job_dir, f'{jid}.json')
            
            job_data = {"job_id": jid, "project_id": project_id, "type": "text_generation"}
            if os.path.exists(job_path):
                try:
                    with open(job_path, 'r') as f:
                        job_data = json.load(f)
                except:
                    pass
                    
            job_data["status"] = status
            job_data["stage"] = stage
            job_data["progress"] = progress
            if message: job_data["message"] = message
            if err: job_data["error"] = err
            if error_code: job_data["error_code"] = error_code
            if error_message: job_data["error_message"] = error_message
            
            with open(job_path, 'w') as f:
                json.dump(job_data, f, indent=2)
                
        # ---------------------------------------------------------
        # Execute Pipeline
        # ---------------------------------------------------------
        try:
            logger.info(f"[TEXT-SYNTHETIC] WORKER ENTERED job_id={job_id}")
            
            # Write the project.json with TEXT_TO_SYNTHETIC specific metadata
            proj_dir = os.path.join(base_dir, project_id)
            os.makedirs(proj_dir, exist_ok=True)
            metadata_path = os.path.join(proj_dir, 'project.json')
            try:
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
            except:
                metadata = {"project_id": project_id}
                
            metadata["generation_mode"] = "TEXT_TO_SYNTHETIC"
            metadata["original_prompt"] = user_request
            metadata["row_count"] = rows
            metadata["state"] = "GENERATING"
            metadata["latest_job_id"] = job_id
            metadata["created_at"] = datetime.utcnow().isoformat()
            
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)

            def progress_callback(stage, progress, message=None, err=None, status="running", error_code=None, error_message=None):
                local_update_job(job_id, stage, progress, message, err, status, error_code, error_message)
                
            local_update_job(job_id, "model_initialization", 5, "Starting text to synthetic pipeline...")
            
            job_dir = os.path.join(base_dir, project_id, 'runs', job_id)
            
            import uuid
            generation_id = str(uuid.uuid4())
            
            from .pipeline import run_text_to_synthetic_pipeline
            
            df, result = run_text_to_synthetic_pipeline(
                user_request=user_request,
                row_count=rows,
                generation_id=job_id,
                reproducible=False,
                seed=seed,
                reference_dataset_id=reference_dataset_id,
                job_dir=job_dir,
                progress_callback=progress_callback,
                plan_dict=plan_dict
            )
            
            # The pipeline correctly writes to job_dir / final / synthetic_dataset.csv
            run_final_path = os.path.join(job_dir, 'final', 'synthetic_dataset.csv')
            
            # Also mirror to project-level final directory for project routes
            proj_final_dir = os.path.join(base_dir, project_id, 'final')
            os.makedirs(proj_final_dir, exist_ok=True)
            df.to_csv(os.path.join(proj_final_dir, 'synthetic_dataset.csv'), index=False, lineterminator="\n")
            df.to_csv(os.path.join(proj_final_dir, 'geneda_synthetic_dataset.csv'), index=False, lineterminator="\n")
            df.to_csv(os.path.join(proj_final_dir, 'final_synthetic_dataset.csv'), index=False, lineterminator="\n")

            # Save final pipeline metadata
            with open(os.path.join(job_dir, 'metadata.json'), 'w') as f:
                f.write(result.model_dump_json(indent=2))
            with open(os.path.join(proj_final_dir, 'metadata.json'), 'w') as f:
                f.write(result.model_dump_json(indent=2))
                
            # Create and save lineage record for this job
            lineage = {
                "job_id": job_id,
                "generation_id": generation_id,
                "selected_generator": result.generator,
                "final_hash": result.dataset_hash,
                "export_hash": result.dataset_hash,
                "row_count": len(df),
                "columns": list(df.columns)
            }
            with open(os.path.join(job_dir, 'lineage.json'), 'w') as f:
                json.dump(lineage, f, indent=2)
            with open(os.path.join(proj_final_dir, 'lineage.json'), 'w') as f:
                json.dump(lineage, f, indent=2)
                
            history_path = os.path.join(base_dir, project_id, 'refinement', 'history.json')
            os.makedirs(os.path.dirname(history_path), exist_ok=True)
            history = []
            
            # Write Baseline (Iteration 0)
            history.append({
                "version": 0,
                "status": "baseline" if result.iteration_count > 0 else ("accepted" if result.status in ["RELEASED", "SPECIFICATION_DRIVEN", "HIGH_FIDELITY_REFERENCE"] else "rejected"),
                "quality": result.validation_report,
                "privacy": result.privacy_report,
                "weak_region": result.weakest_region.region if result.weakest_region else "None",
                "strategy": "Initial Generation"
            })
            
            # Write Actual Refinement Iterations
            for i, iter_data in enumerate(result.refinement_history):
                rep = iter_data.get('validation_report_after') or iter_data.get('validation_report_before')
                priv = result.privacy_report 
                weak_region_dict = iter_data.get('weak_region')
                history.append({
                    "version": i + 1,
                    "status": "accepted" if iter_data.get('success') else "rejected",
                    "quality": rep,
                    "privacy": priv,
                    "weak_region": weak_region_dict.get('region') if weak_region_dict else "None",
                    "strategy": weak_region_dict.get('strategy') if weak_region_dict else "Automated refinement"
                })
                
            with open(history_path, 'w') as f:
                json.dump(history, f, indent=2)
                
            # Update project.json with final state
            metadata_path = os.path.join(base_dir, project_id, 'project.json')
            try:
                with open(metadata_path, 'r') as f:
                    p_meta = json.load(f)
            except Exception:
                p_meta = {"project_id": project_id}
            p_meta['state'] = "COMPLETED"
            p_meta['latest_job_id'] = job_id
            p_meta['dataset_path'] = run_final_path
            p_meta['rows'] = len(df)
            p_meta['columns'] = len(df.columns)
            p_meta['dataset_hash'] = result.dataset_hash
            p_meta['generator'] = result.generator
            p_meta['status'] = result.status
            with open(metadata_path, 'w') as f:
                json.dump(p_meta, f, indent=2)
                
            local_update_job(job_id, "completed", 100, "Text to synthetic generation completed successfully.", status="completed")
            logger.info(f"[TEXT-SYNTHETIC] JOB COMPLETED job_id={job_id} rows={len(df)} generator={result.generator} hash={result.dataset_hash}")
            
        except Exception as e:
            import traceback
            tb_str = traceback.format_exc()
            logger.error(f"[TEXT-SYNTHETIC] JOB FAILED job_id={job_id}\n{tb_str}")
            
            job_dir = os.path.join(base_dir, project_id, 'jobs')
            os.makedirs(job_dir, exist_ok=True)
            with open(os.path.join(job_dir, f"{job_id}_traceback.txt"), "w") as f:
                f.write(tb_str)
                
            local_update_project_state("FAILED")
            
            # Check current job state
            current_job_stage = "failed"
            current_job_progress = 0
            job_path = os.path.join(base_dir, project_id, 'jobs', f'{job_id}.json')
            if os.path.exists(job_path):
                try:
                    with open(job_path, 'r') as f:
                        jd = json.load(f)
                        if jd.get("status") in ["failed", "completed"] or jd.get("stage") == "completed":
                            # It's already in a terminal state; don't overwrite it
                            return
                        current_job_stage = jd.get("stage", "failed")
                        current_job_progress = jd.get("progress", 0)
                except:
                    pass

            local_update_job(job_id, current_job_stage, current_job_progress, message="Failed", err=str(e), status="failed")

def start_text_generation(user_request: str, rows: int, seed: int, reference_dataset_id: str = None, plan_dict: dict = None) -> tuple[str, str]:
    job_id = str(uuid.uuid4())
    project_id = f"txtsyn_{job_id}"
    
    app_config = dict(current_app.config)
    
    # Synchronously create the project structure and initial job state 
    # to prevent 404 race conditions from frontend polling
    create_project_structure(project_id)
    update_job_status(
        project_id, 
        job_id, 
        status="queued", 
        progress=0, 
        message="Initializing job...", 
        job_type="text_generation",
        stage="model_initialization"
    )
    
    # We do NOT use the standard run_job decorator here because we have a dedicated orchestrator 
    # for the Text->Synthetic pipeline. We submit directly to ThreadPoolExecutor.
    job_manager.executor.submit(
        _background_text_generation_task, 
        app_config, 
        job_id, 
        user_request, 
        rows, 
        seed,
        reference_dataset_id,
        plan_dict
    )
    
    logger.info(f"[TEXT-SYNTHETIC] WORKER SUBMITTED job_id={job_id}")
    
    # Return virtual project ID and job ID
    return project_id, job_id
