from flask import Blueprint, jsonify
from services.project_service import get_job_by_id
import math

job_bp = Blueprint('job_bp', __name__)

def sanitize_floats(obj):
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return 0  # Fallback for invalid floats
        return obj
    elif isinstance(obj, dict):
        return {k: sanitize_floats(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_floats(i) for i in obj]
    return obj

@job_bp.route('/<job_id>', methods=['GET'])
def get_job_global(job_id):
    job = get_job_by_id(job_id)
    if job:
        job = sanitize_floats(job)
        return jsonify({
            "success": True,
            "data": job
        }), 200
        
    return jsonify({
        "success": False,
        "error": {
            "code": "JOB_NOT_FOUND",
            "message": "Job not found"
        }
    }), 404

@job_bp.route('/<job_id>/result', methods=['GET'])
def get_job_result(job_id):
    import os
    import json
    import pandas as pd
    import logging
    from flask import current_app
    
    logger = logging.getLogger(__name__)
    
    base_dir = current_app.config['DATA_DIR']
    
    # 1. Resolve project_id
    job_record = get_job_by_id(job_id)
    project_id = (job_record.get('project_id') if job_record else None) or f"txtsyn_{job_id}"
    
    job_dir = os.path.join(base_dir, project_id, 'runs', job_id)
    metadata_path = os.path.join(job_dir, 'metadata.json')
    
    # Fallback search if not in default project_id
    if not os.path.exists(metadata_path) and os.path.exists(base_dir):
        for pid in os.listdir(base_dir):
            candidate_p = os.path.join(base_dir, pid, 'runs', job_id, 'metadata.json')
            if os.path.exists(candidate_p):
                project_id = pid
                job_dir = os.path.join(base_dir, pid, 'runs', job_id)
                metadata_path = candidate_p
                break
    
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, 'r') as f:
                result = json.load(f)
                
            # 1. Dataset stats & preview
            dataset_path = result.get('dataset_path')
            if not dataset_path or not os.path.exists(dataset_path):
                # Fallback to local run final synthetic_dataset.csv
                candidate_csv = os.path.join(job_dir, 'final', 'synthetic_dataset.csv')
                if os.path.exists(candidate_csv):
                    dataset_path = candidate_csv
                else:
                    proj_csv = os.path.join(base_dir, project_id, 'final', 'synthetic_dataset.csv')
                    if os.path.exists(proj_csv):
                        dataset_path = proj_csv
                        
            rows = 0
            columns = []
            preview = []
            if dataset_path and os.path.exists(dataset_path):
                try:
                    df = pd.read_csv(dataset_path)
                    rows = len(df)
                    columns = df.columns.tolist()
                    preview_df = df.head(10).fillna('')
                    preview = preview_df.where(pd.notnull(preview_df), None).to_dict(orient='records')
                except Exception as e:
                    logger.warning(f"Failed to read CSV for result preview: {e}")
                    
            # 2. Extract best candidate and selected generator
            candidates = result.get('candidate_results', [])
            successful_candidates = [c for c in candidates if c.get('status') == 'success']
            best_candidate = None
            if successful_candidates:
                best_candidate = max(successful_candidates, key=lambda c: (c.get('fidelity_metrics') or {}).get('overall_score') or 0)
            elif candidates:
                best_candidate = candidates[-1]
                
            generator = result.get('generator') or (best_candidate.get('generator') if best_candidate else "Unknown")
            generation_mode = result.get('status', 'SPECIFICATION_DRIVEN')
            
            # 3. Metrics mapping
            val_report = result.get('validation_report', {})
            priv_report = result.get('privacy_report', {})
            
            ml_metrics = best_candidate.get('ml_utility_metrics', {}) if best_candidate else {}
            ml_score = None
            if ml_metrics.get("status") == "PASS":
                ml_score = ml_metrics.get("ml_utility_score")
            elif ml_metrics.get("status") == "INVALID":
                ml_score = "INVALID"
            elif ml_metrics.get("status") == "NOT_APPLICABLE":
                ml_score = "N/A"
            
            metrics_raw = {
                "structural_validity": val_report.get('structural_score', 1.0),
                "constraint_fidelity": val_report.get('constraint_score', 1.0),
                "distribution_fidelity": val_report.get('distribution_score'),
                "relationship_fidelity": val_report.get('relationship_score'),
                "ml_utility": ml_score,
                "privacy_gate": priv_report.get('risk_level', 'low'),
                "overall_quality": val_report.get('overall_score', 1.0)
            }
            
            metrics = {k: v for k, v in metrics_raw.items() if v is not None}
            
            # 4. Release Decision
            release_eligible = priv_report.get('risk_level', 'low') == 'low' and val_report.get('overall_score', 1.0) >= 0.70
            release_reason = "Passed privacy and quality gates" if release_eligible else "Failed release thresholds"
                
            metadata = result.get('metadata', {})
            
            # 5. Read lineage if available
            lineage_path = os.path.join(job_dir, 'lineage.json')
            lineage_data = {"dataset_hash": result.get('dataset_hash')}
            if os.path.exists(lineage_path):
                try:
                    with open(lineage_path, 'r') as lf:
                        lineage_data = json.load(lf)
                except Exception:
                    pass
                
            mapped_result = {
                "job_id": job_id,
                "dataset_id": project_id,
                "selected_generator": generator,
                "generator": generator,
                "generation_mode": generation_mode,
                "rows": rows,
                "columns": columns,
                "preview": preview,
                "metrics": metrics,
                "release": {
                    "eligible": release_eligible,
                    "reason": release_reason
                },
                "lineage": lineage_data,
                "target_info": metadata.get("target_info"),
                "candidate_results": candidates,
                "result_available": True
            }
            
            logger.info(f"[FINAL RESULT]\njob_id={job_id}\ndataset_id={project_id}\ngenerator={generator}\ngeneration_mode={generation_mode}\nrows={rows}\ncolumns={len(columns)}\nmetrics={metrics}\npreview_length={len(preview)}")
            
            return jsonify({
                "success": True,
                "data": sanitize_floats(mapped_result)
            }), 200
        except Exception as e:
            logger.error(f"Error mapping result payload: {str(e)}", exc_info=True)
            return jsonify({
                "success": False,
                "error": {
                    "code": "RESULT_PARSE_ERROR",
                    "message": str(e)
                }
            }), 500
            
    return jsonify({
        "success": False,
        "error": {
            "code": "RESULT_NOT_FOUND",
            "message": f"Result metadata not found for this job at {metadata_path}"
        }
    }), 404
