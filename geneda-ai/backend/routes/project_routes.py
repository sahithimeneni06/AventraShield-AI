from flask import Blueprint, jsonify, send_file, request, current_app
import os
import json
import pandas as pd
import math
from typing import Optional, Tuple
from services.project_service import get_project_metadata

project_bp = Blueprint('project_bp', __name__)

@project_bp.route('/', methods=['GET'])
def get_all_projects_route():
    from services.project_service import get_all_projects
    projects = get_all_projects()
    return jsonify({
        "success": True,
        "data": projects
    }), 200

@project_bp.route('/<project_id>', methods=['GET'])
def get_project(project_id):
    metadata = get_project_metadata(project_id)
    if metadata:
        return jsonify({
            "success": True,
            "data": metadata
        }), 200
        
    return jsonify({
        "success": False,
        "error": {
            "code": "PROJECT_NOT_FOUND",
            "message": "Project not found"
        }
    }), 404



import os
import json
import math
import pandas as pd
from flask import current_app, send_file, request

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

def _find_final_dataset_path(base_dir: str, project_id: str, job_id: str = None) -> tuple[Optional[str], Optional[str]]:
    """Helper to locate the final synthetic CSV and its metadata across run-isolated and project directories."""
    # 1. Direct job run path
    if job_id:
        p = os.path.join(base_dir, project_id, 'runs', job_id, 'final', 'synthetic_dataset.csv')
        if os.path.exists(p):
            m = os.path.join(base_dir, project_id, 'runs', job_id, 'metadata.json')
            return p, (m if os.path.exists(m) else None)

    # 2. Check project.json for latest_job_id
    project_json = os.path.join(base_dir, project_id, 'project.json')
    if os.path.exists(project_json):
        try:
            with open(project_json, 'r') as f:
                pdata = json.load(f)
                latest_jid = pdata.get('latest_job_id')
                if latest_jid:
                    p = os.path.join(base_dir, project_id, 'runs', latest_jid, 'final', 'synthetic_dataset.csv')
                    if os.path.exists(p):
                        m = os.path.join(base_dir, project_id, 'runs', latest_jid, 'metadata.json')
                        return p, (m if os.path.exists(m) else None)
        except Exception:
            pass

    # 3. Check project final/ directory
    for fname in ['synthetic_dataset.csv', 'geneda_synthetic_dataset.csv', 'final_synthetic_dataset.csv']:
        p = os.path.join(base_dir, project_id, 'final', fname)
        if os.path.exists(p):
            return p, None

    # 4. Search all runs in project directory sorted by mtime
    runs_dir = os.path.join(base_dir, project_id, 'runs')
    if os.path.exists(runs_dir):
        run_candidates = []
        for r in os.listdir(runs_dir):
            p = os.path.join(runs_dir, r, 'final', 'synthetic_dataset.csv')
            if os.path.exists(p):
                run_candidates.append((os.path.getmtime(p), p, os.path.join(runs_dir, r, 'metadata.json')))
        if run_candidates:
            run_candidates.sort(key=lambda x: x[0], reverse=True)
            best = run_candidates[0]
            return best[1], (best[2] if os.path.exists(best[2]) else None)

    return None, None

@project_bp.route('/<project_id>/final', methods=['GET'])
def get_final_project_data(project_id):
    base_dir = current_app.config['DATA_DIR']
    job_id = request.args.get('job_id')
    
    final_csv_path, run_metadata_path = _find_final_dataset_path(base_dir, project_id, job_id)
    
    if not final_csv_path or not os.path.exists(final_csv_path):
        return jsonify({"success": False, "error": {"code": "NOT_READY", "message": "Final dataset not ready"}}), 404
        
    metadata_path = os.path.join(base_dir, project_id, 'project.json')
    history_path = os.path.join(base_dir, project_id, 'refinement', 'history.json')
    
    md = {}
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, 'r') as f: md = json.load(f)
        except Exception:
            pass
            
    run_md = {}
    if run_metadata_path and os.path.exists(run_metadata_path):
        try:
            with open(run_metadata_path, 'r') as f: run_md = json.load(f)
        except Exception:
            pass
        
    history = []
    if os.path.exists(history_path):
        try:
            with open(history_path, 'r') as f: history = json.load(f)
        except Exception:
            pass
        
    # Find best accepted version
    best_version = {}
    for h in reversed(history):
        if h.get("status") in ["accepted", "baseline"]:
            best_version = h
            break
            
    if not best_version and history:
        best_version = history[0]
    
    try:
        df = pd.read_csv(final_csv_path)
        rows, cols = df.shape
        preview_df = df.head(10).fillna('')
        preview = preview_df.to_dict(orient='records')
    except Exception:
        rows, cols = 0, 0
        preview = []
        
    val_report = run_md.get('validation_report') or best_version.get("quality", {})
    priv_report = run_md.get('privacy_report') or best_version.get("privacy", {})
    
    return jsonify(sanitize_floats({
        "success": True,
        "project_id": project_id,
        "status": md.get("state", "COMPLETED"),
        "release_eligible": priv_report.get("exact_overlap_rate", 0.0) == 0.0,
        "dataset": {
            "filename": os.path.basename(final_csv_path),
            "rows": rows,
            "columns": cols,
            "path": final_csv_path
        },
        "rows": rows,
        "columns": df.columns.tolist() if rows > 0 else [],
        "preview": preview,
        "quality": val_report,
        "privacy": priv_report,
        "candidate_results": run_md.get('candidate_results', []),
        "generator": run_md.get('generator', 'Unknown'),
        "generation_mode": run_md.get('status', 'SPECIFICATION_DRIVEN')
    })), 200

@project_bp.route('/<project_id>/final/preview', methods=['GET'])
def get_final_preview(project_id):
    base_dir = current_app.config['DATA_DIR']
    job_id = request.args.get('job_id')
    
    final_csv_path, _ = _find_final_dataset_path(base_dir, project_id, job_id)
    
    if not final_csv_path or not os.path.exists(final_csv_path):
        return jsonify({"success": False, "error": {"code": "NOT_READY", "message": f"Final dataset not ready for project {project_id}"}}), 404
        
    try:
        df = pd.read_csv(final_csv_path)
        preview_df = df.head(10).fillna('')
        return jsonify({
            "success": True,
            "columns": list(df.columns),
            "rows": len(df),
            "preview": preview_df.to_dict(orient='records')
        }), 200
    except Exception as e:
        return jsonify({"success": False, "error": {"code": "PREVIEW_FAILED", "message": str(e)}}), 500

@project_bp.route('/<project_id>/download', methods=['GET'])
def download_final_dataset(project_id):
    base_dir = current_app.config['DATA_DIR']
    job_id = request.args.get('job_id')
    
    final_csv_path, run_metadata_path = _find_final_dataset_path(base_dir, project_id, job_id)
    
    if not final_csv_path or not os.path.exists(final_csv_path):
        return jsonify({"success": False, "error": {"code": "NOT_READY", "message": f"Final dataset not ready for project {project_id}"}}), 404
        
    # Read the hash from metadata to verify
    try:
        expected_hash = None
        if run_metadata_path and os.path.exists(run_metadata_path):
            with open(run_metadata_path, 'r') as f:
                metadata = json.load(f)
                expected_hash = metadata.get("dataset_hash")
            
        from utils.hash_utils import compute_file_hash
        actual_hash = compute_file_hash(final_csv_path)
        
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"[DOWNLOAD]\nproject_id={project_id}\njob_id={job_id}\ndataset_id={project_id}\npath={final_csv_path}\nhash={actual_hash}")
        
        if expected_hash and actual_hash != expected_hash:
            return jsonify({"success": False, "error": {"code": "HASH_MISMATCH", "message": f"Dataset hash does not match expected lineage hash.\nExpected: {expected_hash},\nActual: {actual_hash}"}}), 500
    except Exception as e:
        import logging
        logger = logging.getLogger(__name__)
        logger.warning(f"[DOWNLOAD] Warning: Hash verification failed to run: {e}")
        
    return send_file(
        final_csv_path,
        mimetype='text/csv',
        as_attachment=True,
        download_name='final_synthetic_dataset.csv'
    )
