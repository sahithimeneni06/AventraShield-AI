from flask import Blueprint, request, jsonify
from services.refinement_service import start_refinement, get_refinement_history
from services.project_service import get_project_metadata

refinement_bp = Blueprint('refinement_bp', __name__)

@refinement_bp.route('/<project_id>/refinement/start', methods=['POST'])
def trigger_refinement(project_id):
    print(f"\nREFINEMENT REQUEST RECEIVED\nproject_id = {project_id}")
    try:
        job_id = start_refinement(project_id)
        print(f"REFINEMENT JOB CREATED\njob_id = {job_id}")
        return jsonify({
            "success": True,
            "job_id": job_id,
            "status": "queued",
            "data": {
                "job_id": job_id
            }
        }), 202
    except Exception as e:
        return jsonify({
            "success": False,
            "error": {
                "code": "REFINEMENT_START_FAILED",
                "message": str(e)
            }
        }), 400

@refinement_bp.route('/<project_id>/refinement/history', methods=['GET'])
def get_history(project_id):
    try:
        history = get_refinement_history(project_id)
        return jsonify({
            "success": True,
            "data": history
        }), 200
    except Exception as e:
        return jsonify({
            "success": False,
            "error": {
                "code": "FETCH_HISTORY_FAILED",
                "message": str(e)
            }
        }), 400

@refinement_bp.route('/<project_id>/refinement/status', methods=['GET'])
def get_refinement_status(project_id):
    try:
        md = get_project_metadata(project_id)
        if not md or 'jobs' not in md or not md['jobs']:
            return jsonify({
                "status": "failed",
                "progress": 0,
                "message": "No refinement jobs found for this project."
            }), 404
            
        # Find the latest job that looks like refinement.
        # We can just take the last job in the dictionary assuming it's refinement 
        # (since this debug endpoint is called during refinement testing).
        jobs = list(md['jobs'].values())
        latest_job = jobs[-1]
        
        return jsonify({
            "status": latest_job.get("status", "unknown"),
            "iteration": latest_job.get("iteration", 0),
            "progress": latest_job.get("progress", 0),
            "current_step": latest_job.get("current_step", ""),
            "current_best_version": latest_job.get("current_best_version", 0),
            "target_region": latest_job.get("weak_region", "N/A"),
            "strategy": latest_job.get("strategy", ""),
            "message": latest_job.get("message", ""),
            "error": latest_job.get("error", None)
        }), 200
    except Exception as e:
        return jsonify({
            "success": False,
            "error": {
                "code": "FETCH_STATUS_FAILED",
                "message": str(e)
            }
        }), 400
