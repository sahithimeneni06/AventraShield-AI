from flask import Blueprint, jsonify
from services.profiling_service import run_profiling, get_profiling_report
from services.project_service import get_project_metadata

profiling_bp = Blueprint('profiling_bp', __name__)

@profiling_bp.route('/<project_id>/profile', methods=['POST'])
def trigger_profiling(project_id):
    # Verify project exists
    if not get_project_metadata(project_id):
        return jsonify({
            "success": False,
            "error": {
                "code": "PROJECT_NOT_FOUND",
                "message": "Project not found"
            }
        }), 404
        
    try:
        result = run_profiling(project_id)
        return jsonify({
            "success": True,
            "data": result
        }), 200
    except Exception as e:
        return jsonify({
            "success": False,
            "error": {
                "code": "PROFILING_FAILED",
                "message": str(e)
            }
        }), 400

@profiling_bp.route('/<project_id>/profile', methods=['GET'])
def get_profiling(project_id):
    if not get_project_metadata(project_id):
        return jsonify({
            "success": False,
            "error": {
                "code": "PROJECT_NOT_FOUND",
                "message": "Project not found"
            }
        }), 404
        
    report = get_profiling_report(project_id)
    if report:
        return jsonify({
            "success": True,
            "data": report
        }), 200
        
    return jsonify({
        "success": True,
        "data": None
    }), 200
