from flask import Blueprint, jsonify, request
from services.quality_service import start_quality_validation, get_quality_report

quality_bp = Blueprint('quality_bp', __name__)

@quality_bp.route('/<project_id>/quality', methods=['POST'])
def trigger_quality(project_id):
    try:
        body = request.get_json(silent=True) or {}
        job_id = body.get('job_id') or request.args.get('job_id')
        val_job_id = start_quality_validation(project_id, target_job_id=job_id)
        return jsonify({
            "success": True,
            "data": {
                "job_id": val_job_id
            }
        }), 202
    except Exception as e:
        return jsonify({
            "success": False,
            "error": {
                "code": "QUALITY_VALIDATION_FAILED",
                "message": str(e)
            }
        }), 400

@quality_bp.route('/<project_id>/quality', methods=['GET'])
def get_quality(project_id):
    report = get_quality_report(project_id)
    if report:
        return jsonify({
            "success": True,
            "data": report
        }), 200
    return jsonify({
        "success": True,
        "data": None
    }), 200
