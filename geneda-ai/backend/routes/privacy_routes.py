from flask import Blueprint, jsonify, request
from services.privacy_service import start_privacy_validation, get_privacy_report

privacy_bp = Blueprint('privacy_bp', __name__)

@privacy_bp.route('/<project_id>/privacy', methods=['POST'])
def trigger_privacy(project_id):
    try:
        body = request.get_json(silent=True) or {}
        job_id = body.get('job_id') or request.args.get('job_id')
        val_job_id = start_privacy_validation(project_id, target_job_id=job_id)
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
                "code": "PRIVACY_VALIDATION_FAILED",
                "message": str(e)
            }
        }), 400

@privacy_bp.route('/<project_id>/privacy', methods=['GET'])
def get_privacy(project_id):
    report = get_privacy_report(project_id)
    if report:
        return jsonify({
            "success": True,
            "data": report
        }), 200
    return jsonify({
        "success": True,
        "data": None
    }), 200
