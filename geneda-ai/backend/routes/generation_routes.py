from flask import Blueprint, request, jsonify
from services.generation_service import start_generation

generation_bp = Blueprint('generation_bp', __name__)

@generation_bp.route('/<project_id>/generate', methods=['POST'])
def generate_data(project_id):
    try:
        data = request.json or {}
        objective = data.get('objective', 'General Synthesis')
        rows = data.get('rows', None)
        seed = data.get('seed', 42)
        
        job_id = start_generation(project_id, objective, rows, seed)
        
        return jsonify({
            "success": True,
            "data": {
                "job_id": job_id
            }
        }), 202
    except Exception as e:
        return jsonify({
            "success": False,
            "error": {
                "code": "GENERATION_START_FAILED",
                "message": str(e)
            }
        }), 400
