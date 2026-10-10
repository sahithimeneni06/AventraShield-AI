from flask import Blueprint, request, jsonify
from services.dataset_service import handle_upload

dataset_bp = Blueprint('dataset_bp', __name__)

@dataset_bp.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({
            "success": False,
            "error": {
                "code": "NO_FILE",
                "message": "No file part in the request"
            }
        }), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({
            "success": False,
            "error": {
                "code": "NO_SELECTED_FILE",
                "message": "No selected file"
            }
        }), 400
        
    if file:
        try:
            result = handle_upload(file)
            return jsonify({
                "success": True,
                "data": result
            }), 200
        except Exception as e:
            return jsonify({
                "success": False,
                "error": {
                    "code": "UPLOAD_FAILED",
                    "message": str(e)
                }
            }), 400
