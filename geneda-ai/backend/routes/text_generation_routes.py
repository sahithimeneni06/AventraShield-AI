from flask import Blueprint, request, jsonify, Response, current_app
import os
import pandas as pd
from text_to_synthetic.service import start_text_generation
from text_to_synthetic.streaming import EventSimulator

text_generation_bp = Blueprint('text_generation_bp', __name__)

@text_generation_bp.route('/health', methods=['GET'])
def model_health():
    return jsonify({
        "status": "ok",
        "service": "text-to-synthetic"
    }), 200

@text_generation_bp.route('/ready', methods=['GET'])
def model_ready():
    from text_to_synthetic.model_manager import model_manager
    
    status = model_manager.get_status()
    
    # Derive simple 'ready' flag for frontend compatibility
    status['status'] = 'ready' if status['planner']['loaded'] else 'waking'
    
    return jsonify(status), 200

@text_generation_bp.route('/start', methods=['POST'])
def generate_from_text():
    try:
        data = request.json or {}
        user_request = data.get('prompt', '')
        rows = data.get('row_count', 500)
        seed = data.get('seed', 42)
        reference_dataset_id = data.get('reference_dataset_id', None)
        plan = data.get('plan', None)
        
        if not user_request and not plan:
            raise ValueError("prompt or plan is required.")
            
        project_id, job_id = start_text_generation(user_request, rows, seed, reference_dataset_id, plan_dict=plan)
        
        return jsonify({
            "success": True,
            "data": {
                "project_id": project_id,
                "job_id": job_id,
                "status": "queued"
            }
        }), 202
    except Exception as e:
        return jsonify({
            "success": False,
            "error": {
                "code": "TEXT_GENERATION_START_FAILED",
                "message": str(e)
            }
        }), 400

@text_generation_bp.route('/<project_id>/stream', methods=['GET'])
def stream_synthetic_events(project_id):
    try:
        base_dir = current_app.config['DATA_DIR']
        job_id = request.args.get('job_id')
        
        if not job_id:
            return jsonify({"error": "job_id query parameter is required"}), 400
            
        final_path = os.path.join(base_dir, project_id, 'runs', job_id, 'final', 'synthetic_dataset.csv')
        
        if not os.path.exists(final_path):
            return jsonify({"error": "Dataset not found or generation not completed"}), 404
            
        df = pd.read_csv(final_path)
        
        # Determine time column
        time_cols = [c for c in df.columns if 'date' in c.lower() or 'time' in c.lower()]
        time_col = time_cols[0] if time_cols else None
        
        simulator = EventSimulator(df, time_column=time_col)
        
        return Response(simulator.stream_events(), mimetype='text/event-stream')
    except Exception as e:
        return jsonify({"error": str(e)}), 500
