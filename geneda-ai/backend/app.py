from flask import Flask, jsonify
from flask_cors import CORS
from config import Config

import os
os.environ['USE_TF'] = '0'
os.environ['USE_TORCH'] = '1'

import logging
from flask import Flask, jsonify

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)
    Config.init_app(app)
    
    # Enable CORS for the frontend
    CORS(app, resources={r"/api/*": {"origins": "*"}})
    
    # Register blueprints (routes)
    from routes.dataset_routes import dataset_bp
    from routes.profiling_routes import profiling_bp
    from routes.generation_routes import generation_bp
    from routes.privacy_routes import privacy_bp
    from routes.quality_routes import quality_bp
    from routes.refinement_routes import refinement_bp
    from routes.project_routes import project_bp
    from routes.report_routes import report_bp
    from routes.job_routes import job_bp
    
    app.register_blueprint(dataset_bp, url_prefix='/api/datasets')
    app.register_blueprint(profiling_bp, url_prefix='/api/projects')
    app.register_blueprint(generation_bp, url_prefix='/api/projects')
    app.register_blueprint(privacy_bp, url_prefix='/api/projects')
    app.register_blueprint(quality_bp, url_prefix='/api/projects')
    app.register_blueprint(refinement_bp, url_prefix='/api/projects')
    
    @app.route('/api/debug/routes', methods=['GET'])
    def list_routes():
        routes = []
        for rule in app.url_map.iter_rules():
            routes.append(f"{','.join(sorted(rule.methods))} {rule}")
        return {"routes": routes}

    app.register_blueprint(project_bp, url_prefix='/api/projects')
    app.register_blueprint(report_bp, url_prefix='/api/projects')
    app.register_blueprint(job_bp, url_prefix='/api/jobs')
    
    from routes.text_generation_routes import text_generation_bp
    app.register_blueprint(text_generation_bp, url_prefix='/api/text-to-synthetic')
    
    from routes.realtime_routes import realtime_bp
    app.register_blueprint(realtime_bp, url_prefix='/api/realtime')
    
    from streaming.stream_routes import stream_bp
    app.register_blueprint(stream_bp, url_prefix='/api/streams')
    
    from werkzeug.exceptions import RequestEntityTooLarge
    
    @app.errorhandler(404)
    def not_found(e):
        return jsonify({
            "success": False,
            "error": {
                "code": "NOT_FOUND",
                "message": "The requested endpoint was not found on the server."
            }
        }), 404
    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(e):
        return jsonify({
            "success": False,
            "error": {
                "code": "FILE_TOO_LARGE",
                "message": "File exceeds the 100MB limit."
            }
        }), 413
    
    @app.route('/api/health', methods=['GET'])
    def health_check():
        return jsonify({
            "success": True,
            "service": "GenEDA AI",
            "status": "ok"
        })
        
    for rule in app.url_map.iter_rules():
        print(f"{rule.methods} {rule}")
    
    # Optional: preload planner model at startup for production
    if app.config.get('MODEL_PRELOAD', False):
        import logging
        _logger = logging.getLogger(__name__)
        _logger.info("[APP] MODEL_PRELOAD=true — preloading planner model at startup...")
        try:
            from text_to_synthetic.model_manager import model_manager
            with app.app_context():
                model_manager.get_planner_model()
            _logger.info("[APP] Planner model preloaded successfully.")
        except Exception as e:
            _logger.warning(f"[APP] MODEL_PRELOAD failed (non-fatal): {e}")
        
    return app

if __name__ == '__main__':
    app = create_app()
    # use_reloader=False prevents Flask from spawning a second process
    # which would load the model twice and double memory usage
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)
