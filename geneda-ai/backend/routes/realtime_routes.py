"""
Aventra Shield / GenEDA — Real-Time Generation API Routes
Endpoints for generating live synthetic events, micro-batches, and streams.
"""

from flask import Blueprint, request, jsonify, Response
import time
import json
import logging
from text_to_synthetic.realtime_engine import RealtimeEventEngine

realtime_bp = Blueprint('realtime_bp', __name__)
logger = logging.getLogger(__name__)

@realtime_bp.route('/generate', methods=['POST'])
def generate_realtime_event():
    """Generates a single synthetic event with optional context overrides."""
    try:
        data = request.json or {}
        project_id = data.get('project_id')
        context_overrides = data.get('context_overrides', {})
        use_current_ts = data.get('use_current_timestamp', True)
        simulated_ts = data.get('simulated_timestamp')
        seed = data.get('seed')
        
        event = RealtimeEventEngine.generate_single_event(
            project_id=project_id,
            context_overrides=context_overrides,
            use_current_timestamp=use_current_ts,
            simulated_timestamp=simulated_ts,
            seed=seed
        )
        
        return jsonify({
            "success": True,
            "data": event
        }), 200
    except Exception as e:
        logger.error(f"[REALTIME API ERROR] {e}")
        return jsonify({
            "success": False,
            "error": {
                "code": "REALTIME_GENERATION_FAILED",
                "message": str(e)
            }
        }), 400

@realtime_bp.route('/batch', methods=['POST'])
def generate_realtime_batch():
    """Generates a batch of N synthetic events."""
    try:
        data = request.json or {}
        count = min(1000, max(1, data.get('count', 10)))
        context_overrides = data.get('context_overrides', {})
        seed = data.get('seed')
        
        events = RealtimeEventEngine.generate_event_batch(
            count=count,
            context_overrides=context_overrides,
            seed=seed
        )
        
        return jsonify({
            "success": True,
            "count": len(events),
            "data": events
        }), 200
    except Exception as e:
        logger.error(f"[REALTIME BATCH ERROR] {e}")
        return jsonify({
            "success": False,
            "error": {
                "code": "REALTIME_BATCH_FAILED",
                "message": str(e)
            }
        }), 400
