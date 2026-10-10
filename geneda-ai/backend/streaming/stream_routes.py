"""
Aventra Shield / GenEDA — Synthetic Stream REST & SSE API Routes
Provides endpoints for starting, pausing, resuming, stopping, and consuming real-time synthetic event streams.
"""

from flask import Blueprint, request, jsonify, Response
import time
import json
import queue
import logging
from typing import Generator

from .stream_models import StreamConfig, ReplayMode, BackpressurePolicy, StreamStatus
from .stream_engine import StreamEngine

stream_bp = Blueprint('stream_bp', __name__)
logger = logging.getLogger(__name__)


@stream_bp.route('/start', methods=['POST'])
def start_stream():
    """Initializes and starts playback of a synthetic event stream."""
    try:
        data = request.json or {}
        dataset_id = data.get('dataset_id')
        if not dataset_id:
            return jsonify({
                "success": False,
                "error": {
                    "code": "MISSING_DATASET_ID",
                    "message": "Field 'dataset_id' is required to start a stream."
                }
            }), 400

        # Parse StreamConfig
        mode_str = data.get('mode', 'fixed_rate')
        try:
            mode = ReplayMode(mode_str)
        except ValueError:
            mode = ReplayMode.FIXED_RATE
            
        policy_str = data.get('backpressure_policy', 'block')
        try:
            policy = BackpressurePolicy(policy_str)
        except ValueError:
            policy = BackpressurePolicy.BLOCK

        config = StreamConfig(
            mode=mode,
            events_per_second=float(data.get('events_per_second', 100.0)),
            speed_multiplier=float(data.get('speed_multiplier', 1.0)),
            jitter_ms=float(data.get('jitter_ms', 0.0)),
            max_batch_size=int(data.get('max_batch_size', 50)),
            allow_out_of_order=bool(data.get('allow_out_of_order', False)),
            out_of_order_probability=float(data.get('out_of_order_probability', 0.0)),
            duplicate_probability=float(data.get('duplicate_probability', 0.0)),
            late_event_probability=float(data.get('late_event_probability', 0.0)),
            late_event_delay_seconds=float(data.get('late_event_delay_seconds', 5.0)),
            burst_probability=float(data.get('burst_probability', 0.0)),
            burst_multiplier=float(data.get('burst_multiplier', 3.0)),
            seed=data.get('seed'),
            realtime=bool(data.get('realtime', True)),
            max_queue_size=int(data.get('max_queue_size', 5000)),
            backpressure_policy=policy,
            model_endpoint=data.get('model_endpoint')
        )

        generation_id = data.get('generation_id')
        stream_id = StreamEngine.create_stream(
            dataset_id=dataset_id,
            config=config,
            generation_id=generation_id
        )
        
        # Start immediately
        metrics = StreamEngine.start_stream(stream_id)

        return jsonify({
            "success": True,
            "stream_id": stream_id,
            "dataset_id": dataset_id,
            "metrics": metrics.model_dump(),
            "config": config.model_dump()
        }), 201

    except ValueError as ve:
        return jsonify({"success": False, "error": {"code": "VALIDATION_ERROR", "message": str(ve)}}), 400
    except FileNotFoundError as fe:
        return jsonify({"success": False, "error": {"code": "DATASET_NOT_FOUND", "message": str(fe)}}), 404
    except Exception as e:
        logger.error(f"[STREAM START ERROR] {e}")
        return jsonify({"success": False, "error": {"code": "STREAM_CREATION_FAILED", "message": str(e)}}), 500


@stream_bp.route('/<stream_id>/stop', methods=['POST'])
def stop_stream(stream_id: str):
    """Stops the designated stream."""
    try:
        metrics = StreamEngine.stop_stream(stream_id)
        return jsonify({
            "success": True,
            "stream_id": stream_id,
            "metrics": metrics.model_dump()
        }), 200
    except KeyError:
        return jsonify({"success": False, "error": {"code": "STREAM_NOT_FOUND", "message": f"Stream '{stream_id}' not found"}}), 404
    except Exception as e:
        return jsonify({"success": False, "error": {"code": "STREAM_STOP_FAILED", "message": str(e)}}), 500


@stream_bp.route('/<stream_id>/pause', methods=['POST'])
def pause_stream(stream_id: str):
    """Pauses playback on the designated stream."""
    try:
        metrics = StreamEngine.pause_stream(stream_id)
        return jsonify({
            "success": True,
            "stream_id": stream_id,
            "metrics": metrics.model_dump()
        }), 200
    except KeyError:
        return jsonify({"success": False, "error": {"code": "STREAM_NOT_FOUND", "message": f"Stream '{stream_id}' not found"}}), 404
    except Exception as e:
        return jsonify({"success": False, "error": {"code": "STREAM_PAUSE_FAILED", "message": str(e)}}), 500


@stream_bp.route('/<stream_id>/resume', methods=['POST'])
def resume_stream(stream_id: str):
    """Resumes playback on the designated stream."""
    try:
        metrics = StreamEngine.resume_stream(stream_id)
        return jsonify({
            "success": True,
            "stream_id": stream_id,
            "metrics": metrics.model_dump()
        }), 200
    except KeyError:
        return jsonify({"success": False, "error": {"code": "STREAM_NOT_FOUND", "message": f"Stream '{stream_id}' not found"}}), 404
    except Exception as e:
        return jsonify({"success": False, "error": {"code": "STREAM_RESUME_FAILED", "message": str(e)}}), 500


@stream_bp.route('/<stream_id>/metrics', methods=['GET'])
def get_stream_metrics(stream_id: str):
    """Fetches real-time measured metrics for the designated stream."""
    try:
        metrics = StreamEngine.get_metrics(stream_id)
        return jsonify({
            "success": True,
            "stream_id": stream_id,
            "metrics": metrics.model_dump()
        }), 200
    except KeyError:
        return jsonify({"success": False, "error": {"code": "STREAM_NOT_FOUND", "message": f"Stream '{stream_id}' not found"}}), 404
    except Exception as e:
        return jsonify({"success": False, "error": {"code": "METRICS_FAILED", "message": str(e)}}), 500


@stream_bp.route('/<stream_id>/lineage', methods=['GET'])
def get_stream_lineage(stream_id: str):
    """Fetches lineage data for the designated stream."""
    try:
        lineage = StreamEngine.get_lineage(stream_id)
        if not lineage:
            return jsonify({"success": False, "error": {"code": "LINEAGE_NOT_FOUND", "message": "No lineage recorded"}}), 404
        return jsonify({
            "success": True,
            "stream_id": stream_id,
            "lineage": lineage.model_dump()
        }), 200
    except KeyError:
        return jsonify({"success": False, "error": {"code": "STREAM_NOT_FOUND", "message": f"Stream '{stream_id}' not found"}}), 404


@stream_bp.route('/<stream_id>/events', methods=['GET'])
def stream_events_sse(stream_id: str):
    """
    Server-Sent Events (SSE) transport endpoint for streaming SyntheticEvents in real-time.
    Clients receive each SyntheticEvent as a JSON payload over HTTP text/event-stream.
    """
    try:
        engine = StreamEngine.get_stream(stream_id)
    except KeyError:
        return jsonify({"error": f"Stream '{stream_id}' not found"}), 404

    def sse_event_generator() -> Generator[str, None, None]:
        # Bounded consumer queue
        client_queue = queue.Queue(maxsize=100)

        def subscriber(ev):
            try:
                client_queue.put_nowait(ev)
            except queue.Full:
                pass

        engine.add_subscriber(subscriber)

        while engine.status in [StreamStatus.RUNNING, StreamStatus.PAUSED, StreamStatus.STARTING]:
            try:
                ev = client_queue.get(timeout=1.0)
                engine.events_consumed += 1
                yield f"data: {json.dumps(ev.model_dump())}\n\n"
            except queue.Empty:
                # Send heartbeat
                yield f": heartbeat\n\n"

        # Drain any remaining events in queue
        while not client_queue.empty():
            try:
                ev = client_queue.get_nowait()
                engine.events_consumed += 1
                yield f"data: {json.dumps(ev.model_dump())}\n\n"
            except queue.Empty:
                break
                
        yield f"event: complete\ndata: {json.dumps(engine.get_metrics().model_dump())}\n\n"

    return Response(sse_event_generator(), mimetype='text/event-stream', headers={
        'Cache-Control': 'no-cache',
        'X-Accel-Buffering': 'no',
        'Connection': 'keep-alive'
    })


@stream_bp.route('/', methods=['GET'])
def list_all_streams():
    """Lists all active, completed, and paused streams."""
    streams = StreamEngine.list_streams()
    return jsonify({
        "success": True,
        "count": len(streams),
        "streams": streams
    }), 200
