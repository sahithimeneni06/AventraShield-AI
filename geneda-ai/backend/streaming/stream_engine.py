"""
Aventra Shield / GenEDA — Stream Manager & Lineage Tracking Engine
Orchestrates stream creation, dataset loading, lineage recording, and lifecycle management.
"""

import os
import json
import hashlib
import logging
import secrets
import uuid
import pandas as pd
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone
from flask import current_app

from .stream_models import StreamConfig, StreamMetrics, StreamStatus, StreamLineage
from .event_scheduler import EventScheduler
from .stream_replay import StreamReplayEngine

logger = logging.getLogger(__name__)


def compute_sha256(filepath: str) -> str:
    """Computes SHA256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


class StreamEngine:
    """High-level singleton manager for all synthetic event streams."""

    _streams: Dict[str, StreamReplayEngine] = {}
    _lineage_registry: Dict[str, StreamLineage] = {}

    @classmethod
    def _resolve_dataset_path(cls, dataset_id: str) -> str:
        """Resolves and validates the dataset filepath securely to prevent path traversal."""
        if not dataset_id or ".." in dataset_id or "/" in dataset_id or "\\" in dataset_id or dataset_id.startswith("."):
            raise ValueError(f"SECURITY_ERROR: Invalid dataset_id '{dataset_id}' containing forbidden path characters.")

        clean_id = os.path.basename(dataset_id.strip())

        base_upload = current_app.config.get('UPLOAD_FOLDER', 'uploads')

        # Check standard upload paths
        candidate_paths = [
            os.path.join(base_upload, clean_id, 'processed', 'real_dataset.csv'),
            os.path.join(base_upload, clean_id, 'processed', 'synthetic_data.csv'),
            os.path.join(base_upload, clean_id, f"{clean_id}.csv"),
            os.path.join('jobs', clean_id, 'final.csv')
        ]

        for cp in candidate_paths:
            if os.path.exists(cp):
                return cp

        # Also check if clean_id is a direct csv path in uploads
        direct_path = os.path.join(base_upload, f"{clean_id}.csv")
        if os.path.exists(direct_path):
            return direct_path

        # --- TEXT_TO_SYNTHETIC / data/projects/ path resolution ---
        # Supports both "txtsyn_<uuid>" project IDs and bare "<uuid>" job IDs
        data_dir = current_app.config.get('DATA_DIR', os.path.join(os.path.dirname(current_app.root_path), 'data', 'projects'))

        # Try both "txtsyn_<id>" prefix and bare id variants
        project_candidates = [clean_id]
        if not clean_id.startswith('txtsyn_'):
            project_candidates.append(f"txtsyn_{clean_id}")
        else:
            project_candidates.append(clean_id[len('txtsyn_'):])

        for pid in project_candidates:
            project_dir = os.path.join(data_dir, pid)
            if not os.path.isdir(project_dir):
                continue

            # 1. Read project.json for latest_job_id
            project_json = os.path.join(project_dir, 'project.json')
            if os.path.exists(project_json):
                try:
                    with open(project_json, 'r') as f:
                        pdata = json.load(f)
                    latest_jid = pdata.get('latest_job_id')
                    if latest_jid:
                        p = os.path.join(project_dir, 'runs', latest_jid, 'final', 'synthetic_dataset.csv')
                        if os.path.exists(p):
                            return p
                except Exception:
                    pass

            # 2. Check project final/ directory
            for fname in ['synthetic_dataset.csv', 'geneda_synthetic_dataset.csv', 'final_synthetic_dataset.csv']:
                p = os.path.join(project_dir, 'final', fname)
                if os.path.exists(p):
                    return p

            # 3. Scan all runs, pick the newest CSV
            runs_dir = os.path.join(project_dir, 'runs')
            if os.path.isdir(runs_dir):
                run_candidates = []
                for r in os.listdir(runs_dir):
                    p = os.path.join(runs_dir, r, 'final', 'synthetic_dataset.csv')
                    if os.path.exists(p):
                        run_candidates.append((os.path.getmtime(p), p))
                if run_candidates:
                    run_candidates.sort(key=lambda x: x[0], reverse=True)
                    return run_candidates[0][1]

        raise FileNotFoundError(f"DATASET_NOT_FOUND: Could not find verified dataset for id '{dataset_id}'")

    @classmethod
    def create_stream(
        cls, 
        dataset_id: str, 
        config: Optional[StreamConfig] = None,
        generation_id: Optional[str] = None,
        custom_df: Optional[pd.DataFrame] = None
    ) -> str:
        """Initializes a new event stream from a validated synthetic dataset."""
        cfg = config or StreamConfig()
        stream_id = f"stream_{uuid.uuid4().hex[:12]}"
        
        # 1. Load DataFrame and compute Hash
        if custom_df is not None:
            df = custom_df
            dataset_hash = hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
        else:
            filepath = cls._resolve_dataset_path(dataset_id)
            dataset_hash = compute_sha256(filepath)
            df = pd.read_csv(filepath)
            
        if len(df) == 0:
            raise ValueError("EMPTY_DATASET: Cannot stream an empty dataset.")

        # 2. Eventize Dataset via EventScheduler
        events = EventScheduler.eventize_dataset(
            df=df,
            dataset_id=dataset_id,
            config=cfg,
            generation_id=generation_id
        )

        # 3. Create StreamReplayEngine instance
        engine = StreamReplayEngine(
            stream_id=stream_id,
            events=events,
            config=cfg
        )
        cls._streams[stream_id] = engine

        # 4. Record Lineage with the engine's resolved effective seed
        started_at_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
        lineage = StreamLineage(
            stream_id=stream_id,
            dataset_id=dataset_id,
            generation_id=generation_id,
            dataset_hash=dataset_hash,
            stream_config=cfg.model_dump(),
            seed=engine._effective_seed,
            started_at=started_at_str,
            status=StreamStatus.CREATED
        )
        cls._lineage_registry[stream_id] = lineage
        
        # Save lineage to disk if folder exists
        try:
            lineage_dir = os.path.join(current_app.config.get('UPLOAD_FOLDER', 'uploads'), dataset_id)
            if os.path.exists(lineage_dir):
                lineage_file = os.path.join(lineage_dir, "stream_lineage.json")
                with open(lineage_file, "w") as f:
                    json.dump(lineage.model_dump(), f, indent=2)
        except Exception as e:
            logger.debug(f"Could not persist stream_lineage.json to disk: {e}")

        logger.info(f"[STREAM MANAGER] Created stream {stream_id} for dataset {dataset_id} (hash: {dataset_hash[:10]}...)")
        return stream_id

    @classmethod
    def get_stream(cls, stream_id: str) -> StreamReplayEngine:
        """Retrieves an active or completed stream engine by ID."""
        if stream_id not in cls._streams:
            raise KeyError(f"STREAM_NOT_FOUND: Stream '{stream_id}' does not exist.")
        return cls._streams[stream_id]

    @classmethod
    def start_stream(cls, stream_id: str) -> StreamMetrics:
        """Starts playback on the designated stream."""
        engine = cls.get_stream(stream_id)
        engine.start()
        if stream_id in cls._lineage_registry:
            cls._lineage_registry[stream_id].status = engine.status
        return engine.get_metrics()

    @classmethod
    def pause_stream(cls, stream_id: str) -> StreamMetrics:
        """Pauses playback on the designated stream."""
        engine = cls.get_stream(stream_id)
        engine.pause()
        if stream_id in cls._lineage_registry:
            cls._lineage_registry[stream_id].status = engine.status
        return engine.get_metrics()

    @classmethod
    def resume_stream(cls, stream_id: str) -> StreamMetrics:
        """Resumes playback on the designated stream."""
        engine = cls.get_stream(stream_id)
        engine.resume()
        if stream_id in cls._lineage_registry:
            cls._lineage_registry[stream_id].status = engine.status
        return engine.get_metrics()

    @classmethod
    def stop_stream(cls, stream_id: str) -> StreamMetrics:
        """Stops playback on the designated stream."""
        engine = cls.get_stream(stream_id)
        engine.stop()
        if stream_id in cls._lineage_registry:
            cls._lineage_registry[stream_id].status = engine.status
            cls._lineage_registry[stream_id].ended_at = engine.metrics.ended_at_str
            cls._lineage_registry[stream_id].stop_time = engine.metrics.ended_at_str
            cls._lineage_registry[stream_id].events_emitted = engine.metrics.events_emitted
        return engine.get_metrics()

    @classmethod
    def get_metrics(cls, stream_id: str) -> StreamMetrics:
        """Fetches live metrics for the designated stream."""
        engine = cls.get_stream(stream_id)
        return engine.get_metrics()

    @classmethod
    def get_lineage(cls, stream_id: str) -> Optional[StreamLineage]:
        """Fetches lineage record for the designated stream."""
        return cls._lineage_registry.get(stream_id)

    @classmethod
    def list_streams(cls) -> List[Dict[str, Any]]:
        """Lists all registered streams and their current status."""
        result = []
        for s_id, engine in cls._streams.items():
            metrics = engine.get_metrics()
            result.append(metrics.model_dump())
        return result
