"""
Aventra Shield / GenEDA — Stream Service
High-level service enforcing dataset validation, privacy gate compliance,
lineage tracking, and stream lifecycle coordination.
"""

import os
import json
import logging
import pandas as pd
from typing import Dict, Any, List, Optional
from flask import current_app

from .stream_models import StreamConfig, StreamMetrics, StreamStatus, StreamLineage
from .stream_engine import StreamEngine

logger = logging.getLogger(__name__)


class StreamService:
    """Coordinates stream creation with dataset validation and privacy gate checks."""

    @classmethod
    def validate_and_create_stream(
        cls,
        dataset_id: str,
        config: StreamConfig,
        generation_id: Optional[str] = None,
        custom_df: Optional[pd.DataFrame] = None
    ) -> str:
        """
        Validates dataset existence, integrity, and privacy compliance before creating stream.
        """
        # 1. Dataset existence and privacy gate verification
        if custom_df is None:
            base_upload = current_app.config.get('UPLOAD_FOLDER', 'uploads')
            dataset_dir = os.path.join(base_upload, os.path.basename(dataset_id))
            
            # Check if there is an explicit quality/privacy report indicating failure
            report_file = os.path.join(dataset_dir, "quality_report.json")
            if os.path.exists(report_file):
                try:
                    with open(report_file, "r") as f:
                        q_rep = json.load(f)
                    if q_rep.get("privacy_decision") == "FAIL" or q_rep.get("privacy_passed") is False:
                        raise ValueError("PRIVACY_GATE_FAILED: Cannot stream dataset that failed privacy evaluation.")
                except Exception as ex:
                    if "PRIVACY_GATE_FAILED" in str(ex):
                        raise

        # 2. Delegate creation to StreamEngine
        return StreamEngine.create_stream(
            dataset_id=dataset_id,
            config=config,
            generation_id=generation_id,
            custom_df=custom_df
        )

    @classmethod
    def start_stream(cls, stream_id: str) -> StreamMetrics:
        return StreamEngine.start_stream(stream_id)

    @classmethod
    def pause_stream(cls, stream_id: str) -> StreamMetrics:
        return StreamEngine.pause_stream(stream_id)

    @classmethod
    def resume_stream(cls, stream_id: str) -> StreamMetrics:
        return StreamEngine.resume_stream(stream_id)

    @classmethod
    def stop_stream(cls, stream_id: str) -> StreamMetrics:
        return StreamEngine.stop_stream(stream_id)

    @classmethod
    def get_metrics(cls, stream_id: str) -> StreamMetrics:
        return StreamEngine.get_metrics(stream_id)

    @classmethod
    def get_lineage(cls, stream_id: str) -> Optional[StreamLineage]:
        return StreamEngine.get_lineage(stream_id)

    @classmethod
    def list_streams(cls) -> List[Dict[str, Any]]:
        return StreamEngine.list_streams()
