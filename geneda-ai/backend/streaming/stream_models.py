"""
Aventra Shield / GenEDA — Stream Data Models
Defines Pydantic models for SyntheticStreamEvent, StreamConfig, StreamMetrics, StreamStatus, and StreamLineage.
Simplified for real-time banking transaction streaming and Aventra Shield detection.
"""

from enum import Enum
from typing import Dict, Any, List, Optional
from datetime import datetime
from pydantic import BaseModel, Field
import uuid


class StreamStatus(str, Enum):
    CREATED = "created"
    STARTING = "starting"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    STOPPED = "stopped"
    FAILED = "failed"


class DetectionClassification(str, Enum):
    NORMAL = "NORMAL"
    SUSPICIOUS = "SUSPICIOUS"
    ALERT = "ALERT"


class DetectionResult(BaseModel):
    classification: DetectionClassification = DetectionClassification.NORMAL
    risk_score: float = 0.0
    reason: str = ""
    flagged_rules: List[str] = Field(default_factory=list)


# Simplified replay modes (legacy modes retained for backwards-compatibility)
class ReplayMode(str, Enum):
    FIXED_RATE = "FIXED_RATE"
    REALTIME_REPLAY = "REALTIME_REPLAY"
    ACCELERATED_REPLAY = "ACCELERATED_REPLAY"
    BURST_REPLAY = "BURST_REPLAY"
    CUSTOM_RATE = "CUSTOM_RATE"


# Simplified backpressure policy
class BackpressurePolicy(str, Enum):
    BLOCK = "block"
    DROP_OLDEST = "drop_oldest"
    DROP_NEWEST = "drop_newest"
    FAIL = "fail"


class SyntheticStreamEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    sequence_number: int
    event_time: str
    processing_time: str
    payload: Dict[str, Any]
    dataset_id: str
    generation_id: Optional[str] = None
    event_time_source: str = "ORIGINAL_TIMESTAMP"
    # Aventra Shield Detection
    detection: Optional[DetectionResult] = None
    # Backwards-compatibility fields with defaults
    is_duplicate: bool = False
    is_late: bool = False
    is_out_of_order: bool = False
    delay_ms: float = 0.0


# Backwards-compatibility alias
SyntheticEvent = SyntheticStreamEvent


class StreamConfig(BaseModel):
    # Core streaming parameters
    events_per_second: float = 10.0
    realtime: bool = True
    seed: Optional[int] = None
    max_queue_size: int = 1000
    
    # Backwards-compatibility parameters (kept with defaults so existing code won't break)
    mode: ReplayMode = ReplayMode.FIXED_RATE
    speed_multiplier: float = 1.0
    base_rate: float = 10.0
    burst_rate: float = 50.0
    burst_duration: float = 2.0
    jitter_ms: float = 0.0
    max_batch_size: int = 50
    allow_out_of_order: bool = False
    out_of_order_probability: float = 0.0
    duplicate_probability: float = 0.0
    late_event_probability: float = 0.0
    late_event_delay_seconds: float = 0.0
    burst_probability: float = 0.0
    backpressure_policy: BackpressurePolicy = BackpressurePolicy.BLOCK
    model_endpoint: Optional[str] = None
    request_timeout_ms: int = 1000
    max_inflight_requests: int = 10


class StreamMetrics(BaseModel):
    stream_id: str
    status: StreamStatus
    events_generated: int = 0
    events_emitted: int = 0
    events_consumed: int = 0
    
    # Aventra Shield Banking Detection counts
    events_normal: int = 0
    events_suspicious: int = 0
    events_alert: int = 0

    # Stream throughput & pacing
    target_events_per_second: float = 0.0
    events_per_second: float = 0.0
    current_queue_depth: int = 0
    queue_depth: int = 0 # Alias
    elapsed_seconds: float = 0.0
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    start_time: Optional[str] = None
    stop_time: Optional[str] = None

    # Backwards-compatibility legacy metric aliases (defaults to 0.0)
    events_failed: int = 0
    events_dropped: int = 0
    dropped_events: int = 0
    events_duplicated: int = 0
    duplicate_events: int = 0
    late_events: int = 0
    out_of_order_events: int = 0
    average_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p90_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    max_latency_ms: float = 0.0
    max_queue_depth: int = 0


class StreamLineage(BaseModel):
    stream_id: str
    dataset_id: str
    generation_id: Optional[str] = None
    dataset_hash: str
    stream_config: Dict[str, Any]
    seed: int
    start_time: str = ""
    stop_time: Optional[str] = None
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    events_emitted: int = 0
    status: StreamStatus = StreamStatus.CREATED
