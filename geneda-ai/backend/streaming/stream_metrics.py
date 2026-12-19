"""
Aventra Shield / GenEDA — Stream Metrics Collector
Simplified to track core streaming progress and Aventra Shield banking detection results:
  - Stream status & progress (generated, emitted, consumed)
  - Aventra Shield detection counts (normal, suspicious, alert)
  - Throughput (events per second) and basic queue depth
"""

import time
from typing import Optional
from .stream_models import StreamMetrics, StreamStatus, DetectionClassification


class MetricsCollector:
    """Collects stream execution telemetry and Aventra Shield detection statistics."""

    def __init__(self, stream_id: str, events_generated: int = 0, target_eps: float = 10.0):
        self.stream_id = stream_id
        self.events_generated = events_generated
        self.target_eps = target_eps
        
        self.events_emitted = 0
        self.events_consumed = 0
        
        # Aventra Shield Detection counters
        self.events_normal = 0
        self.events_suspicious = 0
        self.events_alert = 0
        
        self.current_queue_depth = 0
        self.max_queue_depth = 0
        
        # Timing
        self.start_time: Optional[float] = None  # monotonic
        self.end_time: Optional[float] = None    # monotonic
        self.start_wall: Optional[float] = None
        self.started_at_str: Optional[str] = None
        self.ended_at_str: Optional[str] = None

        # Backwards compatibility legacy fields
        self.events_failed = 0
        self.events_dropped = 0
        self.events_duplicated = 0
        self.late_events = 0
        self.out_of_order_events = 0

    def record_detection(self, classification: DetectionClassification):
        """Increments the detection counter for the given classification."""
        if classification == DetectionClassification.NORMAL:
            self.events_normal += 1
        elif classification == DetectionClassification.SUSPICIOUS:
            self.events_suspicious += 1
        elif classification == DetectionClassification.ALERT:
            self.events_alert += 1

    def update_queue_depth(self, depth: int):
        self.current_queue_depth = depth
        if depth > self.max_queue_depth:
            self.max_queue_depth = depth

    _latencies: list = None

    def record_emission_latency(self, latency_ms: float):
        if self._latencies is None:
            self._latencies = []
        self._latencies.append(latency_ms)
        if len(self._latencies) > 500:
            self._latencies.pop(0)

    def record_queue_latency(self, latency_ms: float):
        pass

    def record_e2e_latency(self, latency_ms: float):
        pass

    def record_latency(self, latency_ms: float):
        self.record_emission_latency(latency_ms)

    def snapshot(self, status: StreamStatus) -> StreamMetrics:
        elapsed = 0.0
        if self.start_time is not None:
            end_t = self.end_time if self.end_time is not None else time.perf_counter()
            elapsed = max(0.001, end_t - self.start_time)

        actual_eps = self.events_emitted / elapsed if elapsed > 0 else 0.0

        avg_lat = 0.0
        p50_lat = 0.0
        p90_lat = 0.0
        p95_lat = 0.0
        p99_lat = 0.0
        max_lat = 0.0
        if self._latencies:
            import numpy as np
            arr = np.array(self._latencies)
            avg_lat = float(np.mean(arr))
            p50_lat = float(np.percentile(arr, 50))
            p90_lat = float(np.percentile(arr, 90))
            p95_lat = float(np.percentile(arr, 95))
            p99_lat = float(np.percentile(arr, 99))
            max_lat = float(np.max(arr))

        return StreamMetrics(
            stream_id=self.stream_id,
            status=status,
            events_generated=self.events_generated,
            events_emitted=self.events_emitted,
            events_consumed=self.events_consumed,
            events_normal=self.events_normal,
            events_suspicious=self.events_suspicious,
            events_alert=self.events_alert,
            target_events_per_second=round(self.target_eps, 2),
            events_per_second=round(actual_eps, 2),
            current_queue_depth=self.current_queue_depth,
            queue_depth=self.current_queue_depth,
            max_queue_depth=self.max_queue_depth,
            elapsed_seconds=round(elapsed, 2),
            started_at=self.started_at_str,
            ended_at=self.ended_at_str,
            start_time=self.started_at_str or "",
            stop_time=self.ended_at_str,
            events_failed=self.events_failed,
            events_dropped=self.events_dropped,
            dropped_events=self.events_dropped,
            events_duplicated=self.events_duplicated,
            duplicate_events=self.events_duplicated,
            late_events=self.late_events,
            out_of_order_events=self.out_of_order_events,
            average_latency_ms=round(avg_lat, 4),
            p50_latency_ms=round(p50_lat, 4),
            p90_latency_ms=round(p90_lat, 4),
            p95_latency_ms=round(p95_lat, 4),
            p99_latency_ms=round(p99_lat, 4),
            max_latency_ms=round(max_lat, 4)
        )
