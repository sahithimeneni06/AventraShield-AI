"""
Aventra Shield / GenEDA — Stream Metrics Collector
Tracks measured stream throughput, latency distributions (mean, p50, p90, p95, p99, max),
queue telemetry, and separated target vs actual rate.

Latency is broken into:
  - queue_latency:     time from event creation to queue enqueue
  - emission_latency:  time from queue enqueue to subscriber dispatch
  - end_to_end_latency: time from event creation to consumer receipt (when consumer reports back)
"""

import time
import numpy as np
from typing import List, Optional
from .stream_models import StreamMetrics, StreamStatus


class MetricsCollector:
    """Collects and calculates measured performance metrics for active streams."""

    WINDOW_SIZE = 5000  # Keep at most 5000 latency samples in sliding window

    def __init__(self, stream_id: str, events_generated: int = 0, target_eps: float = 0.0):
        self.stream_id = stream_id
        self.events_generated = events_generated
        self.target_eps = target_eps
        self.events_emitted = 0
        self.events_failed = 0
        self.events_dropped = 0
        self.events_duplicated = 0
        self.events_consumed = 0
        self.late_events = 0
        self.out_of_order_events = 0
        
        # Separate latency buckets
        self._queue_latencies_ms: List[float] = []
        self._emission_latencies_ms: List[float] = []
        self._e2e_latencies_ms: List[float] = []
        
        self.max_queue_depth = 0
        self.current_queue_depth = 0
        
        self.start_time: Optional[float] = None  # monotonic
        self.end_time: Optional[float] = None     # monotonic
        self.start_wall: Optional[float] = None   # time.time() for display
        self.started_at_str: Optional[str] = None
        self.ended_at_str: Optional[str] = None

    def record_queue_latency(self, latency_ms: float):
        self._queue_latencies_ms.append(max(0.0, latency_ms))
        if len(self._queue_latencies_ms) > self.WINDOW_SIZE:
            self._queue_latencies_ms.pop(0)

    def record_emission_latency(self, latency_ms: float):
        self._emission_latencies_ms.append(max(0.0, latency_ms))
        if len(self._emission_latencies_ms) > self.WINDOW_SIZE:
            self._emission_latencies_ms.pop(0)

    def record_e2e_latency(self, latency_ms: float):
        self._e2e_latencies_ms.append(max(0.0, latency_ms))
        if len(self._e2e_latencies_ms) > self.WINDOW_SIZE:
            self._e2e_latencies_ms.pop(0)

    # Legacy alias
    def record_latency(self, latency_ms: float):
        self.record_emission_latency(latency_ms)

    def update_queue_depth(self, depth: int):
        self.current_queue_depth = depth
        if depth > self.max_queue_depth:
            self.max_queue_depth = depth

    @staticmethod
    def _percentiles(data: List[float]):
        """Compute mean, p50, p90, p95, p99, max from a list of floats."""
        if not data:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        arr = np.array(data)
        return (
            float(np.mean(arr)),
            float(np.percentile(arr, 50)),
            float(np.percentile(arr, 90)) if len(arr) >= 5 else float(np.mean(arr)),
            float(np.percentile(arr, 95)) if len(arr) >= 5 else float(np.mean(arr)),
            float(np.percentile(arr, 99)) if len(arr) >= 10 else float(np.percentile(arr, 95)) if len(arr) >= 5 else float(np.mean(arr)),
            float(np.max(arr))
        )

    def snapshot(self, status: StreamStatus) -> StreamMetrics:
        elapsed = 0.0
        if self.start_time is not None:
            end_t = self.end_time if self.end_time is not None else time.perf_counter()
            elapsed = max(0.001, end_t - self.start_time)
            
        actual_eps = self.events_emitted / elapsed if elapsed > 0 else 0.0

        # Use emission latencies as the primary latency source; fall back to e2e if available
        primary_latencies = self._e2e_latencies_ms if self._e2e_latencies_ms else self._emission_latencies_ms
        avg_lat, p50_lat, p90_lat, p95_lat, p99_lat, max_lat = self._percentiles(primary_latencies)

        return StreamMetrics(
            stream_id=self.stream_id,
            status=status,
            events_generated=self.events_generated,
            events_emitted=self.events_emitted,
            events_failed=self.events_failed,
            events_dropped=self.events_dropped,
            dropped_events=self.events_dropped,
            events_duplicated=self.events_duplicated,
            duplicate_events=self.events_duplicated,
            events_consumed=self.events_consumed,
            late_events=self.late_events,
            out_of_order_events=self.out_of_order_events,
            target_events_per_second=round(self.target_eps, 3),
            events_per_second=round(actual_eps, 3),
            average_latency_ms=round(avg_lat, 4),
            p50_latency_ms=round(p50_lat, 4),
            p90_latency_ms=round(p90_lat, 4),
            p95_latency_ms=round(p95_lat, 4),
            p99_latency_ms=round(p99_lat, 4),
            max_latency_ms=round(max_lat, 4),
            current_queue_depth=self.current_queue_depth,
            queue_depth=self.current_queue_depth,
            max_queue_depth=self.max_queue_depth,
            elapsed_seconds=round(elapsed, 3),
            started_at=self.started_at_str,
            ended_at=self.ended_at_str,
            start_time=self.started_at_str or "",
            stop_time=self.ended_at_str
        )
