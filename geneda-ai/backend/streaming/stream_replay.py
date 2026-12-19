"""
Aventra Shield / GenEDA — Stream Replay Engine
Simplified producer engine: plays back synthetic banking transactions in real time,
buffers them into a bounded queue for reliable consumer streaming, and records Aventra Shield detection metrics.
"""

import time
import queue
import secrets
import threading
import logging
from datetime import datetime, timezone
from typing import List, Optional, Callable

from .stream_models import SyntheticStreamEvent, StreamConfig, StreamMetrics, StreamStatus, DetectionClassification
from .stream_metrics import MetricsCollector
from .detection_engine import AventraShieldDetector

logger = logging.getLogger(__name__)


def _high_res_sleep(duration_sec: float):
    """High-resolution sleep working accurately on Windows."""
    if duration_sec <= 0:
        return
    end = time.perf_counter() + duration_sec
    coarse = duration_sec - 0.017
    if coarse > 0.001:
        time.sleep(coarse)
    while time.perf_counter() < end:
        pass


class StreamReplayEngine:
    """Manages playback of a single synthetic banking event stream."""

    def __init__(self, stream_id: str, events: List[SyntheticStreamEvent], config: StreamConfig):
        self.stream_id = stream_id
        self.events = events
        self.config = config
        self.status = StreamStatus.CREATED
        
        # Bounded event queue for reliable consumer consumption
        self.queue = queue.Queue(maxsize=max(10, config.max_queue_size))
        
        self._effective_seed = config.seed if config.seed is not None else secrets.randbelow(2**31)
        
        # Dedicated Metrics Collector
        self.metrics = MetricsCollector(
            stream_id=stream_id,
            events_generated=len(events),
            target_eps=config.events_per_second
        )
        
        # Initialize detection counts if events already have detections
        for e in events:
            if e.detection:
                pass # Will count as they are emitted
        
        # Concurrency & Control
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()
        self._producer_thread: Optional[threading.Thread] = None
        self._callbacks: List[Callable[[SyntheticStreamEvent], None]] = []
        self._lock = threading.Lock()

    @property
    def events_emitted(self) -> int:
        return self.metrics.events_emitted

    @property
    def events_dropped(self) -> int:
        return self.metrics.events_dropped

    @property
    def events_generated(self) -> int:
        return self.metrics.events_generated

    def add_subscriber(self, callback: Callable[[SyntheticStreamEvent], None]):
        """Registers a consumer callback for emitted events."""
        with self._lock:
            self._callbacks.append(callback)

    def start(self):
        """Starts stream playback in a dedicated background producer thread."""
        with self._lock:
            if self.status in [StreamStatus.RUNNING, StreamStatus.STARTING]:
                return
            self.status = StreamStatus.STARTING
            self.metrics.start_time = time.perf_counter()
            self.metrics.start_wall = time.time()
            self.metrics.started_at_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
            self._stop_event.clear()
            self._pause_event.set()
            
            self._producer_thread = threading.Thread(target=self._run_producer, daemon=True)
            self._producer_thread.start()
            self.status = StreamStatus.RUNNING
            logger.info(f"[STREAM {self.stream_id}] Started replay of {len(self.events)} banking transactions.")

    def pause(self):
        """Pauses stream playback."""
        with self._lock:
            if self.status == StreamStatus.RUNNING:
                self._pause_event.clear()
                self.status = StreamStatus.PAUSED
                logger.info(f"[STREAM {self.stream_id}] Paused.")

    def resume(self):
        """Resumes stream playback."""
        with self._lock:
            if self.status == StreamStatus.PAUSED:
                self._pause_event.set()
                self.status = StreamStatus.RUNNING
                logger.info(f"[STREAM {self.stream_id}] Resumed.")

    def stop(self):
        """Stops stream playback and releases resources."""
        with self._lock:
            if self.status in [StreamStatus.STOPPED, StreamStatus.COMPLETED, StreamStatus.FAILED]:
                return
            self._stop_event.set()
            self._pause_event.set()
            self.status = StreamStatus.STOPPED
            self.metrics.end_time = time.perf_counter()
            self.metrics.ended_at_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
            logger.info(f"[STREAM {self.stream_id}] Stopped. Emitted {self.metrics.events_emitted} events.")

    def _run_producer(self):
        """
        Main producer loop: paces transaction playback and records Aventra Shield detections.
        """
        target_rate = max(0.1, self.config.events_per_second)
        interval = 1.0 / target_rate
        next_emit_time = time.perf_counter()

        for idx, event in enumerate(self.events):
            if self._stop_event.is_set():
                break
                
            self._pause_event.wait()
            if self._stop_event.is_set():
                break

            t_event_created = time.perf_counter()

            # Stamp wall-clock UTC processing time
            event.processing_time = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
            
            # Ensure Aventra Shield detection is evaluated
            if not event.detection:
                event.detection = AventraShieldDetector.evaluate(event.payload)

            # Record detection classification count
            if event.detection:
                self.metrics.record_detection(event.detection.classification)

            # Enqueue to bounded queue (non-blocking if consumer lags)
            try:
                if self.queue.full():
                    try:
                        self.queue.get_nowait()
                        self.metrics.events_dropped += 1
                    except queue.Empty:
                        pass
                self.queue.put_nowait(event)
            except queue.Full:
                self.metrics.events_dropped += 1

            self.metrics.update_queue_depth(self.queue.qsize())

            # Dispatch to direct registered consumer callbacks
            with self._lock:
                callbacks_copy = list(self._callbacks)
            for cb in callbacks_copy:
                try:
                    cb(event)
                except Exception as cb_err:
                    logger.debug(f"Consumer callback error: {cb_err}")

            self.metrics.events_emitted += 1
            self.metrics.record_emission_latency((time.perf_counter() - t_event_created) * 1000.0)

            # Steady pacing
            if self.config.realtime and interval > 0:
                next_emit_time += interval
                wait_remaining = next_emit_time - time.perf_counter()
                if wait_remaining > 0:
                    _high_res_sleep(wait_remaining)
                if time.perf_counter() > next_emit_time + interval:
                    next_emit_time = time.perf_counter()

        with self._lock:
            if not self._stop_event.is_set() and self.status == StreamStatus.RUNNING:
                self.status = StreamStatus.COMPLETED
                self.metrics.end_time = time.perf_counter()
                self.metrics.ended_at_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
                logger.info(f"[STREAM {self.stream_id}] Completed replay of {self.metrics.events_emitted} transactions.")

    def get_metrics(self) -> StreamMetrics:
        """Computes and returns real-time measurable metrics."""
        return self.metrics.snapshot(self.status)
