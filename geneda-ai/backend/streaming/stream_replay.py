"""
Aventra Shield / GenEDA — Stream Replay Engine
Handles event streaming playback, rate pacing across multiple replay modes,
bounded queue backpressure, and metrics tracking via MetricsCollector.

Key fixes for production hardening:
  - Uses time.monotonic() + busy-wait spin for sub-ms scheduling accuracy
    (defeats the Windows ~15.6ms timer resolution that caused the ~64 EPS ceiling)
  - Records queue_latency and emission_latency separately
  - Uses cryptographically random seed per stream when not explicitly supplied
"""

import time
import queue
import secrets
import threading
import logging
import numpy as np
from datetime import datetime, timezone
from typing import List, Optional, Callable, Dict, Any

from .stream_models import SyntheticStreamEvent, StreamConfig, StreamMetrics, StreamStatus, BackpressurePolicy, ReplayMode
from .stream_metrics import MetricsCollector

logger = logging.getLogger(__name__)


def _high_res_sleep(duration_sec: float):
    """
    High-resolution sleep that works on Windows.

    Windows time.sleep() has ~15.6ms granularity.
    Windows time.monotonic() also has ~15.6ms resolution (GetTickCount64).
    We use time.perf_counter() which has sub-microsecond resolution (QueryPerformanceCounter).

    Strategy:
      - For intervals > 20ms: coarse sleep for (interval - 17ms), then busy-spin
      - For intervals <= 20ms: pure busy-spin with perf_counter
    """
    if duration_sec <= 0:
        return
    end = time.perf_counter() + duration_sec
    # Only use coarse sleep when interval is large enough
    WINDOWS_TIMER_MARGIN = 0.017  # 17ms margin above Windows 15.625ms resolution
    coarse = duration_sec - WINDOWS_TIMER_MARGIN
    if coarse > 0.001:
        time.sleep(coarse)
    # Fine-grained busy-spin with high-resolution counter
    while time.perf_counter() < end:
        pass


class StreamReplayEngine:
    """Manages playback of a single synthetic event stream."""

    def __init__(self, stream_id: str, events: List[SyntheticStreamEvent], config: StreamConfig):
        self.stream_id = stream_id
        self.events = events
        self.config = config
        self.status = StreamStatus.CREATED
        
        # Bounded event queue
        self.queue = queue.Queue(maxsize=max(10, config.max_queue_size))
        
        # Resolve effective seed: cryptographically random if not explicitly supplied
        self._effective_seed = config.seed if config.seed is not None else secrets.randbelow(2**31)
        
        # Dedicated Metrics Collector with target rate
        self.metrics = MetricsCollector(
            stream_id=stream_id,
            events_generated=len(events),
            target_eps=config.events_per_second
        )
        self.metrics.late_events = sum(1 for e in events if e.is_late)
        self.metrics.out_of_order_events = sum(1 for e in events if e.is_out_of_order)
        self.metrics.events_duplicated = sum(1 for e in events if e.is_duplicate)
        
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
            logger.info(f"[STREAM {self.stream_id}] Started with {len(self.events)} events in mode {self.config.mode} (seed={self._effective_seed}).")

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
            self._pause_event.set()  # unblock if paused
            self.status = StreamStatus.STOPPED
            self.metrics.end_time = time.perf_counter()
            self.metrics.ended_at_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
            logger.info(f"[STREAM {self.stream_id}] Stopped. Emitted {self.metrics.events_emitted} events.")

    def _run_producer(self):
        """
        Main producer loop.
        Uses perf_counter-anchored scheduling (sub-microsecond on Windows)
        to defeat the 15.6ms timer resolution ceiling.
        """
        rng = np.random.default_rng(self._effective_seed)
        target_rate = max(0.1, self.config.events_per_second)
        
        # Pre-compute inter-arrival intervals for historical modes
        event_dts = []
        for e in self.events:
            try:
                event_dts.append(datetime.strptime(e.event_time, '%Y-%m-%d %H:%M:%S.%f'))
            except Exception:
                try:
                    event_dts.append(datetime.strptime(e.event_time, '%Y-%m-%d %H:%M:%S'))
                except Exception:
                    event_dts.append(datetime.now())

        # Anchor point for high-res scheduling (avoids cumulative drift)
        next_emit_time = time.perf_counter()

        for idx, event in enumerate(self.events):
            if self._stop_event.is_set():
                break
                
            self._pause_event.wait()
            if self._stop_event.is_set():
                break

            t_event_created = time.perf_counter()

            # Stamp processing_time as wall-clock UTC
            event.processing_time = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
            
            # --- Queue Enqueue with Backpressure ---
            try:
                if self.config.backpressure_policy == BackpressurePolicy.BLOCK:
                    self.queue.put(event, block=True, timeout=5.0)
                elif self.config.backpressure_policy == BackpressurePolicy.DROP_OLDEST:
                    if self.queue.full():
                        try:
                            self.queue.get_nowait()
                            self.metrics.events_dropped += 1
                        except queue.Empty:
                            pass
                    self.queue.put_nowait(event)
                elif self.config.backpressure_policy == BackpressurePolicy.DROP_NEWEST:
                    if self.queue.full():
                        self.metrics.events_dropped += 1
                    else:
                        self.queue.put_nowait(event)
                elif self.config.backpressure_policy == BackpressurePolicy.FAIL:
                    if self.queue.full():
                        self.status = StreamStatus.FAILED
                        logger.error(f"[STREAM {self.stream_id}] Queue full under FAIL backpressure policy.")
                        break
                    self.queue.put_nowait(event)
            except queue.Full:
                self.metrics.events_dropped += 1

            t_after_queue = time.perf_counter()
            self.metrics.update_queue_depth(self.queue.qsize())
            self.metrics.record_queue_latency((t_after_queue - t_event_created) * 1000.0)

            # --- Dispatch to direct subscribers ---
            with self._lock:
                callbacks_copy = list(self._callbacks)
            for cb in callbacks_copy:
                try:
                    cb(event)
                except Exception as cb_err:
                    logger.debug(f"Callback error in stream {self.stream_id}: {cb_err}")

            t_after_dispatch = time.perf_counter()
            self.metrics.events_emitted += 1
            self.metrics.record_emission_latency((t_after_dispatch - t_event_created) * 1000.0)

            # --- Calculate inter-event interval based on mode ---
            if self.config.mode in [ReplayMode.FIXED_RATE, ReplayMode.CUSTOM_RATE]:
                interval = 1.0 / target_rate
            elif self.config.mode == ReplayMode.BURST_REPLAY:
                is_burst = rng.random() < self.config.burst_probability
                effective_rate = self.config.burst_rate if is_burst else self.config.base_rate
                interval = 1.0 / max(0.1, effective_rate)
            elif self.config.mode == ReplayMode.ACCELERATED_REPLAY:
                if idx > 0 and idx < len(event_dts):
                    delta_sec = max(0.0, (event_dts[idx] - event_dts[idx-1]).total_seconds())
                    interval = delta_sec / max(0.001, self.config.speed_multiplier)
                else:
                    interval = 1.0 / target_rate
            elif self.config.mode == ReplayMode.REALTIME_REPLAY:
                if idx > 0 and idx < len(event_dts):
                    interval = max(0.0, (event_dts[idx] - event_dts[idx-1]).total_seconds())
                else:
                    interval = 1.0 / target_rate
            else:
                interval = 1.0 / target_rate

            # Apply jitter
            if self.config.jitter_ms > 0:
                jitter_val = rng.uniform(-self.config.jitter_ms / 1000.0, self.config.jitter_ms / 1000.0)
                interval = max(0.0, interval + jitter_val)

            # Apply late event delay
            if event.is_late and event.delay_ms > 0:
                interval += (event.delay_ms / 1000.0)

            # --- perf_counter-anchored pacing (sub-microsecond on Windows) ---
            if self.config.realtime and interval > 0:
                next_emit_time += interval
                wait_remaining = next_emit_time - time.perf_counter()
                if wait_remaining > 0:
                    _high_res_sleep(wait_remaining)
                # If we're behind schedule, don't try to catch up beyond 1 interval
                if time.perf_counter() > next_emit_time + interval:
                    next_emit_time = time.perf_counter()

        with self._lock:
            if not self._stop_event.is_set() and self.status == StreamStatus.RUNNING:
                self.status = StreamStatus.COMPLETED
                self.metrics.end_time = time.perf_counter()
                self.metrics.ended_at_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
                logger.info(f"[STREAM {self.stream_id}] Completed replay of {self.metrics.events_emitted} events.")

    def get_metrics(self) -> StreamMetrics:
        """Computes and returns real-time measurable metrics."""
        return self.metrics.snapshot(self.status)
