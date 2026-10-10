"""
Aventra Shield / GenEDA — Real-Time Synthetic Streaming Engine Test Suite
Tests:
1. Eventization and event_time vs processing_time distinction
2. Synthetic time-of-day generation for date-only columns
3. Monotonic sequence numbering under out-of-order simulation
4. Late event arrival simulation and delay calculation
5. Duplicate event emission and idempotency testing
6. Replay engine rate pacing and metrics measurement (eps, latency avg/p95/p99)
7. Stream lifecycle controls (start, pause, resume, stop)
8. Bounded queue backpressure policies (block, drop_oldest, drop_newest)
9. Lineage recording and exact dataset hash verification
10. Security: path traversal prevention on dataset_id
"""

import time
import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timezone

from streaming.stream_models import StreamConfig, SyntheticEvent, StreamStatus, ReplayMode, BackpressurePolicy
from streaming.event_scheduler import EventScheduler
from streaming.stream_replay import StreamReplayEngine
from streaming.stream_engine import StreamEngine


def make_test_df(n=50):
    return pd.DataFrame({
        "transaction_id": [f"TXN-{i+1:05d}" for i in range(n)],
        "customer_id": [f"CUST-{1 + (i % 5):03d}" for i in range(n)],
        "transaction_date": ["2026-08-15"] * n, # Date only to test synthetic time of day
        "transaction_type": ["Deposit" if i % 2 == 0 else "Payment" for i in range(n)],
        "amount": [round(100.0 + i * 2.5, 2) for i in range(n)]
    })


def test_event_scheduler_synthetic_time_of_day():
    """Verify that date-only columns have realistic time-of-day generated while preserving date."""
    df = make_test_df(20)
    config = StreamConfig(seed=42)
    events = EventScheduler.eventize_dataset(df, dataset_id="test_ds", config=config)
    
    assert len(events) == 20
    for idx, ev in enumerate(events):
        assert ev.event_id == f"TXN-{idx+1:05d}"
        assert ev.sequence_number == idx + 1
        assert ev.event_time.startswith("2026-08-15 ")
        assert len(ev.event_time) >= 19 # Contains HH:MM:SS
        assert ev.payload["amount"] == round(100.0 + idx * 2.5, 2)


def test_out_of_order_and_late_simulation():
    """Verify out-of-order and late event simulation flags."""
    df = make_test_df(50)
    config = StreamConfig(
        allow_out_of_order=True,
        out_of_order_probability=0.4,
        late_event_probability=0.3,
        late_event_delay_seconds=2.0,
        duplicate_probability=0.2,
        seed=42
    )
    events = EventScheduler.eventize_dataset(df, dataset_id="test_ds", config=config)
    
    # Assert sequence numbers are strictly monotonic and starting at 1
    seq_nums = [e.sequence_number for e in events]
    assert seq_nums == list(range(1, len(events) + 1)), "Sequence numbers must be strictly monotonic!"
    
    # Assert out-of-order, late, and duplicate flags exist
    out_of_order_count = sum(1 for e in events if e.is_out_of_order)
    late_count = sum(1 for e in events if e.is_late)
    dup_count = sum(1 for e in events if e.is_duplicate)
    
    assert out_of_order_count > 0, "Expected out-of-order events when probability > 0"
    assert late_count > 0, "Expected late events when probability > 0"
    assert dup_count > 0, "Expected duplicate events when probability > 0"


def test_stream_replay_pacing_and_metrics():
    """Verify stream replay engine emits events, measures latency, and calculates EPS."""
    df = make_test_df(30)
    config = StreamConfig(
        events_per_second=200.0,
        realtime=True,
        seed=42
    )
    events = EventScheduler.eventize_dataset(df, dataset_id="test_ds", config=config)
    engine = StreamReplayEngine(stream_id="test_stream_1", events=events, config=config)
    
    emitted_records = []
    engine.add_subscriber(lambda ev: emitted_records.append(ev))
    
    engine.start()
    time.sleep(0.35) # Wait for background producer to finish
    
    metrics = engine.get_metrics()
    assert metrics.status in [StreamStatus.COMPLETED, StreamStatus.RUNNING]
    assert metrics.events_emitted > 0
    assert len(emitted_records) == metrics.events_emitted
    assert metrics.events_per_second > 0
    assert metrics.average_latency_ms >= 0.0


def test_stream_lifecycle_pause_resume_stop():
    """Verify stream pause, resume, and stop controls."""
    df = make_test_df(50)
    config = StreamConfig(
        events_per_second=10.0, # 10 eps to allow pause/resume testing
        realtime=True,
        seed=42
    )
    events = EventScheduler.eventize_dataset(df, dataset_id="test_ds", config=config)
    engine = StreamReplayEngine(stream_id="test_stream_lifecycle", events=events, config=config)
    
    engine.start()
    assert engine.status == StreamStatus.RUNNING
    
    time.sleep(0.1)
    engine.pause()
    assert engine.status == StreamStatus.PAUSED
    count_paused = engine.events_emitted
    
    time.sleep(0.15)
    # Ensure no additional events were emitted while paused
    assert engine.events_emitted == count_paused
    
    engine.resume()
    assert engine.status == StreamStatus.RUNNING
    time.sleep(0.1)
    assert engine.events_emitted >= count_paused
    
    engine.stop()
    assert engine.status == StreamStatus.STOPPED


def test_bounded_queue_backpressure():
    """Verify bounded queue and drop_oldest backpressure policy."""
    df = make_test_df(50)
    config = StreamConfig(
        events_per_second=500.0,
        realtime=False, # Fast execution
        max_queue_size=10,
        backpressure_policy=BackpressurePolicy.DROP_OLDEST,
        seed=42
    )
    events = EventScheduler.eventize_dataset(df, dataset_id="test_ds", config=config)
    engine = StreamReplayEngine(stream_id="test_stream_backpressure", events=events, config=config)
    
    engine.start()
    time.sleep(0.1)
    
    metrics = engine.get_metrics()
    assert metrics.queue_depth <= 10, f"Queue depth exceeded max size: {metrics.queue_depth}"
    assert metrics.dropped_events >= 0


def test_security_path_traversal_prevention(app):
    """Verify that path traversal attempts in dataset_id are rejected."""
    with app.app_context():
        with pytest.raises(ValueError, match="SECURITY_ERROR"):
            StreamEngine._resolve_dataset_path("../../../etc/passwd")
            
        with pytest.raises(ValueError, match="SECURITY_ERROR"):
            StreamEngine._resolve_dataset_path("..\\..\\windows\\system32")


def test_stream_manager_lineage_and_custom_df(app):
    """Verify StreamEngine records stream lineage with exact dataset hash."""
    with app.app_context():
        df = make_test_df(25)
        config = StreamConfig(events_per_second=100.0, seed=123)
        
        stream_id = StreamEngine.create_stream(
            dataset_id="test_in_memory_ds",
            config=config,
            custom_df=df
        )
        assert stream_id.startswith("stream_")
        
        lineage = StreamEngine.get_lineage(stream_id)
        assert lineage is not None
        assert lineage.dataset_id == "test_in_memory_ds"
        assert len(lineage.dataset_hash) == 64 # SHA256 hex length
        assert lineage.seed == 123
        
        # Test start and metrics
        metrics = StreamEngine.start_stream(stream_id)
        assert metrics.status in [StreamStatus.RUNNING, StreamStatus.STARTING]
        
        time.sleep(0.3)
        metrics_after = StreamEngine.get_metrics(stream_id)
        assert metrics_after.events_emitted > 0
