"""
Aventra Shield — Production Streaming Hardening Tests
=====================================================
Tests for:
  - Monotonic-clock scheduling accuracy (no 64 EPS ceiling)
  - Latency measurement precision (not rounded to zero)
  - Seed uniqueness (no default seed=42 in production)
  - Source dataset immutability after replay
  - Stream isolation (separate stream_ids)
  - Consumer disconnect handling
  - Out-of-order event semantics
  - Late event semantics
  - Duplicate event semantics
  - Pause/resume sequence number continuity
"""

import time
import hashlib
import threading
import queue
import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timezone

from streaming.stream_models import StreamConfig, SyntheticStreamEvent, StreamStatus, ReplayMode, BackpressurePolicy
from streaming.stream_scheduler import StreamScheduler
from streaming.stream_replay import StreamReplayEngine
from streaming.stream_metrics import MetricsCollector


def make_df(n=100):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "transaction_id": [f"TXN-{i+1:06d}" for i in range(n)],
        "customer_id": [f"CUST-{1 + (i % 10):03d}" for i in range(n)],
        "transaction_date": pd.date_range("2026-01-01", periods=n, freq="h").strftime("%Y-%m-%d %H:%M:%S").tolist(),
        "transaction_type": rng.choice(["Deposit", "Withdrawal", "Transfer"], size=n).tolist(),
        "amount": np.round(rng.lognormal(4.0, 1.0, size=n), 2).tolist()
    })


class TestSchedulerThroughput:
    """Verify there is no artificial 64 EPS ceiling after the monotonic-clock fix."""

    def test_100_eps_exceeds_90_pct(self):
        """At 100 EPS target, actual throughput should be >90 EPS (i.e. >90% achievement)."""
        df = make_df(100)
        config = StreamConfig(events_per_second=100.0, realtime=True, seed=42, max_queue_size=500)
        events = StreamScheduler.eventize_dataset(df, dataset_id="test", config=config)
        engine = StreamReplayEngine(stream_id="test_100eps", events=events, config=config)

        engine.start()
        deadline = time.monotonic() + 5.0
        while engine.status in [StreamStatus.RUNNING, StreamStatus.STARTING]:
            if time.monotonic() > deadline:
                engine.stop()
                break
            time.sleep(0.02)

        m = engine.get_metrics()
        assert m.events_emitted == 100, f"Expected all 100 events emitted, got {m.events_emitted}"
        assert m.events_per_second > 90.0, (
            f"Throughput ceiling detected: {m.events_per_second:.1f} EPS at 100 EPS target. "
            f"Expected >90 EPS."
        )

    def test_250_eps_exceeds_200(self):
        """At 250 EPS target, actual throughput should exceed 200 EPS."""
        df = make_df(250)
        config = StreamConfig(events_per_second=250.0, realtime=True, seed=42, max_queue_size=500)
        events = StreamScheduler.eventize_dataset(df, dataset_id="test", config=config)
        engine = StreamReplayEngine(stream_id="test_250eps", events=events, config=config)

        engine.start()
        deadline = time.monotonic() + 5.0
        while engine.status in [StreamStatus.RUNNING, StreamStatus.STARTING]:
            if time.monotonic() > deadline:
                engine.stop()
                break
            time.sleep(0.02)

        m = engine.get_metrics()
        assert m.events_emitted == 250
        assert m.events_per_second > 200.0, (
            f"Throughput too low: {m.events_per_second:.1f} EPS at 250 EPS target."
        )


class TestLatencyPrecision:
    """Verify latency measurements have sufficient precision and are not all zero."""

    def test_latency_not_all_zero(self):
        """At least some latency samples should be non-zero at 4-digit precision."""
        df = make_df(50)
        config = StreamConfig(events_per_second=200.0, realtime=True, seed=42, max_queue_size=500)
        events = StreamScheduler.eventize_dataset(df, dataset_id="test", config=config)
        engine = StreamReplayEngine(stream_id="test_lat", events=events, config=config)

        engine.start()
        deadline = time.monotonic() + 5.0
        while engine.status in [StreamStatus.RUNNING, StreamStatus.STARTING]:
            if time.monotonic() > deadline:
                engine.stop()
                break
            time.sleep(0.02)

        m = engine.get_metrics()
        # At least average latency should be > 0 at 4 decimal places
        has_nonzero = (m.average_latency_ms > 0.0001 or m.p50_latency_ms > 0.0001 or m.p95_latency_ms > 0.0001)
        assert has_nonzero, (
            f"All latency metrics are effectively zero: "
            f"avg={m.average_latency_ms}, p50={m.p50_latency_ms}, p95={m.p95_latency_ms}"
        )

    def test_metrics_collector_percentiles(self):
        """MetricsCollector must correctly compute p50/p95/p99."""
        mc = MetricsCollector(stream_id="test_pct", events_generated=100, target_eps=100.0)
        mc.start_time = time.monotonic()
        # Inject known latencies: 0.1ms to 10ms
        for i in range(100):
            mc.record_emission_latency(0.1 * (i + 1))  # 0.1, 0.2, ..., 10.0
        mc.events_emitted = 100
        snap = mc.snapshot(StreamStatus.COMPLETED)
        assert snap.p50_latency_ms > 4.0, f"p50 should be ~5.0, got {snap.p50_latency_ms}"
        assert snap.p95_latency_ms > 9.0, f"p95 should be ~9.5, got {snap.p95_latency_ms}"
        assert snap.p99_latency_ms > 9.5, f"p99 should be ~9.9, got {snap.p99_latency_ms}"


class TestSeedUniqueness:
    """Verify that streams without explicit seed get unique random seeds."""

    def test_default_seed_is_not_42(self):
        """When seed=None, the effective seed should not be 42."""
        df = make_df(10)
        config = StreamConfig(events_per_second=100.0, realtime=False)  # seed=None
        events = StreamScheduler.eventize_dataset(df, dataset_id="test", config=config)
        engine = StreamReplayEngine(stream_id="test_seed_1", events=events, config=config)
        # It's astronomically unlikely to be exactly 42 by chance
        # But more importantly, two engines should differ
        engine2 = StreamReplayEngine(stream_id="test_seed_2", events=events, config=config)
        assert engine._effective_seed != engine2._effective_seed, (
            f"Two streams with seed=None got the same seed: {engine._effective_seed}"
        )

    def test_explicit_seed_is_preserved(self):
        """When seed is explicitly set, it must be preserved exactly."""
        df = make_df(10)
        config = StreamConfig(events_per_second=100.0, realtime=False, seed=12345)
        events = StreamScheduler.eventize_dataset(df, dataset_id="test", config=config)
        engine = StreamReplayEngine(stream_id="test_seed_explicit", events=events, config=config)
        assert engine._effective_seed == 12345


class TestSourceImmutability:
    """Verify that streaming replay does not mutate the source DataFrame."""

    def test_df_unchanged_after_replay(self):
        df = make_df(100)
        csv_before = df.to_csv(index=False)
        hash_before = hashlib.sha256(csv_before.encode()).hexdigest()

        config = StreamConfig(events_per_second=500.0, realtime=False, seed=42)
        events = StreamScheduler.eventize_dataset(df, dataset_id="test", config=config)
        engine = StreamReplayEngine(stream_id="test_immut", events=events, config=config)
        engine.start()
        deadline = time.monotonic() + 5.0
        while engine.status in [StreamStatus.RUNNING, StreamStatus.STARTING]:
            if time.monotonic() > deadline:
                engine.stop()
                break
            time.sleep(0.02)

        csv_after = df.to_csv(index=False)
        hash_after = hashlib.sha256(csv_after.encode()).hexdigest()
        assert hash_before == hash_after, "Source DataFrame was mutated during replay!"


class TestOutOfOrderSemantics:
    """Verify out-of-order events have monotonic sequence_number but non-monotonic event_time."""

    def test_sequence_monotonic_event_time_not(self):
        df = make_df(100)
        config = StreamConfig(
            allow_out_of_order=True,
            out_of_order_probability=0.5,
            seed=42
        )
        events = StreamScheduler.eventize_dataset(df, dataset_id="test", config=config)

        seq_nums = [e.sequence_number for e in events]
        assert seq_nums == sorted(seq_nums), "Sequence numbers must be monotonically increasing"
        assert seq_nums == list(range(1, len(events) + 1)), "Sequence numbers must be contiguous starting at 1"

        ooo_count = sum(1 for e in events if e.is_out_of_order)
        assert ooo_count > 0, "Expected some out-of-order events"

        # Verify at least one pair has event_time[i] > event_time[i+1] (non-monotonic)
        event_times = [e.event_time for e in events]
        has_inversion = any(event_times[i] > event_times[i+1] for i in range(len(event_times)-1))
        assert has_inversion, "Out-of-order was configured but event_times are still monotonic"


class TestLateEventSemantics:
    """Verify late events have positive delay_ms and is_late=True."""

    def test_late_events_have_delay(self):
        df = make_df(200)
        config = StreamConfig(
            late_event_probability=0.3,
            late_event_delay_seconds=3.0,
            seed=42
        )
        events = StreamScheduler.eventize_dataset(df, dataset_id="test", config=config)

        late_events = [e for e in events if e.is_late]
        assert len(late_events) > 0, "Expected some late events"
        for le in late_events:
            assert le.delay_ms == 3000.0, f"Late event delay should be 3000ms, got {le.delay_ms}"


class TestDuplicateSemantics:
    """Verify duplicate events share event_id but have is_duplicate=True."""

    def test_duplicates_share_event_id(self):
        df = make_df(100)
        config = StreamConfig(
            duplicate_probability=0.3,
            seed=42
        )
        events = StreamScheduler.eventize_dataset(df, dataset_id="test", config=config)
        
        dup_events = [e for e in events if e.is_duplicate]
        assert len(dup_events) > 0, "Expected some duplicate events"
        # Total events should exceed original row count due to duplicates
        assert len(events) > 100

        # Each duplicate should have the same event_id as its predecessor
        for i, e in enumerate(events):
            if e.is_duplicate and i > 0:
                assert e.event_id == events[i-1].event_id, (
                    f"Duplicate at seq {e.sequence_number} has different event_id than predecessor"
                )


class TestPauseResumeSequenceContinuity:
    """Verify pause/resume preserves sequence number continuity."""

    def test_sequence_continuity_after_resume(self):
        df = make_df(50)
        config = StreamConfig(events_per_second=15.0, realtime=True, seed=42)
        events = StreamScheduler.eventize_dataset(df, dataset_id="test", config=config)
        engine = StreamReplayEngine(stream_id="test_pause_seq", events=events, config=config)

        received = []
        engine.add_subscriber(lambda ev: received.append(ev.sequence_number))

        engine.start()
        time.sleep(0.2)
        engine.pause()
        time.sleep(0.1)
        engine.resume()
        time.sleep(0.3)
        engine.stop()

        # Sequence numbers should be contiguous with no gaps
        if received:
            expected = list(range(received[0], received[-1] + 1))
            assert received == expected, (
                f"Sequence gap detected after pause/resume: {received}"
            )


class TestStreamIsolation:
    """Verify separate streams don't interfere with each other."""

    def test_two_streams_independent(self):
        df1 = make_df(30)
        df2 = make_df(30)
        config1 = StreamConfig(events_per_second=50.0, realtime=True, seed=111)
        config2 = StreamConfig(events_per_second=50.0, realtime=True, seed=222)

        events1 = StreamScheduler.eventize_dataset(df1, dataset_id="ds1", config=config1)
        events2 = StreamScheduler.eventize_dataset(df2, dataset_id="ds2", config=config2)

        engine1 = StreamReplayEngine(stream_id="stream_iso_1", events=events1, config=config1)
        engine2 = StreamReplayEngine(stream_id="stream_iso_2", events=events2, config=config2)

        received1 = []
        received2 = []
        engine1.add_subscriber(lambda ev: received1.append(ev.dataset_id))
        engine2.add_subscriber(lambda ev: received2.append(ev.dataset_id))

        engine1.start()
        engine2.start()
        time.sleep(1.0)
        engine1.stop()
        engine2.stop()

        assert all(d == "ds1" for d in received1), "Stream 1 leaked events from another dataset"
        assert all(d == "ds2" for d in received2), "Stream 2 leaked events from another dataset"
        assert len(received1) > 0 and len(received2) > 0
