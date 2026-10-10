"""
Aventra Shield / GenEDA — Stream Event Scheduler
Eventizes synthetic tabular rows into sequenced SyntheticStreamEvent records with
separated event-time vs. processing-time, synthetic time-of-day derivation, jitter,
out-of-order, late arrival, and duplicate simulation.
"""

import time
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Any, Optional

from .stream_models import SyntheticStreamEvent, StreamConfig

logger = logging.getLogger(__name__)


class StreamScheduler:
    """Eventizes synthetic datasets into scheduled event streams."""

    @staticmethod
    def detect_time_column(df: pd.DataFrame) -> Optional[str]:
        """Detects the primary timestamp or date column in the dataframe."""
        for col in df.columns:
            col_l = col.lower()
            if any(k in col_l for k in ["timestamp", "datetime", "event_time", "created_at", "trans_date", "transaction_date", "date"]):
                return col
        return None

    @classmethod
    def eventize_dataset(
        cls,
        df: pd.DataFrame,
        dataset_id: str,
        config: StreamConfig,
        generation_id: Optional[str] = None
    ) -> List[SyntheticStreamEvent]:
        """Converts a tabular DataFrame into a list of SyntheticStreamEvents with simulated scheduling."""
        if len(df) == 0:
            return []

        rng = np.random.default_rng(config.seed if config.seed is not None else 42)
        events: List[SyntheticStreamEvent] = []
        
        time_col = cls.detect_time_column(df)
        base_now = datetime.now(timezone.utc)
        
        # 1. Parse or Generate Event Times
        parsed_event_times: List[datetime] = []
        time_sources: List[str] = []
        
        if time_col is not None:
            try:
                raw_series = pd.to_datetime(df[time_col], errors='coerce')
                valid_mask = raw_series.notnull()
                
                # Check if it was only a date without time-of-day
                has_time_component = (raw_series.dropna().dt.hour.nunique() > 1 or 
                                      raw_series.dropna().dt.minute.nunique() > 1)
                
                for idx, val in raw_series.items():
                    if pd.isnull(val):
                        # Fallback for nulls
                        ev_dt = base_now + timedelta(seconds=idx)
                        time_sources.append("SYNTHETIC_DERIVED")
                    elif not has_time_component:
                        # Date only: synthesize realistic time of day
                        hour_probs = np.array([0.01]*6 + [0.05]*6 + [0.08]*6 + [0.027]*6)
                        hour_probs = hour_probs / hour_probs.sum()
                        synth_hour = int(rng.choice(range(24), p=hour_probs))
                        synth_min = int(rng.integers(0, 60))
                        synth_sec = int(rng.integers(0, 60))
                        synth_ms = int(rng.integers(0, 1000))
                        ev_dt = val.replace(hour=synth_hour, minute=synth_min, second=synth_sec, microsecond=synth_ms*1000)
                        time_sources.append("SYNTHETIC_DERIVED")
                    else:
                        ev_dt = val.to_pydatetime()
                        time_sources.append("ORIGINAL_TIMESTAMP")
                    parsed_event_times.append(ev_dt)
            except Exception as e:
                logger.warning(f"Failed to parse time column '{time_col}': {e}. Generating synthetic timestamps.")
                parsed_event_times = [base_now + timedelta(seconds=i) for i in range(len(df))]
                time_sources = ["SYNTHETIC_DERIVED"] * len(df)
        else:
            # Generate sequential event times spaced by inter-arrival
            parsed_event_times = [base_now + timedelta(milliseconds=i * (1000.0 / max(1.0, config.events_per_second))) 
                                  for i in range(len(df))]
            time_sources = ["SYNTHETIC_DERIVED"] * len(df)

        # 2. Build Base Event Objects
        for idx, (_, row) in enumerate(df.iterrows()):
            payload = row.to_dict()
            clean_payload = {k: (str(v) if isinstance(v, (pd.Timestamp, datetime)) else v) for k, v in payload.items()}
            
            # Extract existing business ID if present
            ev_id = None
            for id_field in ["transaction_id", "order_id", "appointment_id", "event_id", "id"]:
                if id_field in clean_payload and clean_payload[id_field]:
                    ev_id = str(clean_payload[id_field])
                    break
                    
            event_dt = parsed_event_times[idx]
            event_time_str = event_dt.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
            
            ev = SyntheticStreamEvent(
                event_id=ev_id or f"EVT-{idx+1:08d}",
                sequence_number=idx + 1,
                event_time=event_time_str,
                processing_time=event_time_str,
                payload=clean_payload,
                dataset_id=dataset_id,
                generation_id=generation_id,
                event_time_source=time_sources[idx]
            )
            events.append(ev)

        # 3. Simulate Out-of-Order Arrivals (sequence_number stays monotonic, event_time swaps)
        if config.allow_out_of_order and config.out_of_order_probability > 0 and len(events) > 3:
            for i in range(len(events) - 1):
                if rng.random() < config.out_of_order_probability:
                    ev_a, ev_b = events[i], events[i+1]
                    ev_a.event_time, ev_b.event_time = ev_b.event_time, ev_a.event_time
                    ev_a.is_out_of_order = True
                    ev_b.is_out_of_order = True

        # 4. Simulate Late Event Arrivals
        if config.late_event_probability > 0:
            for ev in events:
                if rng.random() < config.late_event_probability:
                    ev.is_late = True
                    ev.delay_ms = config.late_event_delay_seconds * 1000.0

        # 5. Simulate Duplicate Events
        final_events: List[SyntheticStreamEvent] = []
        current_seq = 1
        
        for ev in events:
            ev.sequence_number = current_seq
            current_seq += 1
            final_events.append(ev)
            
            if config.duplicate_probability > 0 and rng.random() < config.duplicate_probability:
                dup_ev = ev.model_copy(deep=True)
                dup_ev.is_duplicate = True
                dup_ev.sequence_number = current_seq
                current_seq += 1
                final_events.append(dup_ev)

        logger.info(f"[STREAM SCHEDULER] Eventized {len(df)} rows into {len(final_events)} stream events.")
        return final_events


# Backwards compatibility alias
EventScheduler = StreamScheduler
