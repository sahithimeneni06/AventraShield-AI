"""
Aventra Shield / GenEDA — Stream Event Scheduler
Eventizes synthetic tabular rows into sequenced SyntheticStreamEvent records with
Aventra Shield real-time fraud & suspicious transaction detection attached.
"""

import logging
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Any, Optional

from .stream_models import SyntheticStreamEvent, StreamConfig
from .detection_engine import AventraShieldDetector

logger = logging.getLogger(__name__)


class StreamScheduler:
    """Eventizes synthetic datasets into scheduled event streams with Aventra Shield detection."""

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
        """Converts a tabular DataFrame into a list of SyntheticStreamEvents with Aventra Shield detection."""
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
                has_time_component = (raw_series.dropna().dt.hour.nunique() > 1 or 
                                      raw_series.dropna().dt.minute.nunique() > 1)
                
                for idx, val in raw_series.items():
                    if pd.isnull(val):
                        ev_dt = base_now + timedelta(seconds=idx)
                        time_sources.append("SYNTHETIC_DERIVED")
                    elif not has_time_component:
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
                logger.warning(f"Failed to parse time column '{time_col}': {e}. Generating sequential timestamps.")
                parsed_event_times = [base_now + timedelta(seconds=i) for i in range(len(df))]
                time_sources = ["SYNTHETIC_DERIVED"] * len(df)
        else:
            parsed_event_times = [base_now + timedelta(milliseconds=i * (1000.0 / max(1.0, config.events_per_second))) 
                                  for i in range(len(df))]
            time_sources = ["SYNTHETIC_DERIVED"] * len(df)

        # 2. Build Base Event Objects and Run Aventra Shield Detection
        for idx, (_, row) in enumerate(df.iterrows()):
            payload = row.to_dict()
            clean_payload = {k: (str(v) if isinstance(v, (pd.Timestamp, datetime)) else v) for k, v in payload.items()}
            
            # Extract business ID if present
            ev_id = None
            for id_field in ["transaction_id", "order_id", "id", "txn_id", "tx_id", "account_id"]:
                if id_field in clean_payload and clean_payload[id_field]:
                    ev_id = str(clean_payload[id_field])
                    break
                    
            event_dt = parsed_event_times[idx]
            event_time_str = event_dt.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
            
            # Run Aventra Shield real-time detection on the transaction
            detection = AventraShieldDetector.evaluate(clean_payload)
            
            ev = SyntheticStreamEvent(
                event_id=ev_id or f"TXN-{idx+1:06d}",
                sequence_number=idx + 1,
                event_time=event_time_str,
                processing_time=event_time_str,
                payload=clean_payload,
                dataset_id=dataset_id,
                generation_id=generation_id,
                event_time_source=time_sources[idx],
                detection=detection
            )
            events.append(ev)

        # Backwards-compatibility simulation hooks (only triggered if probabilities are explicitly > 0)
        if config.allow_out_of_order and config.out_of_order_probability > 0 and len(events) > 3:
            for i in range(len(events) - 1):
                if rng.random() < config.out_of_order_probability:
                    events[i].event_time, events[i+1].event_time = events[i+1].event_time, events[i].event_time
                    events[i].is_out_of_order = True
                    events[i+1].is_out_of_order = True

        if config.late_event_probability > 0:
            for ev in events:
                if rng.random() < config.late_event_probability:
                    ev.is_late = True
                    ev.delay_ms = config.late_event_delay_seconds * 1000.0

        if config.duplicate_probability > 0:
            final_events: List[SyntheticStreamEvent] = []
            current_seq = 1
            for ev in events:
                ev.sequence_number = current_seq
                current_seq += 1
                final_events.append(ev)
                if rng.random() < config.duplicate_probability:
                    dup = ev.model_copy(deep=True)
                    dup.is_duplicate = True
                    dup.sequence_number = current_seq
                    current_seq += 1
                    final_events.append(dup)
            return final_events

        logger.info(f"[STREAM SCHEDULER] Eventized {len(df)} transactions into real-time stream events.")
        return events


# Backwards compatibility alias
EventScheduler = StreamScheduler
