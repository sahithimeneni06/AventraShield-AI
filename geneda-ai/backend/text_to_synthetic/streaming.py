import json
import time
import uuid
import numpy as np
import pandas as pd
from datetime import datetime

class EventSimulator:
    def __init__(self, synthetic_df: pd.DataFrame, time_column: str = None):
        self.df = synthetic_df
        self.time_column = time_column
        self.index = 0
        
        # Sort by time if provided
        if self.time_column and self.time_column in self.df.columns:
            self.df = self.df.sort_values(by=self.time_column).reset_index(drop=True)
            # Estimate mean inter-arrival time in seconds
            try:
                times = pd.to_datetime(self.df[self.time_column])
                diffs = times.diff().dt.total_seconds().dropna()
                self.mean_delay = diffs.mean() if not diffs.empty and diffs.mean() > 0 else 1.0
            except:
                self.mean_delay = 1.0
        else:
            self.mean_delay = 1.0
            
    def stream_events(self):
        """Yields server-sent events for a real-time stream simulation."""
        yield f"data: {json.dumps({'event': 'stream_started', 'timestamp': datetime.utcnow().isoformat()})}\n\n"
        
        while self.index < len(self.df):
            row = self.df.iloc[self.index].to_dict()
            
            # Ensure JSON serializable
            for k, v in row.items():
                if isinstance(v, (np.int64, np.int32)):
                    row[k] = int(v)
                elif isinstance(v, (np.float64, np.float32)):
                    row[k] = float(v)
                elif pd.isna(v):
                    row[k] = None
                    
            if self.time_column:
                row["_simulated_time"] = datetime.utcnow().isoformat()
                
            payload = {
                "event_id": str(uuid.uuid4()),
                "data": row
            }
            
            yield f"data: {json.dumps(payload)}\n\n"
            self.index += 1
            
            # Sleep based on poisson process using mean delay (capped to avoid long hangs in tests)
            delay = np.random.exponential(min(self.mean_delay, 2.0))
            time.sleep(delay)
            
        yield f"data: {json.dumps({'event': 'stream_completed'})}\n\n"
