from concurrent.futures import ThreadPoolExecutor
import uuid
import time
import threading
import logging

logger = logging.getLogger(__name__)

class JobManager:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=4)
        self.active_jobs = {}
        self._monitor_thread = threading.Thread(target=self._heartbeat_monitor, daemon=True)
        self._monitor_thread.start()
        
    def _heartbeat_monitor(self):
        while True:
            time.sleep(10)
            now = time.time()
            # Just log heartbeats for active jobs
            if self.active_jobs:
                for jid, start_time in list(self.active_jobs.items()):
                    elapsed = now - start_time
                    logger.info(f"[JOB HEARTBEAT] job_id={jid} elapsed_time={elapsed:.1f}s")
        
    def submit(self, fn, *args, **kwargs):
        job_id = str(uuid.uuid4())
        self.active_jobs[job_id] = time.time()
        
        def _wrapper():
            try:
                fn(job_id, *args, **kwargs)
            finally:
                self.active_jobs.pop(job_id, None)
                
        self.executor.submit(_wrapper)
        return job_id

# Global job manager
job_manager = JobManager()
