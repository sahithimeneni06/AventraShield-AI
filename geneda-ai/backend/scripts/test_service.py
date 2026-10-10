import os
import sys
import json
import uuid
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app import create_app
from text_to_synthetic.service import _background_text_generation_task
from text_to_synthetic.pipeline import run_text_to_synthetic_pipeline

def test_failure_propagation():
    app = create_app()
    job_id = str(uuid.uuid4())
    project_id = f"txtsyn_{job_id}"
    
    with app.app_context():
        base_dir = app.config['DATA_DIR']
        
        # Manually invoke the background task that was failing
        print(f"Starting background task for {job_id}")
        
        # This should fail internally in dataset_planning because Model Load fails
        # or because we force a failure by passing invalid row_count
        _background_text_generation_task(
            app.config,
            job_id,
            "Create a realistic employee dataset.",
            100,
            42
        )
        
        job_path = os.path.join(base_dir, project_id, 'jobs', f'{job_id}.json')
        print(f"Checking job state at {job_path}")
        with open(job_path, 'r') as f:
            state = json.load(f)
            
        print("Final Job State:")
        print(json.dumps(state, indent=2))
        
if __name__ == "__main__":
    test_failure_propagation()
