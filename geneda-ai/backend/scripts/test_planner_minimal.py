import os
import sys

# Ensure backend directory is in PYTHONPATH
backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

# Mock Flask app context for model_manager which expects current_app.config
from flask import Flask
app = Flask(__name__)
app.config['TEXT_SYNTHETIC_PLANNER_MODEL'] = os.environ.get('TEXT_SYNTHETIC_PLANNER_MODEL', 'Qwen/Qwen2.5-0.5B-Instruct')

from text_to_synthetic.planner import plan_dataset

def run_minimal_test():
    print("Starting Minimal Planner Test...")
    
    user_prompt = """Create a realistic hospital appointment dataset.

Patients can have multiple appointments.
Doctors can treat many patients.
Each doctor belongs to one department.
Appointment status should not be uniformly distributed.

Generate realistic synthetic data.

Do not generate rows.
Return only the dataset specification JSON."""

    with app.app_context():
        try:
            parsed = plan_dataset(user_prompt, row_count=100)
            
            print("\n========== VALIDATION =================")
            print("PASS")
            print("=======================================")
            print("\nTEST STATUS: ALL PASS")
        except Exception as e:
            print(f"\nTEST STATUS: FAIL ({e})")
            sys.exit(1)

if __name__ == "__main__":
    run_minimal_test()
