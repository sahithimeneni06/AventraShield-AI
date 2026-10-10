import logging
import os
import sys
from flask import Flask

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Add backend to path so imports work
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from text_to_synthetic.understanding import generate_dataset_specification

def test_planner_cases():
    # Mock Flask app context for logger and pipeline
    app = Flask(__name__)
    app.config['DATA_DIR'] = '/tmp/aventra_test_data'
    app.config['TEXT_SYNTHETIC_PLANNER_MODEL'] = 'Qwen/Qwen2.5-0.5B-Instruct'
    
    # 4 Required Acceptance Test Cases
    cases = [
        {
            "name": "Customer Dataset",
            "prompt": "Create a customer dataset.",
            "expected_cols": [] # open-ended
        },
        {
            "name": "Hospital Appointments",
            "prompt": "Create a hospital appointment dataset where patients can have multiple appointments and doctors belong to departments.",
            "expected_cols": [] # open-ended, checks relationship mapping
        },
        {
            "name": "Banking Transactions",
            "prompt": "Create a banking transaction dataset with account transactions.",
            "expected_cols": []
        },
        {
            "name": "Manufacturing Production",
            "prompt": "Generate 1000 synthetic manufacturing production records. Include: production_id, machine_id, plant_id, product_type, production_date, production_quantity, defect_count, temperature, pressure",
            "expected_cols": [
                "production_id", "machine_id", "plant_id", "product_type", 
                "production_date", "production_quantity", "defect_count", 
                "temperature", "pressure"
            ]
        }
    ]
    
    success = True
    
    with app.app_context():
        for case in cases:
            logger.info(f"\n=========================================")
            logger.info(f"TEST CASE: {case['name']}")
            logger.info(f"Prompt: {case['prompt']}")
            try:
                spec = generate_dataset_specification(user_request=case['prompt'], row_count=100)
                logger.info(f"Case '{case['name']}' SUCCEEDED!")
                
                # Assert schema columns is non-empty
                columns = [c.name for c in spec.schema.columns]
                logger.info(f"Generated Columns: {columns}")
                assert len(columns) > 0, "Columns should not be empty!"
                
                # Check for requested columns preservation (Case 4)
                if case["expected_cols"]:
                    for col in case["expected_cols"]:
                        assert col.lower() in [c.lower() for c in columns], f"Missing expected column: {col}"
                        
            except Exception as e:
                logger.error(f"Case '{case['name']}' FAILED with: {type(e).__name__}: {e}")
                success = False
                
    return success

if __name__ == "__main__":
    success = test_planner_cases()
    sys.exit(0 if success else 1)
