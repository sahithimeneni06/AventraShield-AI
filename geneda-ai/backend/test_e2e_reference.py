import os
import sys
import pandas as pd
import logging
from flask import Flask

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from text_to_synthetic.pipeline import run_text_to_synthetic_pipeline

# Create dummy Flask app context for configuration
app = Flask(__name__)
app.config['DATA_DIR'] = os.path.abspath('data')
app.config['TEXT_SYNTHETIC_MIN_RELEASE_SCORE'] = 0.5
app.config['TEXT_SYNTHETIC_MAX_REFINEMENT_ITERATIONS'] = 0

def create_reference_data():
    # Simple classification dataset
    import numpy as np
    np.random.seed(42)
    n = 100
    age = np.random.randint(18, 70, n)
    balance = np.random.uniform(100, 10000, n)
    # Risk is 1 if age > 50 and balance < 2000, else 0 with some noise
    risk = ((age > 50) & (balance < 2000)).astype(int)
    # Add noise
    flip = np.random.random(n) < 0.1
    risk = np.abs(risk - flip)
    
    df = pd.DataFrame({
        'age': age,
        'balance': balance,
        'risk': risk
    })
    
    os.makedirs('data/ref_project/processed', exist_ok=True)
    df.to_csv('data/ref_project/processed/real_dataset.csv', index=False)
    return 'ref_project'

with app.app_context():
    try:
        ref_id = create_reference_data()
        
        prompt = "Create a high-fidelity synthetic version of this banking dataset. I want to predict risk based on age and balance."
        
        job_dir = 'data/test_job'
        os.makedirs(job_dir, exist_ok=True)
        
        df, result = run_text_to_synthetic_pipeline(
            user_request=prompt,
            row_count=50,
            reference_dataset_id=ref_id,
            job_dir=job_dir
        )
        
        logging.info("=========================================")
        logging.info("END-TO-END REFERENCE DATA BENCHMARK")
        logging.info(f"Selected Generator: {result.generator}")
        logging.info(f"Status: {result.status}")
        logging.info(f"Overall Quality: {result.validation_report.get('overall_score')}")
        logging.info(f"Target Info: {result.metadata.get('target_info')}")
        
        # Find ML utility
        best_cand = next((c for c in result.candidate_results if c.get("generator") == result.generator), None)
        if best_cand:
            logging.info(f"ML Utility Metrics: {best_cand.get('ml_utility_metrics')}")
        logging.info("=========================================")
        
    except Exception as e:
        logging.error(f"Pipeline failed: {e}", exc_info=True)
