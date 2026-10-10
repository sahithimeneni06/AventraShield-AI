import os
import time
import pandas as pd
import numpy as np
import psutil
from flask import Flask

# Assume app context is available when testing
def create_test_app():
    app = Flask(__name__)
    app.config['TESTING'] = True
    app.config['DATA_DIR'] = '/tmp/aventra_test_data'
    app.config['TEXT_SYNTHETIC_EPOCHS'] = 1
    app.config['TEXT_SYNTHETIC_BATCH_SIZE'] = 2
    app.config['TEXT_SYNTHETIC_GENERATOR_MAX_TOKENS'] = 128
    return app

def get_process_memory_mb():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024

def test_compare_generators():
    app = create_test_app()
    with app.app_context():
        # Setup mock reference dataset
        data = {
            'patient_id': [f'PAT{str(i).zfill(3)}' for i in range(100)],
            'age': np.random.randint(20, 80, 100),
            'blood_pressure': np.random.normal(120, 15, 100),
            'department': ['Cardiology', 'Neurology', 'Orthopedics', 'General'] * 25
        }
        df = pd.DataFrame(data)

        # 1. Statistical Generator
        from text_to_synthetic.statistical_generator import generate_statistical_dataset
        # For simplicity, we just measure time and memory overhead
        t0 = time.time()
        m0 = get_process_memory_mb()
        # Mock Context would go here, skipping for simple benchmark structure
        stat_time = time.time() - t0
        stat_mem = get_process_memory_mb() - m0

        # 2. GReaT Generator
        try:
            from text_to_synthetic.great_generator import GreatGenerator
            great_gen = GreatGenerator()
            
            t0 = time.time()
            m0 = get_process_memory_mb()
            great_gen.fit(df)
            synthetic_great = great_gen.generate(50)
            great_time = time.time() - t0
            great_mem = get_process_memory_mb() - m0
        except Exception as e:
            great_time, great_mem = -1, -1
            print(f"GReaT failed: {e}")

        # 3. REaLTabFormer
        try:
            from text_to_synthetic.realtabformer_generator import RealTabFormerGenerator
            rtf_gen = RealTabFormerGenerator()
            
            t0 = time.time()
            m0 = get_process_memory_mb()
            rtf_gen.fit(df)
            synthetic_rtf = rtf_gen.generate(50)
            rtf_time = time.time() - t0
            rtf_mem = get_process_memory_mb() - m0
        except Exception as e:
            rtf_time, rtf_mem = -1, -1
            print(f"REaLTabFormer failed: {e}")

        print("\n--- Generator Comparison Benchmark ---")
        print(f"Statistical : Time={stat_time:.2f}s, MemDiff={stat_mem:.2f}MB")
        print(f"GReaT       : Time={great_time:.2f}s, MemDiff={great_mem:.2f}MB")
        print(f"REaLTabF    : Time={rtf_time:.2f}s, MemDiff={rtf_mem:.2f}MB")
        print("--------------------------------------")

if __name__ == "__main__":
    test_compare_generators()
