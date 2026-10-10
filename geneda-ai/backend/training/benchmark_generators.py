import os
import sys
import pandas as pd
import numpy as np
import json
import logging
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from text_to_synthetic.profiler import ReferenceProfiler
from text_to_synthetic.evaluator import FidelityEvaluator
from text_to_synthetic.generators.sdv_generator import get_sdv_generators
from text_to_synthetic.generators.great_generator import GReaTCandidate

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

def generate_realistic_ecommerce():
    np.random.seed(42)
    n = 1000
    df = pd.DataFrame({
        "order_id": [f"ORD-{i}" for i in range(n)],
        "customer_id": [f"CUS-{np.random.randint(100, 300)}" for _ in range(n)],
        "product_category": np.random.choice(["Electronics", "Clothing", "Home", "Books"], size=n, p=[0.4, 0.3, 0.2, 0.1]),
        "quantity": np.random.poisson(lam=1.5, size=n) + 1,
        "unit_price": np.random.lognormal(mean=3.5, sigma=1.0, size=n).round(2),
        "order_date": pd.date_range(start="2023-01-01", periods=n, freq="H").astype(str),
        "status": np.random.choice(["Completed", "Cancelled", "Pending"], size=n, p=[0.75, 0.15, 0.10]),
    })
    # Relationship
    df["total_price"] = df["quantity"] * df["unit_price"]
    return "E-Commerce", df

def generate_realistic_banking():
    np.random.seed(43)
    n = 1000
    df = pd.DataFrame({
        "transaction_id": [f"TXN-{i}" for i in range(n)],
        "account_id": [f"ACC-{np.random.randint(10, 50)}" for _ in range(n)],
        "transaction_type": np.random.choice(["Credit", "Debit", "Transfer", "Fee"], size=n, p=[0.3, 0.5, 0.15, 0.05]),
        "amount": np.random.lognormal(mean=4.0, sigma=1.5, size=n).round(2),
        "transaction_time": pd.date_range(start="2023-05-01", periods=n, freq="15T").astype(str),
        "is_fraud": np.random.choice([0, 1], size=n, p=[0.98, 0.02]),
    })
    # Add outlier relationship
    fraud_mask = df["is_fraud"] == 1
    df.loc[fraud_mask, "amount"] = df.loc[fraud_mask, "amount"] * 5
    return "Banking", df

def generate_realistic_healthcare():
    np.random.seed(44)
    n = 1000
    df = pd.DataFrame({
        "patient_id": [f"PAT-{np.random.randint(100, 500)}" for _ in range(n)],
        "age": np.random.normal(loc=55, scale=15, size=n).clip(0, 100).astype(int),
        "gender": np.random.choice(["M", "F"], size=n),
        "department": np.random.choice(["Cardiology", "Neurology", "Orthopedics", "General"], size=n, p=[0.2, 0.1, 0.15, 0.55]),
        "admission_date": pd.date_range(start="2022-01-01", periods=n, freq="4H").astype(str),
        "length_of_stay": np.random.poisson(lam=4.0, size=n) + 1,
        "status": np.random.choice(["Discharged", "Admitted", "Transferred"], size=n, p=[0.8, 0.15, 0.05]),
    })
    # Missingness logic
    mask = np.random.rand(n) < 0.1
    df.loc[mask, "length_of_stay"] = np.nan
    return "Healthcare", df

def run_benchmark():
    datasets = [
        generate_realistic_ecommerce(),
        generate_realistic_banking(),
        generate_realistic_healthcare()
    ]
    
    reports = []
    
    for domain, df in datasets:
        print(f"\n{'='*50}\nEvaluating Domain: {domain}\n{'='*50}")
        profile = ReferenceProfiler.profile(df)
        
        candidates = get_sdv_generators(include_deep=False)
        # candidates.append(GReaTCandidate()) # Removed for speed/memory in quick acceptance run
        
        for c in candidates:
            import time
            print(f"\n--- Running {c.name} on {domain} ---")
            report = {
                "dataset": domain,
                "domain": domain,
                "rows": len(df),
                "columns": len(df.columns),
                "generator": c.name,
                "error": None
            }
            try:
                t0 = time.time()
                c.fit(df, profile)
                report["fit_time"] = time.time() - t0
                
                t1 = time.time()
                syn_df = c.generate(500)
                report["generation_time"] = time.time() - t1
                
                metrics = FidelityEvaluator.evaluate(syn_df, df)
                report.update(metrics)
                report["release_status"] = "PASS" if metrics.get("release_eligible") else "FAIL"
                print(f"Overall Fidelity: {metrics.get('overall_score')}")
                
            except Exception as e:
                report["error"] = str(e)
                report["release_status"] = "FAIL"
                print(f"Failed {c.name}: {e}")
            finally:
                c.unload()
                
            reports.append(report)
            
    # Save reports
    os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'reports'), exist_ok=True)
    csv_path = os.path.join(os.path.dirname(__file__), '..', 'reports', 'high_fidelity_benchmark.csv')
    json_path = os.path.join(os.path.dirname(__file__), '..', 'reports', 'high_fidelity_benchmark.json')
    
    res_df = pd.DataFrame(reports)
    res_df.to_csv(csv_path, index=False)
    with open(json_path, 'w') as f:
        json.dump(reports, f, indent=2)
        
    print(f"\nBenchmarks saved to {csv_path}")

if __name__ == "__main__":
    run_benchmark()
