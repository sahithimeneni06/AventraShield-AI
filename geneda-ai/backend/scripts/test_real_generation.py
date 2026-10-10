import os
import sys
import uuid
import pandas as pd
import numpy as np
import requests

def create_mock_ecommerce_reference(dataset_id="mock_ecommerce_dataset"):
    # Create an e-commerce dataset with a highly specific skewed distribution
    base_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
    
    dataset_dir = os.path.join(base_dir, dataset_id, 'data')
    os.makedirs(dataset_dir, exist_ok=True)
    
    # Generate 500 rows
    np.random.seed(42)
    categories = np.random.choice(["A", "B", "C"], size=500, p=[0.1, 0.2, 0.7])
    payment = np.random.choice(["UPI", "Card", "Cash"], size=500, p=[0.6, 0.3, 0.1])
    quantities = np.random.choice([1, 2, 3, 4], size=500, p=[0.8, 0.1, 0.05, 0.05])
    prices = np.random.uniform(10.0, 50.0, size=500)
    
    df = pd.DataFrame({
        "order_id": [f"ORD-{i:04d}" for i in range(500)],
        "category": categories,
        "payment_method": payment,
        "quantity": quantities,
        "unit_price": prices
    })
    
    csv_path = os.path.join(dataset_dir, 'original.csv')
    df.to_csv(csv_path, index=False)
    print(f"Created reference dataset at {csv_path}")
    return dataset_id

def main():
    dataset_id = create_mock_ecommerce_reference()
    
    import requests
    print("Starting Text-to-Synthetic Pipeline bypass test via API...")
    print("="*60)
    
    prompt = "Create an e-commerce dataset of orders with their categories, payments, quantities, and prices."
    row_count = 100
    
    payload = {
        "prompt": prompt,
        "row_count": row_count,
        "reference_dataset_id": dataset_id
    }
    
    try:
        resp = requests.post("http://localhost:5000/api/text-to-synthetic/start", json=payload)
        print(f"API Response: {resp.status_code}")
        print(resp.json())
        
        job_id = resp.json().get("job_id")
        print(f"Job started with ID: {job_id}")
        print("="*60)
        
    except Exception as e:
        print("="*60)
        print(f"API REQUEST FAILED: {e}")

if __name__ == "__main__":
    main()
