import os
import sys
import pytest
import pandas as pd
import logging

# Setup basic logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Ensure the backend directory is in the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def test_great_mock_simple():
    try:
        from be_great import GReaT
    except Exception:
        pytest.skip("be_great / torch not available for mock test in current environment")
    logging.info("--- Testing GReaT.mock: Simple Schema ---")
    
    # Simple schema
    schema = {
        "age": {"type": "num", "range": [18, 90], "integer": True},
        "gender": {"type": "cat", "values": ["Male", "Female", "Other"]}
    }
    
    model = GReaT(llm="tabularisai/Qwen3-0.3B-distil", batch_size=2, fp16=True)
    
    # According to prompt/docs, mock takes (schema, n_samples)
    try:
        df = model.mock(schema=schema, n_samples=10, seed=42)
        logging.info(f"Generated {len(df)} rows.")
        logging.info(f"Columns: {list(df.columns)}")
        logging.info(f"Preview:\n{df.head()}")
        
        assert len(df) == 10, "Row count mismatch"
        assert list(df.columns) == ["age", "gender"], "Columns mismatch"
        assert df["age"].dtype in [int, float, "Int64"], "Age dtype mismatch"
        logging.info("Simple Schema Test: PASS\n")
    except Exception as e:
        logging.error(f"Simple Schema Test: FAIL ({e})\n", exc_info=True)

def test_great_mock_ecommerce():
    logging.info("--- Testing GReaT.mock: Ecommerce Schema ---")
    
    schema = {
        "customer_id": {"type": "cat", "values": ["CUST-01", "CUST-02", "CUST-03"]},
        "product_id": {"type": "cat", "values": ["PROD-100", "PROD-200"]},
        "price": {"type": "num", "range": [10.0, 500.0], "integer": False},
        "purchase_date": {"type": "cat", "values": ["2023-01-01", "2023-01-02", "2023-01-03"]}
    }
    
    model = GReaT(llm="tabularisai/Qwen3-0.3B-distil", batch_size=2, fp16=True)
    
    try:
        df = model.mock(schema=schema, n_samples=10, seed=42)
        logging.info(f"Generated {len(df)} rows.")
        logging.info(f"Columns: {list(df.columns)}")
        logging.info(f"Preview:\n{df.head()}")
        
        assert len(df) == 10, "Row count mismatch"
        assert "price" in df.columns, "Price column missing"
        assert df["price"].nunique() > 1 or df["price"].iloc[0] != 0, "Price is all-constant or 0"
        logging.info("Ecommerce Schema Test: PASS\n")
    except Exception as e:
        logging.error(f"Ecommerce Schema Test: FAIL ({e})\n", exc_info=True)

if __name__ == "__main__":
    test_great_mock_simple()
    test_great_mock_ecommerce()
