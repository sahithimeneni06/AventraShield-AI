import sys
import os

# Ensure backend root is in PYTHONPATH
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from text_to_synthetic.planner import plan_dataset
from text_to_synthetic.planner_parser import (
    PlannerEmptyOutputError,
    PlannerJsonParseError,
    PlannerJsonTruncatedError,
    PlannerSchemaInvalidError,
    PlannerInferenceError
)

PROMPTS = [
    {
        "name": "TEST A (Employee)",
        "prompt": "Create a realistic employee dataset for a large company. Employees work in different departments, have different levels of experience and compensation, and their performance should vary naturally."
    },
    {
        "name": "TEST B (Hospital)",
        "prompt": "Create a realistic hospital appointment dataset. Patients can visit multiple times, doctors can treat many patients, and doctors belong to medical departments."
    },
    {
        "name": "TEST C (Banking)",
        "prompt": "Create a realistic banking transaction dataset. Customers can perform many transactions over time and transaction risk should depend on transaction characteristics."
    }
]

def main():
    print("Starting Standalone Planner Tests...\n")
    
    for test in PROMPTS:
        print(f"================ {test['name']} ================")
        try:
            specification = plan_dataset(test['prompt'], row_count=100)
            print(f"\n{test['name']} PASSED")
            print("MODEL LOAD: PASS")
            print("INFERENCE: PASS")
            print("JSON EXTRACTION: PASS")
            print("SCHEMA VALIDATION: PASS\n")
        except Exception as e:
            print(f"\n{test['name']} FAILED")
            print(f"Exception: {type(e).__name__}")
            print(f"Details: {str(e)}\n")
            sys.exit(1)
            
    print("ALL TESTS PASSED: MODEL LOAD, INFERENCE, JSON EXTRACTION, SCHEMA VALIDATION.")

if __name__ == "__main__":
    main()
