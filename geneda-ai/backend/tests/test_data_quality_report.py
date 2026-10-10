import os
import sys
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quality.data_quality_report import DataQualityGenerator, make_quality_decision
from text_to_synthetic.models import DatasetSpecification, DatasetSchema, ColumnSpec, UnderstandingSpec

def test_quality_report():
    schema = DatasetSchema(
        columns=[
            ColumnSpec(name="customer_id", semantic_type="identifier", data_type="string", is_entity_key=True),
            ColumnSpec(name="price", semantic_type="float", data_type="float"),
            ColumnSpec(name="category", semantic_type="categorical", data_type="string")
        ]
    )
    spec = DatasetSpecification(schema=schema, constraints=[], understanding=UnderstandingSpec(domain="ecommerce", entities=[]))
    
    # Reference
    ref_df = pd.DataFrame({
        "customer_id": ["C1", "C2", "C3", "C1", "C2"],
        "price": [10.0, 20.0, 30.0, 10.5, 20.5],
        "category": ["A", "B", "C", "A", "B"]
    })
    
    # 1. Perfect Synthetic Data
    syn_df = ref_df.copy()
    report1 = DataQualityGenerator.generate(ref_df, syn_df, spec)
    decision1 = make_quality_decision(report1, privacy_score=1.0)
    
    # TVD should be ~0, KS should be ~0
    assert report1.columns["price"].ks_statistic == 0.0
    assert report1.columns["category"].tvd == 0.0
    assert decision1.distribution_passed == True
    
    # 2. Broken Synthetic Data (Constant values)
    syn_df_broken = pd.DataFrame({
        "customer_id": ["C1", "C2", "C3", "C4", "C5"], # 100% unique -> entity failure
        "price": [10.0, 10.0, 10.0, 10.0, 10.0], # Constant
        "category": ["A", "A", "A", "A", "A"] # Constant
    })
    
    report2 = DataQualityGenerator.generate(ref_df, syn_df_broken, spec)
    decision2 = make_quality_decision(report2, privacy_score=1.0)
    
    assert report2.columns["price"].is_constant_synthetic == True
    assert report2.columns["category"].tvd > 0.0
    assert decision2.distribution_passed == False
    
    print("ALL TESTS PASSED")

if __name__ == "__main__":
    test_quality_report()
