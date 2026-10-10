import os
import sys
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from text_to_synthetic.models import DatasetSpecification, ColumnSpec, DatasetSchema, GeneratorContext, UnderstandingSpec
from text_to_synthetic.statistical_generator import generate_statistical_dataset
from text_to_synthetic.validators import DataContractValidator

def test_ecommerce_generation():
    schema = DatasetSchema(
        columns=[
            ColumnSpec(name="customer_id", semantic_type="identifier", data_type="string", is_entity_key=True),
            ColumnSpec(name="product_id", semantic_type="identifier", data_type="string", is_entity_key=True),
            ColumnSpec(name="category", semantic_type="categorical", data_type="string", is_entity_feature=True),
            ColumnSpec(name="price", semantic_type="float", data_type="float", is_entity_feature=True),
            ColumnSpec(name="status", semantic_type="categorical", data_type="string"),
            ColumnSpec(name="return_reason", semantic_type="categorical", data_type="string"),
            ColumnSpec(name="quantity", semantic_type="integer", data_type="integer"),
            ColumnSpec(name="delivery_time", semantic_type="integer", data_type="integer"),
            ColumnSpec(name="purchase_date", semantic_type="datetime", data_type="string")
        ]
    )
    
    spec = DatasetSpecification(
        schema=schema,
        constraints=[],
        understanding=UnderstandingSpec(domain="ecommerce", entities=[])
    )
    
    from text_to_synthetic.models import GenerationPlan, RelationshipGraph, GenerationRules
    context = GeneratorContext(
        dataset_schema=schema,
        categorical_specs={},
        generation_plan=GenerationPlan(columns=[], total_rows=1000),
        runtime_config={},
        relationship_graph=RelationshipGraph(nodes=[], edges=[]),
        compiled_rules=GenerationRules(rules=[], sequence=[]),
        random_seed=42
    )
    
    rng = np.random.default_rng(42)
    df = generate_statistical_dataset(context, 1000, rng)
    
    # Assert basic generation
    assert len(df) == 1000
    
    # Assert cardinality
    assert df['customer_id'].nunique() < 1000
    assert df['product_id'].nunique() < 1000
    
    # Assert variance
    assert df['price'].nunique() > 1
    assert df['quantity'].nunique() > 1
    
    # Assert conditional delivery_time
    assert pd.api.types.is_numeric_dtype(df['delivery_time'])
    
    completed_mask = (df['status'] == 'Completed') | (df['status'] == 'Returned')
    assert df.loc[completed_mask, 'delivery_time'].notnull().any()
    
    # Assert conditional return_reason
    returned_mask = df['status'] == 'Returned'
    assert df.loc[returned_mask, 'return_reason'].notnull().any()
    
    # Validate through DataContractValidator
    DataContractValidator.validate(df, spec)
    
    print("ALL TESTS PASSED")

if __name__ == "__main__":
    test_ecommerce_generation()
