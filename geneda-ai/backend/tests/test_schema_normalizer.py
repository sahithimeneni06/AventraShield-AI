import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from text_to_synthetic.schema_normalizer import normalize_column_name, normalize_schema
from text_to_synthetic.models import DatasetSpecification, DatasetSchema, ColumnSpec, UnderstandingSpec

def test_normalize_column_name():
    # Casing normalization
    assert normalize_column_name("RiskLevel") == "risk_level"
    assert normalize_column_name("riskLevel") == "risk_level"
    assert normalize_column_name("Risk-Level") == "risk_level"
    assert normalize_column_name("Risk Level") == "risk_level"
    assert normalize_column_name("RISK_LEVEL") == "risk_level"
    
    # Semantic Synonyms
    assert normalize_column_name("CustomerID") == "customer_id"
    assert normalize_column_name("customerId") == "customer_id"
    assert normalize_column_name("PurchaseDate") == "purchase_date"
    assert normalize_column_name("DeliveryTime") == "delivery_time"

def test_normalize_schema():
    raw_spec = DatasetSpecification(
        understanding=UnderstandingSpec(domain="banking", entities=[]),
        schema=DatasetSchema(columns=[
            ColumnSpec(name="CustomerID", semantic_type="identifier", data_type="string"),
            ColumnSpec(name="RiskLevel", semantic_type="categorical", data_type="string"),
            ColumnSpec(name="TransactionDate", semantic_type="datetime", data_type="datetime")
        ]),
        relationships=[
            {"source": "CustomerID", "target": "TransactionDate", "type": "one_to_many"}
        ],
        constraints=[
            {"type": "unique", "column": "CustomerID"},
            {"type": "check", "key": ["CustomerID", "RiskLevel"]}
        ],
        distributions=[
            {"column": "RiskLevel", "type": "categorical", "distribution_type": "categorical"}
        ]
    )
    
    norm_spec, col_map = normalize_schema(raw_spec)
    
    # Check Columns
    cols = [c.name for c in norm_spec.schema.columns]
    assert cols == ["customer_id", "risk_level", "transaction_date"]
    
    # Check original_name tracking
    assert norm_spec.schema.columns[1].original_name == "RiskLevel"
    
    # Check Relationships
    assert norm_spec.relationships[0].source == "customer_id"
    assert norm_spec.relationships[0].target == "transaction_date"
    
    # Check Constraints
    assert norm_spec.constraints[0].column == "customer_id"
    assert norm_spec.constraints[1].key == ["customer_id", "risk_level"]
    
    # Check Distributions
    assert norm_spec.distributions[0].column == "risk_level"
    
    # Check Col Map (Backwards)
    assert col_map["customer_id"] == "CustomerID"
    assert col_map["risk_level"] == "RiskLevel"

if __name__ == "__main__":
    test_normalize_column_name()
    test_normalize_schema()
    print("ALL TESTS PASSED")
