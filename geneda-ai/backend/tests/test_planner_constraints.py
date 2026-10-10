
from text_to_synthetic.planner_parser import extract_planner_json, validate_planner_json

def test_unique_constraint():
    parsed = {
        "dataset_name": "Test",
        "columns": [{"name": "order_id", "semantic_type": "identifier", "data_type": "string"}],
        "constraints": [
            {
                "type": "unique",
                "key": ["order_id"]
            }
        ]
    }
    # This should pass without raising ValidationError
    spec = validate_planner_json(parsed)
    assert spec.constraints[0].type == "unique"
    assert spec.constraints[0].key == ["order_id"]

def test_composite_unique_constraint():
    parsed = {
        "dataset_name": "Test",
        "columns": [
            {"name": "order_id", "semantic_type": "identifier", "data_type": "string"},
            {"name": "product_id", "semantic_type": "identifier", "data_type": "string"}
        ],
        "constraints": [
            {
                "type": "unique",
                "key": ["order_id", "product_id"]
            }
        ]
    }
    spec = validate_planner_json(parsed)
    assert spec.constraints[0].type == "unique"
    assert spec.constraints[0].key == ["order_id", "product_id"]

def test_range_constraint():
    parsed = {
        "dataset_name": "Test",
        "columns": [{"name": "age", "semantic_type": "numeric", "data_type": "int"}],
        "constraints": [
            {
                "type": "range",
                "column": "age",
                "minimum": 18,
                "maximum": 90
            }
        ]
    }
    spec = validate_planner_json(parsed)
    assert spec.constraints[0].type == "range"
    assert spec.constraints[0].column == "age"
    assert spec.constraints[0].minimum == 18
    assert spec.constraints[0].maximum == 90

def test_one_to_one_relationship():
    parsed = {
        "dataset_name": "Test",
        "columns": [
            {"name": "account_id", "semantic_type": "identifier", "data_type": "string"},
            {"name": "customer_id", "semantic_type": "identifier", "data_type": "string"}
        ],
        "relationships": [
            {
                "type": "one_to_one",
                "key": "account_id",
                "key_to": "customer_id"
            }
        ]
    }
    spec = validate_planner_json(parsed)
    assert spec.relationships[0].type == "one_to_one"
    assert spec.relationships[0].key == "account_id"
    assert spec.relationships[0].key_to == "customer_id"

def test_one_to_many_relationship():
    parsed = {
        "dataset_name": "Test",
        "columns": [
            {"name": "customer_id", "semantic_type": "identifier", "data_type": "string"},
            {"name": "order_id", "semantic_type": "identifier", "data_type": "string"}
        ],
        "relationships": [
            {
                "type": "one_to_many",
                "key": "customer_id",
                "key_to": "order_id"
            }
        ]
    }
    spec = validate_planner_json(parsed)
    assert spec.relationships[0].type == "one_to_many"
    assert spec.relationships[0].key == "customer_id"
    assert spec.relationships[0].type == "one_to_many"
    assert spec.relationships[0].key == "customer_id"
    assert spec.relationships[0].key_to == "order_id"

if __name__ == "__main__":
    test_unique_constraint()
    test_composite_unique_constraint()
    test_range_constraint()
    test_one_to_one_relationship()
    test_one_to_many_relationship()
    print("All tests passed!")
