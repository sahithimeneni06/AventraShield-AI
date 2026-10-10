import sys
import os

# Add backend to path so imports work
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from text_to_synthetic.planner_normalizer import normalize_planner_output
from text_to_synthetic.models import DatasetSpecification

def test_complete_planner_json():
    data = {
        "understanding": {
            "dataset_type": "Structured",
            "domain": "Hospital",
            "description": "Hospital patient visits",
            "entities": ["patient", "visit"],
            "requirements": ["privacy-preserving"]
        },
        "schema": {
            "columns": [
                {
                    "name": "visit_id",
                    "semantic_type": "identifier",
                    "description": "Unique visit ID",
                    "nullable": False,
                    "categories": []
                },
                {
                    "name": "patient_name",
                    "semantic_type": "text",
                    "description": "Name of patient",
                    "nullable": True,
                    "categories": None
                }
            ]
        },
        "relationships": [
            {
                "source": "patient_id",
                "target": "patient_name",
                "type": "one-to-many",
                "description": "Patient name reference"
            }
        ],
        "constraints": [
            {
                "column": "age",
                "constraint_type": "range",
                "min_value": 0,
                "max_value": 120
            }
        ],
        "distributions": [
            {
                "column": "gender",
                "distribution_type": "categorical",
                "parameters": {"M": 0.5, "F": 0.5}
            }
        ]
    }
    
    res = normalize_planner_output(data)
    
    # Verify values
    assert res["understanding"]["domain"] == "Hospital"
    assert len(res["schema"]["columns"]) == 2
    assert res["schema"]["columns"][0]["name"] == "visit_id"
    assert res["schema"]["columns"][0]["semantic_type"] == "identifier"
    assert res["schema"]["columns"][1]["nullable"] is True
    assert len(res["relationships"]) == 1
    assert res["relationships"][0]["source"] == "patient_id"
    assert len(res["constraints"]) == 1
    assert len(res["distributions"]) == 1
    
    # Verify Pydantic validation passes
    spec = DatasetSpecification(**res)
    assert spec.understanding.domain == "Hospital"
    assert spec.schema.columns[0].name == "visit_id"

def test_missing_relationships():
    data = {
        "understanding": {"domain": "E-Commerce", "dataset_type": "Structured"},
        "schema": {"columns": [{"name": "product_id", "semantic_type": "identifier"}]},
        "constraints": [],
        "distributions": []
    }
    res = normalize_planner_output(data)
    assert "relationships" in res
    assert res["relationships"] == []
    
    spec = DatasetSpecification(**res)
    assert spec.relationships == []

def test_missing_constraints():
    data = {
        "understanding": {"domain": "E-Commerce", "dataset_type": "Structured"},
        "schema": {"columns": [{"name": "product_id", "semantic_type": "identifier"}]},
        "relationships": [],
        "distributions": []
    }
    res = normalize_planner_output(data)
    assert "constraints" in res
    assert res["constraints"] == []
    
    spec = DatasetSpecification(**res)
    assert spec.constraints == []

def test_missing_distributions():
    data = {
        "understanding": {"domain": "E-Commerce", "dataset_type": "Structured"},
        "schema": {"columns": [{"name": "product_id", "semantic_type": "identifier"}]},
        "relationships": [],
        "constraints": []
    }
    res = normalize_planner_output(data)
    assert "distributions" in res
    assert res["distributions"] == []
    
    spec = DatasetSpecification(**res)
    assert spec.distributions == []

def test_alternate_field_names():
    data = {
        "understanding": {"domain": "E-Commerce"},
        "schema": {
            "columns": [
                {
                    "field_name": "id",
                    "data_type": "str",
                    "required": True
                },
                {
                    "column_name": "price",
                    "datatype": "decimal",
                    "is_nullable": True
                }
            ]
        },
        "relations": [
            {
                "from": "user_id",
                "to": "order_id",
                "relationship_type": "one_to_many"
            }
        ],
        "rules": {
            "constraints": [
                {
                    "column": "price",
                    "type": "min_max",
                    "min": 0.0,
                    "max": 1000.0
                }
            ],
            "distributions": [
                {
                    "column": "category",
                    "dist_type": "enum",
                    "params": {"A": 0.3, "B": 0.7}
                }
            ]
        }
    }
    res = normalize_planner_output(data)
    
    # Check Column 1
    assert res["schema"]["columns"][0]["name"] == "id"
    # id suffix mapped str -> text -> identifier
    assert res["schema"]["columns"][0]["semantic_type"] == "identifier"
    assert res["schema"]["columns"][0]["nullable"] is False
    
    # Check Column 2
    assert res["schema"]["columns"][1]["name"] == "price"
    assert res["schema"]["columns"][1]["semantic_type"] == "float"
    assert res["schema"]["columns"][1]["nullable"] is True
    
    # Check Relationships
    assert len(res["relationships"]) == 1
    assert res["relationships"][0]["source"] == "user_id"
    assert res["relationships"][0]["target"] == "order_id"
    assert res["relationships"][0]["type"] == "one-to-many"
    
    # Check Constraints
    assert len(res["constraints"]) == 1
    assert res["constraints"][0]["column"] == "price"
    assert res["constraints"][0]["constraint_type"] == "range"
    assert res["constraints"][0]["min_value"] == 0.0
    assert res["constraints"][0]["max_value"] == 1000.0
    
    # Check Distributions
    assert len(res["distributions"]) == 1
    assert res["distributions"][0]["column"] == "category"
    assert res["distributions"][0]["distribution_type"] == "categorical"
    assert res["distributions"][0]["parameters"] == {"A": 0.3, "B": 0.7}
    
    # Verify Pydantic
    spec = DatasetSpecification(**res)
    assert spec.schema.columns[0].name == "id"
    assert spec.schema.columns[0].semantic_type == "identifier"
    assert spec.relationships[0].type == "one-to-many"
    assert spec.constraints[0].constraint_type == "range"
    assert spec.distributions[0].distribution_type == "categorical"

def test_nested_schema():
    # LLM returns a flat list of columns instead of schema: {columns: [...]}
    data = {
        "schema": [
            {"name": "col1", "semantic_type": "integer"},
            {"name": "col2", "semantic_type": "text"}
        ]
    }
    res = normalize_planner_output(data)
    assert isinstance(res["schema"], dict)
    assert "columns" in res["schema"]
    assert len(res["schema"]["columns"]) == 2
    assert res["schema"]["columns"][0]["name"] == "col1"
    
    # Verify Pydantic works
    spec = DatasetSpecification(**res)
    assert spec.schema.columns[0].semantic_type == "integer"

def test_empty_arrays():
    data = {
        "understanding": {},
        "schema": {"columns": []},
        "relationships": None,
        "constraints": None,
        "distributions": None
    }
    res = normalize_planner_output(data)
    assert res["relationships"] == []
    assert res["constraints"] == []
    assert res["distributions"] == []

def test_wrong_types():
    data = {
        "understanding": "not a dict",
        "schema": "not a dict",
        "relationships": "not a list",
        "constraints": "not a list",
        "distributions": "not a list"
    }
    res = normalize_planner_output(data)
    assert isinstance(res["understanding"], dict)
    assert isinstance(res["schema"], dict)
    assert res["relationships"] == []
    assert res["constraints"] == []
    assert res["distributions"] == []

def test_constraint_operator_mapping():
    data = {
        "constraints": [
            {
                "column": "age",
                "operator": ">=",
                "value": 18
            },
            {
                "column": "score",
                "operator": "lte",
                "value": 100
            },
            {
                "column": "status",
                "operator": "in",
                "value": ["active", "pending"]
            }
        ]
    }
    res = normalize_planner_output(data)
    
    c1 = res["constraints"][0]
    assert c1["min_value"] == 18
    assert c1["constraint_type"] == "range"
    
    c2 = res["constraints"][1]
    assert c2["max_value"] == 100
    assert c2["constraint_type"] == "range"
    
    c3 = res["constraints"][2]
    assert c3["allowed_values"] == ["active", "pending"]
    assert c3["constraint_type"] == "range"  # Default clean constraint_type
def test_dict_entities_and_requirements():
    data = {
        "understanding": {
            "entities": [
                {"name": "Employee", "semantic_type": "person"},
                "SimpleStringEntity"
            ],
            "requirements": [
                {
                    "entity": "Employee",
                    "required_columns": ["id", "name"]
                },
                "SimpleStringRequirement"
            ]
        }
    }
    res = normalize_planner_output(data)
    u = res["understanding"]
    assert u["entities"] == ["Employee", "SimpleStringEntity"]
    assert u["requirements"] == ["Required columns for Employee: id, name", "SimpleStringRequirement"]

if __name__ == "__main__":
    test_complete_planner_json()
    test_missing_relationships()
    test_missing_constraints()
    test_missing_distributions()
    test_alternate_field_names()
    test_nested_schema()
    test_empty_arrays()
    test_wrong_types()
    test_constraint_operator_mapping()
    test_dict_entities_and_requirements()
    print("ALL PLANNER NORMALIZER TESTS PASSED")
