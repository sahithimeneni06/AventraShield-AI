from planner_normalizer import normalize_planner_output

data = {
  "dataset_name": "e_commerce_customer_orders",
  "columns": [
    {
      "name": "order_id",
      "semantic_type": "object",
      "data_type": "string"
    }
  ],
  "relationships": [],
  "constraints": {},
  "distributions": []
}

res = normalize_planner_output(data)
print(res)
