import requests
import json

BASE_URL = 'http://127.0.0.1:5000/api'

with open('test_state.json', 'r') as f:
    state = json.load(f)
project_id = state['project_id']
job_id = state['job_id']

print("\n=========================================")
print("After Restart:")
res = requests.get(f"{BASE_URL}/projects/{project_id}")
print(f"GET /api/projects/{project_id} -> {res.status_code}")

res = requests.get(f"{BASE_URL}/jobs/{job_id}")
print(f"GET /api/jobs/{job_id} -> {res.status_code}")

print("\n=========================================")
print("FLASK ROUTE TABLE:")
try:
    res = requests.get(f"{BASE_URL}/debug/routes")
    for r in res.json().get("routes", []):
        print(r)
except:
    pass
