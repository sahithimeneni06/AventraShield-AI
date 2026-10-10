import requests
import time
import os
import json

BASE_URL = 'http://127.0.0.1:5000/api'

print("=========================================")
print("1. CREATE PROJECT")

with open('dummy2.csv', 'w') as f:
    f.write("user_id,city,age,favorite_color\n1,Seattle,25,blue\n2,Portland,30,green\n3,Austin,40,red\n4,New York,35,blue\n5,Chicago,28,green\n6,Denver,45,red\n7,Seattle,22,blue\n8,Portland,31,green\n9,Austin,42,red\n10,New York,36,blue")

with open('dummy2.csv', 'rb') as f:
    res = requests.post(f"{BASE_URL}/datasets/upload", files={'file': f})

data = res.json()
project_id = data['data']['project_id']
print(f"FRESH PROJECT CREATED: {project_id}")

res = requests.get(f"{BASE_URL}/projects/{project_id}")
print(f"GET /api/projects/{project_id} -> {res.status_code}")

print(f"\n=========================================")
print(f"START GENERATION")
res = requests.post(f"{BASE_URL}/projects/{project_id}/generate", json={"rows": 10})
job_id = res.json()['data']['job_id']
print(f"FRESH JOB CREATED: {job_id}")

while True:
    res = requests.get(f"{BASE_URL}/jobs/{job_id}")
    print(f"GET /api/jobs/{job_id} -> {res.status_code}")
    job_state = res.json()['data']
    print(f"Status: {job_state['status']} ({job_state.get('progress', 0)}%)")
    if job_state['status'] in ['completed', 'failed']:
        break
    time.sleep(1)

print("\n=========================================")
print("VERIFY PATHS")
target_dir = os.path.abspath(f"data/projects/{project_id}")
print(f"project.json path: {os.path.join(target_dir, 'project.json')}")
print(f"job.json path: {os.path.join(target_dir, 'jobs', job_id + '.json')}")

with open('test_state.json', 'w') as f:
    json.dump({'project_id': project_id, 'job_id': job_id}, f)
