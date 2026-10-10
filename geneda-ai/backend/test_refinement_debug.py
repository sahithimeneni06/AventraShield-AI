import requests
import time
import json
import os


BASE_URL = 'http://127.0.0.1:5000/api'

with open('test_state.json', 'r') as f:
    state = json.load(f)

project_id = state['project_id']
print(f"USING PROJECT ID: {project_id}")

print("\n=========================================")
print("EVALUATING QUALITY AND PRIVACY")
requests.post(f"{BASE_URL}/projects/{project_id}/quality")
requests.post(f"{BASE_URL}/projects/{project_id}/privacy")

print("\n=========================================")
print("STARTING REFINEMENT")
res = requests.post(f"{BASE_URL}/projects/{project_id}/refinement/start")
print("Response:", res.status_code, res.text)
try:
    job_id = res.json()['data']['job_id']
except:
    job_id = None

if job_id:
    print(f"REFINEMENT JOB CREATED: {job_id}")

    while True:
        res = requests.get(f"{BASE_URL}/jobs/{job_id}")
        if res.status_code != 200:
            print("Failed to get job status:", res.text)
            break
            
        job_state = res.json()['data']
        print(f"Status: {job_state['status']} ({job_state.get('progress', 0)}%)")
        if job_state['status'] in ['completed', 'failed']:
            break
        time.sleep(1)

    print("\n=========================================")
    print("INSPECTING JOB RECORD JSON")
    target_dir = os.path.abspath(f"data/projects/{project_id}/jobs")
    job_path = os.path.join(target_dir, job_id + '.json')
    if os.path.exists(job_path):
        with open(job_path, 'r') as f:
            print(json.dumps(json.load(f), indent=2))
    else:
        print("Job JSON not found.")
