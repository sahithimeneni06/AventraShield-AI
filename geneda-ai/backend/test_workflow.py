import requests
import time
import os
import json

BASE_URL = 'http://127.0.0.1:5000/api'

def run_test():
    print("=========================================")
    print("1. CREATE PROJECT")
    
    # Create a dummy CSV file
    with open('dummy.csv', 'w') as f:
        f.write("col1,col2\n1,2\n3,4")
        
    with open('dummy.csv', 'rb') as f:
        res = requests.post(f"{BASE_URL}/datasets/upload", files={'file': f})
        
    data = res.json()
    if not data.get('success'):
        print("Upload failed:", data)
        return
        
    project_id = data['data']['project_id']
    print(f"PROJECT CREATED:\n{project_id}")
    
    # Verify project lookup
    res = requests.get(f"{BASE_URL}/projects/{project_id}")
    print(f"GET /api/projects/{project_id} -> {res.status_code}")
    if res.status_code != 200:
        return
        
    # Helper to run job
    def run_job(endpoint, name):
        print(f"\n=========================================")
        print(f"START {name.upper()}")
        res = requests.post(f"{BASE_URL}/projects/{project_id}/{endpoint}", json={})
        if res.status_code not in [200, 202]:
            print(f"{name} start failed:", res.status_code, res.text)
            return False
            
        job_id = res.json()['data']['job_id']
        print(f"JOB CREATED:\n{job_id}")
        
        while True:
            res = requests.get(f"{BASE_URL}/jobs/{job_id}")
            print(f"GET /api/jobs/{job_id} -> {res.status_code}")
            if res.status_code != 200:
                print("Job lookup failed!")
                return False
                
            job_state = res.json()['data']
            print(f"Status: {job_state['status']} ({job_state.get('progress', 0)}%)")
            
            if job_state['status'] in ['completed', 'failed']:
                return job_state['status'] == 'completed'
                
            time.sleep(2)
            
    if not run_job("generate", "generation"): return
    if not run_job("privacy", "privacy"): return
    if not run_job("quality", "quality"): return
    if not run_job("refinement/start", "refinement"): return
    
    print("\n=========================================")
    print("10. PRINT THE FILESYSTEM")
    
    import subprocess
    
    target_dir = os.path.abspath(f"../backend/data/{project_id}")
    
    print(f"Looking at {target_dir}")
    if os.name == 'nt':
        os.system(f"tree /F \"{target_dir}\"")
    else:
        os.system(f"tree \"{target_dir}\"")

if __name__ == '__main__':
    run_test()
