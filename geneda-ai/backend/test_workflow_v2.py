import requests
import time
import os
import json
import subprocess
import signal

BASE_URL = 'http://127.0.0.1:5000/api'

def run_test():
    print("=========================================")
    print("1. CREATE PROJECT")
    
    # Create a generic dummy CSV file that is NOT appointments
    with open('dummy2.csv', 'w') as f:
        f.write("user_id,city,age,favorite_color\n1,Seattle,25,blue\n2,Portland,30,green\n3,Austin,40,red\n4,New York,35,blue\n5,Chicago,28,green\n6,Denver,45,red\n7,Seattle,22,blue\n8,Portland,31,green\n9,Austin,42,red\n10,New York,36,blue")
        
    with open('dummy2.csv', 'rb') as f:
        res = requests.post(f"{BASE_URL}/datasets/upload", files={'file': f})
        
    data = res.json()
    if not data.get('success'):
        print("Upload failed:", data)
        return
        
    project_id = data['data']['project_id']
    print(f"FRESH PROJECT CREATED: {project_id}")
    
    # Verify project lookup
    res = requests.get(f"{BASE_URL}/projects/{project_id}")
    print(f"GET /api/projects/{project_id} -> {res.status_code}")
    print(f"Project state: {res.json()}")
    if res.status_code != 200:
        return
        
    # Test generation job
    print(f"\n=========================================")
    print(f"START GENERATION")
    res = requests.post(f"{BASE_URL}/projects/{project_id}/generate", json={"rows": 10})
    if res.status_code not in [200, 202]:
        print(f"generation start failed:", res.status_code, res.text)
        return False
        
    job_id = res.json()['data']['job_id']
    print(f"FRESH JOB CREATED: {job_id}")
    
    while True:
        res = requests.get(f"{BASE_URL}/jobs/{job_id}")
        print(f"GET /api/jobs/{job_id} -> {res.status_code}")
        if res.status_code != 200:
            print("Job lookup failed!")
            return False
            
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

    print("\n=========================================")
    print("RESTART TEST (Simulation)")
    print("Wait 5 seconds... Please restart Flask now.")
    time.sleep(5)
    
    print("\nAfter Restart:")
    res = requests.get(f"{BASE_URL}/projects/{project_id}")
    print(f"GET /api/projects/{project_id} -> {res.status_code}")
    
    res = requests.get(f"{BASE_URL}/jobs/{job_id}")
    print(f"GET /api/jobs/{job_id} -> {res.status_code}")
    
    # Print Flask routes
    print("\n=========================================")
    print("FLASK ROUTE TABLE:")
    try:
        res = requests.get(f"{BASE_URL}/debug/routes")
        for r in res.json().get("routes", []):
            print(r)
    except:
        pass
    
    res = requests.get(f"{BASE_URL}/jobs/{job_id}")
    print(f"GET /api/jobs/{job_id} -> {res.status_code}")

if __name__ == '__main__':
    run_test()
