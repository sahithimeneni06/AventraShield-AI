import requests
import time
import sys

BASE_URL = "http://127.0.0.1:5000/api"

def start_generation():
    print("Starting generation job...")
    payload = {
        "prompt": "Create a realistic banking transaction dataset. Customers can perform many transactions over time and transaction risk should depend on transaction characteristics.",
        "row_count": 1000,
        "seed": 42
    }
    resp = requests.post(f"{BASE_URL}/text-to-synthetic/start", json=payload)
    resp.raise_for_status()
    data = resp.json()["data"]
    print(f"Job created: Project={data['project_id']}, Job={data['job_id']}")
    return data['project_id'], data['job_id']

def poll_job(project_id, job_id):
    url = f"{BASE_URL}/jobs/{job_id}"
    while True:
        resp = requests.get(url)
        if resp.status_code != 200:
            print(f"Failed to get status: {resp.status_code}")
            time.sleep(2)
            continue
            
        data_body = resp.json().get("data", {})
        status = data_body.get("status")
        stage = data_body.get("stage", "")
        progress = data_body.get("progress", 0)
        error_code = data_body.get("error_code")
        error_message = data_body.get("error_message")
        
        print(f"[POLL] status={status} stage={stage} progress={progress}")
        
        if status == "completed" or status == "RELEASED":
            print("Job completed successfully!")
            break
        elif status == "failed":
            print(f"Job failed! Error: {error_code} - {error_message}")
            break
            
        time.sleep(3)

if __name__ == "__main__":
    try:
        project_id, job_id = start_generation()
        poll_job(project_id, job_id)
    except Exception as e:
        print(f"Error: {e}")
