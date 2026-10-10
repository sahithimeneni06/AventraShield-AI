import os
import json
import uuid
import threading
from flask import current_app

_metadata_lock = threading.Lock()

def create_project_structure(project_id=None):
    if not project_id:
        project_id = str(uuid.uuid4())
        
    base_dir = current_app.config['DATA_DIR']
    project_dir = os.path.join(base_dir, project_id)
    
    dirs_to_create = [
        'input',
        'processed',
        'synthetic',
        'reports',
        'refinement',
        'final',
        'jobs'
    ]
    
    for d in dirs_to_create:
        os.makedirs(os.path.join(project_dir, d), exist_ok=True)
        
    metadata_path = os.path.join(project_dir, 'project.json')
    with _metadata_lock:
        if not os.path.exists(metadata_path):
            with open(metadata_path, 'w') as f:
                json.dump({
                    "project_id": project_id,
                    "state": "INITIALIZED"
                }, f, indent=2)
                
    return project_id

def update_project_state(project_id, state):
    base_dir = current_app.config['DATA_DIR']
    metadata_path = os.path.join(base_dir, project_id, 'project.json')
    
    with _metadata_lock:
        if os.path.exists(metadata_path):
            try:
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
            except json.JSONDecodeError:
                metadata = {"project_id": project_id}
                
            metadata['state'] = state
            
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)

def get_project_metadata(project_id):
    base_dir = current_app.config['DATA_DIR']
    metadata_path = os.path.join(base_dir, project_id, 'project.json')
    
    with _metadata_lock:
        if os.path.exists(metadata_path):
            try:
                with open(metadata_path, 'r') as f:
                    return json.load(f)
            except json.JSONDecodeError:
                return None
    return None

def get_all_projects():
    base_dir = current_app.config['DATA_DIR']
    projects = []
    
    if os.path.exists(base_dir):
        with _metadata_lock:
            for pid in os.listdir(base_dir):
                metadata_path = os.path.join(base_dir, pid, 'project.json')
                if os.path.exists(metadata_path):
                    try:
                        with open(metadata_path, 'r') as f:
                            metadata = json.load(f)
                            projects.append(metadata)
                    except json.JSONDecodeError:
                        continue
                        
    # Sort by creation time (optional, we'll sort by project_id string for now or frontend sorts)
    return projects

def update_job_status(project_id, job_id, status, progress, message=None, error=None, job_type="unknown", stage=None):
    base_dir = current_app.config['DATA_DIR']
    job_dir = os.path.join(base_dir, project_id, 'jobs')
    os.makedirs(job_dir, exist_ok=True)
    job_path = os.path.join(job_dir, f'{job_id}.json')
    
    with _metadata_lock:
        if os.path.exists(job_path):
            try:
                with open(job_path, 'r') as f:
                    job_data = json.load(f)
            except json.JSONDecodeError:
                job_data = {"job_id": job_id, "project_id": project_id, "type": job_type}
        else:
            job_data = {"job_id": job_id, "project_id": project_id, "type": job_type}
            
        job_data['status'] = status
        job_data['progress'] = progress
        if message is not None: job_data['message'] = message
        if error is not None: job_data['error'] = error
        if stage is not None: job_data['stage'] = stage
        
        with open(job_path, 'w') as f:
            json.dump(job_data, f, indent=2)

def get_job_by_id(job_id):
    base_dir = current_app.config['DATA_DIR']
    if os.path.exists(base_dir):
        with _metadata_lock:
            for pid in os.listdir(base_dir):
                job_path = os.path.join(base_dir, pid, 'jobs', f'{job_id}.json')
                if os.path.exists(job_path):
                    try:
                        with open(job_path, 'r') as f:
                            return json.load(f)
                    except json.JSONDecodeError:
                        continue
    return None
