import os
import json
import pandas as pd
from flask import current_app
from .project_service import update_project_state, get_project_metadata
from .dataset_service import get_project_dataset
from geneda.profiling.analyzer import generate_dataset_summary

def run_profiling(project_id):
    df = get_project_dataset(project_id)
    if df is None:
        raise ValueError("Project dataset not found")
        
    summary = generate_dataset_summary(df)
    
    # Save the report
    base_dir = current_app.config['DATA_DIR']
    report_path = os.path.join(base_dir, project_id, 'reports', 'profiling_report.json')
    
    with open(report_path, 'w') as f:
        json.dump(summary, f, indent=2)
        
    update_project_state(project_id, "PROFILED")
    
    return summary

def get_profiling_report(project_id):
    base_dir = current_app.config['DATA_DIR']
    report_path = os.path.join(base_dir, project_id, 'reports', 'profiling_report.json')
    if os.path.exists(report_path):
        with open(report_path, 'r') as f:
            return json.load(f)
    return None
