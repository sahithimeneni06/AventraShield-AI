from flask import Blueprint, redirect, url_for
from .project_routes import get_final_project_data, download_final_dataset

report_bp = Blueprint('report_bp', __name__)

# Endpoints are unified in project_bp. Aliases retained for backwards-compatibility.
@report_bp.route('/<project_id>/report/final', methods=['GET'])
def get_final_report_alias(project_id):
    return get_final_project_data(project_id)

