import os
import pandas as pd
import chardet
import logging
from werkzeug.utils import secure_filename
from flask import current_app
from .project_service import create_project_structure, update_project_state

SUPPORTED_EXTENSIONS = [".csv", ".xlsx", ".xls", ".json"]
MAX_FILE_SIZE_MB = 100

logger = logging.getLogger(__name__)

def validate_file(file_path):
    extension = os.path.splitext(file_path)[1].lower()
    logger.info(f"Validating extension: {extension}")
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported File Type: {extension}")
    
    file_size = os.path.getsize(file_path)
    size_mb = file_size / (1024 * 1024)
    logger.info(f"File size: {size_mb:.2f} MB")
    if size_mb > MAX_FILE_SIZE_MB:
        raise ValueError(f"File too large: {size_mb:.2f}MB (Max {MAX_FILE_SIZE_MB}MB)")
    
    return extension

def detect_encoding(file_path):
    with open(file_path, 'rb') as f:
        # Read the first 10000 bytes for encoding detection to be fast
        rawdata = f.read(10000)
    result = chardet.detect(rawdata)
    return result['encoding'] or 'utf-8'

def load_dataset(file_path):
    logger.info(f"Loading dataset from: {file_path}")
    extension = validate_file(file_path)
    
    if extension == ".csv":
        encoding = detect_encoding(file_path)
        logger.info(f"Detected encoding: {encoding}")
        try:
            df = pd.read_csv(file_path, encoding=encoding)
        except UnicodeDecodeError:
            logger.warning("UnicodeDecodeError with primary encoding, falling back to latin1")
            df = pd.read_csv(file_path, encoding='latin1')
    elif extension in [".xlsx", ".xls"]:
        df = pd.read_excel(file_path)
    elif extension == ".json":
        df = pd.read_json(file_path)
    else:
        raise ValueError("Unsupported format")
        
    logger.info(f"Pandas loaded dataframe with shape: {df.shape}")
    return df

def handle_upload(file):
    logger.info("Upload request received in service")
    filename = secure_filename(file.filename)
    logger.info(f"Secure filename: {filename}")
    
    project_id = create_project_structure()
    logger.info(f"Created project structure for project_id: {project_id}")
    
    base_dir = current_app.config['DATA_DIR']
    project_input_dir = os.path.join(base_dir, project_id, 'input')
    os.makedirs(project_input_dir, exist_ok=True)
    
    filepath = os.path.join(project_input_dir, filename)
    logger.info(f"Saving file to: {filepath}")
    
    try:
        file.save(filepath)
    except Exception as e:
        logger.error(f"Failed to save file: {str(e)}")
        raise RuntimeError(f"Failed to save file: {str(e)}")
    
    try:
        df = load_dataset(filepath)
    except Exception as e:
        logger.error(f"Failed during Pandas loading: {str(e)}")
        raise RuntimeError(f"Failed to process file with Pandas: {str(e)}")
    
    # Save a standardized processed copy just in case it's needed
    processed_dir = os.path.join(base_dir, project_id, 'processed')
    os.makedirs(processed_dir, exist_ok=True)
    processed_path = os.path.join(processed_dir, 'real_dataset.csv')
    df.to_csv(processed_path, index=False)
    logger.info(f"Saved processed copy to: {processed_path}")
    
    update_project_state(project_id, "UPLOADED")
    
    logger.info("Upload handled successfully")
    return {
        "project_id": project_id,
        "filename": filename,
        "rows": len(df),
        "columns": len(df.columns),
        "columns_detail": list(df.columns)
    }

def get_project_dataset(project_id):
    base_dir = current_app.config['DATA_DIR']
    processed_path = os.path.join(base_dir, project_id, 'processed', 'real_dataset.csv')
    if os.path.exists(processed_path):
        return pd.read_csv(processed_path)
    return None
