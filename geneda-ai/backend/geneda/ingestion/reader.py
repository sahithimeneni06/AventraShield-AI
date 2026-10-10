import os
import pandas as pd
import chardet

SUPPORTED_EXTENSIONS = [".csv", ".xlsx", ".xls", ".json"]
MAX_FILE_SIZE_MB = 100

def validate_file(file_path):
    extension = os.path.splitext(file_path)[1].lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported File Type: {extension}")
    
    file_size = os.path.getsize(file_path)
    size_mb = file_size / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise ValueError(f"File too large: {size_mb:.2f}MB (Max {MAX_FILE_SIZE_MB}MB)")
    
    return extension

def detect_encoding(file_path):
    with open(file_path, 'rb') as f:
        # Read the first 10000 bytes for encoding detection to be fast
        rawdata = f.read(10000)
    result = chardet.detect(rawdata)
    return result['encoding'] or 'utf-8'

def ingest_dataset(file_path):
    extension = validate_file(file_path)
    
    if extension == ".csv":
        encoding = detect_encoding(file_path)
        try:
            df = pd.read_csv(file_path, encoding=encoding)
        except UnicodeDecodeError:
            # Fallback to a safe encoding if detection fails
            df = pd.read_csv(file_path, encoding='latin1')
    elif extension in [".xlsx", ".xls"]:
        df = pd.read_excel(file_path)
    elif extension == ".json":
        df = pd.read_json(file_path)
    else:
        raise ValueError("Unsupported format")
        
    return df
