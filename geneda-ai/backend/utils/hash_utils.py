import hashlib
import pandas as pd
import os

def compute_df_hash(df: pd.DataFrame) -> str:
    """
    Computes a canonical SHA-256 hash of the dataframe.
    This guarantees that the exact same dataframe generates the exact same hash
    by serializing it to CSV first.
    """
    if df is None or df.empty:
        return "empty_hash"
    
    # Generate canonical deterministic CSV bytes
    csv_bytes = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()

def compute_file_hash(filepath: str) -> str:
    """
    Computes a canonical SHA-256 hash of a file's exact bytes.
    """
    if not os.path.exists(filepath):
        return "file_not_found"
        
    hasher = hashlib.sha256()
    with open(filepath, 'rb') as f:
        # Read in chunks to handle large files
        while chunk := f.read(8192):
            hasher.update(chunk)
            
    return hasher.hexdigest()
