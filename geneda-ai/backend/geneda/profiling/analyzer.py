import pandas as pd
import numpy as np

def generate_dataset_summary(df):
    summary = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'memory_usage': float(df.memory_usage(deep=True).sum()) / (1024 * 1024),
        'columns': []
    }
    
    for col in df.columns:
        series = df[col]
        col_type = str(series.dtype)
        num_missing = int(series.isnull().sum())
        num_unique = int(series.nunique())
        
        col_summary = {
            'name': col,
            'type': col_type,
            'missing_count': num_missing,
            'missing_percentage': (num_missing / len(df)) * 100 if len(df) > 0 else 0,
            'unique_count': num_unique,
            'is_identifier': num_unique == len(df) and len(df) > 0,
            'is_constant': num_unique <= 1
        }
        
        # Numeric stats
        if pd.api.types.is_numeric_dtype(series):
            col_summary.update({
                'min': float(series.min()) if not pd.isna(series.min()) else None,
                'max': float(series.max()) if not pd.isna(series.max()) else None,
                'mean': float(series.mean()) if not pd.isna(series.mean()) else None,
                'median': float(series.median()) if not pd.isna(series.median()) else None,
            })
            
        summary['columns'].append(col_summary)
        
    return summary

def analyze_missing_values(df):
    missing_data = df.isnull().sum()
    missing_data = missing_data[missing_data > 0].sort_values(ascending=False)
    
    return {
        'columns_with_missing': len(missing_data),
        'details': [
            {'column': col, 'count': int(count), 'percentage': float((count / len(df)) * 100)}
            for col, count in missing_data.items()
        ]
    }
