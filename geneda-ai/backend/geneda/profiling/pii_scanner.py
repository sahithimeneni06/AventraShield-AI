import pandas as pd
try:
    from presidio_analyzer import AnalyzerEngine
except ImportError:
    AnalyzerEngine = None

def get_analyzer():
    if AnalyzerEngine is not None:
        return AnalyzerEngine()
    return None

def scan_dataframe_with_presidio(df, sample_size=100):
    """
    Scans a dataframe for PII using Presidio.
    Returns a dictionary of findings per column.
    """
    analyzer = get_analyzer()
    if not analyzer:
        return {"error": "Presidio analyzer not available."}
        
    findings = {}
    
    # Sample the dataframe for faster scanning
    df_sample = df.sample(min(len(df), sample_size)) if len(df) > sample_size else df
    
    for col in df_sample.columns:
        if df_sample[col].dtype == 'object':
            col_findings = []
            for val in df_sample[col].dropna().astype(str):
                results = analyzer.analyze(text=val, language='en')
                for res in results:
                    col_findings.append({
                        'entity_type': res.entity_type,
                        'score': res.score
                    })
                    
            if col_findings:
                # Aggregate findings for the column
                df_findings = pd.DataFrame(col_findings)
                agg = df_findings.groupby('entity_type')['score'].mean().to_dict()
                findings[col] = agg
                
    return findings
