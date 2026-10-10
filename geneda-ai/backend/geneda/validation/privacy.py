import pandas as pd

def calculate_exact_row_overlap(real_df, synth_df):
    """
    Calculates the exact match overlap between real and synthetic dataframes.
    """
    real_rows = set(
        tuple(str(val).strip() for val in row)
        for row in real_df.itertuples(index=False, name=None)
    )
    
    exact_matches = 0
    for row in synth_df.itertuples(index=False, name=None):
        normalized = tuple(str(val).strip() for val in row)
        if normalized in real_rows:
            exact_matches += 1
            
    exact_overlap_rate = exact_matches / max(len(synth_df), 1)
    return exact_overlap_rate

def evaluate_privacy(real_df, synth_df):
    overlap_rate = calculate_exact_row_overlap(real_df, synth_df)
    
    privacy_gate = "PASS" if overlap_rate == 0 else "REVIEW"
    
    return {
        "exact_overlap_rate": overlap_rate,
        "privacy_gate": privacy_gate,
        "risk_level": "High" if overlap_rate > 0.05 else "Low"
    }
