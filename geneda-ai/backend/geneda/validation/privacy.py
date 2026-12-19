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


def evaluate_synthetic_privacy(synth_df):
    """
    Evaluates privacy characteristics directly on the generated synthetic dataset
    when no real reference dataset exists (e.g. Text-to-Synthetic).
    """
    total_rows = len(synth_df)
    if total_rows == 0 or len(synth_df.columns) == 0:
        return {
            "exact_overlap_rate": 0.0,
            "duplicate_rate": 0.0,
            "unique_row_ratio": 0.0,
            "privacy_gate": "REVIEW",
            "risk_level": "High",
            "details": ["Generated dataset is empty."]
        }

    duplicate_rows = int(synth_df.duplicated().sum())
    duplicate_rate = float(duplicate_rows / total_rows)
    unique_row_ratio = float((total_rows - duplicate_rows) / total_rows)

    privacy_gate = "PASS" if duplicate_rate <= 0.1 else "REVIEW"
    risk_level = "Low" if duplicate_rate <= 0.1 else ("Medium" if duplicate_rate <= 0.3 else "High")

    return {
        "exact_overlap_rate": 0.0,
        "duplicate_rate": duplicate_rate,
        "unique_row_ratio": unique_row_ratio,
        "privacy_gate": privacy_gate,
        "risk_level": risk_level,
        "details": [
            f"Validated directly on generated dataset ({total_rows} rows, {len(synth_df.columns)} columns; no real reference dataset).",
            f"Internal duplicate rate: {duplicate_rate * 100:.2f}% ({duplicate_rows} duplicate rows)."
        ]
    }
