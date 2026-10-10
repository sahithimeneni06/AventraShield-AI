import pandas as pd
import numpy as np

def basic_distribution_score(real_series, synthetic_series):
    real_values = real_series.dropna().astype(str).str.strip()
    synthetic_values = synthetic_series.dropna().astype(str).str.strip()
    
    if real_values.empty or synthetic_values.empty:
        return 0.0
        
    real_dist = real_values.value_counts(normalize=True)
    synthetic_dist = synthetic_values.value_counts(normalize=True)
    
    categories = set(real_dist.index) | set(synthetic_dist.index)
    
    difference = sum(
        abs(real_dist.get(category, 0.0) - synthetic_dist.get(category, 0.0))
        for category in categories
    )
    
    return float(np.clip(1.0 - difference / 2.0, 0.0, 1.0))

def pairwise_contingency_similarity(real_df, synthetic_df, col1, col2):
    if col1 not in real_df.columns or col2 not in real_df.columns or \
       col1 not in synthetic_df.columns or col2 not in synthetic_df.columns:
        return None
        
    real_dist = real_df.groupby([col1, col2]).size().reset_index(name='count')
    real_dist['freq'] = real_dist['count'] / len(real_df)
    
    synth_dist = synthetic_df.groupby([col1, col2]).size().reset_index(name='count')
    if len(synthetic_df) > 0:
        synth_dist['freq'] = synth_dist['count'] / len(synthetic_df)
    else:
        synth_dist['freq'] = 0.0
        
    merged = pd.merge(real_dist, synth_dist, on=[col1, col2], how='outer', suffixes=('_real', '_synth')).fillna(0)
    diff = abs(merged['freq_real'] - merged['freq_synth']).sum()
    
    return float(np.clip(1.0 - (diff / 2.0), 0.0, 1.0))

def calculate_relationship_score(real_df, synthetic_df):
    target_pairs = []
    
    pair_scores = {}
    
    # Generate generic target pairs from categorical columns
    categorical_cols = [c for c in real_df.columns if real_df[c].dtype == 'object' and 'id' not in c.lower()]
    if len(categorical_cols) >= 2:
        for i in range(len(categorical_cols) - 1):
            c1, c2 = categorical_cols[i], categorical_cols[i+1]
            score = pairwise_contingency_similarity(real_df, synthetic_df, c1, c2)
            if score is not None:
                pair_scores[f"{c1} <-> {c2}"] = score

    if not pair_scores:
        return 1.0, {}
        
    return float(np.mean(list(pair_scores.values()))), pair_scores

def evaluate_quality(real_df, synth_df):
    # Marginal Distribution Score
    scores = []
    
    for col in real_df.columns:
        if 'id' in col.lower() or col not in synth_df.columns:
            continue
        score = basic_distribution_score(real_df[col], synth_df[col])
        scores.append(score)
        
    marginal_score = float(np.mean(scores)) if scores else 0.0
    
    # Relationship Score
    relationship_score, pair_scores = calculate_relationship_score(real_df, synth_df)
    
    # Structural Score (e.g. Uniqueness preservation)
    structural_score = 1.0
    for id_col in real_df.columns:
        if 'id' in id_col.lower() and id_col in synth_df.columns:
            real_unique = real_df[id_col].is_unique
            synth_unique = synth_df[id_col].is_unique
            if real_unique and not synth_unique:
                structural_score = 0.0
                break

    CANDIDATE_DISTRIBUTION_WEIGHT = 0.70
    CANDIDATE_RELATIONSHIP_WEIGHT = 0.30
    
    overall_score = (CANDIDATE_DISTRIBUTION_WEIGHT * marginal_score) + (CANDIDATE_RELATIONSHIP_WEIGHT * relationship_score)
    
    # Structural overrides
    if structural_score == 0.0:
        overall_score = 0.0
        
    return {
        "overall_score": overall_score,
        "marginal_score": marginal_score,
        "relationship_score": relationship_score,
        "structural_score": structural_score,
        "column_scores": scores,
        "pair_scores": pair_scores
    }
