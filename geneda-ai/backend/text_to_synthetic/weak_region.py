from .models import ValidationReport, WeakRegion

def detect_weak_region(report: ValidationReport) -> WeakRegion:
    scores = {
        "STRUCTURAL_VALIDITY": report.structural_score,
        "MISSING_VALUES": report.missing_value_score,
        "DUPLICATES": report.duplicate_score,
        "CONSTRAINT_FIDELITY": report.constraint_score,
        "DISTRIBUTION_FIDELITY": report.distribution_score,
        "RELATIONSHIP_FIDELITY": report.relationship_score
    }
    valid_scores = {k: v for k, v in scores.items() if v is not None}
    
    if not valid_scores:
        return WeakRegion(
            region="UNKNOWN",
            metric="score",
            score=1.0,
            priority="low",
            strategy="No valid scores found",
            affected_columns=[]
        )
        
    weakest = min(valid_scores.items(), key=lambda x: x[1])
    
    return WeakRegion(
        region=weakest[0],
        metric="score",
        score=weakest[1],
        priority="high" if weakest[1] < 0.8 else "low",
        strategy=f"Target {weakest[0]} for repair",
        affected_columns=[]
    )
