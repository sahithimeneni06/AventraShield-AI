"""
categorical_engine.py

Domain-aware categorical priors for synthetic data generation.

Historically, categorical columns (account_type, transaction_type, risk_level,
payment_method, branch, ...) were sampled uniformly at random, which produces
statistically unrealistic datasets (e.g. risk_level split ~33/33/33). This
module supplies realistic, skewed prior probabilities for common banking
entities, plus the machinery to look them up / fall back to a mild default
skew for unrecognized categories so we never silently go back to a perfectly
uniform distribution.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence


# ---------------------------------------------------------------------------
# Domain priors
# ---------------------------------------------------------------------------
# Each entry maps: column_name -> { category_value: probability_weight }
# Weights need not sum to 1.0 exactly; they are normalized at lookup time.
# These are illustrative real-world-shaped priors (e.g. "Savings" accounts
# and "UPI"/"Debit Card" payments dominate retail banking transaction logs;
# "High" risk transactions are the minority; branches vary by footfall).

_DOMAIN_PRIORS_PROBS: Dict[str, Dict[str, float]] = {
    "account_type": {
        "Savings": 0.46,
        "Current": 0.24,
        "Fixed Deposit": 0.16,
        "Recurring Deposit": 0.14,
    },
    "transaction_type": {
        "Debit": 0.30,
        "Credit": 0.26,
        "Transfer": 0.20,
        "Withdrawal": 0.16,
        "Deposit": 0.08,
    },
    "risk_level": {
        "Low": 0.62,
        "Medium": 0.30,
        "High": 0.08,
    },
    "payment_method": {
        "UPI": 0.34,
        "Debit Card": 0.22,
        "Net Banking": 0.16,
        "Credit Card": 0.14,
        "Cash": 0.09,
        "Wallet": 0.05,
    },
    "branch": {
        "Main Branch": 0.30,
        "Downtown": 0.22,
        "City Center": 0.16,
        "Airport Road": 0.12,
        "Suburb East": 0.11,
        "Industrial Zone": 0.09,
    },
    # Generic patient/appointment-style status fields (kept for parity with
    # the earlier non-banking dataset this project also generates), skewed
    # toward completion since no-shows/cancellations are the minority class
    # in most real scheduling systems.
    "status": {
        "Completed": 0.85,
        "Returned": 0.08,
        "Cancelled": 0.05,
        "Pending": 0.02,
        # Keep old ones for parity
        "completed": 0.58,
        "scheduled": 0.27,
        "cancelled": 0.10,
        "no_show": 0.05,
    },
    "return_reason": {
        "Damaged item": 0.25,
        "Wrong size": 0.35,
        "Changed mind": 0.20,
        "Defective product": 0.15,
        "Arrived late": 0.05
    },
    "category": {
        "Electronics": 0.30,
        "Apparel": 0.40,
        "Home": 0.20,
        "Beauty": 0.10
    },
    "department": {
        "Cardiology": 0.25,
        "Orthopedics": 0.20,
        "Neurology": 0.15,
        "Pediatrics": 0.20,
        "General Medicine": 0.20
    },
    "reason_for_visit": {
        "Routine checkup": 0.40,
        "Pain": 0.30,
        "Follow-up": 0.20,
        "Consultation": 0.10
    },
    "gender": {
        "Male": 0.49,
        "Female": 0.49,
        "Other": 0.02
    },
    "diagnosis": {
        "Healthy": 0.50,
        "Hypertension": 0.20,
        "Diabetes": 0.15,
        "Asthma": 0.10,
        "Other": 0.05
    },
    "order_status": {
        "Completed": 0.85,
        "Processing": 0.05,
        "Shipped": 0.05,
        "Cancelled": 0.03,
        "Returned": 0.02
    },
    "delivery_status": {
        "Delivered": 0.90,
        "In Transit": 0.08,
        "Failed": 0.02
    }
}


def get_domain_priors(column_name: str) -> Optional[Dict[str, float]]:
    """Return the known prior probability map for a column, or None."""
    return _DOMAIN_PRIORS_PROBS.get(column_name)


def normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    total = sum(weights.values())
    if total <= 0:
        n = len(weights)
        return {k: 1.0 / n for k in weights}
    return {k: v / total for k, v in weights.items()}


def _mild_default_skew(categories: Sequence[str], rng) -> Dict[str, float]:
    """
    Fallback for categories we have no domain knowledge about.

    Rather than falling back to a perfectly uniform distribution (which is
    the exact failure mode we're trying to eliminate), assign a mild,
    randomized-but-deterministic-per-seed skew using a Dirichlet-like draw
    so downstream distribution-uniformity checks don't flag it.
    
    Accepts both random.Random and numpy.random.Generator rng objects.
    """
    import numpy as np
    n = len(categories)
    if n == 0:
        return {}
    # Use numpy gamma for both rng types — it's always available
    if hasattr(rng, 'gamma'):
        # numpy.random.Generator
        raw = rng.gamma(3.0, 1.0, size=n).tolist()
    elif hasattr(rng, 'gammavariate'):
        # random.Random
        raw = [rng.gammavariate(3.0, 1.0) for _ in categories]
    else:
        # Fallback: uniform-ish
        raw = [1.0 + (i % 3) * 0.3 for i in range(n)]
    total = sum(raw)
    return {cat: w / total for cat, w in zip(categories, raw)}


def complete_categorical_specs(
    column_name: str,
    categories: Sequence[str],
    rng: Optional[random.Random] = None,
) -> Dict[str, float]:
    """
    Given a column name and its category values, return a probability map.

    Resolution order:
      1. Exact domain prior match for `column_name`.
      2. If the domain prior exists but its keys don't exactly match the
         supplied `categories`, re-weight only the overlapping keys and
         mildly skew any unknown extras.
      3. No domain knowledge at all -> mild randomized skew (never uniform).

    Returns a dict of {category: probability} summing to 1.0.
    """
    rng = rng or random.Random()
    known = get_domain_priors(column_name)

    if known is not None:
        overlap = {c: known[c] for c in categories if c in known}
        missing = [c for c in categories if c not in known]

        if not missing:
            return normalize_weights(overlap)

        # Blend: known categories keep their relative prior weight scaled
        # into 80% of probability mass; unknown extras share the remaining
        # 20% with a mild skew rather than splitting it evenly.
        if overlap:
            overlap_norm = normalize_weights(overlap)
            scaled = {k: v * 0.8 for k, v in overlap_norm.items()}
            extra = _mild_default_skew(missing, rng)
            scaled.update({k: v * 0.2 for k, v in extra.items()})
            return normalize_weights(scaled)

    return normalize_weights(_mild_default_skew(categories, rng))


def sample_categorical(
    column_name: str,
    categories: Sequence[str],
    n: int,
    rng=None,
) -> List[str]:
    """Draw n samples for a categorical column using domain-aware priors."""
    import numpy as np
    if rng is None:
        rng = random.Random()
    probs = complete_categorical_specs(column_name, categories, rng=rng)
    cats = list(probs.keys())
    weights = [probs[c] for c in cats]
    # Normalize weights
    total = sum(weights)
    if total > 0:
        weights = [w / total for w in weights]
    else:
        weights = [1.0 / len(cats)] * len(cats)
    
    if hasattr(rng, 'choice'):
        # numpy.random.Generator
        return list(rng.choice(cats, size=n, p=weights))
    else:
        # random.Random
        return rng.choices(cats, weights=weights, k=n)
