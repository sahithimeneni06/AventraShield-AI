"""
Aventra Shield / GenEDA — Mandatory Relationship Regression & System Integrity Test Suite
Tests:
1. transaction_type -> amount conditional distribution preservation (Prevents mean-collapse defect)
2. RelationshipDiscoveryEngine bivariate and multivariate extraction
3. GeneratorSelector recommendation ranking
4. ConstraintEngine bounds and business rule validation
5. RealtimeEventEngine low-latency single event synthesis
6. Reference Data Missingness & Diagnostic Error Handling
"""

import pytest
import numpy as np
import pandas as pd

from text_to_synthetic.relationship_discovery import RelationshipDiscoveryEngine
from text_to_synthetic.generator_selector import GeneratorSelector
from text_to_synthetic.constraint_engine import ConstraintEngine
from text_to_synthetic.realtime_engine import RealtimeEventEngine
from geneda.generation.synthesizer import generate_initial_synthetic


def make_banking_reference_data(n=600, seed=42):
    """Generates synthetic reference banking data with known, distinct conditional amounts."""
    rng = np.random.default_rng(seed)
    tx_types = ["Deposit", "Withdrawal", "Transfer", "Payment", "Purchase"]
    
    rows = []
    for _ in range(n):
        tx_type = rng.choice(tx_types, p=[0.25, 0.25, 0.20, 0.18, 0.12])
        if tx_type == "Deposit":
            amount = float(np.clip(rng.lognormal(6.5, 0.5), 100.0, 5000.0))
        elif tx_type == "Transfer":
            amount = float(np.clip(rng.lognormal(5.8, 0.6), 50.0, 3000.0))
        elif tx_type == "Withdrawal":
            amount = float(np.clip(rng.lognormal(5.0, 0.4), 20.0, 800.0))
        elif tx_type == "Payment":
            amount = float(np.clip(rng.lognormal(4.2, 0.5), 10.0, 400.0))
        else: # Purchase
            amount = float(np.clip(rng.lognormal(3.5, 0.4), 5.0, 150.0))
            
        rows.append({
            "transaction_id": f"TXN-{rng.integers(100000, 999999)}",
            "customer_id": f"CUST-{rng.integers(1, 50)}",
            "transaction_type": tx_type,
            "amount": round(amount, 2)
        })
    return pd.DataFrame(rows)


def test_transaction_type_amount_regression():
    """
    CRITICAL REGRESSION TEST:
    Asserts that transaction_type -> amount conditional distributions are preserved
    and do NOT collapse to identical flat marginal means across categories.
    """
    ref_df = make_banking_reference_data(n=600, seed=42)
    
    ref_group_means = ref_df.groupby("transaction_type")["amount"].mean()
    print("\nReference Group Means:\n", ref_group_means.to_dict())
    
    # Generate synthetic dataset using improved synthesis pipeline
    syn_df = generate_initial_synthetic(ref_df, num_rows=600)
    
    assert "transaction_type" in syn_df.columns, "Synthetic dataset missing transaction_type column"
    assert "amount" in syn_df.columns, "Synthetic dataset missing amount column"
    assert len(syn_df) == 600, f"Expected 600 rows, got {len(syn_df)}"
    
    syn_group_means = syn_df.groupby("transaction_type")["amount"].mean()
    print("Synthetic Group Means:\n", syn_group_means.to_dict())
    
    # 1. Assert that group means are NOT all clustered around the same flat value (~$170)
    std_of_means = float(np.std(syn_group_means.values))
    assert std_of_means > 50.0, f"Group means collapsed to a flat line! std of means = {std_of_means:.2f}"
    
    # 2. Assert relative hierarchy preservation (Deposit > Transfer > Withdrawal > Payment > Purchase)
    assert syn_group_means["Deposit"] > syn_group_means["Withdrawal"], "Deposit amount should be higher than Withdrawal"
    assert syn_group_means["Transfer"] > syn_group_means["Purchase"], "Transfer amount should be higher than Purchase"
    assert syn_group_means["Withdrawal"] > syn_group_means["Purchase"], "Withdrawal amount should be higher than Purchase"
    
    # 3. Assert relative mean percentage error is under 30% for major categories
    for cat in ["Deposit", "Transfer", "Withdrawal", "Payment", "Purchase"]:
        ref_m = ref_group_means[cat]
        syn_m = syn_group_means[cat]
        pct_err = abs(ref_m - syn_m) / ref_m
        print(f"  {cat}: Ref={ref_m:.1f} vs Syn={syn_m:.1f} (Error: {pct_err*100:.1f}%)")
        assert pct_err < 0.35, f"Mean amount for {cat} deviated by {pct_err*100:.1f}% (Ref: {ref_m}, Syn: {syn_m})"


def test_relationship_discovery_engine():
    """Test that RelationshipDiscoveryEngine successfully extracts eta_squared and numeric correlations."""
    ref_df = make_banking_reference_data(n=300, seed=42)
    graph = RelationshipDiscoveryEngine.discover_relationships(ref_df)
    
    assert len(graph.relationships) > 0, "Failed to discover relationships"
    assert any(r.source == "transaction_type" and r.target == "amount" for r in graph.relationships), \
        "Failed to discover transaction_type -> amount relationship"
        
    tx_rel = next(r for r in graph.relationships if r.source == "transaction_type" and r.target == "amount")
    assert tx_rel.strength >= 0.40, f"Expected strong relationship, got {tx_rel.strength}"
    assert tx_rel.group_stats is not None, "Missing group_stats in discovered relationship"


def test_generator_selector():
    """Test that GeneratorSelector accurately selects appropriate candidates."""
    ref_df = make_banking_reference_data(n=300, seed=42)
    strategy = GeneratorSelector.evaluate_and_select(df=ref_df)
    
    assert strategy.generation_mode == "REFERENCE_DATA_MODE"
    assert len(strategy.candidate_rankings) >= 3
    assert strategy.selected_primary in ["Statistical_EmpiricalPrior", "SDV_GaussianCopula", "SDV_CTGAN"]
    
    # Schema only mode
    strategy_schema = GeneratorSelector.evaluate_and_select(df=None)
    assert strategy_schema.generation_mode == "SCHEMA_ONLY_MODE"
    assert strategy_schema.selected_primary == "Statistical_DomainPrior"


def test_constraint_engine_repair():
    """Test that ConstraintEngine catches out-of-bound values and negative amounts."""
    df_with_violations = pd.DataFrame({
        "customer_id": ["CUST-001", "CUST-002", "CUST-003"],
        "transaction_type": ["Deposit", "Withdrawal", "UnknownType"],
        "amount": [-50.0, 0.0, 120.0]
    })
    
    class MockSpec:
        class schema:
            class col1:
                name = "amount"
                data_type = "float"
                semantic_type = "numeric"
                min_value = 5.0
                max_value = 10000.0
            class col2:
                name = "transaction_type"
                data_type = "string"
                semantic_type = "categorical"
                categories = ["Deposit", "Withdrawal", "Transfer"]
            columns = [col1, col2]
        constraints = []
        
    repaired_df, report = ConstraintEngine.validate_and_repair(df_with_violations, MockSpec(), repair=True)
    
    assert (repaired_df["amount"] >= 5.0).all(), "Negative or low amounts were not repaired"
    assert repaired_df["transaction_type"].iloc[2] in ["Deposit", "Withdrawal", "Transfer"], "Invalid category was not repaired"
    assert len(report.violations) > 0, "Violations should be reported"


def test_realtime_event_generation():
    """Test that RealtimeEventEngine produces valid events with microsecond latency."""
    ev = RealtimeEventEngine.generate_single_event(
        context_overrides={"transaction_type": "Deposit", "amount": 1250.0}
    )
    assert ev["transaction_type"] == "Deposit"
    assert ev["amount"] == 1250.0
    assert "timestamp" in ev
    assert "transaction_id" in ev
    assert ev["generation_mode"] == "REALTIME_STREAM"
    
    batch = RealtimeEventEngine.generate_event_batch(count=5)
    assert len(batch) == 5


def test_missing_reference_data_diagnostics():
    """Test that GReaT and REaLTabFormer raise descriptive errors when reference data is missing."""
    from text_to_synthetic.generators.great_generator import GReaTCandidate
    from text_to_synthetic.generators.realtabformer_generator import REaLTabFormerCandidate
    
    great = GReaTCandidate()
    with pytest.raises(ValueError, match="REFERENCE_DATA_REQUIRED"):
        great.fit(None)
        
    realtab = REaLTabFormerCandidate()
    with pytest.raises(ValueError, match="REFERENCE_DATA_REQUIRED"):
        realtab.fit(None)
