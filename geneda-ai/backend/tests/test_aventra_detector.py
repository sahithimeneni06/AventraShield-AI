"""
Aventra Shield — Real-Time Transaction Detection Unit Tests
Tests classification of normal, suspicious, and alert banking transactions.
"""

import pytest
from streaming.detection_engine import AventraShieldDetector
from streaming.stream_models import DetectionClassification


def test_normal_transaction_detection():
    payload = {
        "transaction_id": "TXN-00101",
        "customer_id": "CUST-1001",
        "transaction_type": "Payment",
        "amount": 45.50
    }
    result = AventraShieldDetector.evaluate(payload)
    assert result.classification == DetectionClassification.NORMAL
    assert result.risk_score < 0.40
    assert "Standard transaction" in result.reason


def test_suspicious_elevated_transaction():
    payload = {
        "transaction_id": "TXN-00102",
        "customer_id": "CUST-1002",
        "transaction_type": "Transfer",
        "amount": 2200.00,
        "risk_level": "Medium"
    }
    result = AventraShieldDetector.evaluate(payload)
    assert result.classification in [DetectionClassification.SUSPICIOUS, DetectionClassification.ALERT]
    assert result.risk_score >= 0.40
    assert len(result.flagged_rules) > 0


def test_alert_high_risk_and_fraud_tag():
    payload = {
        "transaction_id": "TXN-00103",
        "customer_id": "CUST-1003",
        "transaction_type": "Wire",
        "amount": 12500.00,
        "is_fraud": 1
    }
    result = AventraShieldDetector.evaluate(payload)
    assert result.classification == DetectionClassification.ALERT
    assert result.risk_score >= 0.85
    assert any("Fraud Indicator" in r for r in result.flagged_rules)
    assert any("High-Value" in r for r in result.flagged_rules)
