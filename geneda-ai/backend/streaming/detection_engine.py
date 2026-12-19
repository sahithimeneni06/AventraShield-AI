"""
Aventra Shield — Real-Time Transaction Detection Engine
Inspects synthetic banking transactions in real time and classifies them into:
  - NORMAL: Standard baseline transaction
  - SUSPICIOUS: Elevated risk or unusual pattern
  - ALERT: High-risk anomaly or fraud trigger
"""

import logging
from typing import Dict, Any, List
from .stream_models import DetectionResult, DetectionClassification

logger = logging.getLogger(__name__)


class AventraShieldDetector:
    """Core real-time detection engine for banking transactions."""

    @classmethod
    def evaluate(cls, payload: Dict[str, Any]) -> DetectionResult:
        """
        Evaluates a single banking transaction payload against fraud rules and risk heuristics.
        """
        flagged_rules: List[str] = []
        risk_score = 0.05
        
        # 1. Extract Amount
        amount = 0.0
        for k in ["amount", "transaction_amount", "txn_amount", "amt"]:
            if k in payload and payload[k] is not None:
                try:
                    amount = float(payload[k])
                    break
                except (ValueError, TypeError):
                    pass

        # 2. Extract Transaction Type
        tx_type = ""
        for k in ["transaction_type", "type", "txn_type", "payment_method"]:
            if k in payload and payload[k]:
                tx_type = str(payload[k]).strip()
                break

        # 3. Check Explicit Ground-Truth / Risk Labels in Dataset
        is_fraud = False
        for k in ["is_fraud", "fraud", "is_suspected", "is_fraudulent"]:
            if k in payload and payload[k] is not None:
                val = str(payload[k]).lower().strip()
                if val in ["1", "true", "yes", "1.0"]:
                    is_fraud = True
                    break

        risk_level = ""
        for k in ["risk_level", "risk", "risk_category"]:
            if k in payload and payload[k]:
                risk_level = str(payload[k]).lower().strip()
                break

        # --- Rule Evaluation ---
        
        # Rule A: Ground-truth fraud flag
        if is_fraud:
            risk_score = max(risk_score, 0.95)
            flagged_rules.append("Fraud Indicator Tagged")

        # Rule B: Explicit High Risk level
        if risk_level in ["high", "critical", "severe"]:
            risk_score = max(risk_score, 0.88)
            flagged_rules.append("High Risk Tier")
        elif risk_level in ["medium", "moderate"]:
            risk_score = max(risk_score, 0.55)
            flagged_rules.append("Medium Risk Tier")

        # Rule C: Extreme Transaction Amount Spike (e.g. > $5,000)
        if amount >= 5000.0:
            risk_score = max(risk_score, 0.85)
            flagged_rules.append(f"High-Value Anomaly (${amount:,.2f})")
        elif amount >= 1500.0:
            risk_score = max(risk_score, 0.50)
            flagged_rules.append(f"Elevated Transaction Value (${amount:,.2f})")

        # Rule D: High-Risk Transaction Types combined with moderate amounts
        tx_lower = tx_type.lower()
        if any(h in tx_lower for h in ["wire", "international", "crypto", "gambling", "transfer"]):
            if amount >= 1000.0:
                risk_score = max(risk_score, 0.65)
                flagged_rules.append(f"High-Risk Channel ({tx_type})")
            else:
                risk_score = max(risk_score, 0.35)

        # Rule E: Rapid Withdrawal
        if "withdrawal" in tx_lower and amount >= 2000.0:
            risk_score = max(risk_score, 0.70)
            flagged_rules.append("Large Cash Withdrawal")

        # --- Decision Categorization ---
        if risk_score >= 0.75:
            classification = DetectionClassification.ALERT
            reason = f"Critical Risk Alert: {', '.join(flagged_rules)}" if flagged_rules else "High-risk threshold exceeded"
        elif risk_score >= 0.40:
            classification = DetectionClassification.SUSPICIOUS
            reason = f"Suspicious Activity: {', '.join(flagged_rules)}" if flagged_rules else "Unusual transaction profile"
        else:
            classification = DetectionClassification.NORMAL
            reason = "Standard transaction activity within baseline profile"

        return DetectionResult(
            classification=classification,
            risk_score=round(risk_score, 2),
            reason=reason,
            flagged_rules=flagged_rules
        )
