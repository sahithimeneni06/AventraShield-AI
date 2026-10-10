"""
identifier_strategy.py

Dedicated semantic identifier generation strategy for Aventra synthetic datasets.
Handles entity pooling (realistic customer/account repetition), semantic prefix derivation,
and guarantees zero Greek/placeholder tokens (no alpha, beta, gamma, customer_id_1, etc.).
"""

from __future__ import annotations
import re
from typing import Optional, List, Dict
import numpy as np


class IdentifierStrategy:
    """Provides semantic identifier derivation and entity-pool sampling."""

    # Standard prefix mappings for common business and domain entities
    _SEMANTIC_PREFIX_MAP: Dict[str, str] = {
        "customer": "CUST-",
        "client": "CUST-",
        "user": "USER-",
        "member": "MEM-",
        "account": "ACCT-",
        "wallet": "WAL-",
        "employee": "EMP-",
        "staff": "EMP-",
        "worker": "EMP-",
        "agent": "AGT-",
        "product": "PROD-",
        "item": "ITEM-",
        "sku": "SKU-",
        "goods": "PROD-",
        "transaction": "TXN-",
        "txn": "TXN-",
        "payment": "PAY-",
        "order": "ORD-",
        "invoice": "INV-",
        "receipt": "REC-",
        "patient": "PAT-",
        "doctor": "DOC-",
        "physician": "DOC-",
        "provider": "PRV-",
        "hospital": "HOSP-",
        "clinic": "CLN-",
        "branch": "BR-",
        "store": "STR-",
        "location": "LOC-",
        "office": "OFF-",
        "machine": "MACH-",
        "device": "DEV-",
        "sensor": "SEN-",
        "equipment": "EQP-",
        "vehicle": "VEH-",
        "card": "CARD-",
        "loan": "LOAN-",
        "policy": "POL-",
        "claim": "CLM-",
        "subscription": "SUB-",
        "session": "SESS-",
        "log": "LOG-",
    }

    # Entities that should be sampled from an entity pool with repetition
    _ENTITY_POOL_KEYWORDS = {
        "customer", "client", "user", "member", "account", "wallet",
        "employee", "staff", "agent", "patient", "doctor", "physician",
        "branch", "store", "product", "item", "machine", "device"
    }

    @classmethod
    def get_prefix(cls, col_name: str) -> str:
        """Derive a clean, uppercase prefix (e.g. 'CUST-', 'ACCT-') from column name."""
        lower = col_name.lower().replace("_", "").replace("-", "")
        
        # Check direct keyword matches
        for kw, prefix in cls._SEMANTIC_PREFIX_MAP.items():
            if kw in lower:
                return prefix
                
        # Clean stripped parts
        parts = [p for p in re.split(r"[_\-\s]+", col_name) if p.lower() not in ("id", "key", "num", "number", "code")]
        if parts:
            clean_token = re.sub(r"[^A-Za-z0-9]", "", parts[0]).upper()
            if len(clean_token) >= 3:
                return f"{clean_token[:4]}-"
            elif clean_token:
                return f"{clean_token}-"
                
        return "ID-"

    @classmethod
    def is_identifier_column(cls, col_name: str, semantic_type: str = "") -> bool:
        """Determine if a column should be treated as an entity or event identifier."""
        sem = semantic_type.lower() if semantic_type else ""
        if sem in ("identifier", "id", "entity_key", "foreign_key", "primary_key"):
            return True
            
        lower = col_name.lower()
        if lower in ("id", "uuid", "guid", "key"):
            return True
        if lower.endswith("_id") or lower.endswith("id") or lower.startswith("id_"):
            return True
        if any(k in lower for k in [
            "account_number", "accountnumber", "customer_number", "customernumber",
            "employee_number", "employeenumber", "patient_number", "patientnumber",
            "invoice_number", "invoicenumber", "order_number", "ordernumber",
            "transaction_id", "transactionid", "card_number", "cardnumber"
        ]):
            return True
            
        return False

    @classmethod
    def is_entity_key(cls, col_name: str) -> bool:
        """Determine if the identifier represents a reusable business entity rather than a unique event."""
        lower = col_name.lower()
        return any(k in lower for k in cls._ENTITY_POOL_KEYWORDS)

    @classmethod
    def generate_identifiers(
        cls,
        col_name: str,
        row_count: int,
        rng: np.random.Generator,
        is_entity: Optional[bool] = None,
        entity_pool_ratio: float = 0.2
    ) -> np.ndarray:
        """Generate formatted identifiers using entity pooling or unique sequences.
        
        Guarantees:
        - No Greek tokens (alpha, beta, gamma, delta, epsilon).
        - No schema label placeholder suffixes (customer_id_1, etc.).
        - Realistic entity repetition when simulating transactional events.
        """
        prefix = cls.get_prefix(col_name)
        
        if is_entity is None:
            is_entity = cls.is_entity_key(col_name)
            
        # Event/Primary transaction IDs: strictly unique
        if not is_entity or row_count <= 5:
            # Generate unique sequential values with uniform zero-padding
            digits = max(6, len(str(row_count)))
            return np.array([f"{prefix}{str(i + 1).zfill(digits)}" for i in range(row_count)])
            
        # Entity keys (e.g. customer_id in transactions): generate an entity pool first
        # Pool size: between 10% and 35% of row_count (minimum 3, maximum row_count)
        pool_size = max(3, min(row_count, int(row_count * entity_pool_ratio)))
        digits = max(6, len(str(pool_size)))
        pool = [f"{prefix}{str(i + 1).zfill(digits)}" for i in range(pool_size)]
        
        # Sample with replacement to create realistic entity repetition across events
        sampled = rng.choice(pool, size=row_count)
        return np.array(sampled)
