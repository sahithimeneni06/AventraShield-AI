import os
import json
import hashlib
import time

import numpy as np
import pandas as pd

from presidio_anonymizer import AnonymizerEngine

print("✅ Libraries imported")

anonymizer = AnonymizerEngine()

print("✅ Presidio Anonymizer initialized")

# ============================================================
# Save Transformation Plan
# ============================================================

import os

PII_REPORT_DIR = "/content/pii_reports"

os.makedirs(
    PII_REPORT_DIR,
    exist_ok=True
)

TRANSFORMATION_PLAN_PATH = os.path.join(
    PII_REPORT_DIR,
    "transformation_plan.csv"
)

transformation_plan_df.to_csv(
    TRANSFORMATION_PLAN_PATH,
    index=False
)

print(
    f"✓ Transformation plan saved to:\n"
    f"{TRANSFORMATION_PLAN_PATH}"
)

import os

print(
    "File exists:",
    os.path.exists(TRANSFORMATION_PLAN_PATH)
)

print(
    "transformation_plan_df"
    in globals()
)

import os

print(
    "\n".join(
        os.listdir("/content/pii_reports")
    )
)

# ============================================================
# Input Files
# ============================================================

DATASET_PATH = "/content/processed_dataset.csv"

TRANSFORMATION_PLAN_PATH = (
    "/content/pii_reports/transformation_plan.csv"
)

PII_INVENTORY_PATH = (
    "/content/pii_reports/final_pii_inventory.csv"
)

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

if not os.path.exists(
    TRANSFORMATION_PLAN_PATH
):
    raise FileNotFoundError(
        "Transformation plan not found: "
        f"{TRANSFORMATION_PLAN_PATH}"
    )

print("✅ Required input files found")

# ============================================================
# Load Original Dataset
# ============================================================

df_original = pd.read_csv(
    DATASET_PATH
)

print(
    f"Rows    : {df_original.shape[0]}"
)

print(
    f"Columns : {df_original.shape[1]}"
)

display(
    df_original.head()
)

# ============================================================
# Load Transformation Plan
# ============================================================

transformation_plan_df = pd.read_csv(
    TRANSFORMATION_PLAN_PATH
)

display(
    transformation_plan_df
)

# ============================================================
# Validate Transformation Plan
# ============================================================

required_columns = [
    "Column",
    "Final Category",
    "Information Type",
    "Final Confidence",
    "Risk Level",
    "Detection Status",
    "Recommended Transformation"
]

missing_columns = [
    column
    for column in required_columns
    if column not in transformation_plan_df.columns
]

if missing_columns:

    raise ValueError(
        "Transformation plan is missing "
        f"columns: {missing_columns}"
    )

print(
    "✅ Transformation plan structure valid"
)

# ============================================================
# Validate Dataset Columns Against Plan
# ============================================================

dataset_columns = set(
    df_original.columns
)

plan_columns = set(
    transformation_plan_df[
        "Column"
    ]
)

missing_from_dataset = (
    plan_columns - dataset_columns
)

if missing_from_dataset:

    raise ValueError(
        "Transformation plan contains "
        "columns not present in dataset: "
        f"{sorted(missing_from_dataset)}"
    )

print(
    "✅ All transformation-plan columns "
    "exist in dataset"
)

# ============================================================
# Transformation Overview
# ============================================================

plan_summary = (
    transformation_plan_df[
        [
            "Column",
            "Final Category",
            "Risk Level",
            "Detection Status",
            "Recommended Transformation"
        ]
    ]
)

display(
    plan_summary
)

# ============================================================
# Separate Transformation Actions
# ============================================================

SYNTHESIZE_COLUMNS = (
    transformation_plan_df[
        transformation_plan_df[
            "Recommended Transformation"
        ] == "SYNTHESIZE"
    ]["Column"]
    .tolist()
)

REVIEW_COLUMNS = (
    transformation_plan_df[
        transformation_plan_df[
            "Recommended Transformation"
        ] == "REVIEW"
    ]["Column"]
    .tolist()
)

KEEP_COLUMNS = (
    transformation_plan_df[
        transformation_plan_df[
            "Recommended Transformation"
        ] == "KEEP"
    ]["Column"]
    .tolist()
)

print(
    "Columns to synthesize:"
)

print(
    SYNTHESIZE_COLUMNS
)

print()

print(
    "Columns requiring review:"
)

print(
    REVIEW_COLUMNS
)

print()

print(
    "Columns to keep:"
)

print(
    KEEP_COLUMNS
)

# ============================================================
# SAFETY CHECK
# ============================================================

if set(
    SYNTHESIZE_COLUMNS
).intersection(
    REVIEW_COLUMNS
):

    raise RuntimeError(
        "A column cannot simultaneously "
        "be SYNTHESIZE and REVIEW."
    )

if set(
    SYNTHESIZE_COLUMNS
).intersection(
    KEEP_COLUMNS
):

    raise RuntimeError(
        "A column cannot simultaneously "
        "be SYNTHESIZE and KEEP."
    )

if set(
    REVIEW_COLUMNS
).intersection(
    KEEP_COLUMNS
):

    raise RuntimeError(
        "A column cannot simultaneously "
        "be REVIEW and KEEP."
    )

print(
    "✅ Transformation plan passed "
    "consistency checks"
)

# ============================================================
# Create Protected Dataset
# ============================================================

df_protected = df_original.copy(
    deep=True
)

print(
    "✅ Protected dataset copy created"
)

print(
    f"Original shape  : "
    f"{df_original.shape}"
)

print(
    f"Protected shape : "
    f"{df_protected.shape}"
)

# ============================================================
# Verify Original Dataset Integrity
# ============================================================

original_hash = hashlib.sha256(
    pd.util.hash_pandas_object(
        df_original,
        index=True
    ).values
).hexdigest()

protected_initial_hash = hashlib.sha256(
    pd.util.hash_pandas_object(
        df_protected,
        index=True
    ).values
).hexdigest()

if original_hash != protected_initial_hash:

    raise RuntimeError(
        "Protected copy does not match "
        "original dataset before transformation."
    )

print(
    "✅ Protected copy initially matches "
    "original dataset"
)

print(
    f"Original hash: "
    f"{original_hash}"
)

display(
    df_original.head()
)

display(
    df_protected.head()
)

from presidio_anonymizer.entities import OperatorConfig

print("✅ OperatorConfig imported")

DEFAULT_OPERATOR = OperatorConfig(
    "replace",
    {
        "new_value": "<REDACTED>"
    }
)

print("✅ Default anonymization operator configured")

def get_operator_for_entity(entity_type):

    return OperatorConfig(
        "replace",
        {
            "new_value":
                f"<{entity_type}>"
        }
    )

# ============================================================
# Test Presidio Anonymization
# ============================================================

test_text = """
Customer email is rahul@example.com
and phone number is +91 9876543210.
"""

test_results = analyzer.analyze(
    text=test_text,
    language="en"
)

operators = {}

for result in test_results:

    operators[
        result.entity_type
    ] = get_operator_for_entity(
        result.entity_type
    )

test_anonymized = anonymizer.anonymize(
    text=test_text,
    analyzer_results=test_results,
    operators=operators
)

print("Original:")
print(test_text)

print()
print("Anonymized:")
print(
    test_anonymized.text
)

# ============================================================
# Reusable Presidio Anonymization Function
# ============================================================

def anonymize_text_with_presidio(
    text,
    language="en"
):
    """
    Detect and anonymize PII in a text value.

    Returns:
        original_text
        anonymized_text
        detections
    """

    if pd.isna(text):

        return {
            "original": text,
            "anonymized": text,
            "detections": []
        }

    text = str(text)

    if not text.strip():

        return {
            "original": text,
            "anonymized": text,
            "detections": []
        }

    results = analyzer.analyze(
        text=text,
        language=language
    )

    if not results:

        return {
            "original": text,
            "anonymized": text,
            "detections": []
        }

    operators = {}

    detections = []

    for result in results:

        entity_type = result.entity_type

        operators[
            entity_type
        ] = get_operator_for_entity(
            entity_type
        )

        detections.append({

            "entity":
                entity_type,

            "confidence":
                float(
                    result.score
                ),

            "value":
                text[
                    result.start:
                    result.end
                ]

        })

    anonymized_result = (
        anonymizer.anonymize(
            text=text,
            analyzer_results=results,
            operators=operators
        )
    )

    return {

        "original": text,

        "anonymized":
            anonymized_result.text,

        "detections":
            detections

    }

# ============================================================
# Test Reusable Function
# ============================================================

result = anonymize_text_with_presidio(
    "Email: sahithi@example.com, "
    "Phone: +91 9876543210"
)

print(
    "Original:"
)

print(
    result["original"]
)

print()

print(
    "Anonymized:"
)

print(
    result["anonymized"]
)

print()

print(
    "Detections:"
)

print(
    result["detections"]
)

# ============================================================
# Columns With Presidio-Detected PII
# ============================================================

if presidio_detection_df.empty:

    PRESIDIO_PII_COLUMNS = []

else:

    PRESIDIO_PII_COLUMNS = sorted(
        presidio_detection_df[
            "Column"
        ]
        .unique()
        .tolist()
    )

print(
    "Columns containing Presidio-detected PII:"
)

for column in PRESIDIO_PII_COLUMNS:

    print(
        f"  • {column}"
    )

# ============================================================
# Anonymization Candidate Columns
# ============================================================

ANONYMIZATION_CANDIDATES = sorted(
    set(
        SYNTHESIZE_COLUMNS
    ).union(
        PRESIDIO_PII_COLUMNS
    )
)

print(
    "Anonymization candidates:"
)

for column in ANONYMIZATION_CANDIDATES:

    print(
        f"  • {column}"
    )

# ============================================================
# Anonymization Preview
# ============================================================

preview_records = []

for column in ANONYMIZATION_CANDIDATES:

    if column not in df_original.columns:
        continue

    sample_values = (
        df_original[column]
        .dropna()
        .head(10)
    )

    for row_index, value in (
        sample_values.items()
    ):

        result = (
            anonymize_text_with_presidio(
                value
            )
        )

        if result["detections"]:

            preview_records.append({

                "Row":
                    int(row_index),

                "Column":
                    column,

                "Original":
                    result["original"],

                "Anonymized":
                    result["anonymized"],

                "Detections":
                    ", ".join(
                        sorted(
                            set(
                                d["entity"]
                                for d in
                                result[
                                    "detections"
                                ]
                            )
                        )
                    )

            })

anonymization_preview_df = pd.DataFrame(
    preview_records
)

display(
    anonymization_preview_df
)

# ============================================================
# Safe Preview Masking
# ============================================================

if not anonymization_preview_df.empty:

    safe_preview_df = (
        anonymization_preview_df.copy()
    )

    safe_preview_df[
        "Original"
    ] = safe_preview_df[
        "Original"
    ].apply(
        mask_detected_value
    )

    safe_preview_df[
        "Anonymized"
    ] = safe_preview_df[
        "Anonymized"
    ].apply(
        lambda value:
        str(value)
    )

else:

    safe_preview_df = (
        anonymization_preview_df.copy()
    )

display(
    safe_preview_df
)

# ============================================================
# Preview Output Directory
# ============================================================

ANONYMIZATION_REPORT_FOLDER = (
    "/content/anonymization_reports"
)

os.makedirs(
    ANONYMIZATION_REPORT_FOLDER,
    exist_ok=True
)

print(
    "✅ Anonymization report directory ready"
)

# ============================================================
# Save Safe Preview
# ============================================================

PREVIEW_PATH = (
    f"{ANONYMIZATION_REPORT_FOLDER}/"
    "anonymization_preview.csv"
)

safe_preview_df.to_csv(
    PREVIEW_PATH,
    index=False
)

print(
    f"✅ Preview saved:\n{PREVIEW_PATH}"
)

# ============================================================
# Preview Statistics
# ============================================================

preview_summary = {

    "candidate_columns":
        len(
            ANONYMIZATION_CANDIDATES
        ),

    "presidio_pii_columns":
        len(
            PRESIDIO_PII_COLUMNS
        ),

    "preview_detections":
        len(
            anonymization_preview_df
        ),

    "preview_rows_checked":
        int(
            min(
                10,
                df_original.shape[0]
            )
        )

}

print(
    json.dumps(
        preview_summary,
        indent=4
    )
)

# ============================================================
# Integrity Check
# ============================================================

current_original_hash = hashlib.sha256(
    pd.util.hash_pandas_object(
        df_original,
        index=True
    ).values
).hexdigest()

if current_original_hash != original_hash:

    raise RuntimeError(
        "🚨 Original dataset changed "
        "during anonymization preview!"
    )

print(
    "✅ Original dataset remains unchanged"
)

print(
    f"SHA-256 dataframe hash: "
    f"{current_original_hash}"
)

# ============================================================
# Anonymization Preview Summary
# ============================================================

print("=" * 70)
print("      AVENTRA SHIELD — ANONYMIZATION PREVIEW")
print("=" * 70)

print()

print(
    f"Dataset rows              : "
    f"{df_original.shape[0]}"
)

print(
    f"Dataset columns           : "
    f"{df_original.shape[1]}"
)

print(
    f"Candidate columns         : "
    f"{len(ANONYMIZATION_CANDIDATES)}"
)

print(
    f"Presidio PII columns      : "
    f"{len(PRESIDIO_PII_COLUMNS)}"
)

print(
    f"Preview detections        : "
    f"{len(anonymization_preview_df)}"
)

print()

if anonymization_preview_df.empty:

    print(
        "No direct Presidio PII was found "
        "in the preview values."
    )

    print()

    print(
        "Identifier-like columns will be "
        "handled separately to preserve "
        "dataset relationships."
    )

else:

    print(
        "Safe anonymization preview:"
    )

    display(
        safe_preview_df
    )

print()

print("=" * 70)

# ============================================================
# Identifier Columns
# ============================================================

# Get identifier-like columns from schema evidence
identifier_columns_from_schema = set()

if (
    "Identifier Like" in schema_evidence_df.columns
):

    identifier_columns_from_schema = set(
        schema_evidence_df.loc[
            schema_evidence_df["Identifier Like"] == True,
            "Column"
        ].tolist()
    )


# Get identifier columns from final category
identifier_columns_from_category = set(
    transformation_plan_df.loc[
        transformation_plan_df[
            "Final Category"
        ]
        .astype(str)
        .str.upper()
        .isin([
            "IDENTIFIER",
            "DIRECT_IDENTIFIER"
        ]),
        "Column"
    ].tolist()
)


# Combine both sources of evidence
IDENTIFIER_COLUMNS = sorted(
    identifier_columns_from_schema
    |
    identifier_columns_from_category
)


print("Identifier columns:")

if IDENTIFIER_COLUMNS:

    for column in IDENTIFIER_COLUMNS:
        print(f"  • {column}")

else:

    print("  None detected")

# ============================================================
# Add Identifier Evidence to Transformation Plan
# ============================================================

identifier_flags = schema_evidence_df[
    [
        "Column",
        "Identifier Like"
    ]
].copy()

transformation_plan_df = (
    transformation_plan_df
    .drop(
        columns=["Identifier Like"],
        errors="ignore"
    )
    .merge(
        identifier_flags,
        on="Column",
        how="left"
    )
)

transformation_plan_df[
    "Identifier Like"
] = (
    transformation_plan_df[
        "Identifier Like"
    ]
    .fillna(False)
    .astype(bool)
)

display(
    transformation_plan_df[
        [
            "Column",
            "Final Category",
            "Information Type",
            "Identifier Like",
            "Final Confidence",
            "Risk Level",
            "Detection Status",
            "Recommended Transformation"
        ]
    ]
)

# ============================================================
# Validate Identifier Columns
# ============================================================

invalid_identifier_columns = [
    column
    for column in IDENTIFIER_COLUMNS
    if column not in df_original.columns
]

if invalid_identifier_columns:

    raise ValueError(
        "Identifier columns not found "
        f"in dataset: "
        f"{invalid_identifier_columns}"
    )

print(
    "✅ Identifier columns validated"
)

# ============================================================
# Synthetic Identifier Prefix
# ============================================================

def get_identifier_prefix(
    column
):

    normalized = (
        str(column)
        .strip()
        .lower()
    )

    if "patient" in normalized:
        return "SYN_PATIENT"

    if "doctor" in normalized:
        return "SYN_DOCTOR"

    if "appointment" in normalized:
        return "SYN_APPOINTMENT"

    if "customer" in normalized:
        return "SYN_CUSTOMER"

    if "user" in normalized:
        return "SYN_USER"

    if "employee" in normalized:
        return "SYN_EMPLOYEE"

    return "SYN_ID"

# ============================================================
# Deterministic Identifier Mapping
# ============================================================

identifier_mappings = {}

for column in IDENTIFIER_COLUMNS:

    prefix = get_identifier_prefix(
        column
    )

    unique_values = (
        df_original[column]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .tolist()
    )

    mapping = {}

    for counter, original_value in enumerate(
        unique_values,
        start=1
    ):

        synthetic_value = (
            f"{prefix}_{counter:06d}"
        )

        mapping[
            original_value
        ] = synthetic_value

    identifier_mappings[
        column
    ] = mapping

    print(
        f"{column}: "
        f"{len(mapping)} unique identifiers"
    )

# ============================================================
# Safe Mapping Preview
# ============================================================

safe_mapping_records = []

for column, mapping in (
    identifier_mappings.items()
):

    for original, synthetic in list(
        mapping.items()
    )[:10]:

        safe_mapping_records.append({

            "Column":
                column,

            "Original Masked":
                mask_detected_value(
                    original
                ),

            "Synthetic":
                synthetic

        })

safe_mapping_df = pd.DataFrame(
    safe_mapping_records
)

display(
    safe_mapping_df
)

# ============================================================
# Apply Deterministic Identifier Mapping
# ============================================================

df_identifier_protected = (
    df_original.copy(deep=True)
)

for column, mapping in (
    identifier_mappings.items()
):

    df_identifier_protected[
        column
    ] = (
        df_identifier_protected[
            column
        ]
        .astype("string")
        .map(mapping)
    )

print(
    "✅ Identifier mappings applied"
)

# ============================================================
# Relationship Preservation Check
# ============================================================

relationship_checks = []

for column in IDENTIFIER_COLUMNS:

    original_unique = (
        df_original[column]
        .nunique(
            dropna=True
        )
    )

    protected_unique = (
        df_identifier_protected[column]
        .nunique(
            dropna=True
        )
    )

    relationship_checks.append({

        "Column":
            column,

        "Original Unique":
            int(
                original_unique
            ),

        "Protected Unique":
            int(
                protected_unique
            ),

        "Preserved":
            original_unique
            == protected_unique

    })

relationship_check_df = pd.DataFrame(
    relationship_checks
)

display(
    relationship_check_df
)

# ============================================================
# Duplicate Structure Verification
# ============================================================

for column in IDENTIFIER_COLUMNS:

    original_counts = (
        df_original[column]
        .value_counts(
            dropna=True
        )
        .sort_values()
        .tolist()
    )

    protected_counts = (
        df_identifier_protected[column]
        .value_counts(
            dropna=True
        )
        .sort_values()
        .tolist()
    )

    if original_counts != protected_counts:

        raise RuntimeError(
            f"Relationship structure "
            f"changed for column: {column}"
        )

print(
    "✅ Identifier relationship "
    "structure preserved"
)

# ============================================================
# Protected Dataset Preview
# ============================================================

comparison_columns = [
    column
    for column in IDENTIFIER_COLUMNS
    if column in df_original.columns
]

print("Original:")

display(
    df_original[
        comparison_columns
    ].head(10)
)

print(
    "Protected:"
)

display(
    df_identifier_protected[
        comparison_columns
    ].head(10)
)

# ============================================================
# Mapping Integrity Hash
# ============================================================

mapping_serializable = {}

for column, mapping in (
    identifier_mappings.items()
):

    mapping_serializable[column] = (
        mapping
    )

mapping_json = json.dumps(
    mapping_serializable,
    sort_keys=True,
    ensure_ascii=False
)

mapping_hash = hashlib.sha256(
    mapping_json.encode(
        "utf-8"
    )
).hexdigest()

print(
    "Identifier mapping SHA-256:"
)

print(
    mapping_hash
)

# ============================================================
# Protected Dataset
# ============================================================

df_protected = (
    df_identifier_protected.copy(
        deep=True
    )
)

print(
    "✅ Protected dataset created"
)

print(
    f"Shape: {df_protected.shape}"
)

# ============================================================
# Original Dataset Integrity
# ============================================================

current_original_hash = hashlib.sha256(
    pd.util.hash_pandas_object(
        df_original,
        index=True
    ).values
).hexdigest()

if current_original_hash != original_hash:

    raise RuntimeError(
        "🚨 Original dataset was modified."
    )

print(
    "✅ Original dataset remains unchanged"
)

# ============================================================
# Count Identifier Transformations
# ============================================================

identifier_change_summary = []

for column in IDENTIFIER_COLUMNS:

    original_series = (
        df_original[column]
        .astype("string")
    )

    protected_series = (
        df_protected[column]
        .astype("string")
    )

    changed = (
        original_series
        != protected_series
    )

    changed_count = int(
        changed.fillna(False).sum()
    )

    identifier_change_summary.append({

        "Column":
            column,

        "Rows Changed":
            changed_count,

        "Original Unique":
            int(
                original_series
                .nunique(
                    dropna=True
                )
            ),

        "Protected Unique":
            int(
                protected_series
                .nunique(
                    dropna=True
                )
            )

    })

identifier_change_summary_df = (
    pd.DataFrame(
        identifier_change_summary
    )
)

display(
    identifier_change_summary_df
)

# ============================================================
# Save Protected Intermediate Dataset
# ============================================================

PROTECTED_DATASET_PATH = (
    "/content/"
    "protected_identifier_dataset.csv"
)

df_protected.to_csv(
    PROTECTED_DATASET_PATH,
    index=False
)

print(
    f"✅ Protected dataset saved:\n"
    f"{PROTECTED_DATASET_PATH}"
)

# ============================================================
# Protected Dataset SHA-256
# ============================================================

with open(
    PROTECTED_DATASET_PATH,
    "rb"
) as file:

    protected_file_hash = (
        hashlib.sha256(
            file.read()
        ).hexdigest()
    )

print(
    "Protected dataset SHA-256:"
)

print(
    protected_file_hash
)

# ============================================================
# Anonymization Audit Record
# ============================================================

anonymization_audit = {

    "input_dataset":
        DATASET_PATH,

    "output_dataset":
        PROTECTED_DATASET_PATH,

    "rows":
        int(
            df_original.shape[0]
        ),

    "columns":
        int(
            df_original.shape[1]
        ),

    "identifier_columns":
        IDENTIFIER_COLUMNS,

    "identifier_mapping_hash":
        mapping_hash,

    "protected_dataset_hash":
        protected_file_hash,

    "relationship_preserved":
        bool(
            relationship_check_df[
                "Preserved"
            ].all()
        ),

    "original_dataset_modified":
        False

}

print(
    json.dumps(
        anonymization_audit,
        indent=4
    )
)

# ============================================================
# Save Anonymization Audit
# ============================================================

AUDIT_PATH = (
    f"{ANONYMIZATION_REPORT_FOLDER}/"
    "anonymization_audit.json"
)

with open(
    AUDIT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        anonymization_audit,
        file,
        indent=4,
        ensure_ascii=False
    )

print(
    f"✅ Audit report saved:\n"
    f"{AUDIT_PATH}"
)

# ============================================================
# Final Verification
# ============================================================

print("=" * 70)
print(
    "AVENTRA SHIELD — IDENTIFIER PROTECTION"
)
print("=" * 70)

print()

print(
    f"Identifier columns      : "
    f"{len(IDENTIFIER_COLUMNS)}"
)

print(
    f"Relationship preserved  : "
    f"{anonymization_audit['relationship_preserved']}"
)

print(
    f"Original modified       : "
    f"{anonymization_audit['original_dataset_modified']}"
)

print(
    f"Protected dataset       : "
    f"{PROTECTED_DATASET_PATH}"
)

print()

display(
    identifier_change_summary_df
)

print()

print("=" * 70)

# ============================================================
# Direct Presidio PII Columns
# ============================================================

DIRECT_PII_COLUMNS = []

if not presidio_detection_df.empty:

    DIRECT_PII_COLUMNS = sorted(
        presidio_detection_df[
            "Column"
        ]
        .unique()
        .tolist()
    )

# Remove identifier columns because they
# were already protected using deterministic mapping.

DIRECT_PII_COLUMNS = [
    column
    for column in DIRECT_PII_COLUMNS
    if column not in IDENTIFIER_COLUMNS
]

print("Direct PII columns:")

for column in DIRECT_PII_COLUMNS:
    print(f"  • {column}")

# ============================================================
# Presidio Entity Configuration
# ============================================================

def create_entity_operators(
    results
):

    operators = {}

    for result in results:

        entity_type = (
            result.entity_type
        )

        operators[
            entity_type
        ] = get_operator_for_entity(
            entity_type
        )

    return operators

# ============================================================
# Anonymize Single Cell
# ============================================================

def anonymize_cell(
    value,
    language="en"
):

    if pd.isna(value):

        return value, []

    text = str(value).strip()

    if not text:

        return value, []

    results = analyzer.analyze(
        text=text,
        language=language
    )

    if not results:

        return value, []

    operators = (
        create_entity_operators(
            results
        )
    )

    anonymized_result = (
        anonymizer.anonymize(
            text=text,
            analyzer_results=results,
            operators=operators
        )
    )

    detections = []

    for result in results:

        detections.append({

            "entity":
                result.entity_type,

            "confidence":
                float(
                    result.score
                )

        })

    return (
        anonymized_result.text,
        detections
    )

# ============================================================
# Direct PII Test
# ============================================================

sample = (
    "Contact Rahul at "
    "rahul@example.com "
    "or +91 9876543210."
)

protected_value, detections = (
    anonymize_cell(sample)
)

print("Original:")
print(sample)

print()

print("Protected:")
print(protected_value)

print()

print("Detected entities:")

for detection in detections:

    print(
        f"  {detection['entity']} "
        f"→ "
        f"{detection['confidence']:.4f}"
    )

# ============================================================
# Direct PII Audit
# ============================================================

direct_pii_audit = []

for column in DIRECT_PII_COLUMNS:

    column_results = (
        presidio_detection_df[
            presidio_detection_df[
                "Column"
            ] == column
        ]
    )

    for _, result in (
        column_results.iterrows()
    ):

        direct_pii_audit.append({

            "Column":
                column,

            "Entity":
                result["Entity"],

            "Category":
                result["Category"],

            "Confidence":
                result["Confidence"],

            "Risk Level":
                result["Risk Level"]

        })

direct_pii_audit_df = pd.DataFrame(
    direct_pii_audit
)

display(
    direct_pii_audit_df
)

# ============================================================
# Apply Presidio Anonymization
# ============================================================

direct_pii_changes = []

for column in DIRECT_PII_COLUMNS:

    for row_index in df_protected.index:

        original_value = (
            df_protected.at[
                row_index,
                column
            ]
        )

        if pd.isna(original_value):
            continue

        protected_value, detections = (
            anonymize_cell(
                original_value
            )
        )

        if detections:

            df_protected.at[
                row_index,
                column
            ] = protected_value

            direct_pii_changes.append({

                "Row":
                    int(row_index),

                "Column":
                    column,

                "Entities":
                    ", ".join(
                        sorted(
                            set(
                                d["entity"]
                                for d in detections
                            )
                        )
                    )

            })

print(
    f"✅ Direct PII anonymization completed"
)

print(
    f"Cells transformed: "
    f"{len(direct_pii_changes)}"
)

# ============================================================
# Direct PII Change Report
# ============================================================

direct_pii_changes_df = pd.DataFrame(
    direct_pii_changes
)

if direct_pii_changes_df.empty:

    print(
        "No direct PII cells were transformed."
    )

else:

    display(
        direct_pii_changes_df.head(20)
    )

# ============================================================
# Re-check Identifier Relationships
# ============================================================

for column in IDENTIFIER_COLUMNS:

    original_counts = (
        df_original[column]
        .value_counts(
            dropna=True
        )
        .sort_values()
        .tolist()
    )

    protected_counts = (
        df_protected[column]
        .value_counts(
            dropna=True
        )
        .sort_values()
        .tolist()
    )

    if original_counts != protected_counts:

        raise RuntimeError(
            "Identifier relationship "
            f"changed for: {column}"
        )

print(
    "✅ Identifier relationships remain intact"
)

# ============================================================
# Shape Verification
# ============================================================

if df_original.shape != df_protected.shape:

    raise RuntimeError(
        "Dataset shape changed "
        "during anonymization."
    )

print(
    "✅ Dataset shape preserved"
)

print(
    f"Shape: {df_protected.shape}"
)

# ============================================================
# Null Count Verification
# ============================================================

original_nulls = (
    df_original.isna().sum()
)

protected_nulls = (
    df_protected.isna().sum()
)

null_comparison_df = pd.DataFrame({

    "Original Nulls":
        original_nulls,

    "Protected Nulls":
        protected_nulls

})

null_comparison_df[
    "Preserved"
] = (
    null_comparison_df[
        "Original Nulls"
    ]
    ==
    null_comparison_df[
        "Protected Nulls"
    ]
)

display(
    null_comparison_df
)

# ============================================================
# Null Structure Safety Check
# ============================================================

if not null_comparison_df[
    "Preserved"
].all():

    raise RuntimeError(
        "Null structure changed "
        "during anonymization."
    )

print(
    "✅ Null structure preserved"
)

# ============================================================
# Data Type Comparison
# ============================================================

dtype_comparison_df = pd.DataFrame({

    "Original Type":
        df_original.dtypes.astype(str),

    "Protected Type":
        df_protected.dtypes.astype(str)

})

dtype_comparison_df[
    "Same Type"
] = (
    dtype_comparison_df[
        "Original Type"
    ]
    ==
    dtype_comparison_df[
        "Protected Type"
    ]
)

display(
    dtype_comparison_df
)

# ============================================================
# Protected Dataset Statistics
# ============================================================

protected_statistics = {

    "rows":
        int(
            df_protected.shape[0]
        ),

    "columns":
        int(
            df_protected.shape[1]
        ),

    "null_cells":
        int(
            df_protected.isna()
            .sum()
            .sum()
        ),

    "identifier_columns":
        len(
            IDENTIFIER_COLUMNS
        ),

    "direct_pii_columns":
        len(
            DIRECT_PII_COLUMNS
        ),

    "direct_pii_cells_changed":
        len(
            direct_pii_changes_df
        )

}

print(
    json.dumps(
        protected_statistics,
        indent=4
    )
)

# ============================================================
# Save Final Protected Intermediate Dataset
# ============================================================

FINAL_PROTECTED_PATH = (
    "/content/"
    "protected_dataset.csv"
)

df_protected.to_csv(
    FINAL_PROTECTED_PATH,
    index=False
)

print(
    f"✅ Protected dataset saved:\n"
    f"{FINAL_PROTECTED_PATH}"
)

# ============================================================
# Protected Dataset Integrity Hash
# ============================================================

with open(
    FINAL_PROTECTED_PATH,
    "rb"
) as file:

    final_protected_hash = (
        hashlib.sha256(
            file.read()
        ).hexdigest()
    )

print(
    "Protected dataset SHA-256:"
)

print(
    final_protected_hash
)

# ============================================================
# Final Anonymization Audit
# ============================================================

final_anonymization_audit = {

    "input_dataset":
        DATASET_PATH,

    "output_dataset":
        FINAL_PROTECTED_PATH,

    "rows":
        int(
            df_protected.shape[0]
        ),

    "columns":
        int(
            df_protected.shape[1]
        ),

    "identifier_columns":
        IDENTIFIER_COLUMNS,

    "direct_pii_columns":
        DIRECT_PII_COLUMNS,

    "identifier_relationships_preserved":
        True,

    "dataset_shape_preserved":
        (
            df_original.shape
            ==
            df_protected.shape
        ),

    "null_structure_preserved":
        bool(
            null_comparison_df[
                "Preserved"
            ].all()
        ),

    "original_dataset_modified":
        False,

    "protected_dataset_sha256":
        final_protected_hash,

    "mapping_sha256":
        mapping_hash

}

print(
    json.dumps(
        final_anonymization_audit,
        indent=4
    )
)

# ============================================================
# Save Final Audit
# ============================================================

FINAL_AUDIT_PATH = (
    f"{ANONYMIZATION_REPORT_FOLDER}/"
    "final_anonymization_audit.json"
)

with open(
    FINAL_AUDIT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        final_anonymization_audit,
        file,
        indent=4,
        ensure_ascii=False
    )

print(
    f"✅ Final audit saved:\n"
    f"{FINAL_AUDIT_PATH}"
)

# ============================================================
# FINAL CHECK
# ============================================================

print("=" * 75)
print(
    "       AVENTRA SHIELD — ANONYMIZATION COMPLETE"
)
print("=" * 75)

print()

print(
    f"Original rows              : "
    f"{df_original.shape[0]}"
)

print(
    f"Protected rows             : "
    f"{df_protected.shape[0]}"
)

print(
    f"Original columns           : "
    f"{df_original.shape[1]}"
)

print(
    f"Protected columns          : "
    f"{df_protected.shape[1]}"
)

print()

print(
    f"Identifier columns         : "
    f"{len(IDENTIFIER_COLUMNS)}"
)

print(
    f"Direct PII columns         : "
    f"{len(DIRECT_PII_COLUMNS)}"
)

print(
    f"Direct PII cells changed   : "
    f"{len(direct_pii_changes_df)}"
)

print()

print(
    f"Relationships preserved    : "
    f"{final_anonymization_audit['identifier_relationships_preserved']}"
)

print(
    f"Null structure preserved   : "
    f"{final_anonymization_audit['null_structure_preserved']}"
)

print(
    f"Original modified          : "
    f"{final_anonymization_audit['original_dataset_modified']}"
)

print()

print(
    f"Output:\n{FINAL_PROTECTED_PATH}"
)

print()

print("=" * 75)

# ============================================================
# Load Protected Dataset
# ============================================================

if not os.path.exists(FINAL_PROTECTED_PATH):
    raise FileNotFoundError(
        f"Protected dataset not found: "
        f"{FINAL_PROTECTED_PATH}"
    )

df_protected = pd.read_csv(
    FINAL_PROTECTED_PATH
)

print("✅ Protected dataset loaded")

print(
    f"Rows    : {df_protected.shape[0]}"
)

print(
    f"Columns : {df_protected.shape[1]}"
)

display(
    df_protected.head()
)

# ============================================================
# Shape Validation
# ============================================================

if (
    df_original.shape
    !=
    df_protected.shape
):

    raise RuntimeError(
        "Protected dataset shape differs "
        "from original dataset."
    )

print(
    "✅ Dataset shape preserved"
)

# ============================================================
# Re-scan Protected Dataset With Presidio
# ============================================================

protected_pii_detections = []

for column in df_protected.columns:

    for row_index, value in (
        df_protected[column].items()
    ):

        if pd.isna(value):
            continue

        text = str(value).strip()

        if not text:
            continue

        try:

            results = analyzer.analyze(
                text=text,
                language="en"
            )

            for result in results:

                protected_pii_detections.append({

                    "Row":
                        int(row_index),

                    "Column":
                        column,

                    "Entity":
                        result.entity_type,

                    "Confidence":
                        round(
                            float(
                                result.score
                            ),
                            4
                        )
                }
                )

        except Exception as error:

            print(
                f"⚠️ Error in "
                f"{column}[{row_index}]: "
                f"{error}"
            )

protected_pii_df = pd.DataFrame(
    protected_pii_detections
)

print(
    "Protected dataset scan completed."
)

print(
    f"PII detections after protection: "
    f"{len(protected_pii_df)}"
)

# ============================================================
# Remaining PII
# ============================================================

if protected_pii_df.empty:

    print(
        "✅ No PII detected in protected dataset."
    )

else:

    display(
        protected_pii_df.head(20)
    )

# ============================================================
# Original Identifier Leakage Check
# ============================================================

identifier_leakage_results = []

for column in IDENTIFIER_COLUMNS:

    original_values = set(
        df_original[column]
        .dropna()
        .astype(str)
        .tolist()
    )

    protected_values = set(
        df_protected[column]
        .dropna()
        .astype(str)
        .tolist()
    )

    leaked_values = (
        original_values
        .intersection(
            protected_values
        )
    )

    identifier_leakage_results.append({

        "Column":
            column,

        "Original Unique":
            len(original_values),

        "Protected Unique":
            len(protected_values),

        "Leaked Original Values":
            len(leaked_values),

        "Leakage Detected":
            len(leaked_values) > 0

    })

identifier_leakage_df = pd.DataFrame(
    identifier_leakage_results
)

display(
    identifier_leakage_df
)

# ============================================================
# Identifier Leakage Safety Check
# ============================================================

if identifier_leakage_df[
    "Leakage Detected"
].any():

    leaked_columns = (
        identifier_leakage_df[
            identifier_leakage_df[
                "Leakage Detected"
            ]
        ]["Column"]
        .tolist()
    )

    raise RuntimeError(
        "🚨 Original identifier values "
        "remain in protected dataset: "
        f"{leaked_columns}"
    )

print(
    "✅ No original identifier values "
    "detected in protected identifier columns"
)

# ============================================================
# Original → Protected Value Overlap
# ============================================================

overlap_results = []

for column in df_original.columns:

    original_values = set(
        df_original[column]
        .dropna()
        .astype(str)
    )

    protected_values = set(
        df_protected[column]
        .dropna()
        .astype(str)
    )

    overlap = (
        original_values
        .intersection(
            protected_values
        )
    )

    overlap_results.append({

        "Column":
            column,

        "Original Unique":
            len(original_values),

        "Protected Unique":
            len(protected_values),

        "Exact Overlap":
            len(overlap),

        "Overlap Ratio":
            round(
                (
                    len(overlap)
                    /
                    max(
                        len(original_values),
                        1
                    )
                ),
                4
            )

    })

value_overlap_df = pd.DataFrame(
    overlap_results
)

display(
    value_overlap_df
)

# ============================================================
# Identifier Consistency Validation
# ============================================================

identifier_consistency = []

for column in IDENTIFIER_COLUMNS:

    grouped = (
        df_protected
        .groupby(column)
        .size()
    )

    original_unique = (
        df_original[column]
        .nunique(
            dropna=True
        )
    )

    protected_unique = (
        df_protected[column]
        .nunique(
            dropna=True
        )
    )

    identifier_consistency.append({

        "Column":
            column,

        "Original Unique":
            int(
                original_unique
            ),

        "Protected Unique":
            int(
                protected_unique
            ),

        "Unique Count Preserved":
            (
                original_unique
                ==
                protected_unique
            ),

        "Protected Values":
            len(grouped)

    })

identifier_consistency_df = pd.DataFrame(
    identifier_consistency
)

display(
    identifier_consistency_df
)

# ============================================================
# Duplicate Frequency Structure
# ============================================================

duplicate_structure_results = []

for column in IDENTIFIER_COLUMNS:

    original_frequency = sorted(
        df_original[column]
        .dropna()
        .astype(str)
        .value_counts()
        .tolist()
    )

    protected_frequency = sorted(
        df_protected[column]
        .dropna()
        .astype(str)
        .value_counts()
        .tolist()
    )

    preserved = (
        original_frequency
        ==
        protected_frequency
    )

    duplicate_structure_results.append({

        "Column":
            column,

        "Original Frequency Structure":
            str(
                original_frequency
            ),

        "Protected Frequency Structure":
            str(
                protected_frequency
            ),

        "Preserved":
            preserved

    })

duplicate_structure_df = pd.DataFrame(
    duplicate_structure_results
)

display(
    duplicate_structure_df
)

# ============================================================
# Relationship Safety Check
# ============================================================

if not duplicate_structure_df[
    "Preserved"
].all():

    raise RuntimeError(
        "🚨 Identifier relationship "
        "structure was changed."
    )

print(
    "✅ Identifier frequency structure preserved"
)

# ============================================================
# Null Structure Validation
# ============================================================

original_null_counts = (
    df_original.isna().sum()
)

protected_null_counts = (
    df_protected.isna().sum()
)

null_validation_df = pd.DataFrame({

    "Original Nulls":
        original_null_counts,

    "Protected Nulls":
        protected_null_counts

})

null_validation_df[
    "Preserved"
] = (
    null_validation_df[
        "Original Nulls"
    ]
    ==
    null_validation_df[
        "Protected Nulls"
    ]
)

display(
    null_validation_df
)

# ============================================================
# Row-Level Integrity
# ============================================================

original_index = (
    df_original.index
)

protected_index = (
    df_protected.index
)

if not original_index.equals(
    protected_index
):

    raise RuntimeError(
        "Row index structure changed."
    )

print(
    "✅ Row structure preserved"
)

# ============================================================
# Privacy Validation Metrics
# ============================================================

presidio_remaining_count = int(
    len(
        protected_pii_df
    )
)

identifier_leakage_count = int(
    identifier_leakage_df[
        "Leaked Original Values"
    ].sum()
)

relationship_failures = int(
    (
        ~duplicate_structure_df[
            "Preserved"
        ]
    ).sum()
)

null_structure_failures = int(
    (
        ~null_validation_df[
            "Preserved"
        ]
    ).sum()
)

privacy_metrics = {

    "presidio_remaining_detections":
        presidio_remaining_count,

    "original_identifier_leakage":
        identifier_leakage_count,

    "relationship_structure_failures":
        relationship_failures,

    "null_structure_failures":
        null_structure_failures,

    "row_count_preserved":
        (
            len(df_original)
            ==
            len(df_protected)
        ),

    "column_count_preserved":
        (
            len(df_original.columns)
            ==
            len(df_protected.columns)
        )

}

print(
    json.dumps(
        privacy_metrics,
        indent=4
    )
)

# ============================================================
# Privacy Validation Decision
# ============================================================

privacy_validation_passed = (

    privacy_metrics[
        "original_identifier_leakage"
    ] == 0

    and

    privacy_metrics[
        "relationship_structure_failures"
    ] == 0

    and

    privacy_metrics[
        "null_structure_failures"
    ] == 0

    and

    privacy_metrics[
        "row_count_preserved"
    ]

    and

    privacy_metrics[
        "column_count_preserved"
    ]
)

if privacy_validation_passed:

    print(
        "✅ PRIVACY VALIDATION PASSED"
    )

else:

    print(
        "❌ PRIVACY VALIDATION FAILED"
    )

# ============================================================
# Privacy Validation Report
# ============================================================

privacy_validation_report = {

    "dataset":
        os.path.basename(
            FINAL_PROTECTED_PATH
        ),

    "validation_status":
        (
            "PASSED"
            if privacy_validation_passed
            else "FAILED"
        ),

    "metrics":
        privacy_metrics,

    "identifier_columns":
        IDENTIFIER_COLUMNS,

    "direct_pii_columns":
        DIRECT_PII_COLUMNS,

    "protected_dataset_sha256":
        final_protected_hash,

    "mapping_sha256":
        mapping_hash

}

print(
    json.dumps(
        privacy_validation_report,
        indent=4
    )
)

# ============================================================
# Save Privacy Validation Report
# ============================================================

PRIVACY_VALIDATION_PATH = (
    f"{ANONYMIZATION_REPORT_FOLDER}/"
    "privacy_validation_report.json"
)

with open(
    PRIVACY_VALIDATION_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        privacy_validation_report,
        file,
        indent=4,
        ensure_ascii=False
    )

print(
    f"✅ Privacy validation report saved:\n"
    f"{PRIVACY_VALIDATION_PATH}"
)

# ============================================================
# Save Validation Tables
# ============================================================

identifier_leakage_df.to_csv(
    f"{ANONYMIZATION_REPORT_FOLDER}/"
    "identifier_leakage_check.csv",
    index=False
)

value_overlap_df.to_csv(
    f"{ANONYMIZATION_REPORT_FOLDER}/"
    "value_overlap_check.csv",
    index=False
)

identifier_consistency_df.to_csv(
    f"{ANONYMIZATION_REPORT_FOLDER}/"
    "identifier_consistency_check.csv",
    index=False
)

duplicate_structure_df.to_csv(
    f"{ANONYMIZATION_REPORT_FOLDER}/"
    "duplicate_structure_check.csv",
    index=False
)

null_validation_df.to_csv(
    f"{ANONYMIZATION_REPORT_FOLDER}/"
    "null_structure_check.csv"
    ,
    index=True
)

print(
    "✅ Validation tables saved"
)

# ============================================================
# FINAL PRIVACY VALIDATION
# ============================================================

print("=" * 75)
print(
    "       AVENTRA SHIELD — PRIVACY VALIDATION"
)
print("=" * 75)

print()

print(
    f"Presidio remaining detections : "
    f"{presidio_remaining_count}"
)

print(
    f"Original identifier leakage   : "
    f"{identifier_leakage_count}"
)

print(
    f"Relationship failures         : "
    f"{relationship_failures}"
)

print(
    f"Null structure failures       : "
    f"{null_structure_failures}"
)

print(
    f"Row count preserved            : "
    f"{privacy_metrics['row_count_preserved']}"
)

print(
    f"Column count preserved         : "
    f"{privacy_metrics['column_count_preserved']}"
)

print()

if privacy_validation_passed:

    print(
        "✅ PRIVACY VALIDATION PASSED"
    )

else:

    print(
        "❌ PRIVACY VALIDATION FAILED"
    )

print()

print(
    "Protected dataset:"
)

print(
    FINAL_PROTECTED_PATH
)

print()

print("=" * 75)

