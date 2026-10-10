!pip install -q "presidio-analyzer==2.2.364" "presidio-anonymizer==2.2.364"

import importlib.metadata as metadata

print("cryptography:", metadata.version("cryptography"))
print("Presidio Analyzer:", metadata.version("presidio-analyzer"))
print("Presidio Anonymizer:", metadata.version("presidio-anonymizer"))

from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine

analyzer = AnalyzerEngine()
anonymizer = AnonymizerEngine()

print("✅ AnalyzerEngine initialized")
print("✅ AnonymizerEngine initialized")

from presidio_analyzer import RecognizerResult

print("✅ Presidio imports successful")

text = "My email is sahithi@example.com"

results = analyzer.analyze(
    text=text,
    language="en"
)

for result in results:
    print(
        f"Entity: {result.entity_type}"
    )
    print(
        f"Score: {result.score:.4f}"
    )
    print(
        f"Start: {result.start}"
    )
    print(
        f"End: {result.end}"
    )
    print()

test_text = """
My name is Rahul Sharma.
My email is rahul@example.com.
My phone number is 9876543210.
I live in Hyderabad.
"""

results = analyzer.analyze(
    text=test_text,
    language="en"
)

for result in results:

    detected_value = test_text[
        result.start:result.end
    ]

    print(
        f"Entity     : {result.entity_type}"
    )

    print(
        f"Value      : {detected_value}"
    )

    print(
        f"Confidence : {result.score:.4f}"
    )

    print("-" * 50)

recognizers = analyzer.registry.get_recognizers(
    language="en",
    all_fields=True
)

print(
    f"English recognizers available: "
    f"{len(recognizers)}"
)

for recognizer in recognizers:
    print(f"- {recognizer.name}")

supported_entities = set()

for recognizer in recognizers:

    for entity in recognizer.supported_entities:

        supported_entities.add(
            entity
        )

print(
    "Supported entities:"
)

for entity in sorted(
    supported_entities
):

    print(
        f"- {entity}"
    )

def analyze_text_with_presidio(
    text,
    language="en"
):
    """
    Analyze text using Microsoft Presidio.

    Returns:
        List of Presidio RecognizerResult objects.
    """

    if text is None:

        return []

    text = str(text).strip()

    if not text:

        return []

    results = analyzer.analyze(
        text=text,
        language=language
    )

    return results

sample_text = (
    "Contact me at "
    "sahithi@example.com"
)

results = analyze_text_with_presidio(
    sample_text
)

for result in results:

    print(
        "Entity:",
        result.entity_type
    )

    print(
        "Score:",
        round(
            result.score,
            4
        )
    )

    print(
        "Detected:",
        sample_text[
            result.start:result.end
        ]
    )

def presidio_results_to_dataframe(
    text,
    results
):

    records = []

    for result in results:

        detected_value = text[
            result.start:result.end
        ]

        records.append({

            "Entity Type":
                result.entity_type,

            "Detected Value":
                detected_value,

            "Start":
                result.start,

            "End":
                result.end,

            "Confidence":
                round(
                    float(
                        result.score
                    ),
                    4
                )

        })

    return pd.DataFrame(
        records
    )

sample_text = """
My name is Rahul Sharma.
My email is rahul@example.com.
My phone number is 9876543210.
"""

results = analyze_text_with_presidio(
    sample_text
)

presidio_test_df = (
    presidio_results_to_dataframe(
        sample_text,
        results
    )
)

display(
    presidio_test_df
)

from presidio_analyzer import (
    Pattern,
    PatternRecognizer
)

print("✅ Custom recognizer classes imported")

# ============================================================
# Indian PAN Recognizer
# ============================================================

pan_pattern = Pattern(
    name="indian_pan_pattern",
    regex=r"\b[A-Z]{5}[0-9]{4}[A-Z]\b",
    score=0.95
)

pan_recognizer = PatternRecognizer(
    supported_entity="IN_PAN",
    patterns=[pan_pattern],
    name="Indian PAN Recognizer"
)

print("✅ PAN recognizer created")

# ============================================================
# Indian Aadhaar Recognizer
# ============================================================

aadhaar_pattern = Pattern(
    name="indian_aadhaar_pattern",
    regex=r"\b[2-9][0-9]{3}[\s-]?[0-9]{4}[\s-]?[0-9]{4}\b",
    score=0.90
)

aadhaar_recognizer = PatternRecognizer(
    supported_entity="IN_AADHAAR",
    patterns=[aadhaar_pattern],
    name="Indian Aadhaar Recognizer"
)

print("✅ Aadhaar recognizer created")

# ============================================================
# Indian IFSC Recognizer
# ============================================================

ifsc_pattern = Pattern(
    name="indian_ifsc_pattern",
    regex=r"\b[A-Z]{4}0[A-Z0-9]{6}\b",
    score=0.90
)

ifsc_recognizer = PatternRecognizer(
    supported_entity="IN_IFSC",
    patterns=[ifsc_pattern],
    name="Indian IFSC Recognizer"
)

print("✅ IFSC recognizer created")

# ============================================================
# Indian Phone Recognizer
# ============================================================

indian_phone_pattern = Pattern(
    name="indian_phone_pattern",
    regex=r"(?<!\d)(?:\+91[\s-]?)?[6-9][0-9]{9}(?!\d)",
    score=0.85
)

indian_phone_recognizer = PatternRecognizer(
    supported_entity="IN_PHONE_NUMBER",
    patterns=[indian_phone_pattern],
    name="Indian Phone Number Recognizer"
)

print("✅ Indian phone recognizer created")

# ============================================================
# Register Custom Recognizers
# ============================================================

analyzer.registry.add_recognizer(
    pan_recognizer
)

analyzer.registry.add_recognizer(
    aadhaar_recognizer
)

analyzer.registry.add_recognizer(
    ifsc_recognizer
)

analyzer.registry.add_recognizer(
    indian_phone_recognizer
)

print("✅ All custom Indian recognizers registered")

custom_recognizer_names = [
    recognizer.name
    for recognizer in analyzer.registry.get_recognizers(
        language="en",
        all_fields=True
    )
    if recognizer.name in [
        "Indian PAN Recognizer",
        "Indian Aadhaar Recognizer",
        "Indian IFSC Recognizer",
        "Indian Phone Number Recognizer"
    ]
]

print("Registered custom recognizers:")

if custom_recognizer_names:
    for name in custom_recognizer_names:
        print(f"  ✓ {name}")
else:
    print("  None")

recognizers = analyzer.registry.get_recognizers(
    language="en",
    all_fields=True
)

print(f"Total English recognizers: {len(recognizers)}")

for recognizer in recognizers:
    print(f"✓ {recognizer.name}")

# ============================================================
# PAN Test
# ============================================================

text = (
    "The PAN number is ABCDE1234F."
)

results = analyzer.analyze(
    text=text,
    language="en"
)

for result in results:

    detected = text[
        result.start:result.end
    ]

    print(
        f"Entity      : {result.entity_type}"
    )

    print(
        f"Value       : {detected}"
    )

    print(
        f"Confidence  : {result.score:.4f}"
    )

    print()

# ============================================================
# Aadhaar Test
# ============================================================

text = (
    "Aadhaar number: 2345 6789 0123"
)

results = analyzer.analyze(
    text=text,
    language="en"
)

for result in results:

    print(
        result.entity_type,
        "→",
        text[
            result.start:result.end
        ],
        "→",
        round(
            result.score,
            4
        )
    )

# ============================================================
# IFSC Test
# ============================================================

text = (
    "Bank IFSC code is SBIN0001234"
)

results = analyzer.analyze(
    text=text,
    language="en"
)

for result in results:

    print(
        result.entity_type,
        "→",
        text[
            result.start:result.end
        ],
        "→",
        round(
            result.score,
            4
        )
    )

# ============================================================
# Indian Phone Test
# ============================================================

text = (
    "Call me at +91 9876543210"
)

results = analyzer.analyze(
    text=text,
    language="en"
)

for result in results:

    print(
        result.entity_type,
        "→",
        text[
            result.start:result.end
        ],
        "→",
        round(
            result.score,
            4
        )
    )

# ============================================================
# Combined Indian PII Test
# ============================================================

test_text = """
Customer name: Rahul Sharma
Email: rahul@example.com
Phone: +91 9876543210
PAN: ABCDE1234F
Aadhaar: 2345 6789 0123
Bank IFSC: SBIN0001234
"""

results = analyzer.analyze(
    text=test_text,
    language="en"
)

for result in results:

    detected_value = test_text[
        result.start:result.end
    ]

    print(
        f"Entity      : "
        f"{result.entity_type}"
    )

    print(
        f"Value       : "
        f"{detected_value}"
    )

    print(
        f"Confidence  : "
        f"{result.score:.4f}"
    )

    print("-" * 60)

# ============================================================
# Aventra Shield Entity Mapping
# ============================================================

AVENTRA_ENTITY_MAP = {

    "PERSON":
        "DIRECT_IDENTIFIER",

    "EMAIL_ADDRESS":
        "CONTACT_INFORMATION",

    "PHONE_NUMBER":
        "CONTACT_INFORMATION",

    "IN_PHONE_NUMBER":
        "CONTACT_INFORMATION",

    "IN_PAN":
        "GOVERNMENT_IDENTIFIER",

    "IN_AADHAAR":
        "GOVERNMENT_IDENTIFIER",

    "IN_IFSC":
        "FINANCIAL_INFORMATION",

    "CREDIT_CARD":
        "FINANCIAL_INFORMATION",

    "IBAN_CODE":
        "FINANCIAL_INFORMATION",

    "IP_ADDRESS":
        "NETWORK_IDENTIFIER",

    "LOCATION":
        "LOCATION_INFORMATION",

    "ADDRESS":
        "LOCATION_INFORMATION",

    "MEDICAL_LICENSE":
        "HEALTH_IDENTIFIER",

    "US_SSN":
        "GOVERNMENT_IDENTIFIER"

}

def convert_presidio_results(
    text,
    results
):

    records = []

    for result in results:

        entity = result.entity_type

        aventra_category = (
            AVENTRA_ENTITY_MAP.get(
                entity,
                "OTHER"
            )
        )

        detected_value = text[
            result.start:result.end
        ]

        records.append({

            "Entity":
                entity,

            "Aventra Category":
                aventra_category,

            "Detected Value":
                detected_value,

            "Start":
                result.start,

            "End":
                result.end,

            "Presidio Confidence":
                round(
                    float(
                        result.score
                    ),
                    4
                )

        })

    return pd.DataFrame(
        records
    )

aventra_test_df = (
    convert_presidio_results(
        test_text,
        results
    )
)

display(
    aventra_test_df
)

# ============================================================
# Load Actual Dataset
# ============================================================

DATASET_PATH = "/content/processed_dataset.csv"

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(
    DATASET_PATH
)

print("✅ Dataset loaded")
print(f"Rows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")

display(df.head())

# ============================================================
# Pre-scan Validation
# ============================================================

if df.empty:
    raise ValueError(
        "Dataset is empty."
    )

if df.shape[1] == 0:
    raise ValueError(
        "Dataset contains no columns."
    )

if df.notna().sum().sum() == 0:
    raise ValueError(
        "Dataset contains no non-null values."
    )

print("✅ Dataset validation passed")

print(
    f"Non-null cells: "
    f"{int(df.notna().sum().sum())}"
)

# ============================================================
# Safe PII Masking
# ============================================================

def mask_detected_value(value):

    if value is None:
        return None

    value = str(value)

    if len(value) <= 4:

        return "*" * len(value)

    if len(value) <= 8:

        return (
            value[:1]
            + "*" * (len(value) - 2)
            + value[-1:]
        )

    visible_start = 2
    visible_end = 2

    masked_length = (
        len(value)
        - visible_start
        - visible_end
    )

    return (
        value[:visible_start]
        + "*" * masked_length
        + value[-visible_end:]
    )

print(
    mask_detected_value(
        "ABCDE1234F"
    )
)

print(
    mask_detected_value(
        "9876543210"
    )
)

print(
    mask_detected_value(
        "rahul@example.com"
    )
)

def scan_cell_with_presidio(
    value,
    language="en"
):
    """
    Analyze a single cell using Presidio.

    Raw detected values are returned internally
    but will be masked before reporting.
    """

    if pd.isna(value):
        return []

    text = str(value).strip()

    if not text:
        return []

    try:

        results = analyzer.analyze(
            text=text,
            language=language
        )

        detections = []

        for result in results:

            detected_value = text[
                result.start:result.end
            ]

            detections.append({

                "entity":
                    result.entity_type,

                "category":
                    AVENTRA_ENTITY_MAP.get(
                        result.entity_type,
                        "OTHER"
                    ),

                "value":
                    detected_value,

                "confidence":
                    float(
                        result.score
                    )

            })

        return detections

    except Exception as error:

        print(
            f"⚠️ Presidio error: {error}"
        )

        return []

test_value = (
    "Contact me at "
    "rahul@example.com"
)

cell_results = scan_cell_with_presidio(
    test_value
)

for result in cell_results:

    print(
        "Entity:",
        result["entity"]
    )

    print(
        "Category:",
        result["category"]
    )

    print(
        "Masked:",
        mask_detected_value(
            result["value"]
        )
    )

    print(
        "Confidence:",
        round(
            result["confidence"],
            4
        )
    )

# ============================================================
# Full Dataset PII Scan
# ============================================================

all_detections = []

scan_errors = []

total_cells = int(
    df.notna().sum().sum()
)

processed_cells = 0

for column in df.columns:

    for row_index, value in (
        df[column].items()
    ):

        if pd.isna(value):
            continue

        processed_cells += 1

        detections = (
            scan_cell_with_presidio(
                value
            )
        )

        for detection in detections:

            all_detections.append({

                "Row":
                    int(row_index),

                "Column":
                    column,

                "Entity":
                    detection["entity"],

                "Category":
                    detection["category"],

                "Masked Value":
                    mask_detected_value(
                        detection["value"]
                    ),

                "Confidence":
                    round(
                        detection["confidence"],
                        4
                    )
            }
            )

print(
    f"Cells scanned: "
    f"{processed_cells}/{total_cells}"
)

print(
    f"PII detections: "
    f"{len(all_detections)}"
)

presidio_detection_df = pd.DataFrame(
    all_detections
)

if presidio_detection_df.empty:

    print(
        "No PII entities detected."
    )

else:

    display(
        presidio_detection_df.head(20)
    )

presidio_detection_df = pd.DataFrame(
    all_detections
)

if presidio_detection_df.empty:

    print(
        "No PII entities detected."
    )

else:

    display(
        presidio_detection_df.head(20)
    )

if presidio_detection_df.empty:

    entity_counts_df = pd.DataFrame(
        columns=[
            "Entity",
            "Count"
        ]
    )

else:

    entity_counts_df = (
        presidio_detection_df[
            "Entity"
        ]
        .value_counts()
        .rename_axis("Entity")
        .reset_index(
            name="Count"
        )
    )

display(
    entity_counts_df
)

if presidio_detection_df.empty:

    category_counts_df = pd.DataFrame(
        columns=[
            "Category",
            "Count"
        ]
    )

else:

    category_counts_df = (
        presidio_detection_df[
            "Category"
        ]
        .value_counts()
        .rename_axis("Category")
        .reset_index(
            name="Count"
        )
    )

display(
    category_counts_df
)

if presidio_detection_df.empty:

    column_pii_summary_df = pd.DataFrame(
        columns=[
            "Column",
            "Detection Count",
            "Entity Types",
            "Categories",
            "Maximum Confidence"
        ]
    )

else:

    column_pii_summary_df = (
        presidio_detection_df
        .groupby("Column")
        .agg(
            Detection_Count=(
                "Entity",
                "count"
            ),

            Entity_Types=(
                "Entity",
                lambda values:
                ", ".join(
                    sorted(
                        set(values)
                    )
                )
            ),

            Categories=(
                "Category",
                lambda values:
                ", ".join(
                    sorted(
                        set(values)
                    )
                )
            ),

            Maximum_Confidence=(
                "Confidence",
                "max"
            )
        )
        .reset_index()
    )

    column_pii_summary_df.rename(
        columns={
            "Detection_Count":
                "Detection Count",

            "Entity_Types":
                "Entity Types",

            "Maximum_Confidence":
                "Maximum Confidence"
        },
        inplace=True
    )

display(
    column_pii_summary_df
)

def calculate_pii_coverage(
    df,
    detection_df
):

    records = []

    for column in df.columns:

        non_null_count = int(
            df[column].notna().sum()
        )

        if detection_df.empty:

            detection_count = 0

        else:

            detection_count = int(
                (
                    detection_df[
                        "Column"
                    ] == column
                ).sum()
            )

        if non_null_count > 0:

            coverage = (
                detection_count /
                non_null_count
            ) * 100

        else:

            coverage = 0.0

        records.append({

            "Column":
                column,

            "Non-Null Values":
                non_null_count,

            "PII Detections":
                detection_count,

            "PII Coverage %":
                round(
                    coverage,
                    2
                )

        })

    return pd.DataFrame(
        records
    )

pii_coverage_df = (
    calculate_pii_coverage(
        df,
        presidio_detection_df
    )
)

display(
    pii_coverage_df
)

PII_CONFIDENCE_THRESHOLD = 0.70

if presidio_detection_df.empty:

    high_confidence_detections_df = (
        presidio_detection_df.copy()
    )

else:

    high_confidence_detections_df = (
        presidio_detection_df[
            presidio_detection_df[
                "Confidence"
            ]
            >= PII_CONFIDENCE_THRESHOLD
        ]
        .copy()
    )

print(
    f"Threshold: "
    f"{PII_CONFIDENCE_THRESHOLD}"
)

print(
    f"High-confidence detections: "
    f"{len(high_confidence_detections_df)}"
)

HIGH_RISK_CATEGORIES = {

    "GOVERNMENT_IDENTIFIER",

    "FINANCIAL_INFORMATION",

    "HEALTH_INFORMATION",

    "HEALTH_IDENTIFIER"

}

def get_risk_from_category(
    category,
    confidence
):

    if confidence < 0.70:

        return "LOW"

    if category in HIGH_RISK_CATEGORIES:

        if confidence >= 0.90:

            return "CRITICAL"

        return "HIGH"

    if category in {

        "DIRECT_IDENTIFIER",

        "CONTACT_INFORMATION",

        "LOCATION_INFORMATION",

        "NETWORK_IDENTIFIER"

    }:

        if confidence >= 0.90:

            return "HIGH"

        return "MEDIUM"

    return "LOW"

if not presidio_detection_df.empty:

    presidio_detection_df[
        "Risk Level"
    ] = presidio_detection_df.apply(

        lambda row:
        get_risk_from_category(

            row["Category"],

            row["Confidence"]

        ),

        axis=1
    )

display(
    presidio_detection_df.head(20)
)

pii_inventory = {

    "dataset": {

        "path":
            DATASET_PATH,

        "rows":
            int(df.shape[0]),

        "columns":
            int(df.shape[1])

    },

    "scan": {

        "total_cells_scanned":
            total_cells,

        "total_detections":
            int(
                len(
                    presidio_detection_df
                )
            ),

        "high_confidence_detections":
            int(
                len(
                    high_confidence_detections_df
                )
            )

    },

    "entities":
        entity_counts_df.to_dict(
            orient="records"
        ),

    "categories":
        category_counts_df.to_dict(
            orient="records"
        ),

    "columns":
        column_pii_summary_df.to_dict(
            orient="records"
        ),

    "coverage":
        pii_coverage_df.to_dict(
            orient="records"
        )

}

PII_INVENTORY_PATH = (
    f"{CONFIG['report_folder']}/"
    "presidio_pii_inventory.json"
)

with open(
    PII_INVENTORY_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        pii_inventory,
        file,
        indent=4,
        ensure_ascii=False,
        default=str
    )

print(
    f"✅ PII inventory saved:\n"
    f"{PII_INVENTORY_PATH}"
)

PII_DETECTION_PATH = (
    f"{CONFIG['report_folder']}/"
    "presidio_cell_detections.csv"
)

presidio_detection_df.to_csv(
    PII_DETECTION_PATH,
    index=False
)

print(
    f"✅ Detection report saved:\n"
    f"{PII_DETECTION_PATH}"
)

print("=" * 70)
print("        AVENTRA SHIELD — PRESIDIO SCAN")
print("=" * 70)

print()

print(
    f"Dataset rows       : {df.shape[0]}"
)

print(
    f"Dataset columns    : {df.shape[1]}"
)

print(
    f"Cells scanned      : {total_cells}"
)

print(
    f"PII detections     : "
    f"{len(presidio_detection_df)}"
)

print(
    f"High-confidence    : "
    f"{len(high_confidence_detections_df)}"
)

print()

if presidio_detection_df.empty:

    print(
        "No Presidio PII entities detected."
    )

else:

    print("Detected entities:")

    for _, row in (
        entity_counts_df.iterrows()
    ):

        print(
            f"  • {row['Entity']}: "
            f"{row['Count']}"
        )

print()

print("=" * 70)

import re

def normalize_column_name(column_name):
    """
    Normalize a column name for schema-based PII analysis.

    Examples:
        'Patient Name'       -> 'patient name'
        'patient_name'       -> 'patient name'
        'Patient-ID'         -> 'patient id'
        ' Aadhaar_Number '   -> 'aadhaar number'
    """
    name = str(column_name).strip().lower()

    # Replace separators with spaces
    name = re.sub(r"[_\-]+", " ", name)

    # Separate camelCase / PascalCase words
    name = re.sub(
        r"(?<=[a-z])(?=[A-Z])",
        " ",
        name
    )

    # Remove remaining special characters
    name = re.sub(r"[^a-z0-9\s]", " ", name)

    # Collapse multiple spaces
    name = re.sub(r"\s+", " ", name).strip()

    return name

test_columns = [
    "Patient Name",
    "patient_name",
    "Patient-ID",
    "Aadhaar_Number",
    "phoneNumber"
]

for column in test_columns:
    print(
        f"{column:20} -> "
        f"{normalize_column_name(column)}"
    )

import pandas as pd
import numpy as np

column_statistics = []

for column in df.columns:

    series = df[column]

    non_null = series.dropna()
    non_null_count = len(non_null)
    unique_count = series.nunique(dropna=True)

    if non_null_count > 0:
        uniqueness_ratio = unique_count / non_null_count
    else:
        uniqueness_ratio = 0.0

    if non_null_count > 0:
        average_length = (
            non_null.astype(str)
            .str.len()
            .mean()
        )
    else:
        average_length = 0.0

    column_statistics.append({
        "Column": column,
        "Unique Values": int(unique_count),
        "Non-Null Values": int(non_null_count),
        "Uniqueness Ratio": float(uniqueness_ratio),
        "Average Length": float(average_length)
    })

column_statistics_df = pd.DataFrame(
    column_statistics
)

display(column_statistics_df)

PII_COLUMN_PATTERNS = {
    "PERSON_NAME": [
        "name",
        "full name",
        "patient name",
        "customer name",
        "employee name",
        "person name"
    ],

    "EMAIL": [
        "email",
        "email address",
        "mail"
    ],

    "PHONE": [
        "phone",
        "phone number",
        "mobile",
        "mobile number",
        "contact number",
        "telephone"
    ],

    "AADHAAR": [
        "aadhaar",
        "aadhar",
        "aadhaar number",
        "aadhar number"
    ],

    "PAN": [
        "pan",
        "pan number",
        "pan card"
    ],

    "IFSC": [
        "ifsc",
        "ifsc code"
    ],

    "ADDRESS": [
        "address",
        "home address",
        "street address",
        "residential address"
    ],

    "DATE_OF_BIRTH": [
        "dob",
        "date of birth",
        "birth date"
    ],

    "ACCOUNT_NUMBER": [
        "account number",
        "bank account",
        "account no"
    ]
}


column_name_detection = []

for column in df.columns:

    normalized = normalize_column_name(column)

    detected_category = None
    confidence = 0.0

    for category, keywords in PII_COLUMN_PATTERNS.items():

        for keyword in keywords:

            normalized_keyword = normalize_column_name(
                keyword
            )

            if (
                normalized == normalized_keyword
                or normalized_keyword in normalized
            ):
                detected_category = category
                confidence = 1.0
                break

        if detected_category is not None:
            break

    column_name_detection.append({
        "Column": column,
        "Detected Category": detected_category,
        "Confidence": confidence
    })

column_name_detection_df = pd.DataFrame(
    column_name_detection
)

display(column_name_detection_df)

required_objects = [
    "df",
    "column_statistics_df",
    "column_name_detection_df",
    "normalize_column_name"
]

print("Notebook state:")
for name in required_objects:
    print(
        f"{'✓' if name in globals() else '✗'} {name}"
    )

schema_evidence = []

for column in df.columns:

    normalized_name = normalize_column_name(column)

    stats_row = column_statistics_df[
        column_statistics_df["Column"] == column
    ]

    if stats_row.empty:
        continue

    stats_row = stats_row.iloc[0]

    name_detection = (
        column_name_detection_df[
            column_name_detection_df["Column"] == column
        ]
    )

    if name_detection.empty:
        name_category = None
        name_confidence = 0.0

    else:
        name_row = name_detection.iloc[0]

        name_category = name_row["Detected Category"]

        name_confidence = float(
            name_row["Confidence"]
        )

    schema_evidence.append({

        "Column": column,

        "Normalized Name": normalized_name,

        "Name Category": name_category,

        "Name Confidence": name_confidence,

        "Uniqueness Ratio": float(
            stats_row["Uniqueness Ratio"]
        ),

        "Unique Values": int(
            stats_row["Unique Values"]
        ),

        "Non-Null Values": int(
            stats_row["Non-Null Values"]
        ),

        "Average Length": float(
            stats_row["Average Length"]
        )
    })

schema_evidence_df = pd.DataFrame(
    schema_evidence
)

display(schema_evidence_df)

# ============================================================
# Identifier-Like Evidence
# ============================================================

identifier_keywords = [
    "id",
    "identifier",
    "customer id",
    "customer identifier",
    "patient id",
    "patient identifier",
    "employee id",
    "employee identifier",
    "user id",
    "user identifier",
    "account id",
    "account identifier",
    "member id",
    "member identifier",
    "record id",
    "record identifier"
]

identifier_evidence = []

for column in df.columns:

    normalized = normalize_column_name(column)

    matched_keyword = None

    for keyword in identifier_keywords:

        normalized_keyword = normalize_column_name(
            keyword
        )

        if (
            normalized == normalized_keyword
            or normalized_keyword in normalized
        ):
            matched_keyword = keyword
            break

    if matched_keyword is not None:

        identifier_evidence.append({
            "Column": column,
            "Identifier Like": True,
            "Matched Keyword": matched_keyword
        })


identifier_evidence_df = pd.DataFrame(
    identifier_evidence
)

display(identifier_evidence_df)

# ============================================================
# Add Identifier-Like Evidence
# ============================================================

identifier_columns = set()

if not identifier_evidence_df.empty:

    identifier_columns = set(
        identifier_evidence_df[
            "Column"
        ].tolist()
    )

schema_evidence_df[
    "Identifier Like"
] = schema_evidence_df[
    "Column"
].apply(
    lambda column:
    column in identifier_columns
)

display(
    schema_evidence_df
)

# ============================================================
# Presidio Evidence Per Column
# ============================================================

presidio_column_evidence = {}

if not presidio_detection_df.empty:

    for column in (
        presidio_detection_df["Column"]
        .unique()
    ):

        column_results = (
            presidio_detection_df[
                presidio_detection_df[
                    "Column"
                ] == column
            ]
        )

        presidio_column_evidence[
            column
        ] = {

            "detection_count":
                len(column_results),

            "max_confidence":
                float(
                    column_results[
                        "Confidence"
                    ].max()
                ),

            "entities":
                sorted(
                    column_results[
                        "Entity"
                    ].unique()
                    .tolist()
                ),

            "categories":
                sorted(
                    column_results[
                        "Category"
                    ].unique()
                    .tolist()
                )

        }

display(
    presidio_column_evidence
)

# ============================================================
# Presidio + Schema Fusion
# ============================================================

def fuse_presidio_schema_evidence(
    column,
    schema_row,
    presidio_evidence
):

    # --------------------------------------------------------
    # Schema evidence
    # --------------------------------------------------------

    name_confidence = float(
        schema_row[
            "Name Confidence"
        ]
    )

    uniqueness_ratio = float(
        schema_row[
            "Uniqueness Ratio"
        ]
    )

    identifier_like = bool(
        schema_row[
            "Identifier Like"
        ]
    )

    name_category = schema_row[
        "Name Category"
    ]

    # --------------------------------------------------------
    # Presidio evidence
    # --------------------------------------------------------

    presidio_data = (
        presidio_evidence.get(
            column,
            {}
        )
    )

    presidio_confidence = float(
        presidio_data.get(
            "max_confidence",
            0.0
        )
    )

    presidio_categories = (
        presidio_data.get(
            "categories",
            []
        )
    )

    presidio_entities = (
        presidio_data.get(
            "entities",
            []
        )
    )

    # --------------------------------------------------------
    # Statistical confidence
    # --------------------------------------------------------

    if identifier_like:

        if uniqueness_ratio >= 0.95:

            statistical_confidence = 0.90

        elif uniqueness_ratio >= 0.80:

            statistical_confidence = 0.75

        else:

            statistical_confidence = 0.60

    else:

        statistical_confidence = 0.0

    # --------------------------------------------------------
    # Evidence scoring
    # --------------------------------------------------------

    scores = []

    if name_confidence > 0:

        scores.append(
            name_confidence
        )

    if presidio_confidence > 0:

        scores.append(
            presidio_confidence
        )

    if statistical_confidence > 0:

        scores.append(
            statistical_confidence
        )

    # --------------------------------------------------------
    # Final confidence
    # --------------------------------------------------------

    if not scores:

        final_confidence = 0.0

    else:

        # Strongest independent evidence
        # receives primary importance.
        final_confidence = max(
            scores
        )

        # Agreement between signals
        # increases confidence slightly.
        if len(scores) >= 2:

            final_confidence += 0.05

        if len(scores) >= 3:

            final_confidence += 0.05

        final_confidence = min(
            final_confidence,
            1.0
        )

    # --------------------------------------------------------
    # Determine category
    # --------------------------------------------------------

    if presidio_categories:

        final_category = (
            presidio_categories[0]
        )

    elif name_category:

        final_category = name_category

    elif identifier_like:

        final_category = "IDENTIFIER"

    else:

        final_category = None

    # --------------------------------------------------------
    # Information type
    # --------------------------------------------------------

    information_type = (
        classify_information_type(
            final_category
        )
    )

    return {

        "Column":
            column,

        "Final Category":
            final_category,

        "Information Type":
            information_type,

        "Presidio Confidence":
            round(
                presidio_confidence,
                4
            ),

        "Column Name Confidence":
            round(
                name_confidence,
                4
            ),

        "Statistical Confidence":
            round(
                statistical_confidence,
                4
            ),

        "Final Confidence":
            round(
                final_confidence,
                4
            ),

        "Identifier Like":
            identifier_like,

        "Uniqueness Ratio":
            uniqueness_ratio,

        "Presidio Entities":
            ", ".join(
                presidio_entities
            ),

        "Evidence Count":
            len(scores)

    }

# ============================================================
# Information Type Classification
# ============================================================

def classify_information_type(category):

    if category is None:
        return "UNKNOWN"

    category = str(category).strip().upper()

    information_type_map = {

        # Direct identifiers
        "PERSON": "DIRECT_IDENTIFIER",
        "PERSON_NAME": "DIRECT_IDENTIFIER",
        "NAME": "DIRECT_IDENTIFIER",

        "EMAIL": "DIRECT_IDENTIFIER",
        "PHONE": "DIRECT_IDENTIFIER",
        "PHONE_NUMBER": "DIRECT_IDENTIFIER",

        "ADDRESS": "DIRECT_IDENTIFIER",
        "IP_ADDRESS": "DIRECT_IDENTIFIER",
        "URL": "DIRECT_IDENTIFIER",

        # Indian identifiers
        "AADHAAR": "GOVERNMENT_IDENTIFIER",
        "INDIAN_AADHAAR": "GOVERNMENT_IDENTIFIER",

        "PAN": "GOVERNMENT_IDENTIFIER",
        "INDIAN_PAN": "GOVERNMENT_IDENTIFIER",

        "IFSC": "FINANCIAL_IDENTIFIER",
        "INDIAN_IFSC": "FINANCIAL_IDENTIFIER",

        # Financial
        "CREDIT_CARD": "FINANCIAL_IDENTIFIER",
        "CREDIT_CARD_NUMBER": "FINANCIAL_IDENTIFIER",
        "BANK_ACCOUNT": "FINANCIAL_IDENTIFIER",
        "ACCOUNT_NUMBER": "FINANCIAL_IDENTIFIER",

        # Government / identity
        "PASSPORT": "GOVERNMENT_IDENTIFIER",
        "DRIVER_LICENSE": "GOVERNMENT_IDENTIFIER",
        "SSN": "GOVERNMENT_IDENTIFIER",

        # Demographic / personal information
        "DATE_OF_BIRTH": "PERSONAL_INFORMATION",
        "DOB": "PERSONAL_INFORMATION",
        "AGE": "PERSONAL_INFORMATION",
        "GENDER": "PERSONAL_INFORMATION",

        # Location
        "LOCATION": "LOCATION_INFORMATION",
        "GPE": "LOCATION_INFORMATION",

        # Organization
        "ORGANIZATION": "ORGANIZATIONAL_INFORMATION",
        "ORG": "ORGANIZATIONAL_INFORMATION",

        # Credentials / secrets
        "PASSWORD": "AUTHENTICATION_SECRET",
        "API_KEY": "AUTHENTICATION_SECRET",
        "TOKEN": "AUTHENTICATION_SECRET",

        # Identifiers
        "IDENTIFIER": "IDENTIFIER",
        "CUSTOMER_ID": "IDENTIFIER",
        "PATIENT_ID": "IDENTIFIER",
        "EMPLOYEE_ID": "IDENTIFIER",
        "USER_ID": "IDENTIFIER",
        "ACCOUNT_ID": "IDENTIFIER",
    }

    return information_type_map.get(
        category,
        "OTHER"
    )

test_categories = [
    "EMAIL",
    "PERSON_NAME",
    "INDIAN_PAN",
    "AADHAAR",
    "PHONE",
    "IFSC",
    "CUSTOMER_ID",
    "DATE_OF_BIRTH",
    None
]

for category in test_categories:
    print(
        f"{category!s:20} -> "
        f"{classify_information_type(category)}"
    )

# ============================================================
# Run Presidio + Schema Fusion
# ============================================================

fusion_results = []

for _, row in (
    schema_evidence_df.iterrows()
):

    column = row["Column"]

    result = (
        fuse_presidio_schema_evidence(
            column,
            row,
            presidio_column_evidence
        )
    )

    fusion_results.append(
        result
    )

presidio_schema_fusion_df = pd.DataFrame(
    fusion_results
)

display(
    presidio_schema_fusion_df
)

# ============================================================
# Final Risk Classification
# ============================================================

def assign_fusion_risk(
    category,
    confidence,
    identifier_like
):

    if category is None:

        return "NONE"

    if category in [
        "GOVERNMENT_IDENTIFIER",
        "FINANCIAL_INFORMATION",
        "HEALTH_INFORMATION",
        "HEALTH_IDENTIFIER"
    ]:

        if confidence >= 0.90:
            return "CRITICAL"

        return "HIGH"

    if category in [
        "DIRECT_IDENTIFIER",
        "CONTACT_INFORMATION"
    ]:

        if confidence >= 0.90:
            return "HIGH"

        return "MEDIUM"

    if category == "IDENTIFIER":

        if identifier_like:

            if confidence >= 0.90:
                return "HIGH"

            return "MEDIUM"

        return "LOW"

    if confidence >= 0.90:
        return "HIGH"

    if confidence >= 0.70:
        return "MEDIUM"

    return "LOW"

presidio_schema_fusion_df[
    "Risk Level"
] = presidio_schema_fusion_df.apply(

    lambda row:
    assign_fusion_risk(

        row["Final Category"],

        row["Final Confidence"],

        row["Identifier Like"]

    ),

    axis=1
)

display(
    presidio_schema_fusion_df
)

def determine_detection_status(
    category,
    confidence,
    identifier_like,
    presidio_confidence
):

    # Strong Presidio evidence
    if presidio_confidence >= 0.70:

        return "CONFIRMED_PII"

    # Strong schema evidence
    if (
        category is not None
        and confidence >= 0.85
        and not identifier_like
    ):

        return "LIKELY_PII"

    # Identifier-like fields
    if (
        category == "IDENTIFIER"
        and identifier_like
    ):

        return "POTENTIAL_IDENTIFIER"

    # Lower confidence
    if confidence >= 0.50:

        return "REVIEW_REQUIRED"

    return "NO_PII_DETECTED"

presidio_schema_fusion_df[
    "Detection Status"
] = presidio_schema_fusion_df.apply(

    lambda row:
    determine_detection_status(

        row["Final Category"],

        row["Final Confidence"],

        row["Identifier Like"],

        row["Presidio Confidence"]

    ),

    axis=1
)

display(
    presidio_schema_fusion_df
)

fusion_view_df = (
    presidio_schema_fusion_df[
        [
            "Column",
            "Final Category",
            "Information Type",
            "Presidio Confidence",
            "Column Name Confidence",
            "Statistical Confidence",
            "Final Confidence",
            "Identifier Like",
            "Uniqueness Ratio",
            "Risk Level",
            "Detection Status"
        ]
    ]
)

display(
    fusion_view_df
)

fusion_view_df = (
    presidio_schema_fusion_df[
        [
            "Column",
            "Final Category",
            "Information Type",
            "Presidio Confidence",
            "Column Name Confidence",
            "Statistical Confidence",
            "Final Confidence",
            "Identifier Like",
            "Uniqueness Ratio",
            "Risk Level",
            "Detection Status"
        ]
    ]
)

display(
    fusion_view_df
)

pii_inventory[
    "schema_fusion"
] = {

    "columns":
        presidio_schema_fusion_df.to_dict(
            orient="records"
        )

}

with open(
    PII_INVENTORY_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        pii_inventory,
        file,
        indent=4,
        ensure_ascii=False,
        default=str
    )

print(
    "✅ Updated PII inventory saved."
)

print("=" * 70)
print("AVENTRA SHIELD — PRESIDIO + SCHEMA FUSION")
print("=" * 70)

print()

print(
    f"Total columns: "
    f"{len(df.columns)}"
)

print(
    "Detection status counts:"
)

print(
    presidio_schema_fusion_df[
        "Detection Status"
    ].value_counts()
)

print()

print(
    "Risk level counts:"
)

print(
    presidio_schema_fusion_df[
        "Risk Level"
    ].value_counts()
)

print()

print("=" * 70)

# ============================================================
# Recommended Privacy Transformation
# ============================================================

def recommend_transformation(
    category,
    information_type,
    risk_level,
    detection_status
):

    # --------------------------------------------------------
    # Confirmed / high-risk government identifiers
    # --------------------------------------------------------

    if category == "GOVERNMENT_IDENTIFIER":

        return "SYNTHESIZE"

    # --------------------------------------------------------
    # Financial information
    # --------------------------------------------------------

    if category == "FINANCIAL_INFORMATION":

        return "SYNTHESIZE"

    # --------------------------------------------------------
    # Health information
    # --------------------------------------------------------

    if category in [
        "HEALTH_INFORMATION",
        "HEALTH_IDENTIFIER"
    ]:

        return "SYNTHESIZE"

    # --------------------------------------------------------
    # Direct identifiers
    # --------------------------------------------------------

    if category == "DIRECT_IDENTIFIER":

        return "SYNTHESIZE"

    # --------------------------------------------------------
    # Contact information
    # --------------------------------------------------------

    if category == "CONTACT_INFORMATION":

        return "SYNTHESIZE"

    # --------------------------------------------------------
    # Location
    # --------------------------------------------------------

    if category == "LOCATION_INFORMATION":

        return "SYNTHESIZE"

    # --------------------------------------------------------
    # Identifiers
    # --------------------------------------------------------

    if category == "IDENTIFIER":

        if risk_level in [
            "HIGH",
            "CRITICAL"
        ]:

            return "SYNTHESIZE"

        return "REVIEW"

    # --------------------------------------------------------
    # Potential identifiers
    # --------------------------------------------------------

    if detection_status == (
        "POTENTIAL_IDENTIFIER"
    ):

        return "REVIEW"

    # --------------------------------------------------------
    # No detected PII
    # --------------------------------------------------------

    return "KEEP"

# ============================================================
# Add Recommended Transformation
# ============================================================

presidio_schema_fusion_df[
    "Recommended Transformation"
] = presidio_schema_fusion_df.apply(

    lambda row:
    recommend_transformation(

        row["Final Category"],

        row["Information Type"],

        row["Risk Level"],

        row["Detection Status"]

    ),

    axis=1
)

display(
    presidio_schema_fusion_df[
        [
            "Column",
            "Final Category",
            "Information Type",
            "Risk Level",
            "Detection Status",
            "Recommended Transformation"
        ]
    ]
)

# ============================================================
# Transformation Reason
# ============================================================

def transformation_reason(
    category,
    transformation
):

    if transformation == "SYNTHESIZE":

        return (
            "Sensitive or identifying information "
            "should be replaced with privacy-safe "
            "synthetic values."
        )

    if transformation == "REVIEW":

        return (
            "Potential identifier detected; "
            "requires additional validation "
            "before transformation."
        )

    return (
        "No sensitive transformation required "
        "based on current evidence."
    )

presidio_schema_fusion_df[
    "Transformation Reason"
] = presidio_schema_fusion_df.apply(

    lambda row:
    transformation_reason(

        row["Final Category"],

        row[
            "Recommended Transformation"
        ]

    ),

    axis=1
)

display(
    presidio_schema_fusion_df[
        [
            "Column",
            "Final Category",
            "Risk Level",
            "Detection Status",
            "Recommended Transformation",
            "Transformation Reason"
        ]
    ]
)

# ============================================================
# Final Column-Level PII Inventory
# ============================================================

pii_inventory_df = (
    presidio_schema_fusion_df[
        [
            "Column",
            "Final Category",
            "Information Type",
            "Presidio Confidence",
            "Column Name Confidence",
            "Statistical Confidence",
            "Final Confidence",
            "Identifier Like",
            "Uniqueness Ratio",
            "Risk Level",
            "Detection Status",
            "Recommended Transformation",
            "Transformation Reason"
        ]
    ]
    .copy()
)

display(
    pii_inventory_df
)

def risk_explanation(
    risk_level
):

    explanations = {

        "CRITICAL":
            "Highly sensitive information requiring strong privacy protection.",

        "HIGH":
            "Sensitive or directly identifying information requiring protection.",

        "MEDIUM":
            "Potentially identifying information requiring privacy-aware handling.",

        "LOW":
            "Low-confidence or lower-risk information.",

        "NONE":
            "No PII risk identified by the current detection pipeline."

    }

    return explanations.get(
        risk_level,
        "Risk level requires review."
    )

pii_inventory_df[
    "Risk Explanation"
] = pii_inventory_df[
    "Risk Level"
].apply(
    risk_explanation
)

display(
    pii_inventory_df
)

# ============================================================
# Transformation Action Table
# ============================================================

transformation_plan_df = (
    pii_inventory_df[
        [
            "Column",
            "Final Category",
            "Information Type",
            "Final Confidence",
            "Risk Level",
            "Detection Status",
            "Recommended Transformation"
        ]
    ]
    .copy()
)

display(
    transformation_plan_df
)

review_required_df = (
    transformation_plan_df[
        transformation_plan_df[
            "Recommended Transformation"
        ] == "REVIEW"
    ]
    .copy()
)

print(
    f"Columns requiring review: "
    f"{len(review_required_df)}"
)

display(
    review_required_df
)

print(
    transformation_plan_df[
        "Recommended Transformation"
    ].value_counts(dropna=False)
)

print(
    transformation_plan_df[
        "Recommended Transformation"
    ].unique()
)

pd.set_option(
    "display.max_columns",
    None
)

display(
    transformation_plan_df
)

display(
    transformation_plan_df[
        [
            "Column",
            "Final Category",
            "Information Type",
            "Final Confidence",
            "Risk Level",
            "Detection Status",
            "Recommended Transformation"
        ]
    ]
)

print(
    transformation_plan_df[
        "Recommended Transformation"
    ].value_counts(dropna=False)
)

display(
    transformation_plan_df[
        [
            "Column",
            "Final Category",
            "Information Type",
            "Final Confidence",
            "Risk Level",
            "Detection Status",
            "Recommended Transformation"
        ]
    ]
)

# ============================================================
# Transformation Planning
# ============================================================

def recommend_transformation(row):

    column = str(row["Column"])
    category = str(row.get("Final Category", "")).upper()
    information_type = str(
        row.get("Information Type", "")
    ).upper()
    risk_level = str(
        row.get("Risk Level", "")
    ).upper()
    detection_status = str(
        row.get("Detection Status", "")
    ).upper()

    # --------------------------------------------------------
    # Identifier columns
    # --------------------------------------------------------
    if (
        information_type == "IDENTIFIER"
        or "IDENTIFIER" in category
        or bool(row.get("Identifier Like", False))
    ):
        return "SYNTHESIZE_ID"

    # --------------------------------------------------------
    # Direct / sensitive PII
    # --------------------------------------------------------
    sensitive_types = {
        "DIRECT_IDENTIFIER",
        "GOVERNMENT_IDENTIFIER",
        "FINANCIAL_IDENTIFIER",
        "AUTHENTICATION_SECRET",
        "PERSONAL_INFORMATION",
        "LOCATION_INFORMATION"
    }

    if information_type in sensitive_types:
        return "SYNTHESIZE"

    # --------------------------------------------------------
    # High-confidence confirmed PII
    # --------------------------------------------------------
    if (
        detection_status == "CONFIRMED_PII"
        and risk_level in {"HIGH", "MEDIUM"}
    ):
        return "SYNTHESIZE"

    # --------------------------------------------------------
    # Everything else
    # --------------------------------------------------------
    return "KEEP"


transformation_plan_df = (
    transformation_plan_df.copy()
)

transformation_plan_df[
    "Recommended Transformation"
] = transformation_plan_df.apply(
    recommend_transformation,
    axis=1
)

display(
    transformation_plan_df[
        [
            "Column",
            "Final Category",
            "Information Type",
            "Final Confidence",
            "Risk Level",
            "Detection Status",
            "Recommended Transformation"
        ]
    ]
)

# ============================================================
# Columns Recommended for Synthesis
# ============================================================

synthesis_transformations = [
    "SYNTHESIZE",
    "SYNTHESIZE_ID"
]

synthesis_columns_df = (
    transformation_plan_df[
        transformation_plan_df[
            "Recommended Transformation"
        ].isin(synthesis_transformations)
    ]
    .copy()
)

print(
    f"Columns recommended for synthesis: "
    f"{len(synthesis_columns_df)}"
)

display(
    synthesis_columns_df
)

# ============================================================
# Carry Schema Identifier Evidence Into Transformation Plan
# ============================================================

identifier_flags = schema_evidence_df[
    [
        "Column",
        "Identifier Like"
    ]
].copy()

transformation_plan_df = (
    transformation_plan_df.drop(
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
] = transformation_plan_df[
    "Identifier Like"
].fillna(False)

keep_columns_df = (
    transformation_plan_df[
        transformation_plan_df[
            "Recommended Transformation"
        ] == "KEEP"
    ]
    .copy()
)

print(
    f"Columns recommended to keep: "
    f"{len(keep_columns_df)}"
)

display(
    keep_columns_df
)

# ============================================================
# Dataset Privacy Summary
# ============================================================

privacy_summary = {

    "dataset":
        os.path.basename(
            DATASET_PATH
        ),

    "rows":
        int(df.shape[0]),

    "columns":
        int(df.shape[1]),

    "columns_requiring_synthesis":
        int(
            len(
                synthesis_columns_df
            )
        ),

    "columns_requiring_review":
        int(
            len(
                review_required_df
            )
        ),

    "columns_to_keep":
        int(
            len(
                keep_columns_df
            )
        ),

    "critical_risk_columns":
        int(
            (
                pii_inventory_df[
                    "Risk Level"
                ] == "CRITICAL"
            ).sum()
        ),

    "high_risk_columns":
        int(
            (
                pii_inventory_df[
                    "Risk Level"
                ] == "HIGH"
            ).sum()
        ),

    "medium_risk_columns":
        int(
            (
                pii_inventory_df[
                    "Risk Level"
                ] == "MEDIUM"
            ).sum()
        )

}

print(
    json.dumps(
        privacy_summary,
        indent=4
    )
)

FINAL_INVENTORY_PATH = (
    f"{CONFIG['report_folder']}/"
    "final_pii_inventory.csv"
)

pii_inventory_df.to_csv(
    FINAL_INVENTORY_PATH,
    index=False
)

print(
    f"✅ Final PII inventory saved:\n"
    f"{FINAL_INVENTORY_PATH}"
)

TRANSFORMATION_PLAN_PATH = (
    f"{CONFIG['report_folder']}/"
    "transformation_plan.csv"
)

transformation_plan_df.to_csv(
    TRANSFORMATION_PLAN_PATH,
    index=False
)

print(
    f"✅ Transformation plan saved:\n"
    f"{TRANSFORMATION_PLAN_PATH}"
)

PRIVACY_SUMMARY_PATH = (
    f"{CONFIG['report_folder']}/"
    "privacy_summary.json"
)

with open(
    PRIVACY_SUMMARY_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        privacy_summary,
        file,
        indent=4,
        ensure_ascii=False
    )

print(
    f"✅ Privacy summary saved:\n"
    f"{PRIVACY_SUMMARY_PATH}"
)

pii_inventory[
    "privacy_summary"
] = privacy_summary

pii_inventory[
    "transformation_plan"
] = (
    transformation_plan_df.to_dict(
        orient="records"
    )
)

with open(
    PII_INVENTORY_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        pii_inventory,
        file,
        indent=4,
        ensure_ascii=False,
        default=str
    )

print(
    "✅ Complete PII inventory updated."
)

print("=" * 75)
print("       AVENTRA SHIELD — FINAL PII INVENTORY")
print("=" * 75)

print()

print(
    f"Dataset                  : "
    f"{privacy_summary['dataset']}"
)

print(
    f"Rows                     : "
    f"{privacy_summary['rows']}"
)

print(
    f"Columns                  : "
    f"{privacy_summary['columns']}"
)

print(
    f"Synthesize               : "
    f"{privacy_summary['columns_requiring_synthesis']}"
)

print(
    f"Review                   : "
    f"{privacy_summary['columns_requiring_review']}"
)

print(
    f"Keep                     : "
    f"{privacy_summary['columns_to_keep']}"
)

print(
    f"Critical Risk            : "
    f"{privacy_summary['critical_risk_columns']}"
)

print(
    f"High Risk                : "
    f"{privacy_summary['high_risk_columns']}"
)

print(
    f"Medium Risk              : "
    f"{privacy_summary['medium_risk_columns']}"
)

print()

print("Transformation plan:")

display(
    transformation_plan_df
)

print()

print("=" * 75)

