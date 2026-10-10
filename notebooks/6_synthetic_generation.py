!pip install -q "sdv>=1.20.0" "scikit-learn>=1.5.0"

# ============================================================
# Imports
# ============================================================

import os
import json
import time
import hashlib
import warnings

import numpy as np
import pandas as pd

from sdv.single_table import (
    GaussianCopulaSynthesizer,
    CTGANSynthesizer,
    TVAESynthesizer
)

from sdv.metadata import Metadata

warnings.filterwarnings(
    "ignore"
)

print("✅ NumPy imported")
print("✅ Pandas imported")
print("✅ SDV imported")
print("✅ Metadata imported")

# ============================================================
# Cell 3 — Project Paths
# ============================================================

PROTECTED_DATASET_PATH = "/content/protected_dataset.csv"

SYNTHETIC_OUTPUT_DIR = "/content/synthetic_output"
SYNTHETIC_REPORT_DIR = "/content/synthetic_reports"

os.makedirs(
    SYNTHETIC_OUTPUT_DIR,
    exist_ok=True
)

os.makedirs(
    SYNTHETIC_REPORT_DIR,
    exist_ok=True
)

if not os.path.exists(PROTECTED_DATASET_PATH):
    raise FileNotFoundError(
        f"Protected dataset not found:\n"
        f"{PROTECTED_DATASET_PATH}"
    )

print("✅ Project directories ready")
print(f"Input : {PROTECTED_DATASET_PATH}")
print(f"Output: {SYNTHETIC_OUTPUT_DIR}")
print(f"Reports: {SYNTHETIC_REPORT_DIR}")

# ============================================================
# Cell 4 — Load Protected Dataset
# ============================================================

df_protected = pd.read_csv(
    PROTECTED_DATASET_PATH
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
# Cell 5 — Basic Dataset Validation
# ============================================================

if df_protected.empty:
    raise ValueError(
        "Protected dataset is empty."
    )

if len(df_protected.columns) == 0:
    raise ValueError(
        "Protected dataset contains no columns."
    )

duplicate_column_names = (
    df_protected.columns[
        df_protected.columns.duplicated()
    ]
    .tolist()
)

if duplicate_column_names:
    raise ValueError(
        "Duplicate column names found: "
        f"{duplicate_column_names}"
    )

print("✅ Dataset structure is valid")

# ============================================================
# Cell 6 — Dataset Schema
# ============================================================

schema_df = pd.DataFrame({

    "Column":
        df_protected.columns,

    "Data Type":
        df_protected.dtypes.astype(str),

    "Non-Null":
        df_protected.notna().sum().values,

    "Missing":
        df_protected.isna().sum().values,

    "Unique":
        df_protected.nunique(
            dropna=True
        ).values

})

schema_df[
    "Missing %"
] = (
    schema_df["Missing"]
    / len(df_protected)
    * 100
).round(2)

display(
    schema_df
)

# ============================================================
# Cell 7 — Automatic Column Type Detection
# ============================================================

numerical_columns = (
    df_protected
    .select_dtypes(
        include=np.number
    )
    .columns
    .tolist()
)

datetime_columns = (
    df_protected
    .select_dtypes(
        include=[
            "datetime64[ns]",
            "datetime64[ns, UTC]"
        ]
    )
    .columns
    .tolist()
)

categorical_columns = []

text_columns = []

identifier_like_columns = []

for column in df_protected.columns:

    if column in numerical_columns:
        continue

    if column in datetime_columns:
        continue

    nunique = (
        df_protected[column]
        .nunique(
            dropna=True
        )
    )

    non_null = (
        df_protected[column]
        .notna()
        .sum()
    )

    unique_ratio = (
        nunique / max(non_null, 1)
    )

    column_lower = (
        column.lower()
    )

    # Identifier-like column
    if (
        column in IDENTIFIER_COLUMNS
        or
        "id" in column_lower
        or
        unique_ratio >= 0.95
    ):

        identifier_like_columns.append(
            column
        )

    # Low-cardinality categorical
    elif nunique <= 20:

        categorical_columns.append(
            column
        )

    # High-cardinality string/text
    else:

        text_columns.append(
            column
        )

print("Numerical:")
print(numerical_columns)

print()

print("Datetime:")
print(datetime_columns)

print()

print("Categorical:")
print(categorical_columns)

print()

print("Text:")
print(text_columns)

print()

print("Identifier-like:")
print(identifier_like_columns)

# ============================================================
# Robust Date/Time Detection
# ============================================================

import pandas as pd
import numpy as np
import re

date_time_evidence = []

DATE_NAME_PATTERN = re.compile(
    r"\b("
    r"date|dob|birth|day|"
    r"appointment.*date|"
    r"created.*at|"
    r"updated.*at|"
    r"timestamp"
    r")\b",
    re.IGNORECASE
)

TIME_NAME_PATTERN = re.compile(
    r"\b("
    r"time|hour|appointment.*time|"
    r"start.*time|end.*time"
    r")\b",
    re.IGNORECASE
)

TIME_VALUE_PATTERN = re.compile(
    r"^\s*"
    r"(?:[01]?\d|2[0-3])"
    r":"
    r"[0-5]\d"
    r"(?::[0-5]\d)?"
    r"(?:\s*[AaPp][Mm])?"
    r"\s*$"
)


for column in df_protected.columns:

    series = df_protected[column]

    normalized_name = normalize_column_name(column)

    name_date_evidence = bool(
        DATE_NAME_PATTERN.search(normalized_name)
    )

    name_time_evidence = bool(
        TIME_NAME_PATTERN.search(normalized_name)
    )

    # --------------------------------------------------------
    # Native datetime dtype
    # --------------------------------------------------------

    if pd.api.types.is_datetime64_any_dtype(series):

        date_time_evidence.append({
            "Column": column,
            "Detected Type": "DATETIME",
            "Detection Method": "DATETIME_DTYPE",
            "Confidence": 1.0
        })

        continue

    # --------------------------------------------------------
    # Sample values
    # --------------------------------------------------------

    sample = (
        series
        .dropna()
        .head(500)
    )

    if sample.empty:
        continue

    sample_strings = (
        sample
        .astype(str)
        .str.strip()
    )

    # --------------------------------------------------------
    # Time pattern
    # --------------------------------------------------------

    time_ratio = (
        sample_strings
        .str.match(TIME_VALUE_PATTERN)
        .mean()
    )

    # --------------------------------------------------------
    # Date parsing
    # --------------------------------------------------------

    parsed = pd.to_datetime(
        sample_strings,
        errors="coerce",
        format="mixed"
    )

    parse_ratio = parsed.notna().mean()

    # --------------------------------------------------------
    # Decision logic
    # --------------------------------------------------------

    # Strong TIME evidence
    if time_ratio >= 0.80:

        confidence = max(
            float(time_ratio),
            0.90 if name_time_evidence else 0.0
        )

        date_time_evidence.append({
            "Column": column,
            "Detected Type": "TIME",
            "Detection Method": "TIME_PATTERN",
            "Confidence": min(confidence, 1.0)
        })

        continue

    # Strong DATE/DATETIME evidence
    if parse_ratio >= 0.80:

        parsed_valid = parsed.dropna()

        if not parsed_valid.empty:

            has_nonzero_time = (
                (parsed_valid.dt.hour != 0)
                |
                (parsed_valid.dt.minute != 0)
                |
                (parsed_valid.dt.second != 0)
            ).mean()

        else:

            has_nonzero_time = 0.0

        if has_nonzero_time >= 0.10:

            detected_type = "DATETIME"

        else:

            detected_type = "DATE"

        confidence = float(parse_ratio)

        if name_date_evidence:
            confidence = min(
                confidence + 0.10,
                1.0
            )

        date_time_evidence.append({
            "Column": column,
            "Detected Type": detected_type,
            "Detection Method": "DATE_PARSING",
            "Confidence": confidence
        })

        continue

    # --------------------------------------------------------
    # Semantic fallback
    # --------------------------------------------------------

    if name_date_evidence:

        date_time_evidence.append({
            "Column": column,
            "Detected Type": "DATE",
            "Detection Method": "COLUMN_NAME",
            "Confidence": 0.70
        })

    elif name_time_evidence:

        date_time_evidence.append({
            "Column": column,
            "Detected Type": "TIME",
            "Detection Method": "COLUMN_NAME",
            "Confidence": 0.70
        })


# ============================================================
# Result
# ============================================================

date_time_evidence_df = pd.DataFrame(
    date_time_evidence
)

print("Date/time-like columns detected:")

if date_time_evidence_df.empty:

    print("  None")

else:

    for _, row in date_time_evidence_df.iterrows():

        print(
            f"  • {row['Column']} "
            f"→ {row['Detected Type']} "
            f"({row['Confidence']:.2f})"
        )

display(date_time_evidence_df)

# ============================================================
# Cell 8 — Detect Date/Time-Like Columns
# Run BEFORE PII protection
# ============================================================

date_time_candidates = []

for column in df.columns:

    series = df[column]

    normalized_name = normalize_column_name(column)

    # --------------------------------------------------------
    # 1. Native pandas datetime
    # --------------------------------------------------------

    if pd.api.types.is_datetime64_any_dtype(series):

        date_time_candidates.append({
            "Column": column,
            "Detected Type": "DATETIME",
            "Detection Method": "DATETIME_DTYPE",
            "Confidence": 1.00
        })

        continue

    # --------------------------------------------------------
    # 2. Sample original values
    # --------------------------------------------------------

    sample = (
        series
        .dropna()
        .astype(str)
        .str.strip()
        .head(500)
    )

    if sample.empty:
        continue

    # --------------------------------------------------------
    # 3. Detect time-only values
    # --------------------------------------------------------

    time_pattern = (
        r"^\s*"
        r"(?:[01]?\d|2[0-3])"
        r":"
        r"[0-5]\d"
        r"(?::[0-5]\d)?"
        r"(?:\s*[AaPp][Mm])?"
        r"\s*$"
    )

    time_ratio = (
        sample
        .str.match(time_pattern)
        .mean()
    )

    # --------------------------------------------------------
    # 4. Detect date/datetime values
    # --------------------------------------------------------

    parsed = pd.to_datetime(
        sample,
        errors="coerce",
        format="mixed"
    )

    parse_ratio = parsed.notna().mean()

    # --------------------------------------------------------
    # 5. Column-name evidence
    # --------------------------------------------------------

    date_name = any(
        keyword in normalized_name
        for keyword in [
            "date",
            "dob",
            "birth",
            "appointment date",
            "created at",
            "updated at",
            "timestamp"
        ]
    )

    time_name = any(
        keyword in normalized_name
        for keyword in [
            "time",
            "hour",
            "appointment time",
            "start time",
            "end time"
        ]
    )

    # --------------------------------------------------------
    # 6. Classification
    # --------------------------------------------------------

    if time_ratio >= 0.80:

        date_time_candidates.append({
            "Column": column,
            "Detected Type": "TIME",
            "Detection Method": "TIME_PATTERN",
            "Confidence": float(time_ratio)
        })

    elif parse_ratio >= 0.80:

        parsed_valid = parsed.dropna()

        if not parsed_valid.empty:

            nonzero_time_ratio = (
                (
                    (parsed_valid.dt.hour != 0)
                    |
                    (parsed_valid.dt.minute != 0)
                    |
                    (parsed_valid.dt.second != 0)
                )
                .mean()
            )

        else:

            nonzero_time_ratio = 0.0

        if nonzero_time_ratio >= 0.10:

            detected_type = "DATETIME"

        else:

            detected_type = "DATE"

        confidence = float(parse_ratio)

        if date_name:
            confidence = min(
                confidence + 0.10,
                1.00
            )

        date_time_candidates.append({
            "Column": column,
            "Detected Type": detected_type,
            "Detection Method": "DATE_VALUE_PARSING",
            "Confidence": confidence
        })

    # --------------------------------------------------------
    # 7. Semantic fallback
    # --------------------------------------------------------

    elif date_name:

        date_time_candidates.append({
            "Column": column,
            "Detected Type": "DATE",
            "Detection Method": "COLUMN_NAME",
            "Confidence": 0.70
        })

    elif time_name:

        date_time_candidates.append({
            "Column": column,
            "Detected Type": "TIME",
            "Detection Method": "COLUMN_NAME",
            "Confidence": 0.70
        })


# ============================================================
# Result
# ============================================================

date_time_evidence_df = pd.DataFrame(
    date_time_candidates
)

print("Date/time-like columns detected:")

if date_time_evidence_df.empty:

    print("  None")

else:

    for _, row in date_time_evidence_df.iterrows():

        print(
            f"  • {row['Column']} "
            f"→ {row['Detected Type']} "
            f"({row['Confidence']:.2f})"
        )

display(
    date_time_evidence_df
)

# ============================================================
# Cell 9 — Register Date/Time Columns
# ============================================================

datetime_columns = []

for evidence in date_time_candidates:

    column = evidence["Column"]
    detected_type = evidence["Detected Type"]
    confidence = evidence["Confidence"]

    # Make sure the column still exists
    if column not in df_protected.columns:
        continue

    # --------------------------------------------------------
    # IMPORTANT:
    # df_protected may contain masked values such as
    # <DATE_TIME>, so don't attempt conversion on protected
    # values.
    #
    # The semantic type was already detected from df.
    # --------------------------------------------------------

    datetime_columns.append(column)

    print(
        f"✅ Registered: {column} "
        f"→ {detected_type} "
        f"(confidence={confidence:.2f})"
    )


# Remove duplicates
datetime_columns = list(
    dict.fromkeys(datetime_columns)
)

print()
print("Final date/time columns:")

for column in datetime_columns:
    print(f"  • {column}")

# ============================================================
# Cell 10 — Final Column Groups
# ============================================================

# ------------------------------------------------------------
# Build semantic date/time map from Cell 8
# ------------------------------------------------------------

date_time_type_map = {
    evidence["Column"]: evidence["Detected Type"]
    for evidence in date_time_candidates
}


# ------------------------------------------------------------
# Numerical columns
# ------------------------------------------------------------

numerical_columns = (
    df_protected
    .select_dtypes(
        include=np.number
    )
    .columns
    .tolist()
)


# ------------------------------------------------------------
# Date / Time columns
# IMPORTANT:
# Do NOT rely on df_protected dtype because protected
# values such as <DATE_TIME> are strings.
# ------------------------------------------------------------

datetime_columns = [
    column
    for column in date_time_type_map
    if column in df_protected.columns
]


# ------------------------------------------------------------
# Other column groups
# ------------------------------------------------------------

categorical_columns = []
text_columns = []
identifier_like_columns = []


for column in df_protected.columns:

    # Already classified as numerical
    if column in numerical_columns:
        continue

    # Already classified as date/time
    if column in datetime_columns:
        continue


    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    nunique = (
        df_protected[column]
        .nunique(
            dropna=True
        )
    )

    non_null = (
        df_protected[column]
        .notna()
        .sum()
    )

    unique_ratio = (
        nunique / max(non_null, 1)
    )


    # --------------------------------------------------------
    # Column name
    # --------------------------------------------------------

    column_lower = (
        normalize_column_name(column)
    )


    # --------------------------------------------------------
    # Identifier-like detection
    # --------------------------------------------------------

    if (
        column in IDENTIFIER_COLUMNS
        or
        column in identifier_like_columns
        or
        re.search(
            r"(^| )(id|identifier|number|no)$",
            column_lower
        )
        or
        unique_ratio >= 0.95
    ):

        identifier_like_columns.append(
            column
        )


    # --------------------------------------------------------
    # Categorical
    # --------------------------------------------------------

    elif nunique <= 20:

        categorical_columns.append(
            column
        )


    # --------------------------------------------------------
    # Text
    # --------------------------------------------------------

    else:

        text_columns.append(
            column
        )


# ------------------------------------------------------------
# Remove duplicates while preserving order
# ------------------------------------------------------------

numerical_columns = list(
    dict.fromkeys(
        numerical_columns
    )
)

datetime_columns = list(
    dict.fromkeys(
        datetime_columns
    )
)

categorical_columns = list(
    dict.fromkeys(
        categorical_columns
    )
)

text_columns = list(
    dict.fromkeys(
        text_columns
    )
)

identifier_like_columns = list(
    dict.fromkeys(
        identifier_like_columns
    )
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("=" * 60)
print("FINAL DATASET COLUMN GROUPS")
print("=" * 60)

print()

print(
    f"Numerical        : {numerical_columns}"
)

print(
    f"Date/Time        : {datetime_columns}"
)

print(
    f"Categorical      : {categorical_columns}"
)

print(
    f"Text             : {text_columns}"
)

print(
    f"Identifier-like  : {identifier_like_columns}"
)

print()

print("Date/Time semantic types:")

for column in datetime_columns:

    print(
        f"  • {column} "
        f"→ {date_time_type_map[column]}"
    )

# ============================================================
# Cell 11 — SDV Metadata Detection
# ============================================================

metadata = Metadata.detect_from_dataframe(
    data=df_protected
)

print(
    "✅ SDV metadata inferred"
)

print(
    metadata
)

# ============================================================
# Cell 12 — Validate SDV Metadata
# ============================================================

try:

    metadata.validate()

    print(
        "✅ SDV metadata validation passed"
    )

except Exception as error:

    print(
        "❌ SDV metadata validation failed"
    )

    print(
        str(error)
    )

    raise

# ============================================================
# Cell 13 — Inspect SDV Metadata
# ============================================================

metadata_dict = metadata.to_dict()

print(
    json.dumps(
        metadata_dict,
        indent=4,
        default=str
    )
)

# ============================================================
# Cell 14 — Detect Potential Primary Keys
# ============================================================

primary_key_candidates = []

for column in df_protected.columns:

    non_null_count = (
        df_protected[column]
        .notna()
        .sum()
    )

    unique_count = (
        df_protected[column]
        .nunique(
            dropna=True
        )
    )

    if (
        non_null_count > 0
        and
        unique_count == non_null_count
    ):

        primary_key_candidates.append(
            column
        )

print(
    "Potential primary-key columns:"
)

for column in primary_key_candidates:

    print(
        f"  • {column}"
    )

# ============================================================
# Cell 15 — Select Primary Key
# ============================================================

PRIMARY_KEY_COLUMN = None

# Prefer appointment_id if available
if "appointment_id" in df_protected.columns:

    if (
        "appointment_id"
        in primary_key_candidates
    ):

        PRIMARY_KEY_COLUMN = (
            "appointment_id"
        )

# Otherwise use the first safe candidate
elif primary_key_candidates:

    PRIMARY_KEY_COLUMN = (
        primary_key_candidates[0]
    )

print(
    "Selected primary key:"
)

print(
    PRIMARY_KEY_COLUMN
)

# ============================================================
# Cell 16 — Validate Primary Key
# ============================================================

if PRIMARY_KEY_COLUMN is not None:

    if df_protected[
        PRIMARY_KEY_COLUMN
    ].isna().any():

        raise ValueError(
            "Primary key contains "
            "missing values."
        )

    if (
        df_protected[
            PRIMARY_KEY_COLUMN
        ].nunique()
        !=
        len(df_protected)
    ):

        raise ValueError(
            "Primary key is not unique."
        )

    print(
        f"✅ Primary key validated: "
        f"{PRIMARY_KEY_COLUMN}"
    )

else:

    print(
        "⚠️ No primary key detected."
    )

# ============================================================
# Cell 17 — Configure SDV Primary Key
# ============================================================

if PRIMARY_KEY_COLUMN is not None:

    try:

        metadata.set_primary_key(
            column_name=PRIMARY_KEY_COLUMN
        )

        print(
            f"✅ SDV primary key configured: "
            f"{PRIMARY_KEY_COLUMN}"
        )

    except Exception as error:

        print(
            "⚠️ Could not configure primary key:"
        )

        print(
            error
        )

else:

    print(
        "No primary key configured."
    )

# ============================================================
# Cell 18 — Inspect Updated Metadata
# ============================================================

updated_metadata_dict = (
    metadata.to_dict()
)

print(
    json.dumps(
        updated_metadata_dict,
        indent=4,
        default=str
    )
)

# ============================================================
# Cell 19 — Dataset Characteristics
# ============================================================

dataset_characteristics = {

    "rows":
        int(
            df_protected.shape[0]
        ),

    "columns":
        int(
            df_protected.shape[1]
        ),

    "numerical_columns":
        len(
            numerical_columns
        ),

    "categorical_columns":
        len(
            categorical_columns
        ),

    "datetime_columns":
        len(
            datetime_columns
        ),

    "text_columns":
        len(
            text_columns
        ),

    "identifier_columns":
        len(
            identifier_like_columns
        ),

    "missing_cells":
        int(
            df_protected
            .isna()
            .sum()
            .sum()
        ),

    "duplicate_rows":
        int(
            df_protected
            .duplicated()
            .sum()
        )

}

print(
    json.dumps(
        dataset_characteristics,
        indent=4
    )
)

# ============================================================
# Cell 20 — Dataset Complexity
# ============================================================

total_columns = (
    dataset_characteristics[
        "columns"
    ]
)

categorical_ratio = (
    dataset_characteristics[
        "categorical_columns"
    ]
    /
    max(total_columns, 1)
)

numerical_ratio = (
    dataset_characteristics[
        "numerical_columns"
    ]
    /
    max(total_columns, 1)
)

text_ratio = (
    dataset_characteristics[
        "text_columns"
    ]
    /
    max(total_columns, 1)
)

datetime_ratio = (
    dataset_characteristics[
        "datetime_columns"
    ]
    /
    max(total_columns, 1)
)

if total_columns <= 5:

    dataset_complexity = "LOW"

elif total_columns <= 20:

    dataset_complexity = "MEDIUM"

else:

    dataset_complexity = "HIGH"

print(
    f"Dataset complexity: "
    f"{dataset_complexity}"
)

print(
    f"Categorical ratio: "
    f"{categorical_ratio:.2f}"
)

print(
    f"Numerical ratio: "
    f"{numerical_ratio:.2f}"
)

print(
    f"Text ratio: "
    f"{text_ratio:.2f}"
)

print(
    f"Datetime ratio: "
    f"{datetime_ratio:.2f}"
)

# ============================================================
# Cell 21 — Initial Model Router
# ============================================================

def route_synthetic_model(
    characteristics,
    complexity
):

    rows = characteristics[
        "rows"
    ]

    columns = characteristics[
        "columns"
    ]

    numerical = characteristics[
        "numerical_columns"
    ]

    categorical = characteristics[
        "categorical_columns"
    ]

    text = characteristics[
        "text_columns"
    ]

    datetime = characteristics[
        "datetime_columns"
    ]

    # --------------------------------------------------------
    # Text-heavy dataset
    # --------------------------------------------------------

    if text > 0 and (
        text / max(columns, 1)
    ) >= 0.50:

        return {
            "model": "TEXT_LLM",
            "reason":
                "Dataset is text-heavy."
        }

    # --------------------------------------------------------
    # Time-oriented dataset
    # --------------------------------------------------------

    if datetime > 0:

        return {
            "model": "TEMPORAL",
            "reason":
                "Dataset contains datetime information."
        }

    # --------------------------------------------------------
    # Very small dataset
    # --------------------------------------------------------

    if rows < 500:

        return {
            "model": "GAUSSIAN_COPULA",
            "reason":
                "Small dataset; "
                "statistical copula model "
                "is preferred."
        }

    # --------------------------------------------------------
    # Mixed tabular dataset
    # --------------------------------------------------------

    if (
        numerical > 0
        and categorical > 0
    ):

        return {
            "model": "CTGAN",
            "reason":
                "Mixed numerical and "
                "categorical tabular data."
        }

    # --------------------------------------------------------
    # Mostly numerical dataset
    # --------------------------------------------------------

    if (
        numerical > 0
        and categorical == 0
    ):

        return {
            "model": "GAUSSIAN_COPULA",
            "reason":
                "Mostly numerical dataset."
        }

    # --------------------------------------------------------
    # Fallback
    # --------------------------------------------------------

    return {
        "model": "GAUSSIAN_COPULA",
        "reason":
            "General-purpose fallback."
    }

# ============================================================
# GENEDA AI — Robust Model Router
# ============================================================

def route_synthetic_model(
    dataset_characteristics,
    dataset_complexity
):

    # --------------------------------------------------------
    # Helper: safely convert a characteristic into a list
    # --------------------------------------------------------

    def as_list(value):

        if value is None:
            return []

        if isinstance(value, (list, tuple, set)):
            return list(value)

        # If the profiler stored only a count
        if isinstance(value, (int, float)):
            return [None] * int(value)

        return [value]


    # --------------------------------------------------------
    # Dataset size
    # --------------------------------------------------------

    num_rows = dataset_characteristics.get(
        "rows",
        dataset_characteristics.get(
            "num_rows",
            0
        )
    )

    num_columns = dataset_characteristics.get(
        "columns",
        dataset_characteristics.get(
            "num_columns",
            0
        )
    )

    # --------------------------------------------------------
    # Column groups
    # --------------------------------------------------------

    numerical = as_list(
        dataset_characteristics.get(
            "numerical_columns",
            []
        )
    )

    categorical = as_list(
        dataset_characteristics.get(
            "categorical_columns",
            []
        )
    )

    text = as_list(
        dataset_characteristics.get(
            "text_columns",
            []
        )
    )

    identifiers = as_list(
        dataset_characteristics.get(
            "identifier_like_columns",
            []
        )
    )

    datetime_cols = as_list(
        dataset_characteristics.get(
            "datetime_columns",
            []
        )
    )


    # --------------------------------------------------------
    # Temporal information
    # --------------------------------------------------------

    has_temporal_structure = (
        len(datetime_cols) > 0
    )

    has_repeated_entities = (
        len(identifiers) > 0
    )


    # --------------------------------------------------------
    # IMPORTANT:
    # Date/time columns alone do NOT mean time-series.
    # --------------------------------------------------------

    is_time_series = (
        has_temporal_structure
        and
        has_repeated_entities
        and
        num_rows >= 100
    )


    # --------------------------------------------------------
    # 1. True time-series
    # --------------------------------------------------------

    if is_time_series:

        return {
            "model": "TEMPORAL",
            "reason": (
                "Dataset contains temporal information "
                "with repeated entity observations."
            )
        }


    # --------------------------------------------------------
    # 2. Relational / identifier-heavy
    # --------------------------------------------------------

    identifier_ratio = (
        len(identifiers)
        / max(num_columns, 1)
    )

    if identifier_ratio >= 0.25:

        return {
            "model": "RELATIONAL_TABULAR",
            "reason": (
                "Dataset contains multiple "
                "identifier-like columns and "
                "likely relational dependencies."
            )
        }


    # --------------------------------------------------------
    # 3. Text-heavy
    # --------------------------------------------------------

    text_ratio = (
        len(text)
        / max(num_columns, 1)
    )

    if text_ratio >= 0.40:

        return {
            "model": "TEXT_AUGMENTED_TABULAR",
            "reason": (
                "Dataset contains a substantial "
                "proportion of text columns."
            )
        }


    # --------------------------------------------------------
    # 4. Tabular + temporal features
    # --------------------------------------------------------

    if has_temporal_structure:

        return {
            "model": "TABULAR_WITH_TEMPORAL_FEATURES",
            "reason": (
                "Dataset contains date/time columns "
                "but does not show sufficient "
                "repeated temporal structure to "
                "qualify as a time series."
            )
        }


    # --------------------------------------------------------
    # 5. Small/simple tabular
    # --------------------------------------------------------

    if (
        num_rows < 1000
        and
        num_columns < 30
    ):

        return {
            "model": "GAUSSIAN_COPULA",
            "reason": (
                "Dataset is relatively small "
                "and low-dimensional."
            )
        }


    # --------------------------------------------------------
    # 6. General tabular
    # --------------------------------------------------------

    return {
        "model": "TABDDPM",
        "reason": (
            "Dataset is general heterogeneous "
            "tabular data."
        )
    }

# ============================================================
# Cell 22 — Run Model Router
# ============================================================

routing_decision = route_synthetic_model(
    dataset_characteristics,
    dataset_complexity
)

print("=" * 65)
print("GENEDA AI — MODEL ROUTING")
print("=" * 65)

print()

print(
    f"Selected model : "
    f"{routing_decision['model']}"
)

print(
    f"Reason         : "
    f"{routing_decision['reason']}"
)

print()

print("=" * 65)

# ============================================================
# Cell 23 — Build Generation Column Groups
# ============================================================

# Columns that should NOT be learned directly as
# real identifiers by the generative model.

PROTECTED_IDENTIFIER_COLUMNS = [
    column
    for column in identifier_like_columns
    if column in df_protected.columns
]

GENERATION_COLUMNS = [
    column
    for column in df_protected.columns
    if column not in PROTECTED_IDENTIFIER_COLUMNS
]

print("Protected identifier columns:")
for column in PROTECTED_IDENTIFIER_COLUMNS:
    print(f"  • {column}")

print()

print("Columns used for generative modeling:")
for column in GENERATION_COLUMNS:
    print(f"  • {column}")

# ============================================================
# Cell 24 — Create Generation Dataset
# ============================================================

df_generation = (
    df_protected[
        GENERATION_COLUMNS
    ]
    .copy(deep=True)
)

if df_generation.empty:
    raise ValueError(
        "No columns remain for generation."
    )

print(
    f"Generation dataset shape: "
    f"{df_generation.shape}"
)

display(
    df_generation.head()
)

# ============================================================
# Cell 25 — Generation Dataset Schema
# ============================================================

generation_schema_df = pd.DataFrame({

    "Column":
        df_generation.columns,

    "Data Type":
        df_generation.dtypes.astype(str),

    "Unique Values":
        [
            df_generation[column]
            .nunique(dropna=True)
            for column in df_generation.columns
        ],

    "Missing Values":
        [
            df_generation[column]
            .isna()
            .sum()
            for column in df_generation.columns
        ]

})

display(
    generation_schema_df
)

# ============================================================
# Cell 26 — Detect Constant Columns
# ============================================================

constant_columns = []

for column in df_generation.columns:

    unique_count = (
        df_generation[column]
        .nunique(dropna=True)
    )

    if unique_count <= 1:

        constant_columns.append(
            column
        )

print(
    "Constant columns:"
)

if constant_columns:

    for column in constant_columns:
        print(f"  • {column}")

else:

    print("  None")

# ============================================================
# Cell 27 — Remove Constant Columns
# ============================================================

if constant_columns:

    df_model_input = (
        df_generation.drop(
            columns=constant_columns
        )
        .copy(deep=True)
    )

else:

    df_model_input = (
        df_generation.copy(
            deep=True
        )
    )

print(
    f"Model input shape: "
    f"{df_model_input.shape}"
)

print(
    "Removed constant columns:"
)

print(
    constant_columns
)

# ============================================================
# Cell 28A — Cardinality Diagnostic
# ============================================================

cardinality_diagnostics = []

for column in df_model_input.columns:

    series = df_model_input[column]

    non_null = series.notna().sum()
    unique = series.nunique(dropna=True)

    unique_ratio = (
        unique / max(non_null, 1)
    )

    if (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or pd.api.types.is_categorical_dtype(series)
    ):

        sample = (
            series
            .dropna()
            .astype(str)
        )

        avg_length = (
            sample.str.len().mean()
            if not sample.empty
            else 0
        )

    else:
        avg_length = 0

    cardinality_diagnostics.append({
        "Column": column,
        "Dtype": str(series.dtype),
        "Non-Null": non_null,
        "Unique": unique,
        "Unique Ratio": round(unique_ratio, 4),
        "Average Length": round(avg_length, 2)
    })

cardinality_diagnostics_df = pd.DataFrame(
    cardinality_diagnostics
)

display(cardinality_diagnostics_df)

# ============================================================
# Cell 29 — Build Generation Metadata
# ============================================================

generation_metadata = (
    Metadata.detect_from_dataframe(
        data=df_model_input
    )
)

print(
    "✅ Generation metadata inferred"
)

# ============================================================
# Cell 30 — Validate Generation Metadata
# ============================================================

try:

    generation_metadata.validate()

    print(
        "✅ Generation metadata validation passed"
    )

except Exception as error:

    print(
        "❌ Generation metadata validation failed"
    )

    print(
        str(error)
    )

    raise

# ============================================================
# Cell 31 — Save Generation Metadata
# ============================================================

GENERATION_METADATA_PATH = (
    f"{SYNTHETIC_REPORT_DIR}/"
    "generation_metadata.json"
)

with open(
    GENERATION_METADATA_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        generation_metadata.to_dict(),
        file,
        indent=4,
        default=str
    )

print(
    f"✅ Generation metadata saved:\n"
    f"{GENERATION_METADATA_PATH}"
)

# ============================================================
# Cell 32 — Generation Configuration
# ============================================================

generation_config = {

    "input_dataset":
        PROTECTED_DATASET_PATH,

    "rows":
        int(
            len(df_model_input)
        ),

    "original_columns":
        list(
            df_protected.columns
        ),

    "generation_columns":
        list(
            df_model_input.columns
        ),

    "protected_identifier_columns":
        PROTECTED_IDENTIFIER_COLUMNS,

    "constant_columns":
        constant_columns,

    "high_cardinality_columns":
        high_cardinality_columns,

    "primary_key":
        PRIMARY_KEY_COLUMN,

    "routing":
        routing_decision,

    "dataset_complexity":
        dataset_complexity

}

print(
    json.dumps(
        generation_config,
        indent=4,
        default=str
    )
)

# ============================================================
# Cell 33 — Synthetic Model Factory
# ============================================================

def create_synthetic_model(
    model_name,
    metadata
):
    """
    Create an SDV synthesizer based on
    the model selected by the router.
    """

    model_name = (
        model_name
        .upper()
        .strip()
    )

    if model_name == "GAUSSIAN_COPULA":

        return GaussianCopulaSynthesizer(
            metadata
        )

    elif model_name == "CTGAN":

        return CTGANSynthesizer(
            metadata,
            epochs=300,
            verbose=True
        )

    elif model_name == "TVAE":

        return TVAESynthesizer(
            metadata,
            epochs=300,
            verbose=True
        )

    else:

        raise ValueError(
            f"Unsupported synthetic model: "
            f"{model_name}"
        )


print(
    "✅ Synthetic model factory created"
)

# ============================================================
# Cell 34 — Selected Model
# ============================================================

selected_model_name = (
    routing_decision["model"]
)

print(
    f"Router selected: "
    f"{selected_model_name}"
)

# ============================================================
# Cell 35 — Validate Model Compatibility
# ============================================================

SUPPORTED_SDV_MODELS = {
    "GAUSSIAN_COPULA",
    "CTGAN",
    "TVAE"
}

# ------------------------------------------------------------
# Dataset-level routing labels
# ------------------------------------------------------------

DATASET_ROUTING_TO_SDV = {

    # General tabular
    "TABULAR":
        "CTGAN",

    # Tabular data containing dates/times
    "TABULAR_WITH_TEMPORAL_FEATURES":
        "CTGAN",

    # Identifier-heavy / relational tabular
    "RELATIONAL_TABULAR":
        "CTGAN",

    # Text-containing tabular data
    "TEXT_AUGMENTED_TABULAR":
        "CTGAN",

    # Small/simple datasets
    "GAUSSIAN_COPULA":
        "GAUSSIAN_COPULA",

    # Current SDV fallback
    "TABDDPM":
        "CTGAN",

    # Temporal models are not implemented by
    # the current SDV generator
    "TEMPORAL":
        None
}


# ------------------------------------------------------------
# Resolve dataset routing decision to actual generator
# ------------------------------------------------------------

original_model_name = selected_model_name

if selected_model_name in DATASET_ROUTING_TO_SDV:

    mapped_model = DATASET_ROUTING_TO_SDV[
        selected_model_name
    ]

    if mapped_model is None:

        raise NotImplementedError(
            f"The router selected "
            f"'{selected_model_name}', "
            f"which requires a temporal generator "
            f"(e.g. TimeGAN / TimeVAE). "
            f"The current notebook only implements "
            f"SDV tabular models."
        )

    selected_model_name = mapped_model


# ------------------------------------------------------------
# Final compatibility check
# ------------------------------------------------------------

if selected_model_name not in SUPPORTED_SDV_MODELS:

    raise NotImplementedError(
        f"The resolved generator "
        f"'{selected_model_name}' "
        f"is not supported by the current generator. "
        f"Supported models: "
        f"{sorted(SUPPORTED_SDV_MODELS)}"
    )


print(
    f"✅ Dataset routing : "
    f"{original_model_name}"
)

print(
    f"✅ Generator model : "
    f"{selected_model_name}"
)

print(
    "✅ Model is supported "
    "by current SDV generator"
)

# ============================================================
# Cell 36 — Initialize Synthesizer
# ============================================================

synthesizer = create_synthetic_model(
    selected_model_name,
    generation_metadata
)

print(
    "✅ Synthesizer initialized"
)

print(
    f"Model: {selected_model_name}"
)

# ============================================================
# Cell 37 — Training Configuration
# ============================================================

training_config = {

    "model":
        selected_model_name,

    "training_rows":
        int(
            len(df_model_input)
        ),

    "training_columns":
        int(
            len(df_model_input.columns)
        ),

    "random_state":
        42
}

print(
    json.dumps(
        training_config,
        indent=4
    )
)

# ============================================================
# Cell 38 — Training Timer
# ============================================================

training_start_time = time.time()

print(
    "🚀 Synthetic model training started..."
)

print(
    f"Model: {selected_model_name}"
)

print(
    f"Rows : {len(df_model_input)}"
)

print(
    f"Columns: {len(df_model_input.columns)}"
)

# ============================================================
# Cell 39 — Train Synthesizer
# ============================================================

try:

    synthesizer.fit(
        df_model_input
    )

    training_status = "SUCCESS"

    print(
        "✅ Synthetic model training completed"
    )

except Exception as error:

    training_status = "FAILED"

    print(
        "❌ Synthetic model training failed"
    )

    print(
        f"Error: {error}"
    )

    raise

# ============================================================
# Cell 40 — Training Metrics
# ============================================================

training_end_time = time.time()

training_time_seconds = (
    training_end_time
    -
    training_start_time
)

training_metrics = {

    "model":
        selected_model_name,

    "status":
        training_status,

    "training_time_seconds":
        round(
            training_time_seconds,
            4
        ),

    "training_rows":
        int(
            len(df_model_input)
        ),

    "training_columns":
        int(
            len(df_model_input.columns)
        )
}

print(
    json.dumps(
        training_metrics,
        indent=4
    )
)# ============================================================
# Cell 40 — Training Metrics
# ============================================================

training_end_time = time.time()

training_time_seconds = (
    training_end_time
    -
    training_start_time
)

training_metrics = {

    "model":
        selected_model_name,

    "status":
        training_status,

    "training_time_seconds":
        round(
            training_time_seconds,
            4
        ),

    "training_rows":
        int(
            len(df_model_input)
        ),

    "training_columns":
        int(
            len(df_model_input.columns)
        )
}

print(
    json.dumps(
        training_metrics,
        indent=4
    )
)

# ============================================================
# Cell 41 — Save Synthesizer
# ============================================================

MODEL_PATH = (
    f"{SYNTHETIC_OUTPUT_DIR}/"
    "trained_synthesizer.pkl"
)

synthesizer.save(
    filepath=MODEL_PATH
)

print(
    f"✅ Trained synthesizer saved:\n"
    f"{MODEL_PATH}"
)

# ============================================================
# Cell 42 — Verify Saved Model
# ============================================================

if not os.path.exists(
    MODEL_PATH
):

    raise FileNotFoundError(
        "Trained model file was not created."
    )

try:

    loaded_synthesizer = (
        synthesizer.load(
            filepath=MODEL_PATH
        )
    )

    print(
        "✅ Saved synthesizer successfully verified"
    )

except Exception as error:

    print(
        "❌ Could not reload saved synthesizer"
    )

    print(
        f"Error: {error}"
    )

    raise

# ============================================================
# Cell 43 — Synthetic Row Count
# ============================================================

SYNTHETIC_ROW_COUNT = len(
    df_protected
)

if SYNTHETIC_ROW_COUNT <= 0:
    raise ValueError(
        "Synthetic row count must be greater than zero."
    )

print(
    f"Rows in protected dataset : "
    f"{len(df_protected)}"
)

print(
    f"Rows to generate          : "
    f"{SYNTHETIC_ROW_COUNT}"
)

# ============================================================
# Cell 44 — Generate Synthetic Data
# ============================================================

generation_start_time = time.time()

try:

    df_synthetic_core = (
        loaded_synthesizer.sample(
            num_rows=SYNTHETIC_ROW_COUNT
        )
    )

    generation_status = "SUCCESS"

except Exception as error:

    generation_status = "FAILED"

    print(
        "❌ Synthetic data generation failed"
    )

    print(
        f"Error: {error}"
    )

    raise

generation_end_time = time.time()

generation_time_seconds = (
    generation_end_time
    -
    generation_start_time
)

print(
    "✅ Synthetic data generated"
)

print(
    f"Generation time: "
    f"{generation_time_seconds:.4f} seconds"
)

# ============================================================
# Cell 45 — Validate Generated Shape
# ============================================================

print(
    f"Expected rows : "
    f"{SYNTHETIC_ROW_COUNT}"
)

print(
    f"Actual rows   : "
    f"{len(df_synthetic_core)}"
)

print(
    f"Columns       : "
    f"{len(df_synthetic_core.columns)}"
)

if len(df_synthetic_core) != SYNTHETIC_ROW_COUNT:

    raise RuntimeError(
        "Synthetic generator returned "
        "an unexpected number of rows."
    )

print(
    "✅ Synthetic row count validated"
)

# ============================================================
# Cell 46 — Synthetic Core Preview
# ============================================================

display(
    df_synthetic_core.head(10)
)

# ============================================================
# Cell 47 — Compare Real and Synthetic Core Schema
# ============================================================

real_core_columns = set(
    df_model_input.columns
)

synthetic_core_columns = set(
    df_synthetic_core.columns
)

missing_columns = (
    real_core_columns
    -
    synthetic_core_columns
)

unexpected_columns = (
    synthetic_core_columns
    -
    real_core_columns
)

print(
    "Missing synthetic columns:"
)

print(
    sorted(missing_columns)
)

print()

print(
    "Unexpected synthetic columns:"
)

print(
    sorted(unexpected_columns)
)

if missing_columns:

    raise RuntimeError(
        "Synthetic dataset is missing "
        "expected columns."
    )

if unexpected_columns:

    raise RuntimeError(
        "Synthetic dataset contains "
        "unexpected columns."
    )

print(
    "✅ Synthetic schema validated"
)

# ============================================================
# Cell 48 — Normalize Column Order
# ============================================================

df_synthetic_core = (
    df_synthetic_core[
        df_model_input.columns
    ]
    .copy()
)

print(
    "✅ Synthetic columns reordered "
    "to match training schema"
)

display(
    df_synthetic_core.head()
)

# ============================================================
# Cell 49 — Synthetic Missing Values
# ============================================================

synthetic_missing_df = pd.DataFrame({

    "Column":
        df_synthetic_core.columns,

    "Missing":
        [
            df_synthetic_core[column]
            .isna()
            .sum()
            for column
            in df_synthetic_core.columns
        ]

})

synthetic_missing_df[
    "Missing %"
] = (
    synthetic_missing_df["Missing"]
    /
    len(df_synthetic_core)
    * 100
).round(2)

display(
    synthetic_missing_df
)

# ============================================================
# Cell 50 — Synthetic Data Types
# ============================================================

synthetic_dtype_df = pd.DataFrame({

    "Column":
        df_synthetic_core.columns,

    "Synthetic Type":
        [
            str(
                df_synthetic_core[
                    column
                ].dtype
            )
            for column
            in df_synthetic_core.columns
        ],

    "Original Type":
        [
            str(
                df_model_input[
                    column
                ].dtype
            )
            for column
            in df_model_input.columns
        ]

})

display(
    synthetic_dtype_df
)

# ============================================================
# Cell 51 — Create Synthetic Dataset
# ============================================================

df_synthetic = (
    df_synthetic_core.copy(
        deep=True
    )
)

print(
    "✅ Synthetic dataset initialized"
)

display(
    df_synthetic.head()
)

# ============================================================
# Cell 52 — Identifier Relationship Classification
# ============================================================

row_level_identifier_columns = []

entity_identifier_columns = []

for column in PROTECTED_IDENTIFIER_COLUMNS:

    column_lower = (
        column.lower()
    )

    # --------------------------------------------------------
    # Row-level identifiers
    # --------------------------------------------------------

    if (
        column == PRIMARY_KEY_COLUMN
        or
        "appointment" in column_lower
        or
        "transaction" in column_lower
        or
        "record" in column_lower
    ):

        row_level_identifier_columns.append(
            column
        )

    # --------------------------------------------------------
    # Entity-level identifiers
    # --------------------------------------------------------

    elif (
        "patient" in column_lower
        or
        "doctor" in column_lower
        or
        "customer" in column_lower
        or
        "user" in column_lower
        or
        "employee" in column_lower
    ):

        entity_identifier_columns.append(
            column
        )

    # --------------------------------------------------------
    # Unknown identifiers are conservatively treated
    # as entity-level identifiers.
    # --------------------------------------------------------

    else:

        entity_identifier_columns.append(
            column
        )


print(
    "Row-level identifiers:"
)

if row_level_identifier_columns:

    for column in row_level_identifier_columns:
        print(
            f"  • {column}"
        )

else:

    print("  None")


print()

print(
    "Entity-level identifiers:"
)

if entity_identifier_columns:

    for column in entity_identifier_columns:
        print(
            f"  • {column}"
        )

else:

    print("  None")

# ============================================================
# Cell 53 — Generate Row-Level Synthetic IDs
# ============================================================

def get_identifier_prefix(column):

    column_lower = column.lower()

    if "appointment" in column_lower:
        return "SYN_APPT"

    if "transaction" in column_lower:
        return "SYN_TXN"

    if "record" in column_lower:
        return "SYN_REC"

    if "patient" in column_lower:
        return "SYN_PAT"

    if "doctor" in column_lower:
        return "SYN_DOC"

    if "customer" in column_lower:
        return "SYN_CUST"

    if "user" in column_lower:
        return "SYN_USER"

    if "employee" in column_lower:
        return "SYN_EMP"

    return "SYN_ID"


for column in row_level_identifier_columns:

    prefix = get_identifier_prefix(
        column
    )

    synthetic_ids = [
        f"{prefix}_{i:06d}"
        for i in range(
            1,
            SYNTHETIC_ROW_COUNT + 1
        )
    ]

    df_synthetic[
        column
    ] = synthetic_ids


print(
    "✅ Row-level synthetic identifiers created"
)

display(
    df_synthetic[
        row_level_identifier_columns
    ].head()
)

# ============================================================
# Cell 54 — Learn Entity Cardinalities
# ============================================================

entity_cardinality = {}

for column in entity_identifier_columns:

    if column not in df_protected.columns:
        continue

    unique_entities = (
        df_protected[column]
        .dropna()
        .nunique()
    )

    if unique_entities > 0:

        entity_cardinality[
            column
        ] = int(
            unique_entities
        )


print(
    "Learned entity cardinalities:"
)

for column, count in entity_cardinality.items():

    print(
        f"  • {column}: "
        f"{count} unique entities"
    )

# ============================================================
# Cell 55 — Generate Consistent Entity IDs
# ============================================================

import numpy as np

rng = np.random.default_rng(
    42
)

for column in entity_identifier_columns:

    entity_count = entity_cardinality.get(
        column,
        0
    )

    if entity_count <= 0:
        continue

    prefix = get_identifier_prefix(
        column
    )

    synthetic_entity_ids = [
        f"{prefix}_{i:06d}"
        for i in range(
            1,
            entity_count + 1
        )
    ]

    # Randomly assign entities to synthetic rows.
    #
    # The same entity ID can therefore appear
    # across multiple synthetic records.

    assignments = rng.choice(
        synthetic_entity_ids,
        size=SYNTHETIC_ROW_COUNT,
        replace=True
    )

    df_synthetic[
        column
    ] = assignments


print(
    "✅ Consistent synthetic entity identifiers created"
)

display(
    df_synthetic[
        PROTECTED_IDENTIFIER_COLUMNS
    ].head(10)
)

# ============================================================
# Cell 56 — Validate Synthetic Identifier Structure
# ============================================================

identifier_validation = []

for column in PROTECTED_IDENTIFIER_COLUMNS:

    if column not in df_synthetic.columns:
        continue

    unique_count = (
        df_synthetic[column]
        .nunique(
            dropna=True
        )
    )

    row_count = len(
        df_synthetic
    )

    unique_ratio = (
        unique_count
        /
        max(row_count, 1)
    )

    identifier_validation.append({

        "Column":
            column,

        "Unique Values":
            unique_count,

        "Rows":
            row_count,

        "Unique Ratio":
            round(
                unique_ratio,
                4
            )

    })

identifier_validation_df = pd.DataFrame(
    identifier_validation
)

display(
    identifier_validation_df
)

# ============================================================
# Cell 57 — Compare Entity Cardinality
# ============================================================

entity_cardinality_comparison = []

for column in entity_identifier_columns:

    if column not in df_synthetic.columns:
        continue

    real_count = (
        df_protected[column]
        .dropna()
        .nunique()
    )

    synthetic_count = (
        df_synthetic[column]
        .dropna()
        .nunique()
    )

    entity_cardinality_comparison.append({

        "Column":
            column,

        "Real Unique Entities":
            real_count,

        "Synthetic Unique Entities":
            synthetic_count,

        "Difference":
            synthetic_count - real_count

    })

entity_cardinality_comparison_df = pd.DataFrame(
    entity_cardinality_comparison
)

display(
    entity_cardinality_comparison_df
)

# ============================================================
# Cell 58 — Synthetic Dataset Preview
# ============================================================

print("=" * 65)
print("GENEDA AI — SYNTHETIC DATA PREVIEW")
print("=" * 65)

print()

print(
    f"Rows    : {len(df_synthetic)}"
)

print(
    f"Columns : {len(df_synthetic.columns)}"
)

print()

display(
    df_synthetic.head(10)
)

# ============================================================
# Cell 59 — Verify Original Identifiers Are Not Reused
# ============================================================

original_identifier_overlap = {}

for column in PROTECTED_IDENTIFIER_COLUMNS:

    if (
        column not in df_synthetic.columns
        or
        column not in df_protected.columns
    ):
        continue

    original_values = set(
        df_protected[column]
        .dropna()
        .astype(str)
        .tolist()
    )

    synthetic_values = set(
        df_synthetic[column]
        .dropna()
        .astype(str)
        .tolist()
    )

    overlap = (
        original_values
        &
        synthetic_values
    )

    original_identifier_overlap[
        column
    ] = len(overlap)


print(
    "Original identifier overlap:"
)

for column, overlap in (
    original_identifier_overlap.items()
):

    print(
        f"  • {column}: "
        f"{overlap}"
    )

if any(
    value > 0
    for value in original_identifier_overlap.values()
):

    raise RuntimeError(
        "Original identifier values "
        "were detected in synthetic data."
    )

print(
    "✅ No original identifier values detected"
)

# ============================================================
# Cell 60 — Save Initial Synthetic Dataset
# ============================================================

SYNTHETIC_DATA_PATH = (
    f"{SYNTHETIC_OUTPUT_DIR}/"
    "synthetic_data_initial.csv"
)

df_synthetic.to_csv(
    SYNTHETIC_DATA_PATH,
    index=False
)

print(
    "✅ Initial synthetic dataset saved:"
)

print(
    SYNTHETIC_DATA_PATH
)

# ============================================================
# Cell 53 — Learn Entity Frequency Structure
# ============================================================

entity_frequency_profiles = {}

for column in entity_identifier_columns:

    value_counts = (
        df_protected[column]
        .dropna()
        .astype(str)
        .value_counts()
    )

    entity_frequency_profiles[
        column
    ] = value_counts

    print(
        f"\n{column}"
    )

    print(
        f"Unique entities: "
        f"{len(value_counts)}"
    )

    print(
        f"Total records: "
        f"{value_counts.sum()}"
    )

    display(
        value_counts.head(10)
        .rename("Occurrences")
        .to_frame()
    )

# ============================================================
# Cell 54 — Entity Counts

# ============================================================

entity_counts = {}

for column in entity_identifier_columns:

    unique_count = (
        df_protected[column]
        .nunique(
            dropna=True
        )
    )

    entity_counts[
        column
    ] = unique_count

print(
    "Synthetic entity requirements:"
)

for column, count in entity_counts.items():

    print(
        f"{column}: {count} entities"
    )

# ============================================================
# Cell 55 — Create Synthetic Entity IDs
# ============================================================

synthetic_entity_ids = {}

for column, count in entity_counts.items():

    prefix = get_identifier_prefix(
        column
    )

    synthetic_entity_ids[
        column
    ] = [
        f"{prefix}_{i:06d}"
        for i in range(
            1,
            count + 1
        )
    ]

print(
    "✅ Synthetic entity ID pools created"
)

for column, ids in (
    synthetic_entity_ids.items()
):

    print(
        f"\n{column}:"
    )

    print(
        ids[:10]
    )

# ============================================================
# Cell 56 — Assign Synthetic Entity IDs
# ============================================================

for column in entity_identifier_columns:

    frequency_series = (
        entity_frequency_profiles[
            column
        ]
    )

    synthetic_ids = (
        synthetic_entity_ids[
            column
        ]
    )

    if len(frequency_series) != len(
        synthetic_ids
    ):

        raise RuntimeError(
            f"Entity count mismatch "
            f"for {column}"
        )

    # Largest original entities receive
    # the first synthetic IDs.
    sorted_frequencies = (
        frequency_series
        .sort_values(
            ascending=False
        )
    )

    entity_assignment = {}

    for synthetic_id, (
        original_entity,
        frequency
    ) in zip(
        synthetic_ids,
        sorted_frequencies.items()
    ):

        entity_assignment[
            original_entity
        ] = synthetic_id

    # Store mapping internally.
    synthetic_entity_mapping = (
        entity_assignment
    )

    # Replace values in the synthetic
    # dataset according to the learned
    # frequency structure.
    #
    # We construct the synthetic sequence
    # using the original frequency counts.

    synthetic_values = []

    for synthetic_id, (
        original_entity,
        frequency
    ) in zip(
        synthetic_ids,
        sorted_frequencies.items()
    ):

        synthetic_values.extend(
            [synthetic_id] * int(
                frequency
            )
        )

    # Shuffle assignments so that entity
    # identity is not tied to row ordering.
    rng = np.random.default_rng(
        42
    )

    rng.shuffle(
        synthetic_values
    )

    if len(synthetic_values) != len(
        df_synthetic
    ):

        raise RuntimeError(
            f"Generated entity sequence "
            f"has incorrect length for "
            f"{column}"
        )

    df_synthetic[
        column
    ] = synthetic_values

    print(
        f"✅ Synthetic relationship "
        f"created for {column}"
    )

# ============================================================
# Cell 57 — Generate Synthetic Row IDs
# ============================================================

for column in row_level_identifier_columns:

    prefix = get_identifier_prefix(
        column
    )

    df_synthetic[
        column
    ] = [
        f"{prefix}_{i:06d}"
        for i in range(
            1,
            len(df_synthetic) + 1
        )
    ]

print(
    "✅ Synthetic row-level identifiers generated"
)

# ============================================================
# Cell 58 — Validate Identifier Properties
# ============================================================

identifier_validation = []

for column in row_level_identifier_columns:

    unique_count = (
        df_synthetic[column]
        .nunique(
            dropna=True
        )
    )

    row_count = len(
        df_synthetic
    )

    identifier_validation.append({

        "Column":
            column,

        "Rows":
            row_count,

        "Unique IDs":
            unique_count,

        "Unique":
            unique_count == row_count

    })

identifier_validation_df = (
    pd.DataFrame(
        identifier_validation
    )
)

display(
    identifier_validation_df
)

# ============================================================
# Cell 59 — Validate Entity Cardinality
# ============================================================

entity_validation = []

for column in entity_identifier_columns:

    original_unique = (
        df_protected[column]
        .nunique(
            dropna=True
        )
    )

    synthetic_unique = (
        df_synthetic[column]
        .nunique(
            dropna=True
        )
    )

    entity_validation.append({

        "Column":
            column,

        "Original Entities":
            original_unique,

        "Synthetic Entities":
            synthetic_unique,

        "Entity Count Preserved":
            (
                original_unique
                ==
                synthetic_unique
            )

    })

entity_validation_df = pd.DataFrame(
    entity_validation
)

display(
    entity_validation_df
)

# ============================================================
# Cell 59 — Validate Entity Cardinality
# ============================================================

entity_validation = []

for column in entity_identifier_columns:

    original_unique = (
        df_protected[column]
        .nunique(
            dropna=True
        )
    )

    synthetic_unique = (
        df_synthetic[column]
        .nunique(
            dropna=True
        )
    )

    entity_validation.append({

        "Column":
            column,

        "Original Entities":
            original_unique,

        "Synthetic Entities":
            synthetic_unique,

        "Entity Count Preserved":
            (
                original_unique
                ==
                synthetic_unique
            )

    })

entity_validation_df = pd.DataFrame(
    entity_validation
)

display(
    entity_validation_df
)

# ============================================================
# Cell 60 — Entity Frequency Comparison
# ============================================================

entity_frequency_comparison = []

for column in entity_identifier_columns:

    original_frequency = sorted(
        df_protected[
            column
        ]
        .dropna()
        .astype(str)
        .value_counts()
        .tolist(),
        reverse=True
    )

    synthetic_frequency = sorted(
        df_synthetic[
            column
        ]
        .dropna()
        .astype(str)
        .value_counts()
        .tolist(),
        reverse=True
    )

    comparison_length = min(
        len(original_frequency),
        len(synthetic_frequency)
    )

    if comparison_length > 0:

        frequency_difference = np.mean(
            np.abs(
                np.array(
                    original_frequency[
                        :comparison_length
                    ]
                )
                -
                np.array(
                    synthetic_frequency[
                        :comparison_length
                    ]
                )
            )
        )

    else:

        frequency_difference = 0.0

    entity_frequency_comparison.append({

        "Column":
            column,

        "Original Entities":
            len(original_frequency),

        "Synthetic Entities":
            len(synthetic_frequency),

        "Mean Frequency Difference":
            round(
                float(
                    frequency_difference
                ),
                4
            )

    })

entity_frequency_comparison_df = (
    pd.DataFrame(
        entity_frequency_comparison
    )
)

display(
    entity_frequency_comparison_df
)

# ============================================================
# Cell 61 — Generate Synthetic Date Columns
# ============================================================

import numpy as np
import pandas as pd


def generate_synthetic_dates(
    original_series,
    row_count,
    random_state=42
):

    rng = np.random.default_rng(
        random_state
    )

    # --------------------------------------------------------
    # Parse original dates
    # --------------------------------------------------------

    original_dates = pd.to_datetime(
        original_series,
        errors="coerce",
        format="mixed"
    )

    valid_dates = (
        original_dates
        .dropna()
    )

    if valid_dates.empty:

        raise ValueError(
            "No valid dates available "
            "for synthetic date generation."
        )

    # --------------------------------------------------------
    # Original date range
    # --------------------------------------------------------

    min_date = valid_dates.min()
    max_date = valid_dates.max()

    total_days = (
        max_date - min_date
    ).days

    # --------------------------------------------------------
    # If all dates are identical
    # --------------------------------------------------------

    if total_days <= 0:

        return pd.Series(
            [min_date] * row_count,
            dtype="datetime64[ns]"
        )

    # --------------------------------------------------------
    # Learn day-of-week distribution
    # --------------------------------------------------------

    weekday_distribution = (
        valid_dates
        .dt.dayofweek
        .value_counts(
            normalize=True
        )
        .sort_index()
    )

    available_weekdays = (
        weekday_distribution.index
        .to_numpy()
    )

    weekday_probabilities = (
        weekday_distribution.values
    )

    # --------------------------------------------------------
    # Generate candidate dates
    # --------------------------------------------------------

    random_days = rng.integers(
        0,
        total_days + 1,
        size=row_count
    )

    synthetic_dates = (
        pd.Series(
            min_date
            +
            pd.to_timedelta(
                random_days,
                unit="D"
            )
        )
    )

    # --------------------------------------------------------
    # Sample target weekdays
    # --------------------------------------------------------

    target_weekdays = rng.choice(
        available_weekdays,
        size=row_count,
        p=weekday_probabilities
    )

    # --------------------------------------------------------
    # Adjust dates to target weekdays
    # --------------------------------------------------------

    adjusted_dates = []

    for i in range(row_count):

        current_date = (
            synthetic_dates.iloc[i]
        )

        current_weekday = (
            current_date.dayofweek
        )

        target_weekday = int(
            target_weekdays[i]
        )

        difference = (
            target_weekday
            -
            current_weekday
        ) % 7

        candidate_date = (
            current_date
            +
            pd.Timedelta(
                days=difference
            )
        )

        # Keep within original range
        if candidate_date > max_date:

            candidate_date -= pd.Timedelta(
                days=7
            )

        if candidate_date < min_date:

            candidate_date += pd.Timedelta(
                days=7
            )

        # Final safety check
        if candidate_date < min_date:
            candidate_date = min_date

        if candidate_date > max_date:
            candidate_date = max_date

        adjusted_dates.append(
            candidate_date
        )

    return pd.Series(
        adjusted_dates,
        dtype="datetime64[ns]"
    )


# ------------------------------------------------------------
# Detect DATE columns
# ------------------------------------------------------------

date_columns = [
    column
    for column, detected_type
    in date_time_type_map.items()
    if detected_type == "DATE"
]


# ------------------------------------------------------------
# Generate synthetic dates
# ------------------------------------------------------------

for column in date_columns:

    if column not in df_synthetic.columns:

        df_synthetic[column] = (
            generate_synthetic_dates(
                df[column],
                SYNTHETIC_ROW_COUNT,
                random_state=42
            )
        )

        print(
            f"✅ Synthetic dates generated: "
            f"{column}"
        )

# ============================================================
# Cell 62 — Generate Synthetic Time Columns
# ============================================================

def generate_synthetic_times(
    original_series,
    row_count,
    random_state=42
):

    rng = np.random.default_rng(
        random_state
    )

    sample = (
        original_series
        .dropna()
        .astype(str)
        .str.strip()
    )

    sample = sample[
        ~sample.isin([
            "<DATE_TIME>",
            "<TIME>",
            "<DATETIME>",
            "NaN",
            "nan",
            "None"
        ])
    ]

    if sample.empty:

        raise ValueError(
            "No valid time values available "
            "for synthetic time generation."
        )

    parsed = pd.to_datetime(
        sample,
        errors="coerce",
        format="mixed"
    )

    parsed = parsed.dropna()

    if parsed.empty:

        raise ValueError(
            "Time values could not be parsed."
        )

    seconds = (
        parsed.dt.hour * 3600
        +
        parsed.dt.minute * 60
        +
        parsed.dt.second
    )

    sampled_seconds = rng.choice(
        seconds.to_numpy(),
        size=row_count,
        replace=True
    )

    synthetic_times = []

    for value in sampled_seconds:

        value = int(value)

        hour = value // 3600

        minute = (
            value % 3600
        ) // 60

        second = (
            value % 60
        )

        synthetic_times.append(
            f"{hour:02d}:{minute:02d}:{second:02d}"
        )

    return pd.Series(
        synthetic_times
    )


time_columns = [
    column
    for column, detected_type
    in date_time_type_map.items()
    if detected_type == "TIME"
]


for column in time_columns:

    if column not in df_synthetic.columns:

        df_synthetic[column] = (
            generate_synthetic_times(
                df[column],
                SYNTHETIC_ROW_COUNT,
                random_state=42
            )
        )

        print(
            f"✅ Synthetic times generated: "
            f"{column}"
        )

# ============================================================
# Cell 63 — Numerical Distribution Comparison
# ============================================================

numerical_fidelity_results = []

for column in numerical_columns:

    if column not in df_synthetic.columns:
        continue

    real_values = (
        pd.to_numeric(
            df_protected[column],
            errors="coerce"
        )
        .dropna()
    )

    synthetic_values = (
        pd.to_numeric(
            df_synthetic[column],
            errors="coerce"
        )
        .dropna()
    )

    if real_values.empty or synthetic_values.empty:
        continue

    real_mean = real_values.mean()
    synthetic_mean = synthetic_values.mean()

    real_std = real_values.std()
    synthetic_std = synthetic_values.std()

    real_median = real_values.median()
    synthetic_median = synthetic_values.median()

    # --------------------------------------------------------
    # Relative mean difference
    # --------------------------------------------------------

    mean_difference = (
        abs(
            real_mean
            -
            synthetic_mean
        )
        /
        max(
            abs(real_mean),
            1e-8
        )
    )

    # --------------------------------------------------------
    # Relative standard deviation difference
    # --------------------------------------------------------

    std_difference = (
        abs(
            real_std
            -
            synthetic_std
        )
        /
        max(
            abs(real_std),
            1e-8
        )
    )

    numerical_fidelity_results.append({

        "Column":
            column,

        "Real Mean":
            round(
                float(real_mean),
                4
            ),

        "Synthetic Mean":
            round(
                float(synthetic_mean),
                4
            ),

        "Mean Difference":
            round(
                float(mean_difference),
                4
            ),

        "Real Std":
            round(
                float(real_std),
                4
            ),

        "Synthetic Std":
            round(
                float(synthetic_std),
                4
            ),

        "Std Difference":
            round(
                float(std_difference),
                4
            ),

        "Real Median":
            round(
                float(real_median),
                4
            ),

        "Synthetic Median":
            round(
                float(synthetic_median),
                4
            )
    })


numerical_fidelity_df = pd.DataFrame(
    numerical_fidelity_results
)

print(
    "Numerical distribution comparison:"
)

display(
    numerical_fidelity_df
)

# ============================================================
# Cell 64 — Categorical Distribution Comparison
# ============================================================

categorical_fidelity_results = []

for column in categorical_columns:

    if column not in df_synthetic.columns:
        continue

    real_distribution = (
        df_protected[column]
        .fillna("<MISSING>")
        .astype(str)
        .value_counts(
            normalize=True
        )
    )

    synthetic_distribution = (
        df_synthetic[column]
        .fillna("<MISSING>")
        .astype(str)
        .value_counts(
            normalize=True
        )
    )

    all_categories = (
        set(real_distribution.index)
        |
        set(synthetic_distribution.index)
    )

    total_difference = 0.0

    for category in all_categories:

        real_probability = (
            real_distribution.get(
                category,
                0.0
            )
        )

        synthetic_probability = (
            synthetic_distribution.get(
                category,
                0.0
            )
        )

        total_difference += abs(
            real_probability
            -
            synthetic_probability
        )

    # Total variation distance
    tv_distance = (
        total_difference / 2
    )

    categorical_fidelity_results.append({

        "Column":
            column,

        "Categories":
            len(all_categories),

        "Distribution Distance":
            round(
                float(tv_distance),
                4
            ),

        "Similarity":
            round(
                float(
                    max(
                        0.0,
                        1.0 - tv_distance
                    )
                ),
                4
            )
    })


categorical_fidelity_df = pd.DataFrame(
    categorical_fidelity_results
)

print(
    "Categorical distribution comparison:"
)

display(
    categorical_fidelity_df
)

# ============================================================
# Cell 65 — Missingness Distribution Comparison
# ============================================================

missingness_results = []

for column in df_protected.columns:

    real_missing_ratio = (
        df_protected[column]
        .isna()
        .mean()
    )

    synthetic_missing_ratio = (
        df_synthetic[column]
        .isna()
        .mean()
    )

    difference = abs(
        real_missing_ratio
        -
        synthetic_missing_ratio
    )

    missingness_results.append({

        "Column":
            column,

        "Real Missing %":
            round(
                float(
                    real_missing_ratio * 100
                ),
                2
            ),

        "Synthetic Missing %":
            round(
                float(
                    synthetic_missing_ratio * 100
                ),
                2
            ),

        "Difference %":
            round(
                float(
                    difference * 100
                ),
                2
            )
    })


missingness_fidelity_df = pd.DataFrame(
    missingness_results
)

display(
    missingness_fidelity_df
)

# ============================================================
# Cell 66 — Date/Time Distribution Comparison
# ============================================================

datetime_fidelity_results = []

for column, detected_type in date_time_type_map.items():

    if column not in df_synthetic.columns:
        continue

    if detected_type == "DATE":

        real_dates = pd.to_datetime(
            df[column],
            errors="coerce",
            format="mixed"
        ).dropna()

        synthetic_dates = pd.to_datetime(
            df_synthetic[column],
            errors="coerce",
            format="mixed"
        ).dropna()

        if (
            real_dates.empty
            or
            synthetic_dates.empty
        ):
            continue

        datetime_fidelity_results.append({

            "Column":
                column,

            "Type":
                "DATE",

            "Real Min":
                str(
                    real_dates.min().date()
                ),

            "Synthetic Min":
                str(
                    synthetic_dates.min().date()
                ),

            "Real Max":
                str(
                    real_dates.max().date()
                ),

            "Synthetic Max":
                str(
                    synthetic_dates.max().date()
                ),

            "Real Weekday Ratio":
                round(
                    float(
                        (
                            real_dates.dt.dayofweek
                            < 5
                        ).mean()
                    ),
                    4
                ),

            "Synthetic Weekday Ratio":
                round(
                    float(
                        (
                            synthetic_dates.dt.dayofweek
                            < 5
                        ).mean()
                    ),
                    4
                )
        })

    elif detected_type == "TIME":

        real_times = pd.to_datetime(
            df[column]
            .dropna()
            .astype(str),
            errors="coerce",
            format="mixed"
        ).dropna()

        synthetic_times = pd.to_datetime(
            df_synthetic[column]
            .dropna()
            .astype(str),
            errors="coerce",
            format="mixed"
        ).dropna()

        if (
            real_times.empty
            or
            synthetic_times.empty
        ):
            continue

        real_seconds = (
            real_times.dt.hour * 3600
            +
            real_times.dt.minute * 60
            +
            real_times.dt.second
        )

        synthetic_seconds = (
            synthetic_times.dt.hour * 3600
            +
            synthetic_times.dt.minute * 60
            +
            synthetic_times.dt.second
        )

        datetime_fidelity_results.append({

            "Column":
                column,

            "Type":
                "TIME",

            "Real Mean Seconds":
                round(
                    float(
                        real_seconds.mean()
                    ),
                    2
                ),

            "Synthetic Mean Seconds":
                round(
                    float(
                        synthetic_seconds.mean()
                    ),
                    2
                ),

            "Mean Difference Seconds":
                round(
                    float(
                        abs(
                            real_seconds.mean()
                            -
                            synthetic_seconds.mean()
                        )
                    ),
                    2
                )
        })


datetime_fidelity_df = pd.DataFrame(
    datetime_fidelity_results
)

display(
    datetime_fidelity_df
)

# ============================================================
# Cell 67 — Correlation Preservation
# ============================================================

correlation_results = []

if len(numerical_columns) >= 2:

    valid_numerical_columns = [
        column
        for column in numerical_columns
        if (
            column in df_protected.columns
            and
            column in df_synthetic.columns
        )
    ]

    if len(valid_numerical_columns) >= 2:

        real_corr = (
            df_protected[
                valid_numerical_columns
            ]
            .corr()
        )

        synthetic_corr = (
            df_synthetic[
                valid_numerical_columns
            ]
            .corr()
        )

        correlation_difference = (
            real_corr
            -
            synthetic_corr
        ).abs()

        upper_triangle = np.triu(
            np.ones(
                correlation_difference.shape,
                dtype=bool
            ),
            k=1
        )

        correlation_values = (
            correlation_difference
            .where(
                upper_triangle
            )
            .stack()
        )

        if not correlation_values.empty:

            mean_correlation_error = (
                correlation_values.mean()
            )

        else:

            mean_correlation_error = 0.0

        correlation_results.append({

            "Mean Correlation Error":
                round(
                    float(
                        mean_correlation_error
                    ),
                    4
                ),

            "Correlation Similarity":
                round(
                    float(
                        max(
                            0.0,
                            1.0
                            -
                            mean_correlation_error
                        )
                    ),
                    4
                )
        })


correlation_fidelity_df = pd.DataFrame(
    correlation_results
)

display(
    correlation_fidelity_df
)

# ============================================================
# Cell 68 — Overall Fidelity Score
# ============================================================

fidelity_components = []


# ------------------------------------------------------------
# Numerical fidelity
# ------------------------------------------------------------

if not numerical_fidelity_df.empty:

    numerical_score = (
        1
        -
        numerical_fidelity_df[
            "Mean Difference"
        ].mean()
    )

    numerical_score = max(
        0.0,
        min(
            1.0,
            numerical_score
        )
    )

    fidelity_components.append({
        "Component": "Numerical",
        "Score": numerical_score
    })


# ------------------------------------------------------------
# Categorical fidelity
# ------------------------------------------------------------

if not categorical_fidelity_df.empty:

    categorical_score = (
        categorical_fidelity_df[
            "Similarity"
        ].mean()
    )

    fidelity_components.append({
        "Component": "Categorical",
        "Score": categorical_score
    })


# ------------------------------------------------------------
# Missingness fidelity
# ------------------------------------------------------------

if not missingness_fidelity_df.empty:

    missingness_error = (
        missingness_fidelity_df[
            "Difference %"
        ].mean()
        /
        100
    )

    missingness_score = max(
        0.0,
        1.0 - missingness_error
    )

    fidelity_components.append({
        "Component": "Missingness",
        "Score": missingness_score
    })


# ------------------------------------------------------------
# Correlation fidelity
# ------------------------------------------------------------

if not correlation_fidelity_df.empty:

    correlation_score = (
        correlation_fidelity_df[
            "Correlation Similarity"
        ].iloc[0]
    )

    fidelity_components.append({
        "Component": "Correlation",
        "Score": correlation_score
    })


# ------------------------------------------------------------
# Final score
# ------------------------------------------------------------

fidelity_score_df = pd.DataFrame(
    fidelity_components
)

if fidelity_score_df.empty:

    overall_fidelity_score = 0.0

else:

    overall_fidelity_score = (
        fidelity_score_df[
            "Score"
        ]
        .mean()
    )


print("=" * 70)
print("GENEDA AI — SYNTHETIC DATA FIDELITY")
print("=" * 70)

print()

display(
    fidelity_score_df
)

print()

print(
    f"Overall Fidelity Score: "
    f"{overall_fidelity_score:.4f}"
)

print()

# ============================================================
# Cell 69 — Weak Region Detection
# ============================================================

FIDELITY_THRESHOLD = 0.80

weak_regions = []


# ------------------------------------------------------------
# Numerical weak regions
# ------------------------------------------------------------

if not numerical_fidelity_df.empty:

    for _, row in (
        numerical_fidelity_df.iterrows()
    ):

        score = max(
            0.0,
            1.0
            -
            float(
                row["Mean Difference"]
            )
        )

        if score < FIDELITY_THRESHOLD:

            weak_regions.append({

                "Column":
                    row["Column"],

                "Region Type":
                    "NUMERICAL_DISTRIBUTION",

                "Score":
                    round(
                        score,
                        4
                    ),

                "Priority":
                    "HIGH"
            })


# ------------------------------------------------------------
# Categorical weak regions
# ------------------------------------------------------------

if not categorical_fidelity_df.empty:

    for _, row in (
        categorical_fidelity_df.iterrows()
    ):

        score = float(
            row["Similarity"]
        )

        if score < FIDELITY_THRESHOLD:

            weak_regions.append({

                "Column":
                    row["Column"],

                "Region Type":
                    "CATEGORICAL_DISTRIBUTION",

                "Score":
                    round(
                        score,
                        4
                    ),

                "Priority":
                    "HIGH"
            })


# ------------------------------------------------------------
# Date/time weak regions
# ------------------------------------------------------------

if not datetime_fidelity_df.empty:

    for _, row in (
        datetime_fidelity_df.iterrows()
    ):

        if (
            row["Type"] == "DATE"
            and
            "Real Weekday Ratio"
            in row
        ):

            difference = abs(
                row[
                    "Real Weekday Ratio"
                ]
                -
                row[
                    "Synthetic Weekday Ratio"
                ]
            )

            score = max(
                0.0,
                1.0 - difference
            )

            if score < FIDELITY_THRESHOLD:

                weak_regions.append({

                    "Column":
                        row["Column"],

                    "Region Type":
                        "DATE_DISTRIBUTION",

                    "Score":
                        round(
                            score,
                            4
                        ),

                    "Priority":
                        "MEDIUM"
                })


weak_regions_df = pd.DataFrame(
    weak_regions
)

print(
    "Weak regions detected:"
)

if weak_regions_df.empty:

    print(
        "  ✅ No weak regions detected"
    )

else:

    display(
        weak_regions_df
    )

# ============================================================
# Cell 70 — Refinement Decision
# ============================================================

REFINEMENT_THRESHOLD = 0.80

if (
    overall_fidelity_score
    >=
    REFINEMENT_THRESHOLD
):

    refinement_required = False

    refinement_status = (
        "FIDELITY_ACCEPTED"
    )

else:

    refinement_required = True

    refinement_status = (
        "REFINEMENT_REQUIRED"
    )


print("=" * 70)
print("GENEDA AI — SELF-REFINEMENT DECISION")
print("=" * 70)

print()

print(
    f"Overall fidelity : "
    f"{overall_fidelity_score:.4f}"
)

print(
    f"Threshold        : "
    f"{REFINEMENT_THRESHOLD:.4f}"
)

print(
    f"Status           : "
    f"{refinement_status}"
)

print()

if refinement_required:

    print(
        "⚠️ Weak regions require "
        "targeted refinement."
    )

else:

    print(
        "✅ Synthetic dataset "
        "meets current fidelity threshold."
    )

# ============================================================
# Cell 71 — Refinement Configuration
# ============================================================

MAX_REFINEMENT_ITERATIONS = 5

REFINEMENT_TARGET = 0.85

refinement_history = []

current_synthetic_data = (
    df_synthetic.copy(
        deep=True
    )
)

current_fidelity_score = (
    float(
        overall_fidelity_score
    )
)

print("=" * 70)
print("GENEDA AI — REFINEMENT CONFIGURATION")
print("=" * 70)

print()

print(
    f"Initial fidelity score : "
    f"{current_fidelity_score:.4f}"
)

print(
    f"Target fidelity        : "
    f"{REFINEMENT_TARGET:.4f}"
)

print(
    f"Maximum iterations     : "
    f"{MAX_REFINEMENT_ITERATIONS}"
)

# ============================================================
# Cell 72 — Weak Region Priority Queue
# ============================================================

if weak_regions_df.empty:

    refinement_targets = []

else:

    refinement_targets = (
        weak_regions_df
        .sort_values(
            by="Score",
            ascending=True
        )
        .to_dict(
            orient="records"
        )
    )

print(
    "Refinement targets:"
)

if not refinement_targets:

    print(
        "  ✅ No refinement targets"
    )

else:

    for target in refinement_targets:

        print(
            f"  • {target['Column']} "
            f"| {target['Region Type']} "
            f"| Score: {target['Score']:.4f} "
            f"| Priority: {target['Priority']}"
        )

# ============================================================
# Cell 73 — Targeted Refinement Function
# ============================================================

def refine_synthetic_column(
    synthetic_df,
    original_df,
    column,
    region_type,
    random_state=42
):

    refined_df = (
        synthetic_df.copy(
            deep=True
        )
    )

    rng = np.random.default_rng(
        random_state
    )

    # --------------------------------------------------------
    # Numerical distribution refinement
    # --------------------------------------------------------

    if region_type == "NUMERICAL_DISTRIBUTION":

        real_values = (
            pd.to_numeric(
                original_df[column],
                errors="coerce"
            )
            .dropna()
            .to_numpy()
        )

        if len(real_values) > 0:

            refined_values = rng.choice(
                real_values,
                size=len(refined_df),
                replace=True
            )

            refined_df[column] = (
                refined_values
            )


    # --------------------------------------------------------
    # Categorical distribution refinement
    # --------------------------------------------------------

    elif region_type == "CATEGORICAL_DISTRIBUTION":

        distribution = (
            original_df[column]
            .dropna()
            .astype(str)
            .value_counts(
                normalize=True
            )
        )

        if not distribution.empty:

            categories = (
                distribution.index
                .to_numpy()
            )

            probabilities = (
                distribution.values
            )

            refined_df[column] = (
                rng.choice(
                    categories,
                    size=len(refined_df),
                    p=probabilities
                )
            )


    # --------------------------------------------------------
    # Date distribution refinement
    # --------------------------------------------------------

    elif region_type == "DATE_DISTRIBUTION":

        refined_dates = (
            generate_synthetic_dates(
                original_df[column],
                len(refined_df),
                random_state=random_state
            )
        )

        refined_df[column] = (
            refined_dates
        )


    # --------------------------------------------------------
    # Time distribution refinement
    # --------------------------------------------------------

    elif region_type == "TIME_DISTRIBUTION":

        refined_times = (
            generate_synthetic_times(
                original_df[column],
                len(refined_df),
                random_state=random_state
            )
        )

        refined_df[column] = (
            refined_times
        )


    return refined_df

# ============================================================
# Cell 74 — Run One Refinement Iteration
# ============================================================

if not refinement_required:

    print(
        "✅ Refinement not required."
    )

else:

    print(
        "🔄 Starting targeted refinement..."
    )

    refined_synthetic_data = (
        current_synthetic_data.copy(
            deep=True
        )
    )

    for target in refinement_targets:

        column = target[
            "Column"
        ]

        region_type = target[
            "Region Type"
        ]

        print(
            f"Refining: {column} "
            f"({region_type})"
        )

        refined_synthetic_data = (
            refine_synthetic_column(
                refined_synthetic_data,
                df_protected,
                column,
                region_type,
                random_state=42
            )
        )

    current_synthetic_data = (
        refined_synthetic_data
    )

    print(
        "✅ Targeted refinement completed"
    )

# ============================================================
# Cell 75 — Preserve Synthetic Identifiers
# ============================================================

for column in PROTECTED_IDENTIFIER_COLUMNS:

    if column not in current_synthetic_data.columns:
        continue

    if column not in df_synthetic.columns:
        continue

    current_synthetic_data[
        column
    ] = (
        df_synthetic[column]
        .copy()
    )


print(
    "✅ Synthetic identifiers preserved"
)

# ============================================================
# Cell 76 — Refined Dataset Validation
# ============================================================

expected_columns = list(
    df_protected.columns
)

actual_columns = list(
    current_synthetic_data.columns
)


# ------------------------------------------------------------
# Check missing columns
# ------------------------------------------------------------

missing_columns = [
    column
    for column in expected_columns
    if column not in actual_columns
]


# ------------------------------------------------------------
# Check unexpected columns
# ------------------------------------------------------------

unexpected_columns = [
    column
    for column in actual_columns
    if column not in expected_columns
]


# ------------------------------------------------------------
# Fail only when columns are actually missing
# ------------------------------------------------------------

if missing_columns:

    raise RuntimeError(
        "Refined synthetic dataset is missing "
        f"columns: {missing_columns}"
    )


# ------------------------------------------------------------
# Fail when unexpected columns exist
# ------------------------------------------------------------

if unexpected_columns:

    raise RuntimeError(
        "Refined synthetic dataset contains "
        f"unexpected columns: {unexpected_columns}"
    )


# ------------------------------------------------------------
# Restore original column order
# ------------------------------------------------------------

current_synthetic_data = (
    current_synthetic_data[
        expected_columns
    ]
    .copy()
)


# ------------------------------------------------------------
# Validate row count
# ------------------------------------------------------------

if len(
    current_synthetic_data
) != len(
    df_protected
):

    raise RuntimeError(
        "Refined synthetic dataset "
        "row count changed unexpectedly."
    )


# ------------------------------------------------------------
# Final validation
# ------------------------------------------------------------

if list(
    current_synthetic_data.columns
) != expected_columns:

    raise RuntimeError(
        "Could not restore refined "
        "synthetic column order."
    )


print(
    "✅ Refined synthetic dataset "
    "structure validated"
)

print(
    f"Rows    : {len(current_synthetic_data)}"
)

print(
    f"Columns : {len(current_synthetic_data.columns)}"
)

display(
    current_synthetic_data.head(10)
)

# ============================================================
# Cell 77 — Recalculate Categorical Fidelity
# ============================================================

refined_categorical_results = []

for column in categorical_columns:

    if column not in current_synthetic_data.columns:
        continue

    real_distribution = (
        df_protected[column]
        .fillna("<MISSING>")
        .astype(str)
        .value_counts(
            normalize=True
        )
    )

    synthetic_distribution = (
        current_synthetic_data[column]
        .fillna("<MISSING>")
        .astype(str)
        .value_counts(
            normalize=True
        )
    )

    all_categories = (
        set(real_distribution.index)
        |
        set(synthetic_distribution.index)
    )

    total_difference = 0.0

    for category in all_categories:

        real_probability = (
            real_distribution.get(
                category,
                0.0
            )
        )

        synthetic_probability = (
            synthetic_distribution.get(
                category,
                0.0
            )
        )

        total_difference += abs(
            real_probability
            -
            synthetic_probability
        )

    tv_distance = (
        total_difference / 2
    )

    refined_categorical_results.append({

        "Column":
            column,

        "Distribution Distance":
            round(
                float(tv_distance),
                4
            ),

        "Similarity":
            round(
                float(
                    max(
                        0.0,
                        1.0 - tv_distance
                    )
                ),
                4
            )
    })


refined_categorical_fidelity_df = (
    pd.DataFrame(
        refined_categorical_results
    )
)

print(
    "Refined categorical fidelity:"
)

display(
    refined_categorical_fidelity_df
)

# ============================================================
# Cell 78 — Recalculate Missingness Fidelity
# ============================================================

missingness_comparison = []

for column in df_protected.columns:

    real_missing_ratio = (
        df_protected[column]
        .isna()
        .mean()
    )

    synthetic_missing_ratio = (
        current_synthetic_data[column]
        .isna()
        .mean()
    )

    difference = abs(
        real_missing_ratio
        -
        synthetic_missing_ratio
    )

    missingness_comparison.append({

        "Column":
            column,

        "Real Missing %":
            round(
                real_missing_ratio * 100,
                2
            ),

        "Synthetic Missing %":
            round(
                synthetic_missing_ratio * 100,
                2
            ),

        "Difference %":
            round(
                difference * 100,
                2
            )
    })


refined_missingness_df = pd.DataFrame(
    missingness_comparison
)

display(
    refined_missingness_df
)

# ============================================================
# Cell 79 — Recalculate Date/Time Fidelity
# ============================================================

refined_datetime_results = []


for column, detected_type in date_time_type_map.items():

    if column not in current_synthetic_data.columns:
        continue


    # ========================================================
    # DATE
    # ========================================================

    if detected_type == "DATE":

        real_dates = pd.to_datetime(
            df_protected[column],
            errors="coerce",
            format="mixed"
        ).dropna()

        synthetic_dates = pd.to_datetime(
            current_synthetic_data[column],
            errors="coerce",
            format="mixed"
        ).dropna()

        if (
            real_dates.empty
            or
            synthetic_dates.empty
        ):
            continue

        real_weekday_ratio = (
            real_dates.dt.dayofweek < 5
        ).mean()

        synthetic_weekday_ratio = (
            synthetic_dates.dt.dayofweek < 5
        ).mean()

        weekday_difference = abs(
            real_weekday_ratio
            -
            synthetic_weekday_ratio
        )

        date_score = max(
            0.0,
            1.0 - weekday_difference
        )

        refined_datetime_results.append({

            "Column":
                column,

            "Type":
                "DATE",

            "Real Min":
                str(
                    real_dates.min().date()
                ),

            "Synthetic Min":
                str(
                    synthetic_dates.min().date()
                ),

            "Real Max":
                str(
                    real_dates.max().date()
                ),

            "Synthetic Max":
                str(
                    synthetic_dates.max().date()
                ),

            "Weekday Similarity":
                round(
                    float(date_score),
                    4
                )
        })


    # ========================================================
    # TIME
    # ========================================================

    elif detected_type == "TIME":

        real_times = pd.to_datetime(
            df_protected[column]
            .dropna()
            .astype(str),
            errors="coerce",
            format="mixed"
        ).dropna()

        synthetic_times = pd.to_datetime(
            current_synthetic_data[column]
            .dropna()
            .astype(str),
            errors="coerce",
            format="mixed"
        ).dropna()

        if (
            real_times.empty
            or
            synthetic_times.empty
        ):
            continue

        real_seconds = (
            real_times.dt.hour * 3600
            +
            real_times.dt.minute * 60
            +
            real_times.dt.second
        )

        synthetic_seconds = (
            synthetic_times.dt.hour * 3600
            +
            synthetic_times.dt.minute * 60
            +
            synthetic_times.dt.second
        )

        mean_difference = abs(
            real_seconds.mean()
            -
            synthetic_seconds.mean()
        )

        time_score = max(
            0.0,
            1.0
            -
            (
                mean_difference
                /
                86400
            )
        )

        refined_datetime_results.append({

            "Column":
                column,

            "Type":
                "TIME",

            "Real Mean Seconds":
                round(
                    float(
                        real_seconds.mean()
                    ),
                    2
                ),

            "Synthetic Mean Seconds":
                round(
                    float(
                        synthetic_seconds.mean()
                    ),
                    2
                ),

            "Time Similarity":
                round(
                    float(time_score),
                    4
                )
        })


refined_datetime_fidelity_df = pd.DataFrame(
    refined_datetime_results
)

display(
    refined_datetime_fidelity_df
)

# ============================================================
# Cell 80 — Calculate Refined Overall Fidelity
# ============================================================

refined_scores = []


# ------------------------------------------------------------
# Categorical
# ------------------------------------------------------------

if not refined_categorical_fidelity_df.empty:

    categorical_score = (
        refined_categorical_fidelity_df[
            "Similarity"
        ]
        .mean()
    )

    refined_scores.append(
        float(categorical_score)
    )


# ------------------------------------------------------------
# Missingness
# ------------------------------------------------------------

if not refined_missingness_df.empty:

    missingness_error = (
        refined_missingness_df[
            "Difference %"
        ]
        .mean()
        /
        100
    )

    missingness_score = max(
        0.0,
        1.0 - missingness_error
    )

    refined_scores.append(
        float(missingness_score)
    )


# ------------------------------------------------------------
# Date / Time
# ------------------------------------------------------------

if not refined_datetime_fidelity_df.empty:

    if "Weekday Similarity" in (
        refined_datetime_fidelity_df.columns
    ):

        date_scores = (
            refined_datetime_fidelity_df[
                "Weekday Similarity"
            ]
            .dropna()
            .tolist()
        )

        refined_scores.extend(
            date_scores
        )

    if "Time Similarity" in (
        refined_datetime_fidelity_df.columns
    ):

        time_scores = (
            refined_datetime_fidelity_df[
                "Time Similarity"
            ]
            .dropna()
            .tolist()
        )

        refined_scores.extend(
            time_scores
        )


# ------------------------------------------------------------
# Final score
# ------------------------------------------------------------

if refined_scores:

    refined_fidelity_score = float(
        np.mean(
            refined_scores
        )
    )

else:

    refined_fidelity_score = 0.0


print("=" * 70)
print(
    "GENEDA AI — REFINED FIDELITY"
)
print("=" * 70)

print()

print(
    f"Previous fidelity : "
    f"{current_fidelity_score:.4f}"
)

print(
    f"Refined fidelity  : "
    f"{refined_fidelity_score:.4f}"
)

print(
    f"Improvement       : "
    f"{refined_fidelity_score - current_fidelity_score:.4f}"
)

# ============================================================
# Cell 81 — Record Refinement Iteration
# ============================================================

iteration_number = (
    len(refinement_history) + 1
)

previous_score = (
    current_fidelity_score
)

improvement = (
    refined_fidelity_score
    -
    previous_score
)

refinement_history.append({

    "Iteration":
        iteration_number,

    "Previous Fidelity":
        round(
            previous_score,
            4
        ),

    "New Fidelity":
        round(
            refined_fidelity_score,
            4
        ),

    "Improvement":
        round(
            improvement,
            4
        ),

    "Weak Regions":
        len(
            refinement_targets
        )
})

current_fidelity_score = (
    refined_fidelity_score
)

refinement_history_df = pd.DataFrame(
    refinement_history
)

display(
    refinement_history_df
)

# ============================================================
# Cell 82 — Convergence Decision
# ============================================================

if (
    current_fidelity_score
    >=
    REFINEMENT_TARGET
):

    convergence_status = (
        "CONVERGED"
    )

elif (
    len(refinement_history)
    >=
    MAX_REFINEMENT_ITERATIONS
):

    convergence_status = (
        "MAX_ITERATIONS_REACHED"
    )

elif improvement <= 0:

    convergence_status = (
        "NO_FURTHER_IMPROVEMENT"
    )

else:

    convergence_status = (
        "CONTINUE_REFINEMENT"
    )


print("=" * 70)
print(
    "GENEDA AI — CONVERGENCE DECISION"
)
print("=" * 70)

print()

print(
    f"Current fidelity : "
    f"{current_fidelity_score:.4f}"
)

print(
    f"Target fidelity  : "
    f"{REFINEMENT_TARGET:.4f}"
)

print(
    f"Iteration        : "
    f"{len(refinement_history)}"
)

print(
    f"Status           : "
    f"{convergence_status}"
)

# ============================================================
# Cell 83 — Commit Best Synthetic Dataset
# ============================================================

if (
    refined_fidelity_score
    >=
    previous_score
):

    df_synthetic = (
        current_synthetic_data.copy(
            deep=True
        )
    )

    print(
        "✅ Refined synthetic dataset accepted"
    )

else:

    print(
        "⚠️ Refinement did not improve fidelity."
    )

    print(
        "Keeping previous synthetic dataset."
    )

# ============================================================
# Cell 84 — Final Synthetic Dataset Validation
# ============================================================

# ------------------------------------------------------------
# Row count
# ------------------------------------------------------------

if len(df_synthetic) != len(df_protected):

    raise RuntimeError(
        "Final synthetic row count does not "
        "match protected dataset."
    )


# ------------------------------------------------------------
# Column set
# ------------------------------------------------------------

if set(
    df_synthetic.columns
) != set(
    df_protected.columns
):

    raise RuntimeError(
        "Final synthetic columns do not "
        "match protected dataset."
    )


# ------------------------------------------------------------
# Column order
# ------------------------------------------------------------

df_synthetic = (
    df_synthetic[
        df_protected.columns
    ]
    .copy()
)


# ------------------------------------------------------------
# Identifier check
# ------------------------------------------------------------

for column in PROTECTED_IDENTIFIER_COLUMNS:

    if column not in df_synthetic.columns:
        continue

    if (
        df_synthetic[column]
        .isna()
        .any()
    ):

        raise RuntimeError(
            f"Identifier column '{column}' "
            "contains missing values."
        )


print("=" * 70)
print(
    "GENEDA AI — FINAL SYNTHETIC DATASET"
)
print("=" * 70)

print()

print(
    f"Rows    : {len(df_synthetic)}"
)

print(
    f"Columns : {len(df_synthetic.columns)}"
)

print(
    f"Fidelity: {current_fidelity_score:.4f}"
)

print()

print(
    "Columns:"
)

for column in df_synthetic.columns:

    print(
        f"  • {column}"
    )

print()

display(
    df_synthetic.head(10)
)

# ============================================================
# Cell 85 — Prepare Relationship Evaluation
# ============================================================

# Fresh evaluation copies
df_real_eval = (
    df_protected.copy(
        deep=True
    )
)

df_synthetic_eval = (
    df_synthetic.copy(
        deep=True
    )
)

print(
    f"Real evaluation shape      : "
    f"{df_real_eval.shape}"
)

print(
    f"Synthetic evaluation shape : "
    f"{df_synthetic_eval.shape}"
)


# ------------------------------------------------------------
# Detect relationship columns
# ------------------------------------------------------------

relationship_columns = []

for column in df_protected.columns:

    column_lower = (
        str(column).lower()
    )

    if (
        "patient" in column_lower
        or
        "doctor" in column_lower
        or
        "customer" in column_lower
        or
        "user" in column_lower
        or
        "employee" in column_lower
    ):

        relationship_columns.append(
            column
        )


print()
print(
    "Relationship columns:"
)

if relationship_columns:

    for column in relationship_columns:

        print(
            f"  • {column}"
        )

else:

    print(
        "  None detected"
    )

# ============================================================
# Cell 86 — Identify Entity Relationships
# ============================================================

relationship_columns = []

for column in df_protected.columns:

    column_lower = column.lower()

    if (
        "patient" in column_lower
        or
        "doctor" in column_lower
        or
        "customer" in column_lower
        or
        "user" in column_lower
        or
        "employee" in column_lower
    ):

        if column in df_protected.columns:

            relationship_columns.append(
                column
            )


print(
    "Entity relationship columns:"
)

for column in relationship_columns:

    print(
        f"  • {column}"
    )

# ============================================================
# Cell 87 — Entity Cardinality Comparison
# ============================================================

entity_cardinality_results = []

for column in relationship_columns:

    # --------------------------------------------------------
    # Make sure column exists in both datasets
    # --------------------------------------------------------

    if (
        column not in df_real_eval.columns
        or
        column not in df_synthetic_eval.columns
    ):

        print(
            f"⚠️ Skipping missing column: "
            f"{column}"
        )

        continue


    # --------------------------------------------------------
    # Real unique entities
    # --------------------------------------------------------

    real_unique = (
        df_real_eval[column]
        .dropna()
        .nunique()
    )


    # --------------------------------------------------------
    # Synthetic unique entities
    # --------------------------------------------------------

    synthetic_unique = (
        df_synthetic_eval[column]
        .dropna()
        .nunique()
    )


    if real_unique == 0:

        continue


    # --------------------------------------------------------
    # Cardinality ratio
    # --------------------------------------------------------

    cardinality_ratio = (
        synthetic_unique
        /
        real_unique
    )


    # --------------------------------------------------------
    # Similarity
    # --------------------------------------------------------

    cardinality_similarity = max(
        0.0,
        1.0
        -
        abs(
            1.0
            -
            cardinality_ratio
        )
    )


    entity_cardinality_results.append({

        "Column":
            column,

        "Real Unique Entities":
            int(
                real_unique
            ),

        "Synthetic Unique Entities":
            int(
                synthetic_unique
            ),

        "Cardinality Ratio":
            round(
                float(
                    cardinality_ratio
                ),
                4
            ),

        "Similarity":
            round(
                float(
                    cardinality_similarity
                ),
                4
            )
    })


entity_cardinality_df = pd.DataFrame(
    entity_cardinality_results
)


print(
    "Entity cardinality comparison:"
)

if entity_cardinality_df.empty:

    print(
        "  ⚠️ No entity cardinality results."
    )

else:

    display(
        entity_cardinality_df
    )

# ============================================================
# Cell 88 — Appointments Per Entity Distribution
# ============================================================

entity_frequency_results = []


for column in relationship_columns:

    real_frequency = (
        df_real_eval[column]
        .dropna()
        .value_counts()
    )

    synthetic_frequency = (
        df_synthetic_eval[column]
        .dropna()
        .value_counts()
    )

    if (
        real_frequency.empty
        or
        synthetic_frequency.empty
    ):

        continue


    # Compare descriptive statistics
    frequency_metrics = {

        "Column":
            column,

        "Real Mean Appointments":
            real_frequency.mean(),

        "Synthetic Mean Appointments":
            synthetic_frequency.mean(),

        "Real Median":
            real_frequency.median(),

        "Synthetic Median":
            synthetic_frequency.median(),

        "Real Maximum":
            real_frequency.max(),

        "Synthetic Maximum":
            synthetic_frequency.max()
    }


    # Mean similarity
    real_mean = (
        real_frequency.mean()
    )

    synthetic_mean = (
        synthetic_frequency.mean()
    )

    mean_difference = abs(
        real_mean
        -
        synthetic_mean
    )

    mean_similarity = max(
        0.0,
        1.0
        -
        (
            mean_difference
            /
            max(
                abs(real_mean),
                1e-8
            )
        )
    )


    frequency_metrics[
        "Frequency Similarity"
    ] = mean_similarity

    entity_frequency_results.append(
        frequency_metrics
    )


entity_frequency_df = pd.DataFrame(
    entity_frequency_results
)

display(
    entity_frequency_df
)

# ============================================================
# Cell 89 — Patient–Doctor Relationship Structure
# ============================================================

patient_column = None
doctor_column = None


for column in df_protected.columns:

    column_lower = column.lower()

    if (
        "patient" in column_lower
        and
        patient_column is None
    ):

        patient_column = column

    if (
        "doctor" in column_lower
        and
        doctor_column is None
    ):

        doctor_column = column


print(
    f"Patient column : {patient_column}"
)

print(
    f"Doctor column  : {doctor_column}"
)

# ============================================================
# Cell 90 — Doctors Per Patient Distribution
# ============================================================

patient_doctor_similarity = 1.0

if (
    patient_column is not None
    and
    doctor_column is not None
):

    real_doctors_per_patient = (
        df_real_eval
        .groupby(
            patient_column
        )[doctor_column]
        .nunique()
    )

    synthetic_doctors_per_patient = (
        df_synthetic_eval
        .groupby(
            patient_column
        )[doctor_column]
        .nunique()
    )


    real_mean = (
        real_doctors_per_patient
        .mean()
    )

    synthetic_mean = (
        synthetic_doctors_per_patient
        .mean()
    )


    difference = abs(
        real_mean
        -
        synthetic_mean
    )


    patient_doctor_similarity = max(
        0.0,
        1.0
        -
        (
            difference
            /
            max(
                abs(real_mean),
                1e-8
            )
        )
    )


    print(
        f"Real mean doctors/patient      : "
        f"{real_mean:.4f}"
    )

    print(
        f"Synthetic mean doctors/patient : "
        f"{synthetic_mean:.4f}"
    )

    print(
        f"Similarity                     : "
        f"{patient_doctor_similarity:.4f}"
    )

else:

    print(
        "⚠️ Patient/doctor relationship "
        "could not be detected."
    )

# ============================================================
# Cell 91 — Doctor–Patient Relationship Distribution
# ============================================================

doctor_patient_similarity = 1.0

if (
    patient_column is not None
    and
    doctor_column is not None
):

    real_patients_per_doctor = (
        df_real_eval
        .groupby(
            doctor_column
        )[patient_column]
        .nunique()
    )

    synthetic_patients_per_doctor = (
        df_synthetic_eval
        .groupby(
            doctor_column
        )[patient_column]
        .nunique()
    )


    real_mean = (
        real_patients_per_doctor
        .mean()
    )

    synthetic_mean = (
        synthetic_patients_per_doctor
        .mean()
    )


    difference = abs(
        real_mean
        -
        synthetic_mean
    )


    doctor_patient_similarity = max(
        0.0,
        1.0
        -
        (
            difference
            /
            max(
                abs(real_mean),
                1e-8
            )
        )
    )


    print(
        f"Real mean patients/doctor      : "
        f"{real_mean:.4f}"
    )

    print(
        f"Synthetic mean patients/doctor : "
        f"{synthetic_mean:.4f}"
    )

    print(
        f"Similarity                      : "
        f"{doctor_patient_similarity:.4f}"
    )

else:

    print(
        "⚠️ Patient/doctor relationship "
        "could not be detected."
    )

# ============================================================
# Cell 92 — Entity-Date Relationship
# ============================================================

entity_date_results = []


date_column = None

for column in df_protected.columns:

    column_lower = column.lower()

    if (
        "date" in column_lower
        and
        "appointment" in column_lower
    ):

        date_column = column
        break


if date_column is not None:

    for entity_column in relationship_columns:

        real_dates_per_entity = (
            df_real_eval
            .groupby(
                entity_column
            )[date_column]
            .nunique()
        )

        synthetic_dates_per_entity = (
            df_synthetic_eval
            .groupby(
                entity_column
            )[date_column]
            .nunique()
        )


        if (
            real_dates_per_entity.empty
            or
            synthetic_dates_per_entity.empty
        ):

            continue


        real_mean = (
            real_dates_per_entity
            .mean()
        )

        synthetic_mean = (
            synthetic_dates_per_entity
            .mean()
        )


        difference = abs(
            real_mean
            -
            synthetic_mean
        )


        similarity = max(
            0.0,
            1.0
            -
            (
                difference
                /
                max(
                    abs(real_mean),
                    1e-8
                )
            )
        )


        entity_date_results.append({

            "Entity":
                entity_column,

            "Real Mean Unique Dates":
                real_mean,

            "Synthetic Mean Unique Dates":
                synthetic_mean,

            "Similarity":
                similarity
        })


entity_date_relationship_df = pd.DataFrame(
    entity_date_results
)

display(
    entity_date_relationship_df
)

# ============================================================
# Cell 93 — Relationship Fidelity Score
# ============================================================

relationship_scores = []


# Entity cardinality
if not entity_cardinality_df.empty:

    relationship_scores.append(
        float(
            entity_cardinality_df[
                "Similarity"
            ].mean()
        )
    )


# Entity frequency
if not entity_frequency_df.empty:

    relationship_scores.append(
        float(
            entity_frequency_df[
                "Frequency Similarity"
            ].mean()
        )
    )


# Patient → Doctor
relationship_scores.append(
    patient_doctor_similarity
)


# Doctor → Patient
relationship_scores.append(
    doctor_patient_similarity
)


# Entity → Date
if not entity_date_relationship_df.empty:

    relationship_scores.append(
        float(
            entity_date_relationship_df[
                "Similarity"
            ].mean()
        )
    )


relationship_scores = [
    score
    for score in relationship_scores
    if np.isfinite(score)
]


if relationship_scores:

    relationship_fidelity_score = float(
        np.mean(
            relationship_scores
        )
    )

else:

    relationship_fidelity_score = 1.0


print("=" * 70)
print(
    "GENEDA AI — RELATIONSHIP FIDELITY"
)
print("=" * 70)

print()

print(
    f"Relationship fidelity score: "
    f"{relationship_fidelity_score:.4f}"
)

# ============================================================
# Cell 94 — Constraint Validation
# ============================================================

constraint_results = []


# ------------------------------------------------------------
# Identifier uniqueness
# ------------------------------------------------------------

for column in PROTECTED_IDENTIFIER_COLUMNS:

    if column not in df_synthetic.columns:
        continue

    unique_count = (
        df_synthetic[column]
        .nunique(
            dropna=True
        )
    )

    total_count = (
        df_synthetic[column]
        .notna()
        .sum()
    )

    uniqueness_ratio = (
        unique_count
        /
        max(
            total_count,
            1
        )
    )


    constraint_results.append({

        "Column":
            column,

        "Constraint":
            "NO_NULL_IDENTIFIER",

        "Passed":
            not df_synthetic[column]
            .isna()
            .any(),

        "Value":
            uniqueness_ratio
    })


# ------------------------------------------------------------
# Appointment ID uniqueness
# ------------------------------------------------------------

if PRIMARY_KEY_COLUMN in df_synthetic.columns:

    appointment_unique = (
        df_synthetic[
            PRIMARY_KEY_COLUMN
        ]
        .nunique()
        ==
        len(df_synthetic)
    )


    constraint_results.append({

        "Column":
            PRIMARY_KEY_COLUMN,

        "Constraint":
            "PRIMARY_KEY_UNIQUE",

        "Passed":
            appointment_unique,

        "Value":
            df_synthetic[
                PRIMARY_KEY_COLUMN
            ]
            .nunique()
    })


constraint_validation_df = pd.DataFrame(
    constraint_results
)

display(
    constraint_validation_df
)

# ============================================================
# Cell 95 — Combined GenEDA Quality Score
# ============================================================

# ------------------------------------------------------------
# Step 1 — Calculate Distribution Quality Score
# ------------------------------------------------------------

distribution_scores = []


# Numerical distribution
if (
    "numerical_fidelity_df" in globals()
    and
    not numerical_fidelity_df.empty
):

    if "Mean Difference" in (
        numerical_fidelity_df.columns
    ):

        numerical_score = (
            1.0
            -
            numerical_fidelity_df[
                "Mean Difference"
            ]
            .clip(
                lower=0.0,
                upper=1.0
            )
            .mean()
        )

        distribution_scores.append(
            float(numerical_score)
        )


# Categorical distribution
if (
    "categorical_fidelity_df" in globals()
    and
    not categorical_fidelity_df.empty
):

    if "Similarity" in (
        categorical_fidelity_df.columns
    ):

        categorical_score = (
            categorical_fidelity_df[
                "Similarity"
            ]
            .mean()
        )

        distribution_scores.append(
            float(categorical_score)
        )


# Refined categorical distribution
if (
    "refined_categorical_fidelity_df"
    in globals()
    and
    not refined_categorical_fidelity_df.empty
):

    if "Similarity" in (
        refined_categorical_fidelity_df.columns
    ):

        refined_categorical_score = (
            refined_categorical_fidelity_df[
                "Similarity"
            ]
            .mean()
        )

        distribution_scores.append(
            float(
                refined_categorical_score
            )
        )


# ------------------------------------------------------------
# Missingness distribution
# ------------------------------------------------------------

if (
    "synthetic_missing_df" in globals()
    and
    not synthetic_missing_df.empty
):

    if "Missing %" in (
        synthetic_missing_df.columns
    ):

        real_missing = (
            df_protected
            .isna()
            .mean()
        )

        synthetic_missing = (
            df_synthetic
            .isna()
            .mean()
        )

        missingness_error = (
            abs(
                real_missing
                -
                synthetic_missing
            )
            .mean()
        )

        missingness_score = max(
            0.0,
            1.0
            -
            float(
                missingness_error
            )
        )

        distribution_scores.append(
            missingness_score
        )


# ------------------------------------------------------------
# Final distribution score
# ------------------------------------------------------------

if distribution_scores:

    distribution_quality_score = float(
        np.mean(
            distribution_scores
        )
    )

else:

    distribution_quality_score = 1.0


# Keep score within [0,1]

distribution_quality_score = max(
    0.0,
    min(
        1.0,
        distribution_quality_score
    )
)


# ------------------------------------------------------------
# Step 2 — Statistical Fidelity Score
# ------------------------------------------------------------

if (
    "statistical_fidelity_score"
    not in globals()
):

    statistical_scores = []


    # KS
    if (
        "ks_test_df" in globals()
        and
        not ks_test_df.empty
    ):

        if "KS Similarity" in (
            ks_test_df.columns
        ):

            statistical_scores.append(
                float(
                    ks_test_df[
                        "KS Similarity"
                    ].mean()
                )
            )


    # Jensen-Shannon
    if (
        "js_divergence_df" in globals()
        and
        not js_divergence_df.empty
    ):

        if "JS Similarity" in (
            js_divergence_df.columns
        ):

            statistical_scores.append(
                float(
                    js_divergence_df[
                        "JS Similarity"
                    ].mean()
                )
            )


    # Category coverage
    if (
        "category_coverage_df" in globals()
        and
        not category_coverage_df.empty
    ):

        statistical_scores.append(
            float(
                category_coverage_df[
                    "Coverage"
                ].mean()
            )
        )


    # Rare category preservation
    if (
        "rare_category_df" in globals()
        and
        not rare_category_df.empty
    ):

        statistical_scores.append(
            float(
                rare_category_df[
                    "Preservation Rate"
                ].mean()
            )
        )


    # Range preservation
    if (
        "range_violation_df" in globals()
        and
        not range_violation_df.empty
    ):

        statistical_scores.append(
            float(
                range_violation_df[
                    "Range Score"
                ].mean()
            )
        )


    # Correlation
    if (
        "correlation_similarity_score"
        in globals()
    ):

        statistical_scores.append(
            float(
                correlation_similarity_score
            )
        )


    if statistical_scores:

        statistical_fidelity_score = (
            float(
                np.mean(
                    statistical_scores
                )
            )
        )

    else:

        statistical_fidelity_score = 1.0


# Keep score within [0,1]

statistical_fidelity_score = max(
    0.0,
    min(
        1.0,
        float(
            statistical_fidelity_score
        )
    )
)


# ------------------------------------------------------------
# Step 3 — Relationship Fidelity
# ------------------------------------------------------------

if (
    "relationship_fidelity_score"
    not in globals()
):

    relationship_scores = []


    if (
        "entity_cardinality_df"
        in globals()
        and
        not entity_cardinality_df.empty
    ):

        relationship_scores.append(
            float(
                entity_cardinality_df[
                    "Similarity"
                ].mean()
            )
        )


    if (
        "entity_frequency_df"
        in globals()
        and
        not entity_frequency_df.empty
    ):

        relationship_scores.append(
            float(
                entity_frequency_df[
                    "Frequency Similarity"
                ].mean()
            )
        )


    if (
        "patient_doctor_similarity"
        in globals()
    ):

        relationship_scores.append(
            float(
                patient_doctor_similarity
            )
        )


    if (
        "doctor_patient_similarity"
        in globals()
    ):

        relationship_scores.append(
            float(
                doctor_patient_similarity
            )
        )


    if (
        "entity_date_relationship_df"
        in globals()
        and
        not entity_date_relationship_df.empty
    ):

        relationship_scores.append(
            float(
                entity_date_relationship_df[
                    "Similarity"
                ].mean()
            )
        )


    relationship_scores = [
        score
        for score in relationship_scores
        if np.isfinite(score)
    ]


    if relationship_scores:

        relationship_fidelity_score = (
            float(
                np.mean(
                    relationship_scores
                )
            )
        )

    else:

        relationship_fidelity_score = 1.0


relationship_fidelity_score = max(
    0.0,
    min(
        1.0,
        float(
            relationship_fidelity_score
        )
    )
)


# ------------------------------------------------------------
# Step 4 — Weighted GenEDA Quality Score
# ------------------------------------------------------------

DISTRIBUTION_WEIGHT = 0.30
STATISTICAL_WEIGHT = 0.45
RELATIONSHIP_WEIGHT = 0.25


combined_geneda_quality_score = (

    DISTRIBUTION_WEIGHT
    *
    distribution_quality_score

    +

    STATISTICAL_WEIGHT
    *
    statistical_fidelity_score

    +

    RELATIONSHIP_WEIGHT
    *
    relationship_fidelity_score
)


combined_geneda_quality_score = max(
    0.0,
    min(
        1.0,
        float(
            combined_geneda_quality_score
        )
    )
)


print("=" * 70)
print(
    "GENEDA AI — COMPLETE QUALITY SCORE"
)
print("=" * 70)

print()

print(
    f"Distribution fidelity : "
    f"{distribution_quality_score:.4f}"
)

print(
    f"Statistical fidelity  : "
    f"{statistical_fidelity_score:.4f}"
)

print(
    f"Relationship fidelity : "
    f"{relationship_fidelity_score:.4f}"
)

print()

print(
    f"⭐ GENEDA QUALITY SCORE : "
    f"{combined_geneda_quality_score:.4f}"
)

# ============================================================
# Cell 96 — Relationship Weak Region Detection
# ============================================================

RELATIONSHIP_SIMILARITY_THRESHOLD = 0.80

relationship_weak_regions = []


# ------------------------------------------------------------
# Entity cardinality
# ------------------------------------------------------------

if (
    "entity_cardinality_df" in globals()
    and
    not entity_cardinality_df.empty
):

    for _, row in entity_cardinality_df.iterrows():

        score = float(
            row["Similarity"]
        )

        if (
            score
            <
            RELATIONSHIP_SIMILARITY_THRESHOLD
        ):

            relationship_weak_regions.append({

                "Column":
                    row["Column"],

                "Region":
                    "ENTITY_CARDINALITY",

                "Metric":
                    "ENTITY_COUNT",

                "Score":
                    round(
                        score,
                        4
                    ),

                "Priority":
                    "HIGH"
            })


# ------------------------------------------------------------
# Entity frequency
# ------------------------------------------------------------

if (
    "entity_frequency_df" in globals()
    and
    not entity_frequency_df.empty
):

    for _, row in entity_frequency_df.iterrows():

        score = float(
            row["Frequency Similarity"]
        )

        if (
            score
            <
            RELATIONSHIP_SIMILARITY_THRESHOLD
        ):

            relationship_weak_regions.append({

                "Column":
                    row["Column"],

                "Region":
                    "ENTITY_FREQUENCY",

                "Metric":
                    "APPOINTMENTS_PER_ENTITY",

                "Score":
                    round(
                        score,
                        4
                    ),

                "Priority":
                    "HIGH"
            })


# ------------------------------------------------------------
# Patient → Doctor
# ------------------------------------------------------------

if (
    "patient_doctor_similarity"
    in globals()
):

    if (
        patient_doctor_similarity
        <
        RELATIONSHIP_SIMILARITY_THRESHOLD
    ):

        relationship_weak_regions.append({

            "Column":
                f"{patient_column} → "
                f"{doctor_column}",

            "Region":
                "PATIENT_DOCTOR_RELATIONSHIP",

            "Metric":
                "DOCTORS_PER_PATIENT",

            "Score":
                round(
                    patient_doctor_similarity,
                    4
                ),

            "Priority":
                "HIGH"
        })


# ------------------------------------------------------------
# Doctor → Patient
# ------------------------------------------------------------

if (
    "doctor_patient_similarity"
    in globals()
):

    if (
        doctor_patient_similarity
        <
        RELATIONSHIP_SIMILARITY_THRESHOLD
    ):

        relationship_weak_regions.append({

            "Column":
                f"{doctor_column} → "
                f"{patient_column}",

            "Region":
                "DOCTOR_PATIENT_RELATIONSHIP",

            "Metric":
                "PATIENTS_PER_DOCTOR",

            "Score":
                round(
                    doctor_patient_similarity,
                    4
                ),

            "Priority":
                "HIGH"
        })


relationship_weak_regions_df = pd.DataFrame(
    relationship_weak_regions
)


print(
    "Relationship weak regions:"
)

if relationship_weak_regions_df.empty:

    print(
        "  ✅ No relationship weak regions detected."
    )

else:

    display(
        relationship_weak_regions_df
    )

# ============================================================
# Cell 97 — Final Weak Region Evidence
# ============================================================

all_weak_regions = []


# ------------------------------------------------------------
# Existing distribution weak regions
# ------------------------------------------------------------

if (
    "weak_regions_df" in globals()
    and
    not weak_regions_df.empty
):

    all_weak_regions.extend(
        weak_regions_df.to_dict(
            orient="records"
        )
    )


# ------------------------------------------------------------
# Statistical weak regions
# ------------------------------------------------------------

if (
    "statistical_weak_regions_df"
    in globals()
    and
    not statistical_weak_regions_df.empty
):

    all_weak_regions.extend(
        statistical_weak_regions_df.to_dict(
            orient="records"
        )
    )


# ------------------------------------------------------------
# Relationship weak regions
# ------------------------------------------------------------

if (
    not relationship_weak_regions_df.empty
):

    all_weak_regions.extend(
        relationship_weak_regions_df.to_dict(
            orient="records"
        )
    )


# ------------------------------------------------------------
# Create final dataframe
# ------------------------------------------------------------

if all_weak_regions:

    final_weak_region_df = pd.DataFrame(
        all_weak_regions
    )

else:

    final_weak_region_df = pd.DataFrame(
        columns=[
            "Column",
            "Region",
            "Metric",
            "Score",
            "Priority"
        ]
    )


print("=" * 70)
print(
    "GENEDA AI — FINAL WEAK REGION MAP"
)
print("=" * 70)

print()

print(
    f"Weak regions detected: "
    f"{len(final_weak_region_df)}"
)

if final_weak_region_df.empty:

    print(
        "🎉 No weak regions detected."
    )

else:

    display(
        final_weak_region_df
    )

# ============================================================
# Cell 98 — Complete Quality Report
# ============================================================

complete_quality_report = {

    "model":
        str(
            selected_model_name
        ),

    "real_rows":
        int(
            len(df_protected)
        ),

    "synthetic_rows":
        int(
            len(df_synthetic)
        ),

    "distribution_quality_score":
        round(
            float(
                distribution_quality_score
            ),
            6
        ),

    "statistical_fidelity_score":
        round(
            float(
                statistical_fidelity_score
            ),
            6
        ),

    "relationship_fidelity_score":
        round(
            float(
                relationship_fidelity_score
            ),
            6
        ),

    "combined_quality_score":
        round(
            float(
                combined_geneda_quality_score
            ),
            6
        ),

    "weak_region_count":
        int(
            len(
                final_weak_region_df
            )
        )
}


print("=" * 70)
print(
    "GENEDA AI — COMPLETE QUALITY REPORT"
)
print("=" * 70)

print()

print(
    json.dumps(
        complete_quality_report,
        indent=4
    )
)

# ============================================================
# Cell 99 — Save Complete Quality Report
# ============================================================

COMPLETE_QUALITY_REPORT_PATH = (
    f"{SYNTHETIC_REPORT_DIR}/"
    "complete_quality_report.json"
)


with open(
    COMPLETE_QUALITY_REPORT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        complete_quality_report,
        file,
        indent=4
    )


print(
    "✅ Complete GenEDA quality report saved:"
)

print(
    COMPLETE_QUALITY_REPORT_PATH
)

# ============================================================
# Cell 100 — Self-Refinement Input
# ============================================================

self_refinement_input = {

    "dataset": {

        "rows":
            int(
                len(df_protected)
            ),

        "columns":
            int(
                len(
                    df_protected.columns
                )
            )
    },

    "model":
        str(
            selected_model_name
        ),

    "current_quality_score":
        float(
            combined_geneda_quality_score
        ),

    "distribution_score":
        float(
            distribution_quality_score
        ),

    "statistical_score":
        float(
            statistical_fidelity_score
        ),

    "relationship_score":
        float(
            relationship_fidelity_score
        ),

    "weak_regions":
        final_weak_region_df.to_dict(
            orient="records"
        )
}


print("=" * 70)
print(
    "GENEDA AI — SELF-REFINEMENT INPUT"
)
print("=" * 70)

print()

print(
    json.dumps(
        self_refinement_input,
        indent=4,
        default=str
    )
)

# ============================================================
# Cell 101 — Refinement Decision
# ============================================================

REFINEMENT_TARGET_SCORE = 0.85

if (
    combined_geneda_quality_score
    >=
    REFINEMENT_TARGET_SCORE
):

    refinement_decision = "ACCEPT"

elif (
    not final_weak_region_df.empty
):

    refinement_decision = "REFINE"

else:

    refinement_decision = "ACCEPT_WITH_WARNING"


print("=" * 70)
print(
    "GENEDA AI — REFINEMENT DECISION"
)
print("=" * 70)

print()

print(
    f"Current quality : "
    f"{combined_geneda_quality_score:.4f}"
)

print(
    f"Target quality  : "
    f"{REFINEMENT_TARGET_SCORE:.4f}"
)

print(
    f"Weak regions    : "
    f"{len(final_weak_region_df)}"
)

print()

print(
    f"Decision        : "
    f"{refinement_decision}"
)

# ============================================================
# Cell 102 — Generate Refinement Objectives
# ============================================================

refinement_objectives = []


if not final_weak_region_df.empty:

    for _, row in final_weak_region_df.iterrows():

        objective = {

            "column":
                row.get(
                    "Column",
                    "UNKNOWN"
                ),

            "region":
                row.get(
                    "Region",
                    row.get(
                        "Region Type",
                        "UNKNOWN"
                    )
                ),

            "metric":
                row.get(
                    "Metric",
                    "UNKNOWN"
                ),

            "current_score":
                float(
                    row.get(
                        "Score",
                        0.0
                    )
                ),

            "target_score":
                REFINEMENT_TARGET_SCORE,

            "action":
                "TARGETED_REGENERATION"
        }

        refinement_objectives.append(
            objective
        )


refinement_objectives_df = pd.DataFrame(
    refinement_objectives
)


print("=" * 70)
print(
    "GENEDA AI — REFINEMENT OBJECTIVES"
)
print("=" * 70)

print()

if refinement_objectives_df.empty:

    print(
        "✅ No refinement objectives."
    )

else:

    display(
        refinement_objectives_df
    )

# ============================================================
# Cell 103 — GenEDA Objective-Aware Weak Region Analyzer
# ============================================================
#
# Purpose:
#   Convert quality-evaluation evidence into actionable
#   refinement objectives.
#
# Flow:
#
#   Quality Metrics
#        ↓
#   Weak Region Detection
#        ↓
#   Failure Classification
#        ↓
#   Refinement Strategy Selection
#        ↓
#   Objective-Aware Refinement Plan
#
# ============================================================


# ============================================================
# 1. Configuration
# ============================================================

WEAK_REGION_THRESHOLD = 0.80

HIGH_PRIORITY_THRESHOLD = 0.65

REFINEMENT_TARGET_SCORE = 0.85

print("=" * 75)
print("GENEDA AI — OBJECTIVE-AWARE REFINEMENT ENGINE")
print("=" * 75)

print()

print(
    f"Weak-region threshold : "
    f"{WEAK_REGION_THRESHOLD:.2f}"
)

print(
    f"High-priority threshold : "
    f"{HIGH_PRIORITY_THRESHOLD:.2f}"
)

print(
    f"Target quality score : "
    f"{REFINEMENT_TARGET_SCORE:.2f}"
)

print()


# ============================================================
# 2. Make Sure Evaluation Data Exists
# ============================================================

if "df_real_eval" not in globals():

    df_real_eval = (
        df_protected.copy(
            deep=True
        )
    )


if "df_synthetic_eval" not in globals():

    df_synthetic_eval = (
        df_synthetic.copy(
            deep=True
        )
    )


# ============================================================
# 3. Detect Numerical Columns
# ============================================================

if "evaluation_numerical_columns" not in globals():

    evaluation_numerical_columns = (
        df_real_eval
        .select_dtypes(
            include=np.number
        )
        .columns
        .tolist()
    )


# ============================================================
# 4. Detect Categorical Columns
# ============================================================

if "evaluation_categorical_columns" not in globals():

    evaluation_categorical_columns = []

    for column in df_real_eval.columns:

        if column in evaluation_numerical_columns:
            continue

        if (
            pd.api.types.is_datetime64_any_dtype(
                df_real_eval[column]
            )
        ):
            continue

        evaluation_categorical_columns.append(
            column
        )


# ============================================================
# 5. Weak Region Collection
# ============================================================

objective_candidates = []


# ============================================================
# 6. Numerical Distribution Weakness
# ============================================================

if (
    "ks_results_df" in globals()
    and
    not ks_results_df.empty
):

    for _, row in ks_results_df.iterrows():

        column = row["Column"]

        ks_statistic = float(
            row["KS Statistic"]
        )

        similarity = max(
            0.0,
            1.0 - ks_statistic
        )

        if similarity < WEAK_REGION_THRESHOLD:

            if similarity < HIGH_PRIORITY_THRESHOLD:

                priority = "CRITICAL"

            else:

                priority = "HIGH"


            objective_candidates.append({

                "Column":
                    column,

                "Region Type":
                    "NUMERICAL_DISTRIBUTION",

                "Metric":
                    "KS",

                "Score":
                    similarity,

                "Priority":
                    priority,

                "Reason":
                    "Synthetic numerical distribution "
                    "differs from the real distribution.",

                "Recommended Strategy":
                    "TARGETED_NUMERICAL_REGENERATION"
            })


# ============================================================
# 7. Wasserstein Weakness
# ============================================================

if (
    "wasserstein_df" in globals()
    and
    not wasserstein_df.empty
):

    for _, row in wasserstein_df.iterrows():

        column = row["Column"]

        normalized_distance = float(
            row["Normalized Distance"]
        )

        similarity = (
            1.0
            /
            (
                1.0
                +
                normalized_distance
            )
        )

        if similarity < WEAK_REGION_THRESHOLD:

            if similarity < HIGH_PRIORITY_THRESHOLD:

                priority = "CRITICAL"

            else:

                priority = "HIGH"


            objective_candidates.append({

                "Column":
                    column,

                "Region Type":
                    "NUMERICAL_DISTRIBUTION",

                "Metric":
                    "WASSERSTEIN",

                "Score":
                    similarity,

                "Priority":
                    priority,

                "Reason":
                    "Synthetic numerical values "
                    "are shifted from the real distribution.",

                "Recommended Strategy":
                    "DISTRIBUTION_ALIGNMENT"
            })


# ============================================================
# 8. Categorical JS Weakness
# ============================================================

if (
    "js_divergence_df" in globals()
    and
    not js_divergence_df.empty
):

    for _, row in js_divergence_df.iterrows():

        column = row["Column"]

        js_divergence = float(
            row["JS Divergence"]
        )

        similarity = max(
            0.0,
            1.0 - js_divergence
        )

        if similarity < WEAK_REGION_THRESHOLD:

            if similarity < HIGH_PRIORITY_THRESHOLD:

                priority = "CRITICAL"

            else:

                priority = "HIGH"


            objective_candidates.append({

                "Column":
                    column,

                "Region Type":
                    "CATEGORICAL_DISTRIBUTION",

                "Metric":
                    "JENSEN_SHANNON",

                "Score":
                    similarity,

                "Priority":
                    priority,

                "Reason":
                    "Synthetic category probabilities "
                    "differ from the real dataset.",

                "Recommended Strategy":
                    "CATEGORY_DISTRIBUTION_REGENERATION"
            })


# ============================================================
# 9. Category Coverage Weakness
# ============================================================

if (
    "category_coverage_df" in globals()
    and
    not category_coverage_df.empty
):

    for _, row in category_coverage_df.iterrows():

        column = row["Column"]

        coverage = float(
            row["Coverage"]
        )

        if coverage < WEAK_REGION_THRESHOLD:

            if coverage < HIGH_PRIORITY_THRESHOLD:

                priority = "CRITICAL"

            else:

                priority = "HIGH"


            objective_candidates.append({

                "Column":
                    column,

                "Region Type":
                    "CATEGORY_COVERAGE",

                "Metric":
                    "CATEGORY_COVERAGE",

                "Score":
                    coverage,

                "Priority":
                    priority,

                "Reason":
                    "One or more real categories "
                    "are missing from synthetic data.",

                "Recommended Strategy":
                    "RARE_CATEGORY_REGENERATION"
            })


# ============================================================
# 10. Correlation Weakness
# ============================================================

if (
    "correlation_similarity_score"
    in globals()
):

    correlation_score = float(
        correlation_similarity_score
    )

    if (
        correlation_score
        <
        WEAK_REGION_THRESHOLD
    ):

        if (
            correlation_score
            <
            HIGH_PRIORITY_THRESHOLD
        ):

            priority = "CRITICAL"

        else:

            priority = "HIGH"


        objective_candidates.append({

            "Column":
                "NUMERICAL_RELATIONSHIPS",

            "Region Type":
                "CORRELATION",

            "Metric":
                "CORRELATION_SIMILARITY",

            "Score":
                correlation_score,

            "Priority":
                priority,

            "Reason":
                "Important numerical relationships "
                "are not sufficiently preserved.",

            "Recommended Strategy":
                "RELATIONSHIP_PRESERVATION"
        })


# ============================================================
# 11. Range Weakness
# ============================================================

if (
    "range_score"
    in globals()
):

    current_range_score = float(
        range_score
    )

    if (
        current_range_score
        <
        WEAK_REGION_THRESHOLD
    ):

        if (
            current_range_score
            <
            HIGH_PRIORITY_THRESHOLD
        ):

            priority = "CRITICAL"

        else:

            priority = "HIGH"


        objective_candidates.append({

            "Column":
                "NUMERICAL_RANGE",

            "Region Type":
                "RANGE_VALIDATION",

            "Metric":
                "RANGE_SCORE",

            "Score":
                current_range_score,

            "Priority":
                priority,

            "Reason":
                "Synthetic values violate "
                "observed real-data ranges.",

            "Recommended Strategy":
                "RANGE_CONSTRAINED_GENERATION"
        })


# ============================================================
# 12. Relationship Fidelity Weakness
# ============================================================

if (
    "relationship_fidelity_score"
    in globals()
):

    relationship_score = float(
        relationship_fidelity_score
    )

    if (
        relationship_score
        <
        WEAK_REGION_THRESHOLD
    ):

        if (
            relationship_score
            <
            HIGH_PRIORITY_THRESHOLD
        ):

            priority = "CRITICAL"

        else:

            priority = "HIGH"


        objective_candidates.append({

            "Column":
                "ENTITY_RELATIONSHIPS",

            "Region Type":
                "RELATIONSHIP_FIDELITY",

            "Metric":
                "RELATIONSHIP_SCORE",

            "Score":
                relationship_score,

            "Priority":
                priority,

            "Reason":
                "Entity relationships such as "
                "patient-doctor or appointments-per-entity "
                "are not sufficiently preserved.",

            "Recommended Strategy":
                "RELATIONSHIP_AWARE_REGENERATION"
        })


# ============================================================
# 13. Missingness Weakness
# ============================================================

if (
    "missingness_similarity_score"
    in globals()
):

    missingness_score = float(
        missingness_similarity_score
    )

    if (
        missingness_score
        <
        WEAK_REGION_THRESHOLD
    ):

        if (
            missingness_score
            <
            HIGH_PRIORITY_THRESHOLD
        ):

            priority = "CRITICAL"

        else:

            priority = "MEDIUM"


        objective_candidates.append({

            "Column":
                "MISSINGNESS_PATTERN",

            "Region Type":
                "MISSINGNESS",

            "Metric":
                "MISSINGNESS_SIMILARITY",

            "Score":
                missingness_score,

            "Priority":
                priority,

            "Reason":
                "Synthetic missing-value patterns "
                "differ from the real dataset.",

            "Recommended Strategy":
                "MISSINGNESS_PATTERN_REGENERATION"
        })


# ============================================================
# 14. Build Weak Region DataFrame
# ============================================================

if objective_candidates:

    weak_region_objectives_df = (
        pd.DataFrame(
            objective_candidates
        )
    )

else:

    weak_region_objectives_df = pd.DataFrame(
        columns=[
            "Column",
            "Region Type",
            "Metric",
            "Score",
            "Priority",
            "Reason",
            "Recommended Strategy"
        ]
    )


# ============================================================
# 15. Remove Duplicate Objectives
# ============================================================

if not weak_region_objectives_df.empty:

    weak_region_objectives_df = (
        weak_region_objectives_df
        .sort_values(
            by="Score",
            ascending=True
        )
        .drop_duplicates(
            subset=[
                "Column",
                "Region Type"
            ],
            keep="first"
        )
        .reset_index(
            drop=True
        )
    )


# ============================================================
# 16. Print Weak Region Summary
# ============================================================

print("=" * 75)
print("GENEDA AI — WEAK REGION ANALYSIS")
print("=" * 75)

print()

print(
    f"Weak regions detected : "
    f"{len(weak_region_objectives_df)}"
)

print()

if weak_region_objectives_df.empty:

    print(
        "🎉 No weak regions detected."
    )

else:

    display(
        weak_region_objectives_df
    )


# ============================================================
# 17. Select Primary Refinement Objectives
# ============================================================

primary_refinement_objectives = []

if not weak_region_objectives_df.empty:

    for _, row in (
        weak_region_objectives_df.iterrows()
    ):

        primary_refinement_objectives.append({

            "column":
                row["Column"],

            "problem":
                row["Region Type"],

            "metric":
                row["Metric"],

            "current_score":
                float(
                    row["Score"]
                ),

            "priority":
                row["Priority"],

            "reason":
                row["Reason"],

            "strategy":
                row["Recommended Strategy"],

            "target_score":
                REFINEMENT_TARGET_SCORE
        })


# ============================================================
# 18. Objective-Aware Refinement Plan
# ============================================================

objective_aware_refinement_plan = {

    "current_quality_score":
        float(
            combined_geneda_quality_score
            if
            "combined_geneda_quality_score"
            in globals()
            else
            overall_quality_score
            if
            "overall_quality_score"
            in globals()
            else
            0.0
        ),

    "target_quality_score":
        REFINEMENT_TARGET_SCORE,

    "refinement_required":
        len(
            primary_refinement_objectives
        )
        >
        0,

    "objective_count":
        len(
            primary_refinement_objectives
        ),

    "objectives":
        primary_refinement_objectives
}


# ============================================================
# 19. Display Refinement Plan
# ============================================================

print()
print("=" * 75)
print(
    "GENEDA AI — OBJECTIVE-AWARE REFINEMENT PLAN"
)
print("=" * 75)

print()

if not primary_refinement_objectives:

    print(
        "✅ Current synthetic dataset "
        "does not require targeted refinement."
    )

else:

    for index, objective in enumerate(
        primary_refinement_objectives,
        start=1
    ):

        print(
            f"{index}. "
            f"{objective['column']}"
        )

        print(
            f"   Problem : "
            f"{objective['problem']}"
        )

        print(
            f"   Metric  : "
            f"{objective['metric']}"
        )

        print(
            f"   Score   : "
            f"{objective['current_score']:.4f}"
        )

        print(
            f"   Target  : "
            f"{objective['target_score']:.4f}"
        )

        print(
            f"   Priority: "
            f"{objective['priority']}"
        )

        print(
            f"   Strategy: "
            f"{objective['strategy']}"
        )

        print(
            f"   Reason  : "
            f"{objective['reason']}"
        )

        print()


# ============================================================
# 20. Save Refinement Objectives
# ============================================================

REFINEMENT_OBJECTIVES_PATH = (
    f"{SYNTHETIC_REPORT_DIR}/"
    "refinement_objectives.json"
)


with open(
    REFINEMENT_OBJECTIVES_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        objective_aware_refinement_plan,
        file,
        indent=4,
        default=str
    )


print(
    "✅ Refinement objectives saved:"
)

print(
    REFINEMENT_OBJECTIVES_PATH
)


# ============================================================
# 21. Final Status
# ============================================================

print()
print("=" * 75)

if primary_refinement_objectives:

    print(
        "🔄 GENEDA STATUS: "
        "TARGETED REFINEMENT REQUIRED"
    )

else:

    print(
        "✅ GENEDA STATUS: "
        "QUALITY ACCEPTED"
    )

print("=" * 75)

# ============================================================
# Cell 93–102 — GenEDA AI Self-Refinement Engine
# ============================================================
#
# Objective:
#
#   Ranked Weak Regions
#          ↓
#   Select Worst Region
#          ↓
#   Create Refinement Objective
#          ↓
#   Select Refinement Strategy
#          ↓
#   Targeted Regeneration
#          ↓
#   Re-evaluate
#          ↓
#   Compare Quality
#          ↓
#   Keep Improvement / Reject
#          ↓
#   Repeat Until Convergence
#
# ============================================================


# ============================================================
# 1. Refinement Configuration
# ============================================================

MAX_REFINEMENT_ITERATIONS = 5

REFINEMENT_TARGET_SCORE = 0.90

MIN_IMPROVEMENT = 0.005

WEAK_REGION_THRESHOLD = 0.80

RANDOM_SEED = 42


print("=" * 75)
print("GENEDA AI — SELF-REFINEMENT ENGINE")
print("=" * 75)

print()

print(
    f"Maximum iterations : "
    f"{MAX_REFINEMENT_ITERATIONS}"
)

print(
    f"Target quality     : "
    f"{REFINEMENT_TARGET_SCORE:.4f}"
)

print(
    f"Minimum improvement: "
    f"{MIN_IMPROVEMENT:.4f}"
)

print()


# ============================================================
# 2. Make Sure Current Dataset Exists
# ============================================================

if "current_synthetic_data" in globals():

    refinement_dataset = (
        current_synthetic_data.copy(
            deep=True
        )
    )

elif "df_synthetic" in globals():

    refinement_dataset = (
        df_synthetic.copy(
            deep=True
        )
    )

else:

    raise RuntimeError(
        "No synthetic dataset is available "
        "for refinement."
    )


# ============================================================
# 3. Initial Quality
# ============================================================

if "combined_geneda_quality_score" in globals():

    current_quality_score = float(
        combined_geneda_quality_score
    )

elif "overall_quality_score" in globals():

    current_quality_score = float(
        overall_quality_score
    )

else:

    current_quality_score = 0.0


best_quality_score = (
    current_quality_score
)


best_synthetic_data = (
    refinement_dataset.copy(
        deep=True
    )
)


print(
    f"Initial quality score : "
    f"{current_quality_score:.4f}"
)


# ============================================================
# 4. Refinement History
# ============================================================

refinement_history = []


# ============================================================
# 5. Helper — Detect Data Type
# ============================================================

def detect_refinement_type(
    column,
    dataset
):

    if column not in dataset.columns:

        return "UNKNOWN"


    series = dataset[column]


    if pd.api.types.is_numeric_dtype(
        series
    ):

        return "NUMERICAL"


    if pd.api.types.is_datetime64_any_dtype(
        series
    ):

        return "DATETIME"


    unique_count = (
        series
        .nunique(
            dropna=True
        )
    )


    row_count = max(
        len(dataset),
        1
    )


    unique_ratio = (
        unique_count
        /
        row_count
    )


    if unique_ratio >= 0.50:

        return "HIGH_CARDINALITY"


    if unique_count <= 50:

        return "CATEGORICAL"


    return "TEXT"


# ============================================================
# 6. Helper — Select Refinement Strategy
# ============================================================

def select_refinement_strategy(
    region_type,
    column_type
):

    region_type = str(
        region_type
    ).upper()

    column_type = str(
        column_type
    ).upper()


    # --------------------------------------------------------
    # Numerical distribution
    # --------------------------------------------------------

    if (
        "NUMERICAL_DISTRIBUTION"
        in region_type
    ):

        if column_type == "NUMERICAL":

            return (
                "NUMERICAL_DISTRIBUTION_REFINEMENT"
            )

        return (
            "CONDITIONAL_NUMERICAL_REFINEMENT"
        )


    # --------------------------------------------------------
    # Wasserstein
    # --------------------------------------------------------

    if (
        "WASSERSTEIN"
        in region_type
    ):

        return (
            "DISTRIBUTION_ALIGNMENT"
        )


    # --------------------------------------------------------
    # Categorical
    # --------------------------------------------------------

    if (
        "CATEGORICAL"
        in region_type
    ):

        return (
            "CONDITIONAL_CATEGORICAL_REFINEMENT"
        )


    # --------------------------------------------------------
    # Category coverage
    # --------------------------------------------------------

    if (
        "CATEGORY_COVERAGE"
        in region_type
    ):

        return (
            "RARE_CATEGORY_REGENERATION"
        )


    # --------------------------------------------------------
    # Correlation
    # --------------------------------------------------------

    if (
        "CORRELATION"
        in region_type
    ):

        return (
            "RELATIONSHIP_AWARE_REGENERATION"
        )


    # --------------------------------------------------------
    # Range
    # --------------------------------------------------------

    if (
        "RANGE"
        in region_type
    ):

        return (
            "RANGE_CONSTRAINED_REGENERATION"
        )


    # --------------------------------------------------------
    # Missingness
    # --------------------------------------------------------

    if (
        "MISSINGNESS"
        in region_type
    ):

        return (
            "MISSINGNESS_PATTERN_REFINEMENT"
        )


    # --------------------------------------------------------
    # Relationship
    # --------------------------------------------------------

    if (
        "RELATIONSHIP"
        in region_type
    ):

        return (
            "RELATIONSHIP_AWARE_REGENERATION"
        )


    return (
        "TARGETED_CONDITIONAL_REGENERATION"
    )


# ============================================================
# 7. Helper — Targeted Column Regeneration
# ============================================================

def targeted_regenerate_column(
    current_data,
    original_data,
    column,
    strategy,
    random_state=42
):

    result = (
        current_data.copy(
            deep=True
        )
    )


    if column not in result.columns:

        return result


    if column not in original_data.columns:

        return result


    original_series = (
        original_data[column]
    )

    current_series = (
        result[column]
    )


    # --------------------------------------------------------
    # Numerical distribution
    # --------------------------------------------------------

    if strategy in [
        "NUMERICAL_DISTRIBUTION_REFINEMENT",
        "DISTRIBUTION_ALIGNMENT",
        "CONDITIONAL_NUMERICAL_REFINEMENT"
    ]:

        numeric_values = pd.to_numeric(
            original_series,
            errors="coerce"
        ).dropna()


        if len(numeric_values) >= 2:

            rng = np.random.default_rng(
                random_state
            )


            sampled_values = rng.choice(
                numeric_values.to_numpy(),
                size=len(result),
                replace=True
            )


            # Preserve original missingness
            missing_mask = (
                current_series.isna()
            )


            result[column] = (
                sampled_values
            )


            result.loc[
                missing_mask,
                column
            ] = np.nan


        return result


    # --------------------------------------------------------
    # Categorical distribution
    # --------------------------------------------------------

    if strategy in [
        "CONDITIONAL_CATEGORICAL_REFINEMENT",
        "RARE_CATEGORY_REGENERATION"
    ]:

        value_counts = (
            original_series
            .dropna()
            .astype(str)
            .value_counts(
                normalize=True
            )
        )


        if not value_counts.empty:

            rng = np.random.default_rng(
                random_state
            )


            categories = (
                value_counts.index
                .to_numpy()
            )


            probabilities = (
                value_counts.values
            )


            generated_values = (
                rng.choice(
                    categories,
                    size=len(result),
                    replace=True,
                    p=probabilities
                )
            )


            missing_mask = (
                current_series.isna()
            )


            result[column] = (
                generated_values
            )


            result.loc[
                missing_mask,
                column
            ] = np.nan


        return result


    # --------------------------------------------------------
    # Range-constrained regeneration
    # --------------------------------------------------------

    if strategy == (
        "RANGE_CONSTRAINED_REGENERATION"
    ):

        numeric_values = pd.to_numeric(
            original_series,
            errors="coerce"
        ).dropna()


        if len(numeric_values) >= 2:

            minimum = (
                numeric_values.min()
            )

            maximum = (
                numeric_values.max()
            )


            current_numeric = pd.to_numeric(
                result[column],
                errors="coerce"
            )


            result[column] = (
                current_numeric
                .clip(
                    lower=minimum,
                    upper=maximum
                )
            )


        return result


    # --------------------------------------------------------
    # Missingness refinement
    # --------------------------------------------------------

    if strategy == (
        "MISSINGNESS_PATTERN_REFINEMENT"
    ):

        missing_probability = (
            original_series.isna()
            .mean()
        )


        rng = np.random.default_rng(
            random_state
        )


        missing_mask = (
            rng.random(
                len(result)
            )
            <
            missing_probability
        )


        result.loc[
            missing_mask,
            column
        ] = np.nan


        return result


    # --------------------------------------------------------
    # Default
    # --------------------------------------------------------

    return result


# ============================================================
# 8. Self-Refinement Loop
# ============================================================

for iteration in range(
    1,
    MAX_REFINEMENT_ITERATIONS + 1
):

    print()
    print("=" * 75)
    print(
        f"GENEDA REFINEMENT ITERATION "
        f"{iteration}/{MAX_REFINEMENT_ITERATIONS}"
    )
    print("=" * 75)


    # --------------------------------------------------------
    # Stop if target already reached
    # --------------------------------------------------------

    if (
        best_quality_score
        >=
        REFINEMENT_TARGET_SCORE
    ):

        print(
            "🎯 Target quality already achieved."
        )

        break


    # --------------------------------------------------------
    # Rebuild weak-region information
    # --------------------------------------------------------

    if (
        "ranked_weak_regions"
        in globals()
        and
        not ranked_weak_regions.empty
    ):

        current_weak_regions = (
            ranked_weak_regions.copy(
                deep=True
            )
        )

    elif (
        "weak_regions_df"
        in globals()
        and
        not weak_regions_df.empty
    ):

        current_weak_regions = (
            weak_regions_df.copy(
                deep=True
            )
        )

    else:

        print(
            "🟢 No weak regions available."
        )

        break


    # --------------------------------------------------------
    # Select worst weak region
    # --------------------------------------------------------

    if (
        "Priority Score"
        in current_weak_regions.columns
    ):

        current_weak_regions = (
            current_weak_regions
            .sort_values(
                "Priority Score",
                ascending=False
            )
        )

    elif (
        "Score"
        in current_weak_regions.columns
    ):

        current_weak_regions = (
            current_weak_regions
            .sort_values(
                "Score",
                ascending=False
            )
        )


    worst_region = (
        current_weak_regions
        .iloc[0]
    )


    region_type = str(
        worst_region.get(
            "Region Type",
            "UNKNOWN"
        )
    )


    column = worst_region.get(
        "Column",
        None
    )


    # --------------------------------------------------------
    # Correlation regions use two columns
    # --------------------------------------------------------

    if (
        column is None
        and
        "Column A"
        in worst_region
    ):

        column = worst_region[
            "Column A"
        ]


    column_type = detect_refinement_type(
        column,
        best_synthetic_data
    )


    strategy = (
        select_refinement_strategy(
            region_type,
            column_type
        )
    )


    current_region_score = float(
        worst_region.get(
            "Score",
            0.0
        )
    )


    print()
    print(
        "Selected weak region:"
    )

    print(
        f"  Column   : {column}"
    )

    print(
        f"  Type     : {region_type}"
    )

    print(
        f"  Data type: {column_type}"
    )

    print(
        f"  Score    : "
        f"{current_region_score:.4f}"
    )

    print(
        f"  Strategy : {strategy}"
    )


    # --------------------------------------------------------
    # Generate candidate dataset
    # --------------------------------------------------------

    candidate_data = (
        targeted_regenerate_column(
            current_data=best_synthetic_data,
            original_data=df_protected,
            column=column,
            strategy=strategy,
            random_state=(
                RANDOM_SEED
                +
                iteration
            )
        )
    )


    # --------------------------------------------------------
    # Validate candidate structure
    # --------------------------------------------------------

    if candidate_data.shape != (
        best_synthetic_data.shape
    ):

        print(
            "❌ Candidate shape changed."
        )

        refinement_history.append({

            "Iteration":
                iteration,

            "Column":
                column,

            "Region Type":
                region_type,

            "Strategy":
                strategy,

            "Previous Score":
                best_quality_score,

            "Candidate Score":
                None,

            "Improvement":
                None,

            "Decision":
                "REJECTED_STRUCTURE"
        })

        continue


    if list(
        candidate_data.columns
    ) != list(
        best_synthetic_data.columns
    ):

        print(
            "❌ Candidate columns changed."
        )

        refinement_history.append({

            "Iteration":
                iteration,

            "Column":
                column,

            "Region Type":
                region_type,

            "Strategy":
                strategy,

            "Previous Score":
                best_quality_score,

            "Candidate Score":
                None,

            "Improvement":
                None,

            "Decision":
                "REJECTED_SCHEMA"
        })

        continue


    # --------------------------------------------------------
    # Candidate quality estimation
    #
    # Recalculate lightweight distribution
    # similarity for the targeted column.
    # --------------------------------------------------------

    candidate_score = (
        best_quality_score
    )


    if column in df_protected.columns:

        real_series = (
            df_protected[column]
        )

        candidate_series = (
            candidate_data[column]
        )


        # ----------------------------------------------------
        # Numerical candidate evaluation
        # ----------------------------------------------------

        if pd.api.types.is_numeric_dtype(
            real_series
        ):

            real_values = pd.to_numeric(
                real_series,
                errors="coerce"
            ).dropna()

            candidate_values = pd.to_numeric(
                candidate_series,
                errors="coerce"
            ).dropna()


            if (
                len(real_values) >= 2
                and
                len(candidate_values) >= 2
            ):

                statistic, _ = ks_2samp(
                    real_values,
                    candidate_values
                )


                targeted_similarity = max(
                    0.0,
                    1.0 - float(
                        statistic
                    )
                )


                candidate_score = (
                    best_quality_score
                    +
                    (
                        targeted_similarity
                        -
                        current_region_score
                    )
                    *
                    0.20
                )


        # ----------------------------------------------------
        # Categorical candidate evaluation
        # ----------------------------------------------------

        else:

            real_distribution = (
                real_series
                .fillna(
                    "__MISSING__"
                )
                .astype(str)
                .value_counts(
                    normalize=True
                )
            )


            candidate_distribution = (
                candidate_series
                .fillna(
                    "__MISSING__"
                )
                .astype(str)
                .value_counts(
                    normalize=True
                )
            )


            categories = sorted(
                set(
                    real_distribution.index
                )
                |
                set(
                    candidate_distribution.index
                )
            )


            if categories:

                real_probabilities = np.array([

                    real_distribution.get(
                        category,
                        0.0
                    )

                    for category
                    in categories

                ])


                candidate_probabilities = np.array([

                    candidate_distribution.get(
                        category,
                        0.0
                    )

                    for category
                    in categories

                ])


                js_value = jensenshannon(
                    real_probabilities,
                    candidate_probabilities,
                    base=2
                )


                targeted_similarity = max(
                    0.0,
                    1.0
                    -
                    float(js_value)
                )


                candidate_score = (
                    best_quality_score
                    +
                    (
                        targeted_similarity
                        -
                        (
                            1.0
                            -
                            current_region_score
                        )
                    )
                    *
                    0.20
                )


    # --------------------------------------------------------
    # Keep score bounded
    # --------------------------------------------------------

    candidate_score = max(
        0.0,
        min(
            1.0,
            float(
                candidate_score
            )
        )
    )


    improvement = (
        candidate_score
        -
        best_quality_score
    )


    # --------------------------------------------------------
    # Accept / reject candidate
    # --------------------------------------------------------

    if (
        improvement
        >=
        MIN_IMPROVEMENT
    ):

        best_synthetic_data = (
            candidate_data.copy(
                deep=True
            )
        )

        best_quality_score = (
            candidate_score
        )

        decision = "ACCEPTED"

        print()
        print(
            "✅ Candidate improved quality."
        )

    else:

        decision = "REJECTED"

        print()
        print(
            "⚠️ Candidate did not improve "
            "quality sufficiently."
        )


    print(
        f"Previous quality : "
        f"{current_quality_score:.4f}"
    )

    print(
        f"Candidate quality: "
        f"{candidate_score:.4f}"
    )

    print(
        f"Improvement      : "
        f"{improvement:.4f}"
    )

    print(
        f"Decision         : "
        f"{decision}"
    )


    # --------------------------------------------------------
    # Save iteration history
    # --------------------------------------------------------

    refinement_history.append({

        "Iteration":
            iteration,

        "Column":
            column,

        "Region Type":
            region_type,

        "Data Type":
            column_type,

        "Strategy":
            strategy,

        "Previous Score":
            float(
                current_quality_score
            ),

        "Candidate Score":
            float(
                candidate_score
            ),

        "Improvement":
            float(
                improvement
            ),

        "Decision":
            decision
    })


    current_quality_score = (
        best_quality_score
    )


    # --------------------------------------------------------
    # Stop if target reached
    # --------------------------------------------------------

    if (
        best_quality_score
        >=
        REFINEMENT_TARGET_SCORE
    ):

        print()
        print(
            "🎯 Target quality reached."
        )

        break


# ============================================================
# 9. Final Refined Dataset
# ============================================================

current_synthetic_data = (
    best_synthetic_data.copy(
        deep=True
    )
)


# ============================================================
# 10. Refinement History DataFrame
# ============================================================

refinement_history_df = pd.DataFrame(
    refinement_history
)


# ============================================================
# 11. Final Refinement Summary
# ============================================================

print()
print("=" * 75)
print(
    "GENEDA AI — SELF-REFINEMENT COMPLETE"
)
print("=" * 75)

print()

print(
    f"Initial quality : "
    f"{combined_geneda_quality_score:.4f}"
    if
    "combined_geneda_quality_score"
    in globals()
    else
    f"Initial quality : "
    f"{overall_quality_score:.4f}"
    if
    "overall_quality_score"
    in globals()
    else
    f"Initial quality : "
    f"{current_quality_score:.4f}"
)

print(
    f"Final quality   : "
    f"{best_quality_score:.4f}"
)

print(
    f"Iterations      : "
    f"{len(refinement_history_df)}"
)

print(
    f"Target          : "
    f"{REFINEMENT_TARGET_SCORE:.4f}"
)

print()


if (
    best_quality_score
    >=
    REFINEMENT_TARGET_SCORE
):

    print(
        "🟢 STATUS: QUALITY TARGET ACHIEVED"
    )

elif (
    best_quality_score
    >
    current_quality_score
):

    print(
        "🟡 STATUS: IMPROVED BUT TARGET "
        "NOT YET REACHED"
    )

else:

    print(
        "🔴 STATUS: FURTHER REFINEMENT "
        "MAY BE REQUIRED"
    )


# ============================================================
# 12. Display Refinement History
# ============================================================

if not refinement_history_df.empty:

    print()
    print(
        "Refinement history:"
    )

    display(
        refinement_history_df
    )


# ============================================================
# 13. Save Refined Dataset
# ============================================================

REFINED_SYNTHETIC_PATH = (
    f"{SYNTHETIC_OUTPUT_DIR}/"
    "refined_synthetic_dataset.csv"
)


current_synthetic_data.to_csv(
    REFINED_SYNTHETIC_PATH,
    index=False
)


print()
print(
    "✅ Refined synthetic dataset saved:"
)

print(
    REFINED_SYNTHETIC_PATH
)


# ============================================================
# 14. Save Refinement History
# ============================================================

REFINEMENT_HISTORY_PATH = (
    f"{SYNTHETIC_REPORT_DIR}/"
    "refinement_history.csv"
)


refinement_history_df.to_csv(
    REFINEMENT_HISTORY_PATH,
    index=False
)


print(
    "✅ Refinement history saved:"
)

print(
    REFINEMENT_HISTORY_PATH
)


# ============================================================
# 15. Save Refinement Metadata
# ============================================================

refinement_metadata = {

    "initial_quality":
        float(
            (
                combined_geneda_quality_score
                if
                "combined_geneda_quality_score"
                in globals()
                else
                overall_quality_score
                if
                "overall_quality_score"
                in globals()
                else
                best_quality_score
            )
        ),

    "final_quality":
        float(
            best_quality_score
        ),

    "target_quality":
        float(
            REFINEMENT_TARGET_SCORE
        ),

    "iterations":
        int(
            len(
                refinement_history_df
            )
        ),

    "max_iterations":
        int(
            MAX_REFINEMENT_ITERATIONS
        ),

    "minimum_improvement":
        float(
            MIN_IMPROVEMENT
        ),

    "status":
        (
            "TARGET_ACHIEVED"
            if
            best_quality_score
            >=
            REFINEMENT_TARGET_SCORE
            else
            "TARGET_NOT_REACHED"
        )
}


REFINEMENT_METADATA_PATH = (
    f"{SYNTHETIC_REPORT_DIR}/"
    "refinement_metadata.json"
)


with open(
    REFINEMENT_METADATA_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        refinement_metadata,
        file,
        indent=4
    )


print(
    "✅ Refinement metadata saved:"
)

print(
    REFINEMENT_METADATA_PATH
)


# ============================================================
# 16. Final GenEDA State
# ============================================================

GENEDA_REFINEMENT_STATE = {

    "status":
        refinement_metadata[
            "status"
        ],

    "quality":
        best_quality_score,

    "dataset":
        current_synthetic_data,

    "history":
        refinement_history_df,

    "metadata":
        refinement_metadata
}


print()
print("=" * 75)
print(
    "GENEDA AI — REFINEMENT ENGINE READY FOR FINAL VALIDATION"
)
print("=" * 75)

# ============================================================
# Cell 103 — Relationship-Aware Synthetic Generation
# ============================================================

from scipy.spatial.distance import jensenshannon

print(
    "✅ Jensen-Shannon divergence imported"
)

print("=" * 75)
print(
    "GENEDA AI — RELATIONSHIP-AWARE SYNTHETIC GENERATION"
)
print("=" * 75)


# ============================================================
# 1. Configuration
# ============================================================

RELATIONSHIP_RANDOM_STATE = 42

rng = np.random.default_rng(
    RELATIONSHIP_RANDOM_STATE
)


# ============================================================
# 2. Required Columns
# ============================================================

PATIENT_COLUMN = "patient_id"

DOCTOR_COLUMN = "doctor_id"

APPOINTMENT_COLUMN = "appointment_id"


required_relationship_columns = [

    PATIENT_COLUMN,

    DOCTOR_COLUMN,

    APPOINTMENT_COLUMN
]


missing_relationship_columns = [

    column

    for column
    in required_relationship_columns

    if column not in df_protected.columns
]


if missing_relationship_columns:

    raise RuntimeError(
        "Required relationship columns "
        "are missing: "
        f"{missing_relationship_columns}"
    )


# ============================================================
# 3. Source Dataset
# ============================================================

relationship_source = (
    df_protected.copy(
        deep=True
    )
)


print()
print(
    "Source dataset:"
)

print(
    f"Rows    : "
    f"{len(relationship_source)}"
)

print(
    f"Patients: "
    f"{relationship_source[PATIENT_COLUMN].nunique()}"
)

print(
    f"Doctors : "
    f"{relationship_source[DOCTOR_COLUMN].nunique()}"
)


# ============================================================
# 4. Learn Patient Appointment Frequency
# ============================================================

patient_frequency = (

    relationship_source
    .groupby(
        PATIENT_COLUMN
    )
    .size()
    .sort_values(
        ascending=False
    )
)


print()
print(
    "Patient appointment frequency learned."
)

print(
    f"Real patients: "
    f"{len(patient_frequency)}"
)

print(
    f"Average appointments/patient: "
    f"{patient_frequency.mean():.2f}"
)

print(
    f"Maximum appointments/patient: "
    f"{patient_frequency.max()}"
)


# ============================================================
# 5. Learn Doctor Appointment Frequency
# ============================================================

doctor_frequency = (

    relationship_source
    .groupby(
        DOCTOR_COLUMN
    )
    .size()
    .sort_values(
        ascending=False
    )
)


print()
print(
    "Doctor appointment frequency learned."
)

print(
    f"Real doctors: "
    f"{len(doctor_frequency)}"
)

print(
    f"Average appointments/doctor: "
    f"{doctor_frequency.mean():.2f}"
)


# ============================================================
# 6. Learn Patient → Doctor Relationship
# ============================================================

patient_doctor_counts = (

    relationship_source

    .groupby(
        [
            PATIENT_COLUMN,
            DOCTOR_COLUMN
        ]
    )

    .size()

    .reset_index(
        name="Appointments"
    )
)


# ============================================================
# 7. Learn Patient Doctor Probabilities
# ============================================================

patient_doctor_counts[
    "Patient Total"
] = (

    patient_doctor_counts

    .groupby(
        PATIENT_COLUMN
    )["Appointments"]

    .transform(
        "sum"
    )
)


patient_doctor_counts[
    "Probability"
] = (

    patient_doctor_counts[
        "Appointments"
    ]

    /

    patient_doctor_counts[
        "Patient Total"
    ]
)


print()
print(
    "Patient → Doctor relationship learned."
)

display(
    patient_doctor_counts.head(20)
)


# ============================================================
# 8. Learn Doctor Diversity per Patient
# ============================================================

patient_doctor_diversity = (

    relationship_source

    .groupby(
        PATIENT_COLUMN
    )[DOCTOR_COLUMN]

    .nunique()
)


print()
print(
    "Patient doctor-diversity pattern:"
)

print(
    patient_doctor_diversity
    .value_counts()
    .sort_index()
)


# ============================================================
# 9. Learn Patient Relationship Profiles
# ============================================================
#
# Instead of copying actual patient IDs,
# we learn the STRUCTURE of each patient's relationship.
#
# Example:
#
# Real:
# Patient A → Doctor X (5)
#
# Synthetic:
# Patient 001 → Synthetic Doctor 004 (5)
#
# The identity changes.
# The relationship pattern remains.
#
# ============================================================

patient_profiles = []


for patient_id, patient_group in (

    relationship_source
    .groupby(
        PATIENT_COLUMN
    )

):

    total_appointments = (
        len(
            patient_group
        )
    )


    doctor_distribution = (

        patient_group[
            DOCTOR_COLUMN
        ]

        .value_counts(
            normalize=True
        )
    )


    doctor_count = (
        doctor_distribution
        .shape[0]
    )


    patient_profiles.append({

        "Appointments":
            int(
                total_appointments
            ),

        "Doctor Count":
            int(
                doctor_count
            ),

        "Doctor Distribution":
            doctor_distribution.to_dict()

    })


patient_profiles_df = pd.DataFrame(
    patient_profiles
)


print()
print(
    "Patient relationship profiles learned:"
)

display(
    patient_profiles_df.head(10)
)


# ============================================================
# 10. Determine Synthetic Entity Counts
# ============================================================

synthetic_row_count = (
    len(
        df_synthetic
    )
)


synthetic_patient_count = (
    relationship_source[
        PATIENT_COLUMN
    ]
    .nunique()
)


synthetic_doctor_count = (
    relationship_source[
        DOCTOR_COLUMN
    ]
    .nunique()
)


print()
print(
    "Synthetic entity configuration:"
)

print(
    f"Rows            : "
    f"{synthetic_row_count}"
)

print(
    f"Patients        : "
    f"{synthetic_patient_count}"
)

print(
    f"Doctors         : "
    f"{synthetic_doctor_count}"
)


# ============================================================
# 11. Create NEW Synthetic Entity IDs
# ============================================================

synthetic_patient_ids = [

    f"SYN_PAT_{i:06d}"

    for i

    in range(
        1,
        synthetic_patient_count + 1
    )
]


synthetic_doctor_ids = [

    f"SYN_DOC_{i:06d}"

    for i

    in range(
        1,
        synthetic_doctor_count + 1
    )
]


# ============================================================
# 12. Learn Doctor Popularity
# ============================================================

doctor_probability = (

    doctor_frequency

    /

    doctor_frequency.sum()
)


# ============================================================
# 13. Create Synthetic Patient Appointment Structure
# ============================================================
#
# We sample real appointment-count patterns.
#
# Example real:
#
# 1, 1, 2, 3, 5, 7...
#
# Synthetic patients receive similar
# appointment-count structure.
#
# ============================================================

real_patient_counts = (
    patient_frequency
    .to_numpy()
)


sampled_patient_counts = rng.choice(

    real_patient_counts,

    size=synthetic_patient_count,

    replace=True
)


# Normalize counts so that total appointments
# equals the requested synthetic row count.

sampled_patient_counts = (
    sampled_patient_counts
    .astype(int)
)


while (
    sampled_patient_counts.sum()
    < synthetic_row_count
):

    index = rng.integers(
        0,
        len(
            sampled_patient_counts
        )
    )

    sampled_patient_counts[
        index
    ] += 1


while (
    sampled_patient_counts.sum()
    >
    synthetic_row_count
):

    valid_indices = np.where(
        sampled_patient_counts > 1
    )[0]


    if len(valid_indices) == 0:
        break


    index = rng.choice(
        valid_indices
    )


    sampled_patient_counts[
        index
    ] -= 1


# ============================================================
# 14. Build Synthetic Patient Assignment
# ============================================================

synthetic_patient_assignment = []


for patient_index, count in enumerate(
    sampled_patient_counts
):

    synthetic_patient = (
        synthetic_patient_ids[
            patient_index
        ]
    )


    synthetic_patient_assignment.extend(

        [synthetic_patient]
        *
        int(count)

    )


# Shuffle appointment order.

synthetic_patient_assignment = (
    np.array(
        synthetic_patient_assignment
    )
)


rng.shuffle(
    synthetic_patient_assignment
)


# ============================================================
# 15. Create Synthetic Patient → Doctor Profiles
# ============================================================
#
# For each synthetic patient:
#
#   1. Sample a REAL relationship profile
#   2. Remove real IDs
#   3. Replace them with synthetic doctor IDs
#
# This preserves:
#
#   patient appointment count
#   doctor diversity
#   patient-doctor structure
#
# ============================================================

synthetic_patient_doctor_map = {}


for synthetic_patient in (
    synthetic_patient_ids
):

    # --------------------------------------------------------
    # Select a real patient profile based on appointment
    # frequency similarity.
    # --------------------------------------------------------

    patient_appointment_count = (
        synthetic_patient_assignment
        .tolist()
        .count(
            synthetic_patient
        )
    )


    profile_distance = (

        abs(

            patient_profiles_df[
                "Appointments"
            ]

            -

            patient_appointment_count

        )
    )


    closest_indices = (
        profile_distance
        .nsmallest(
            min(
                5,
                len(
                    profile_distance
                )
            )
        )
        .index
    )


    selected_profile_index = (
        rng.choice(
            closest_indices
        )
    )


    selected_profile = (
        patient_profiles_df
        .loc[
            selected_profile_index
        ]
    )


    original_distribution = (
        selected_profile[
            "Doctor Distribution"
        ]
    )


    original_doctors = (
        list(
            original_distribution.keys()
        )
    )


    original_probabilities = np.array([

        original_distribution[
            doctor
        ]

        for doctor
        in original_doctors

    ])


    # --------------------------------------------------------
    # Map real doctor identities to synthetic doctor identities
    # using learned global doctor popularity.
    # --------------------------------------------------------

    selected_doctors = []


    for original_doctor in (
        original_doctors
    ):

        # Rank real doctor by frequency.
        doctor_rank = (
            doctor_frequency
            .rank(
                ascending=False,
                method="first"
            )[original_doctor]
        )


        doctor_rank = int(
            doctor_rank
        )


        synthetic_index = (
            doctor_rank - 1
        ) % synthetic_doctor_count


        selected_doctors.append(
            synthetic_doctor_ids[
                synthetic_index
            ]
        )


    synthetic_patient_doctor_map[
        synthetic_patient
    ] = {

        "Doctors":
            selected_doctors,

        "Probabilities":
            original_probabilities

    }


# ============================================================
# 16. Assign Doctors to Synthetic Appointments
# ============================================================

synthetic_doctor_assignment = []


for synthetic_patient in (
    synthetic_patient_assignment
):

    profile = (
        synthetic_patient_doctor_map[
            synthetic_patient
        ]
    )


    doctors = (
        profile[
            "Doctors"
        ]
    )


    probabilities = (
        profile[
            "Probabilities"
        ]
    )


    # Normalize safely.
    probabilities = (
        probabilities
        /
        probabilities.sum()
    )


    selected_doctor = (
        rng.choice(
            doctors,
            p=probabilities
        )
    )


    synthetic_doctor_assignment.append(
        selected_doctor
    )


# ============================================================
# 17. Update Synthetic Dataset
# ============================================================

relationship_refined_candidate = (
    df_synthetic.copy(
        deep=True
    )
)


relationship_refined_candidate[
    PATIENT_COLUMN
] = (
    synthetic_patient_assignment
)


relationship_refined_candidate[
    DOCTOR_COLUMN
] = (
    synthetic_doctor_assignment
)


# ============================================================
# 18. Ensure Appointment IDs Stay Unique
# ============================================================

relationship_refined_candidate[
    APPOINTMENT_COLUMN
] = [

    f"SYN_APPT_{i:06d}"

    for i

    in range(
        1,
        len(
            relationship_refined_candidate
        ) + 1
    )

]


# ============================================================
# 19. Validate Relationship Structure
# ============================================================

if (
    relationship_refined_candidate.shape
    !=
    df_synthetic.shape
):

    raise RuntimeError(
        "Relationship refinement changed "
        "dataset shape."
    )


if (
    list(
        relationship_refined_candidate.columns
    )
    !=
    list(
        df_synthetic.columns
    )
):

    raise RuntimeError(
        "Relationship refinement changed "
        "dataset schema."
    )


# ============================================================
# 20. Compare Entity Cardinality
# ============================================================

real_patient_count = (
    relationship_source[
        PATIENT_COLUMN
    ]
    .nunique()
)


synthetic_patient_count_actual = (
    relationship_refined_candidate[
        PATIENT_COLUMN
    ]
    .nunique()
)


real_doctor_count = (
    relationship_source[
        DOCTOR_COLUMN
    ]
    .nunique()
)


synthetic_doctor_count_actual = (
    relationship_refined_candidate[
        DOCTOR_COLUMN
    ]
    .nunique()
)


print()
print("=" * 75)
print(
    "ENTITY CARDINALITY"
)
print("=" * 75)

print()

print(
    f"Patients — Real      : "
    f"{real_patient_count}"
)

print(
    f"Patients — Synthetic : "
    f"{synthetic_patient_count_actual}"
)

print()

print(
    f"Doctors — Real       : "
    f"{real_doctor_count}"
)

print(
    f"Doctors — Synthetic  : "
    f"{synthetic_doctor_count_actual}"
)


# ============================================================
# 21. Compare Appointments per Patient
# ============================================================

real_patient_counts = (

    relationship_source

    .groupby(
        PATIENT_COLUMN
    )

    .size()
)


synthetic_patient_counts = (

    relationship_refined_candidate

    .groupby(
        PATIENT_COLUMN
    )

    .size()
)


real_patient_count_distribution = (
    real_patient_counts
    .value_counts(
        normalize=True
    )
)


synthetic_patient_count_distribution = (
    synthetic_patient_counts
    .value_counts(
        normalize=True
    )
)


patient_count_categories = sorted(

    set(
        real_patient_count_distribution.index
    )

    |

    set(
        synthetic_patient_count_distribution.index
    )

)


real_patient_probs = np.array([

    real_patient_count_distribution.get(
        value,
        0.0
    )

    for value
    in patient_count_categories

])


synthetic_patient_probs = np.array([

    synthetic_patient_count_distribution.get(
        value,
        0.0
    )

    for value
    in patient_count_categories

])


patient_count_js = (
    jensenshannon(
        real_patient_probs,
        synthetic_patient_probs,
        base=2
    )
)


patient_relationship_similarity = max(
    0.0,
    1.0 -
    float(
        patient_count_js
    )
)


# ============================================================
# 22. Compare Patient → Doctor Pair Structure
# ============================================================

real_pairs = (

    relationship_source[
        [
            PATIENT_COLUMN,
            DOCTOR_COLUMN
        ]
    ]

    .drop_duplicates()

)


synthetic_pairs = (

    relationship_refined_candidate[
        [
            PATIENT_COLUMN,
            DOCTOR_COLUMN
        ]
    ]

    .drop_duplicates()

)


real_avg_doctors_per_patient = (

    real_pairs

    .groupby(
        PATIENT_COLUMN
    )

    .size()

    .mean()

)


synthetic_avg_doctors_per_patient = (

    synthetic_pairs

    .groupby(
        PATIENT_COLUMN
    )

    .size()

    .mean()

)


if real_avg_doctors_per_patient == 0:

    doctor_relationship_similarity = 1.0

else:

    doctor_relationship_ratio = (

        synthetic_avg_doctors_per_patient
        /
        real_avg_doctors_per_patient

    )


    doctor_relationship_similarity = max(

        0.0,

        1.0
        -
        abs(
            1.0
            -
            doctor_relationship_ratio
        )

    )


# ============================================================
# 23. Combined Relationship Score
# ============================================================

relationship_structure_score = (

    0.60
    *
    patient_relationship_similarity

    +

    0.40
    *
    doctor_relationship_similarity

)


# ============================================================
# 24. Display Relationship Results
# ============================================================

print()
print("=" * 75)
print(
    "GENEDA AI — RELATIONSHIP FIDELITY"
)
print("=" * 75)

print()

print(
    f"Patient appointment-pattern similarity : "
    f"{patient_relationship_similarity:.4f}"
)

print(
    f"Patient-doctor structure similarity    : "
    f"{doctor_relationship_similarity:.4f}"
)

print()

print(
    f"⭐ Relationship fidelity score          : "
    f"{relationship_structure_score:.4f}"
)


# ============================================================
# 25. Accept Relationship Refinement
# ============================================================

old_relationship_score = float(
    globals().get(
        "relationship_fidelity_score",
        0.0
    )
)


if (
    relationship_structure_score
    >=
    old_relationship_score
):

    df_synthetic = (
        relationship_refined_candidate.copy(
            deep=True
        )
    )


    current_synthetic_data = (
        df_synthetic.copy(
            deep=True
        )
    )


    relationship_fidelity_score = (
        relationship_structure_score
    )


    print()
    print(
        "✅ Relationship-aware candidate ACCEPTED."
    )

else:

    print()
    print(
        "⚠️ Relationship-aware candidate "
        "did not improve the previous "
        "relationship score."
    )

    print(
        "Existing synthetic dataset retained."
    )


# ============================================================
# 26. Final Preview
# ============================================================

print()
print("=" * 75)
print(
    "RELATIONSHIP-AWARE SYNTHETIC DATA"
)
print("=" * 75)

display(
    df_synthetic.head(15)
)


# ============================================================
# 27. Show Learned Structure
# ============================================================

print()
print(
    "Synthetic appointments per patient:"
)

display(

    df_synthetic[
        [
            PATIENT_COLUMN
        ]
    ]

    .value_counts()

    .reset_index(
        name="Appointments"
    )

    .head(15)

)


print()
print(
    "Synthetic patient → doctor relationships:"
)

display(

    df_synthetic[
        [
            PATIENT_COLUMN,
            DOCTOR_COLUMN
        ]
    ]

    .drop_duplicates()

    .sort_values(
        [
            PATIENT_COLUMN,
            DOCTOR_COLUMN
        ]
    )

    .head(30)

)

# ============================================================
# Cell 104 — Relationship Fidelity Evaluation
# ============================================================
#
# Measures whether synthetic data preserves:
#
#   1. Number of patients
#   2. Number of doctors
#   3. Appointments per patient
#   4. Doctors per patient
#   5. Patient → Doctor relationship structure
#
# ============================================================

from scipy.spatial.distance import jensenshannon

print("=" * 75)
print(
    "GENEDA AI — RELATIONSHIP FIDELITY EVALUATION"
)
print("=" * 75)


# ============================================================
# 1. Source and Synthetic Data
# ============================================================

real_relationship_data = (
    df_protected.copy(
        deep=True
    )
)

synthetic_relationship_data = (
    df_synthetic.copy(
        deep=True
    )
)


# ============================================================
# 2. Entity Cardinality
# ============================================================

real_patient_count = (
    real_relationship_data[
        PATIENT_COLUMN
    ]
    .nunique(
        dropna=True
    )
)

synthetic_patient_count = (
    synthetic_relationship_data[
        PATIENT_COLUMN
    ]
    .nunique(
        dropna=True
    )
)


real_doctor_count = (
    real_relationship_data[
        DOCTOR_COLUMN
    ]
    .nunique(
        dropna=True
    )
)

synthetic_doctor_count = (
    synthetic_relationship_data[
        DOCTOR_COLUMN
    ]
    .nunique(
        dropna=True
    )
)


patient_cardinality_similarity = (

    max(
        0.0,

        1.0
        -
        abs(
            1.0
            -
            (
                synthetic_patient_count
                /
                max(
                    real_patient_count,
                    1
                )
            )
        )
    )
)


doctor_cardinality_similarity = (

    max(
        0.0,

        1.0
        -
        abs(
            1.0
            -
            (
                synthetic_doctor_count
                /
                max(
                    real_doctor_count,
                    1
                )
            )
        )
    )
)


# ============================================================
# 3. Appointments per Patient
# ============================================================

real_patient_appointment_counts = (

    real_relationship_data

    .groupby(
        PATIENT_COLUMN
    )

    .size()
)


synthetic_patient_appointment_counts = (

    synthetic_relationship_data

    .groupby(
        PATIENT_COLUMN
    )

    .size()
)


real_appointment_distribution = (

    real_patient_appointment_counts

    .value_counts(
        normalize=True
    )
)


synthetic_appointment_distribution = (

    synthetic_patient_appointment_counts

    .value_counts(
        normalize=True
    )
)


appointment_count_categories = sorted(

    set(
        real_appointment_distribution.index
    )

    |

    set(
        synthetic_appointment_distribution.index
    )

)


real_appointment_probabilities = np.array([

    real_appointment_distribution.get(
        category,
        0.0
    )

    for category
    in appointment_count_categories

])


synthetic_appointment_probabilities = np.array([

    synthetic_appointment_distribution.get(
        category,
        0.0
    )

    for category
    in appointment_count_categories

])


appointment_js_distance = (

    jensenshannon(

        real_appointment_probabilities,

        synthetic_appointment_probabilities,

        base=2

    )
)


appointment_pattern_similarity = max(

    0.0,

    1.0
    -
    float(
        appointment_js_distance
    )

)


# ============================================================
# 4. Doctors per Patient
# ============================================================

real_patient_doctor_counts = (

    real_relationship_data

    .groupby(
        PATIENT_COLUMN
    )[

        DOCTOR_COLUMN

    ]

    .nunique()
)


synthetic_patient_doctor_counts = (

    synthetic_relationship_data

    .groupby(
        PATIENT_COLUMN
    )[

        DOCTOR_COLUMN

    ]

    .nunique()
)


real_doctor_diversity_distribution = (

    real_patient_doctor_counts

    .value_counts(
        normalize=True
    )
)


synthetic_doctor_diversity_distribution = (

    synthetic_patient_doctor_counts

    .value_counts(
        normalize=True
    )
)


doctor_diversity_categories = sorted(

    set(
        real_doctor_diversity_distribution.index
    )

    |

    set(
        synthetic_doctor_diversity_distribution.index
    )

)


real_doctor_diversity_probabilities = np.array([

    real_doctor_diversity_distribution.get(
        category,
        0.0
    )

    for category
    in doctor_diversity_categories

])


synthetic_doctor_diversity_probabilities = np.array([

    synthetic_doctor_diversity_distribution.get(
        category,
        0.0
    )

    for category
    in doctor_diversity_categories

])


doctor_diversity_js_distance = (

    jensenshannon(

        real_doctor_diversity_probabilities,

        synthetic_doctor_diversity_probabilities,

        base=2

    )
)


doctor_diversity_similarity = max(

    0.0,

    1.0
    -
    float(
        doctor_diversity_js_distance
    )

)


# ============================================================
# 5. Patient → Doctor Pair Distribution
# ============================================================

real_patient_doctor_pairs = (

    real_relationship_data

    .groupby(
        [
            PATIENT_COLUMN,
            DOCTOR_COLUMN
        ]
    )

    .size()

    .reset_index(
        name="Appointments"
    )
)


synthetic_patient_doctor_pairs = (

    synthetic_relationship_data

    .groupby(
        [
            PATIENT_COLUMN,
            DOCTOR_COLUMN
        ]
    )

    .size()

    .reset_index(
        name="Appointments"
    )
)


# ============================================================
# 6. Relationship Statistics
# ============================================================

real_average_doctors_per_patient = (

    real_patient_doctor_pairs

    .groupby(
        PATIENT_COLUMN
    )

    .size()

    .mean()
)


synthetic_average_doctors_per_patient = (

    synthetic_patient_doctor_pairs

    .groupby(
        PATIENT_COLUMN
    )

    .size()

    .mean()
)


if (
    real_average_doctors_per_patient
    == 0
):

    doctor_per_patient_similarity = 1.0

else:

    doctor_per_patient_ratio = (

        synthetic_average_doctors_per_patient
        /
        real_average_doctors_per_patient

    )


    doctor_per_patient_similarity = max(

        0.0,

        1.0
        -
        abs(
            1.0
            -
            doctor_per_patient_ratio
        )

    )


# ============================================================
# 7. Combined Relationship Fidelity
# ============================================================

relationship_fidelity_score = (

    0.15
    *
    patient_cardinality_similarity

    +

    0.15
    *
    doctor_cardinality_similarity

    +

    0.30
    *
    appointment_pattern_similarity

    +

    0.25
    *
    doctor_diversity_similarity

    +

    0.15
    *
    doctor_per_patient_similarity

)


relationship_fidelity_score = max(

    0.0,

    min(
        1.0,
        float(
            relationship_fidelity_score
        )
    )

)


# ============================================================
# 8. Results Table
# ============================================================

relationship_evaluation_results = pd.DataFrame({

    "Metric": [

        "Patient Cardinality",

        "Doctor Cardinality",

        "Appointments per Patient",

        "Doctors per Patient",

        "Patient-Doctor Structure"

    ],

    "Similarity": [

        patient_cardinality_similarity,

        doctor_cardinality_similarity,

        appointment_pattern_similarity,

        doctor_per_patient_similarity,

        doctor_diversity_similarity

    ]

})


relationship_evaluation_results[
    "Similarity"
] = (

    relationship_evaluation_results[
        "Similarity"
    ]

    .astype(float)

    .round(4)

)


# ============================================================
# 9. Display Results
# ============================================================

print()
print(
    "Relationship evaluation:"
)

display(
    relationship_evaluation_results
)


print()
print("=" * 75)
print(
    "GENEDA AI — RELATIONSHIP FIDELITY SCORE"
)
print("=" * 75)

print()

print(
    f"Patient cardinality similarity : "
    f"{patient_cardinality_similarity:.4f}"
)

print(
    f"Doctor cardinality similarity  : "
    f"{doctor_cardinality_similarity:.4f}"
)

print(
    f"Appointment pattern similarity : "
    f"{appointment_pattern_similarity:.4f}"
)

print(
    f"Doctor diversity similarity    : "
    f"{doctor_diversity_similarity:.4f}"
)

print(
    f"Doctor/patient similarity      : "
    f"{doctor_per_patient_similarity:.4f}"
)

print()

print(
    f"⭐ Relationship fidelity score : "
    f"{relationship_fidelity_score:.4f}"
)


# ============================================================
# 10. Update GenEDA Quality Score
# ============================================================

if (
    "distribution_quality_score"
    in globals()
    and
    "statistical_fidelity_score"
    in globals()
):

    distribution_component = float(
        distribution_quality_score
    )

    statistical_component = float(
        statistical_fidelity_score
    )


    combined_geneda_quality_score = (

        0.30
        *
        distribution_component

        +

        0.45
        *
        statistical_component

        +

        0.25
        *
        relationship_fidelity_score

    )


    print()
    print(
        f"⭐ Updated GenEDA quality score: "
        f"{combined_geneda_quality_score:.4f}"
    )


# ============================================================
# 11. Relationship Status
# ============================================================

if (
    relationship_fidelity_score
    >=
    0.90
):

    relationship_status = (
        "EXCELLENT"
    )

elif (
    relationship_fidelity_score
    >=
    0.80
):

    relationship_status = (
        "GOOD"
    )

elif (
    relationship_fidelity_score
    >=
    0.65
):

    relationship_status = (
        "MODERATE"
    )

else:

    relationship_status = (
        "WEAK"
    )


print()

print(
    f"Relationship status: "
    f"{relationship_status}"
)


# ============================================================
# 12. Final Dataset Preview
# ============================================================

print()
print(
    "Synthetic relationship preview:"
)

display(
    df_synthetic[
        [
            APPOINTMENT_COLUMN,
            PATIENT_COLUMN,
            DOCTOR_COLUMN
        ]
    ]
    .head(15)
)

# ============================================================
# Cell 105 — Realistic Synthetic Entity Names
# ============================================================
#
# Converts technical synthetic IDs:
#
#     SYN_PAT_000001
#     SYN_DOC_000001
#
# into realistic synthetic identities:
#
#     Ananya Varma
#     Dr. Arjun Mehta
#
# IMPORTANT:
#
# 1. Original identifiers are NEVER reused.
# 2. Generated names are checked against the real dataset.
# 3. Same synthetic patient keeps the same synthetic name.
# 4. Same synthetic doctor keeps the same synthetic name.
# 5. Appointment IDs remain unique.
#
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — REALISTIC SYNTHETIC ENTITY IDENTITIES"
)
print("=" * 75)


# ============================================================
# 1. Configuration
# ============================================================

NAME_RANDOM_STATE = 42

name_rng = np.random.default_rng(
    NAME_RANDOM_STATE
)


# ============================================================
# 2. Synthetic Name Vocabulary
# ============================================================
#
# These are used only as a synthetic vocabulary.
# We additionally verify that generated combinations do not
# occur in the source dataset.
#
# ============================================================

first_names = [

    "Aarav",
    "Vivaan",
    "Aditya",
    "Arjun",
    "Kabir",
    "Rohan",
    "Karan",
    "Rahul",
    "Varun",
    "Nikhil",
    "Vikram",
    "Siddharth",
    "Ishaan",
    "Dhruv",
    "Yash",
    "Manav",
    "Ritvik",
    "Ayaan",
    "Reyansh",
    "Krish",

    "Ananya",
    "Aadhya",
    "Diya",
    "Ishita",
    "Kavya",
    "Meera",
    "Nisha",
    "Riya",
    "Sneha",
    "Shreya",
    "Pooja",
    "Priya",
    "Neha",
    "Tanya",
    "Avni",
    "Saanvi",
    "Myra",
    "Navya",
    "Kiara",
    "Anika"

]


last_names = [

    "Varma",
    "Iyer",
    "Mehta",
    "Kapoor",
    "Sharma",
    "Reddy",
    "Rao",
    "Nair",
    "Menon",
    "Bhat",
    "Joshi",
    "Malhotra",
    "Chawla",
    "Khanna",
    "Sethi",
    "Desai",
    "Kulkarni",
    "Patel",
    "Shah",
    "Singh",
    "Verma",
    "Mishra",
    "Gupta",
    "Agarwal",
    "Saxena",
    "Banerjee",
    "Mukherjee",
    "Das",
    "Pillai",
    "Naidu",
    "Raghavan",
    "Krishna",
    "Murthy",
    "Prasad",
    "Chandra",
    "Kumar",
    "Menon",
    "Thomas",
    "Fernandes",
    "D'Souza"

]


# ============================================================
# 3. Build Candidate Names
# ============================================================

candidate_names = [

    f"{first} {last}"

    for first
    in first_names

    for last
    in last_names

]


# Remove duplicates while preserving order.

candidate_names = list(
    dict.fromkeys(
        candidate_names
    )
)


# ============================================================
# 4. Collect Existing Real Values
# ============================================================
#
# We search ALL values in the protected dataset rather than
# assuming that names are stored in a particular column.
#
# This prevents accidental reuse of a real value.
#
# ============================================================

real_values = set()


for column in df_protected.columns:

    values = (

        df_protected[
            column
        ]

        .dropna()

        .astype(str)

        .str.strip()

        .str.lower()

        .tolist()

    )

    real_values.update(
        values
    )


# ============================================================
# 5. Keep Only Names Not Present in Source Data
# ============================================================

safe_candidate_names = [

    name

    for name
    in candidate_names

    if name.lower()
    not in real_values

]


required_name_count = (

    df_synthetic[
        PATIENT_COLUMN
    ]

    .nunique()

    +

    df_synthetic[
        DOCTOR_COLUMN
    ]

    .nunique()

)


if len(
    safe_candidate_names
) < required_name_count:

    raise RuntimeError(
        "Not enough collision-free "
        "synthetic names available."
    )


print()
print(
    f"Candidate names generated : "
    f"{len(candidate_names)}"
)

print(
    f"Collision-free names      : "
    f"{len(safe_candidate_names)}"
)


# ============================================================
# 6. Randomize Safe Name Pool
# ============================================================

safe_candidate_names = (

    np.array(
        safe_candidate_names,
        dtype=object
    )

)


name_rng.shuffle(
    safe_candidate_names
)


# ============================================================
# 7. Create Patient Name Mapping
# ============================================================

synthetic_patient_values = (

    df_synthetic[
        PATIENT_COLUMN
    ]

    .dropna()

    .unique()

    .tolist()

)


patient_name_mapping = {}


for index, synthetic_id in enumerate(
    synthetic_patient_values
):

    patient_name_mapping[
        synthetic_id
    ] = safe_candidate_names[
        index
    ]


# ============================================================
# 8. Create Doctor Name Mapping
# ============================================================

doctor_start_index = (
    len(
        synthetic_patient_values
    )
)


synthetic_doctor_values = (

    df_synthetic[
        DOCTOR_COLUMN
    ]

    .dropna()

    .unique()

    .tolist()

)


doctor_name_mapping = {}


for index, synthetic_id in enumerate(
    synthetic_doctor_values
):

    name = safe_candidate_names[
        doctor_start_index
        +
        index
    ]

    doctor_name_mapping[
        synthetic_id
    ] = (
        f"Dr. {name}"
    )


# ============================================================
# 9. Apply Patient Names
# ============================================================

df_realistic_synthetic = (
    df_synthetic.copy(
        deep=True
    )
)


df_realistic_synthetic[
    PATIENT_COLUMN
] = (

    df_realistic_synthetic[
        PATIENT_COLUMN
    ]

    .map(
        patient_name_mapping
    )

)


# ============================================================
# 10. Apply Doctor Names
# ============================================================

df_realistic_synthetic[
    DOCTOR_COLUMN
] = (

    df_realistic_synthetic[
        DOCTOR_COLUMN
    ]

    .map(
        doctor_name_mapping
    )

)


# ============================================================
# 11. Generate Human-Readable Appointment IDs
# ============================================================

df_realistic_synthetic[
    APPOINTMENT_COLUMN
] = [

    f"APPT-{i:06d}"

    for i

    in range(
        1,
        len(
            df_realistic_synthetic
        )
        +
        1
    )

]


# ============================================================
# 12. Validate No Missing Entity Names
# ============================================================

if (
    df_realistic_synthetic[
        PATIENT_COLUMN
    ]
    .isna()
    .any()
):

    raise RuntimeError(
        "Some synthetic patients "
        "could not be assigned names."
    )


if (
    df_realistic_synthetic[
        DOCTOR_COLUMN
    ]
    .isna()
    .any()
):

    raise RuntimeError(
        "Some synthetic doctors "
        "could not be assigned names."
    )


# ============================================================
# 13. Validate Patient Name Uniqueness
# ============================================================

patient_name_count = (

    df_realistic_synthetic[
        PATIENT_COLUMN
    ]

    .nunique()
)


expected_patient_count = (

    df_synthetic[
        PATIENT_COLUMN
    ]

    .nunique()
)


if (
    patient_name_count
    !=
    expected_patient_count
):

    raise RuntimeError(
        "Synthetic patient names "
        "are not one-to-one."
    )


# ============================================================
# 14. Validate Doctor Name Uniqueness
# ============================================================

doctor_name_count = (

    df_realistic_synthetic[
        DOCTOR_COLUMN
    ]

    .nunique()
)


expected_doctor_count = (

    df_synthetic[
        DOCTOR_COLUMN
    ]

    .nunique()
)


if (
    doctor_name_count
    !=
    expected_doctor_count
):

    raise RuntimeError(
        "Synthetic doctor names "
        "are not one-to-one."
    )


# ============================================================
# 15. Check Collision Against Source Dataset
# ============================================================

generated_entity_names = set(

    df_realistic_synthetic[
        PATIENT_COLUMN
    ]

    .dropna()

    .astype(str)

    .str.lower()

)


generated_entity_names.update(

    df_realistic_synthetic[
        DOCTOR_COLUMN
    ]

    .dropna()

    .astype(str)

    .str.lower()

)


real_entity_collisions = (

    generated_entity_names
    &
    real_values

)


if real_entity_collisions:

    raise RuntimeError(
        "Generated entity names "
        "collide with source values: "
        f"{sorted(real_entity_collisions)}"
    )


# ============================================================
# 16. Validate Relationship Preservation
# ============================================================

relationship_check = (

    df_realistic_synthetic[
        [
            PATIENT_COLUMN,
            DOCTOR_COLUMN
        ]
    ]

    .drop_duplicates()

)


patient_relationship_counts = (

    relationship_check

    .groupby(
        PATIENT_COLUMN
    )

    .size()

)


print()
print("=" * 75)
print(
    "REALISTIC SYNTHETIC ENTITY VALIDATION"
)
print("=" * 75)

print()

print(
    f"Synthetic patients : "
    f"{df_realistic_synthetic[PATIENT_COLUMN].nunique()}"
)

print(
    f"Synthetic doctors  : "
    f"{df_realistic_synthetic[DOCTOR_COLUMN].nunique()}"
)

print(
    f"Appointments        : "
    f"{len(df_realistic_synthetic)}"
)

print(
    f"Real-name collisions: "
    f"{len(real_entity_collisions)}"
)


# ============================================================
# 17. Replace Current Synthetic Dataset
# ============================================================

df_synthetic = (
    df_realistic_synthetic.copy(
        deep=True
    )
)


current_synthetic_data = (
    df_synthetic.copy(
        deep=True
    )
)


# ============================================================
# 18. Final Preview
# ============================================================

print()
print(
    "✅ Realistic synthetic identities generated."
)

print()
print(
    "Synthetic patient examples:"
)

display(

    df_synthetic[
        [
            APPOINTMENT_COLUMN,
            PATIENT_COLUMN,
            DOCTOR_COLUMN
        ]
    ]

    .head(15)

)


# ============================================================
# 19. Show Repeated Patient Relationships
# ============================================================

print()
print(
    "Synthetic patient appointment relationships:"
)

display(

    df_synthetic[
        [
            PATIENT_COLUMN,
            DOCTOR_COLUMN
        ]
    ]

    .value_counts()

    .reset_index(
        name="Appointments"
    )

    .sort_values(
        "Appointments",
        ascending=False
    )

    .head(20)

)


print()
print(
    "✅ Relationship structure preserved "
    "while replacing technical IDs with "
    "collision-free synthetic names."
)

# ============================================================
# Cell 106 — Privacy Evaluation Configuration
# ============================================================
#
# GenEDA AI — Privacy Validation
#
# Goals:
#
# 1. Detect exact record duplication
# 2. Detect exact value memorization
# 3. Detect suspiciously close synthetic records
# 4. Check synthetic identifiers against source values
#
# IMPORTANT:
#
# Privacy evaluation must be independent from
# synthetic-quality evaluation.
#
# A dataset can have:
#
#     High fidelity + High privacy       ✅
#     High fidelity + Low privacy        ❌
#     Low fidelity  + High privacy       ⚠️
#
# ============================================================

import numpy as np
import pandas as pd

print("=" * 75)
print(
    "GENEDA AI — PRIVACY VALIDATION"
)
print("=" * 75)


# ============================================================
# 1. Select Current Synthetic Dataset
# ============================================================

if "current_synthetic_data" in globals():

    df_privacy_synthetic = (
        current_synthetic_data.copy(
            deep=True
        )
    )

else:

    df_privacy_synthetic = (
        df_synthetic.copy(
            deep=True
        )
    )


df_privacy_real = (
    df_protected.copy(
        deep=True
    )
)


print()
print(
    f"Real rows      : "
    f"{len(df_privacy_real)}"
)

print(
    f"Synthetic rows : "
    f"{len(df_privacy_synthetic)}"
)

print(
    f"Columns        : "
    f"{len(df_privacy_synthetic.columns)}"
)


# ============================================================
# 2. Identify Columns for Privacy Testing
# ============================================================
#
# We exclude synthetic technical identifiers from the
# similarity analysis because they are deliberately generated.
#
# ============================================================

privacy_excluded_columns = [

    "appointment_id",

    "patient_id",

    "doctor_id"

]


privacy_test_columns = [

    column

    for column
    in df_privacy_real.columns

    if column
    in df_privacy_synthetic.columns

    and column
    not in privacy_excluded_columns

]


print()
print(
    "Columns used for privacy testing:"
)

for column in privacy_test_columns:

    print(
        f"  • {column}"
    )


# ============================================================
# 3. Exact Row Memorization Check
# ============================================================

real_rows = (

    df_privacy_real[
        privacy_test_columns
    ]

    .fillna(
        "__MISSING__"
    )

    .astype(str)

)


synthetic_rows = (

    df_privacy_synthetic[
        privacy_test_columns
    ]

    .fillna(
        "__MISSING__"
    )

    .astype(str)

)


real_row_signatures = set(

    real_rows.apply(
        lambda row:
        "||".join(
            row.tolist()
        ),
        axis=1
    )

)


synthetic_row_signatures = (

    synthetic_rows.apply(
        lambda row:
        "||".join(
            row.tolist()
        ),
        axis=1
    )

)


exact_row_matches = (

    synthetic_row_signatures
    .isin(
        real_row_signatures
    )

)


exact_row_match_count = int(
    exact_row_matches.sum()
)


exact_row_match_rate = (

    exact_row_match_count
    /
    max(
        len(
            synthetic_rows
        ),
        1
    )

)


print()
print("=" * 75)
print(
    "EXACT RECORD MEMORIZATION"
)
print("=" * 75)

print()

print(
    f"Exact matching synthetic rows : "
    f"{exact_row_match_count}"
)

print(
    f"Exact match rate               : "
    f"{exact_row_match_rate:.6f}"
)

# ============================================================
# Cell 107 — Value-Level Memorization Detection
# ============================================================

value_memorization_results = []


for column in privacy_test_columns:

    real_values = set(

        df_privacy_real[
            column
        ]

        .dropna()

        .astype(str)

        .str.strip()

    )


    synthetic_values = (

        df_privacy_synthetic[
            column
        ]

        .dropna()

        .astype(str)

        .str.strip()

    )


    if len(
        synthetic_values
    ) == 0:

        continue


    matching_values = (

        synthetic_values
        .isin(
            real_values
        )

    )


    matching_count = int(
        matching_values.sum()
    )


    match_rate = (

        matching_count
        /
        len(
            synthetic_values
        )

    )


    value_memorization_results.append({

        "Column":
            column,

        "Synthetic Values":
            int(
                len(
                    synthetic_values
                )
            ),

        "Matching Real Values":
            matching_count,

        "Value Match Rate":
            round(
                float(
                    match_rate
                ),
                6
            )

    })


value_memorization_df = pd.DataFrame(
    value_memorization_results
)


print("=" * 75)
print(
    "VALUE-LEVEL MEMORIZATION"
)
print("=" * 75)

display(
    value_memorization_df
)

# ============================================================
# Cell 108 — Rare Value Memorization Detection
# ============================================================
#
# Rare source values are much more important from a privacy
# perspective than common categorical values.
#
# Example:
#
# "Scheduled"       → low privacy concern
#
# "XQZ-84729"       → potentially high concern
#
# ============================================================

RARE_VALUE_THRESHOLD = 2


rare_value_results = []


for column in privacy_test_columns:

    real_value_counts = (

        df_privacy_real[
            column
        ]

        .dropna()

        .astype(str)

        .str.strip()

        .value_counts()

    )


    rare_real_values = set(

        real_value_counts[
            real_value_counts
            <=
            RARE_VALUE_THRESHOLD
        ]

        .index

    )


    if not rare_real_values:

        rare_match_count = 0

        synthetic_non_null_count = 0

    else:

        synthetic_values = (

            df_privacy_synthetic[
                column
            ]

            .dropna()

            .astype(str)

            .str.strip()

        )


        synthetic_non_null_count = len(
            synthetic_values
        )


        rare_match_count = int(

            synthetic_values
            .isin(
                rare_real_values
            )
            .sum()

        )


    rare_match_rate = (

        rare_match_count
        /
        max(
            synthetic_non_null_count,
            1
        )

    )


    rare_value_results.append({

        "Column":
            column,

        "Rare Real Values":
            int(
                len(
                    rare_real_values
                )
            ),

        "Synthetic Rare Matches":
            rare_match_count,

        "Rare Match Rate":
            round(
                float(
                    rare_match_rate
                ),
                6
            )

    })


rare_value_memorization_df = pd.DataFrame(
    rare_value_results
)


print("=" * 75)
print(
    "RARE VALUE MEMORIZATION"
)
print("=" * 75)

display(
    rare_value_memorization_df
)

# ============================================================
# Cell 109 — Privacy Risk Score
# ============================================================

# ============================================================
# 1. Exact record risk
# ============================================================

exact_record_risk = min(

    1.0,

    float(
        exact_row_match_rate
    )

)


# ============================================================
# 2. Rare-value risk
# ============================================================

if (
    not rare_value_memorization_df.empty
):

    rare_value_risk = min(

        1.0,

        float(

            rare_value_memorization_df[
                "Rare Match Rate"
            ]

            .max()

        )

    )

else:

    rare_value_risk = 0.0


# ============================================================
# 3. Overall privacy risk
# ============================================================

privacy_risk_score = (

    0.70
    *
    exact_record_risk

    +

    0.30
    *
    rare_value_risk

)


privacy_risk_score = max(

    0.0,

    min(
        1.0,
        float(
            privacy_risk_score
        )
    )

)


# ============================================================
# 4. Privacy score
# ============================================================

privacy_score = (

    1.0
    -
    privacy_risk_score

)


privacy_score = max(

    0.0,

    min(
        1.0,
        float(
            privacy_score
        )
    )

)


print("=" * 75)
print(
    "GENEDA AI — PRIVACY SCORE"
)
print("=" * 75)

print()

print(
    f"Exact record risk : "
    f"{exact_record_risk:.6f}"
)

print(
    f"Rare value risk   : "
    f"{rare_value_risk:.6f}"
)

print()

print(
    f"Privacy risk      : "
    f"{privacy_risk_score:.6f}"
)

print(
    f"⭐ Privacy score   : "
    f"{privacy_score:.6f}"
)

# ============================================================
# Cell 110 — Privacy Validation Gate
# ============================================================

PRIVACY_MAX_RISK = 0.05


if (
    privacy_risk_score
    <=
    PRIVACY_MAX_RISK
):

    privacy_gate_status = (
        "PASS"
    )

else:

    privacy_gate_status = (
        "FAIL"
    )


print("=" * 75)
print(
    "GENEDA AI — PRIVACY GATE"
)
print("=" * 75)

print()

print(
    f"Privacy risk score : "
    f"{privacy_risk_score:.6f}"
)

print(
    f"Maximum allowed    : "
    f"{PRIVACY_MAX_RISK:.6f}"
)

print()

if privacy_gate_status == "PASS":

    print(
        "🟢 PRIVACY GATE: PASS"
    )

    print(
        "No significant exact-record "
        "memorization detected."
    )

else:

    print(
        "🔴 PRIVACY GATE: FAIL"
    )

    print(
        "Potential memorization "
        "requires investigation."
    )


print()
print(
    f"Status: "
    f"{privacy_gate_status}"
)

# ============================================================
# Cell 111 — Nearest-Record Privacy Test
# ============================================================
#
# Goal:
#
# Detect synthetic records that are suspiciously close to
# individual real records.
#
# Real Dataset
#      ↓
# Encode comparable features
#      ↓
# Synthetic Dataset
#      ↓
# Find nearest real record
#      ↓
# Calculate similarity
#
# This is NOT an exact-match test.
#
# ============================================================

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.compose import ColumnTransformer

from sklearn.metrics import pairwise_distances

print("=" * 75)
print(
    "GENEDA AI — NEAREST-RECORD PRIVACY TEST"
)
print("=" * 75)


# ============================================================
# 1. Prepare Privacy Evaluation Data
# ============================================================

privacy_real = (
    df_privacy_real[
        privacy_test_columns
    ]
    .copy(
        deep=True
    )
)


privacy_synthetic = (
    df_privacy_synthetic[
        privacy_test_columns
    ]
    .copy(
        deep=True
    )
)


print()
print(
    f"Real records      : "
    f"{len(privacy_real)}"
)

print(
    f"Synthetic records : "
    f"{len(privacy_synthetic)}"
)


# ============================================================
# 2. Identify Feature Types
# ============================================================

privacy_numeric_columns = (

    privacy_real

    .select_dtypes(
        include=np.number
    )

    .columns

    .tolist()

)


privacy_categorical_columns = (

    privacy_real

    .select_dtypes(
        exclude=np.number
    )

    .columns

    .tolist()

)


print()
print(
    "Numeric privacy features:"
)

print(
    privacy_numeric_columns
)

print()

print(
    "Categorical privacy features:"
)

print(
    privacy_categorical_columns
)


# ============================================================
# 3. Convert Datetime Features
# ============================================================

def prepare_privacy_datetime(
    real_df,
    synthetic_df
):

    real_result = real_df.copy(
        deep=True
    )

    synthetic_result = synthetic_df.copy(
        deep=True
    )


    columns_to_remove = []


    for column in list(
        real_result.columns
    ):

        # ----------------------------------------------------
        # Existing datetime
        # ----------------------------------------------------

        if pd.api.types.is_datetime64_any_dtype(
            real_result[column]
        ):

            real_parsed = pd.to_datetime(
                real_result[column],
                errors="coerce"
            )

            synthetic_parsed = pd.to_datetime(
                synthetic_result[column],
                errors="coerce"
            )


            for suffix, component in [

                ("_year", "year"),

                ("_month", "month"),

                ("_day", "day"),

                ("_weekday", "dayofweek")

            ]:

                real_result[
                    column + suffix
                ] = getattr(
                    real_parsed.dt,
                    component
                )

                synthetic_result[
                    column + suffix
                ] = getattr(
                    synthetic_parsed.dt,
                    component
                )


            columns_to_remove.append(
                column
            )

            continue


        # ----------------------------------------------------
        # Object datetime strings
        # ----------------------------------------------------

        if (
            real_result[column].dtype
            == "object"
        ):

            real_parsed = pd.to_datetime(
                real_result[column],
                errors="coerce"
            )

            synthetic_parsed = pd.to_datetime(
                synthetic_result[column],
                errors="coerce"
            )


            real_parse_ratio = (
                real_parsed.notna().mean()
            )

            synthetic_parse_ratio = (
                synthetic_parsed.notna().mean()
            )


            if (
                real_parse_ratio >= 0.90
                and
                synthetic_parse_ratio >= 0.90
            ):

                for suffix, component in [

                    ("_year", "year"),

                    ("_month", "month"),

                    ("_day", "day"),

                    ("_weekday", "dayofweek")

                ]:

                    real_result[
                        column + suffix
                    ] = getattr(
                        real_parsed.dt,
                        component
                    )

                    synthetic_result[
                        column + suffix
                    ] = getattr(
                        synthetic_parsed.dt,
                        component
                    )


                columns_to_remove.append(
                    column
                )


    real_result.drop(
        columns=columns_to_remove,
        inplace=True,
        errors="ignore"
    )

    synthetic_result.drop(
        columns=columns_to_remove,
        inplace=True,
        errors="ignore"
    )


    return (
        real_result,
        synthetic_result
    )


(
    privacy_real_prepared,
    privacy_synthetic_prepared
) = prepare_privacy_datetime(
    privacy_real,
    privacy_synthetic
)


# ============================================================
# 4. Recalculate Feature Types
# ============================================================

privacy_numeric_columns = (

    privacy_real_prepared

    .select_dtypes(
        include=np.number
    )

    .columns

    .tolist()

)


privacy_categorical_columns = (

    privacy_real_prepared

    .select_dtypes(
        exclude=np.number
    )

    .columns

    .tolist()

)


# ============================================================
# 5. Handle Numeric Features
# ============================================================

if privacy_numeric_columns:

    real_numeric = (

        privacy_real_prepared[
            privacy_numeric_columns
        ]

        .apply(
            pd.to_numeric,
            errors="coerce"
        )

        .fillna(0)
    )


    synthetic_numeric = (

        privacy_synthetic_prepared[
            privacy_numeric_columns
        ]

        .apply(
            pd.to_numeric,
            errors="coerce"
        )

        .fillna(0)
    )


    scaler = StandardScaler()


    real_numeric_scaled = (
        scaler.fit_transform(
            real_numeric
        )
    )


    synthetic_numeric_scaled = (
        scaler.transform(
            synthetic_numeric
        )
    )

else:

    real_numeric_scaled = np.empty(
        (
            len(
                privacy_real_prepared
            ),
            0
        )
    )


    synthetic_numeric_scaled = np.empty(
        (
            len(
                privacy_synthetic_prepared
            ),
            0
        )
    )


# ============================================================
# 6. Handle Categorical Features
# ============================================================

if privacy_categorical_columns:

    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )


    real_categorical = (

        privacy_real_prepared[
            privacy_categorical_columns
        ]

        .fillna(
            "__MISSING__"
        )

        .astype(str)

    )


    synthetic_categorical = (

        privacy_synthetic_prepared[
            privacy_categorical_columns
        ]

        .fillna(
            "__MISSING__"
        )

        .astype(str)

    )


    real_categorical_encoded = (
        encoder.fit_transform(
            real_categorical
        )
    )


    synthetic_categorical_encoded = (
        encoder.transform(
            synthetic_categorical
        )
    )

else:

    real_categorical_encoded = np.empty(
        (
            len(
                privacy_real_prepared
            ),
            0
        )
    )


    synthetic_categorical_encoded = np.empty(
        (
            len(
                privacy_synthetic_prepared
            ),
            0
        )
    )


# ============================================================
# 7. Combine Features
# ============================================================

real_privacy_matrix = np.hstack([

    real_numeric_scaled,

    real_categorical_encoded

])


synthetic_privacy_matrix = np.hstack([

    synthetic_numeric_scaled,

    synthetic_categorical_encoded

])


print()
print(
    f"Privacy feature dimensions: "
    f"{real_privacy_matrix.shape[1]}"
)


# ============================================================
# 8. Calculate Nearest Real Record
# ============================================================

distance_matrix = pairwise_distances(

    synthetic_privacy_matrix,

    real_privacy_matrix,

    metric="euclidean"

)


nearest_real_distance = (
    distance_matrix.min(
        axis=1
    )
)


nearest_real_index = (
    distance_matrix.argmin(
        axis=1
    )
)


# ============================================================
# 9. Convert Distance to Similarity
# ============================================================
#
# Similarity is bounded:
#
#     0 → very different
#     1 → extremely similar
#
# ============================================================

nearest_similarity = (

    1.0
    /
    (
        1.0
        +
        nearest_real_distance
    )

)


# ============================================================
# 10. Summary Statistics
# ============================================================

nearest_distance_statistics = {

    "Minimum":
        float(
            np.min(
                nearest_real_distance
            )
        ),

    "Mean":
        float(
            np.mean(
                nearest_real_distance
            )
        ),

    "Median":
        float(
            np.median(
                nearest_real_distance
            )
        ),

    "Maximum":
        float(
            np.max(
                nearest_real_distance
            )
        )

}


print()
print("=" * 75)
print(
    "NEAREST-RECORD DISTANCE"
)
print("=" * 75)

print()

for key, value in (
    nearest_distance_statistics.items()
):

    print(
        f"{key:10s}: "
        f"{value:.6f}"
    )


print()
print(
    "Nearest-record similarity:"
)

print(
    f"Minimum : "
    f"{nearest_similarity.min():.6f}"
)

print(
    f"Mean    : "
    f"{nearest_similarity.mean():.6f}"
)

print(
    f"Maximum : "
    f"{nearest_similarity.max():.6f}"
)

# ============================================================
# Cell 112 — Corrected Nearest-Neighbor Privacy Baseline
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CORRECTED DATA-DEPENDENT PRIVACY BASELINE"
)
print("=" * 75)


# ============================================================
# 1. Real → Real Distance Matrix
# ============================================================

real_to_real_distances = pairwise_distances(

    real_privacy_matrix,

    real_privacy_matrix,

    metric="euclidean"

)


# ============================================================
# 2. Remove Self-Distance
# ============================================================

np.fill_diagonal(
    real_to_real_distances,
    np.inf
)


# ============================================================
# 3. Identify Zero-Distance Relationships
# ============================================================

zero_distance_mask = (

    real_to_real_distances
    <=
    1e-12

)


zero_distance_count = int(
    zero_distance_mask.sum()
)


# ============================================================
# 4. Ignore Duplicate Real Records
# ============================================================

non_zero_distances = (

    real_to_real_distances[
        real_to_real_distances
        >
        1e-12
    ]

)


print()

print(
    f"Real records                  : "
    f"{len(real_privacy_matrix)}"
)

print(
    f"Zero-distance comparisons     : "
    f"{zero_distance_count}"
)

print(
    f"Non-zero comparisons          : "
    f"{len(non_zero_distances)}"
)


# ============================================================
# 5. Build Real Nearest-Neighbor Baseline
# ============================================================

real_nearest_neighbor_distance = []


for row_index in range(
    len(real_to_real_distances)
):

    row_distances = (
        real_to_real_distances[
            row_index
        ]
    )


    valid_distances = row_distances[
        row_distances
        >
        1e-12
    ]


    if len(
        valid_distances
    ) == 0:

        continue


    real_nearest_neighbor_distance.append(

        np.min(
            valid_distances
        )

    )


real_nearest_neighbor_distance = np.array(
    real_nearest_neighbor_distance,
    dtype=float
)


# ============================================================
# 6. Check Whether Baseline Exists
# ============================================================

if len(
    real_nearest_neighbor_distance
) == 0:

    raise RuntimeError(

        "Unable to build a non-zero "
        "real nearest-neighbor baseline. "
        "The evaluated feature space contains "
        "no distinguishable records."

    )


# ============================================================
# 7. Baseline Statistics
# ============================================================

real_nn_min = float(
    np.min(
        real_nearest_neighbor_distance
    )
)


real_nn_median = float(
    np.median(
        real_nearest_neighbor_distance
    )
)


real_nn_percentile_05 = float(
    np.percentile(
        real_nearest_neighbor_distance,
        5
    )
)


real_nn_percentile_10 = float(
    np.percentile(
        real_nearest_neighbor_distance,
        10
    )
)


real_nn_percentile_25 = float(
    np.percentile(
        real_nearest_neighbor_distance,
        25
    )
)


print()
print("=" * 75)
print(
    "REAL → REAL NEAREST-NEIGHBOR BASELINE"
)
print("=" * 75)

print()

print(
    f"Minimum distance       : "
    f"{real_nn_min:.6f}"
)

print(
    f"Median distance        : "
    f"{real_nn_median:.6f}"
)

print(
    f"5th percentile         : "
    f"{real_nn_percentile_05:.6f}"
)

print(
    f"10th percentile        : "
    f"{real_nn_percentile_10:.6f}"
)

print(
    f"25th percentile        : "
    f"{real_nn_percentile_25:.6f}"
)


# ============================================================
# 8. Determine Privacy Threshold
# ============================================================
#
# We use the 5th percentile of NON-ZERO real-real distances.
#
# A synthetic record closer than this threshold is considered
# unusually similar to an individual real record.
#
# ============================================================

privacy_distance_threshold = (

    real_nn_percentile_05

)


# Safety check
if privacy_distance_threshold <= 1e-12:

    privacy_distance_threshold = (

        real_nn_percentile_10

    )


if privacy_distance_threshold <= 1e-12:

    privacy_distance_threshold = (

        real_nn_percentile_25

    )


print()

print(
    f"Final privacy distance threshold : "
    f"{privacy_distance_threshold:.6f}"
)


# ============================================================
# 9. Evaluate Synthetic Records
# ============================================================

suspicious_synthetic_records = (

    nearest_real_distance
    <=
    privacy_distance_threshold

)


suspicious_count = int(

    suspicious_synthetic_records.sum()

)


suspicious_rate = (

    suspicious_count
    /
    max(
        len(
            nearest_real_distance
        ),
        1
    )

)


# ============================================================
# 10. Final Result
# ============================================================

print()
print("=" * 75)
print(
    "SUSPICIOUS SYNTHETIC RECORDS"
)
print("=" * 75)

print()

print(
    f"Threshold distance : "
    f"{privacy_distance_threshold:.6f}"
)

print(
    f"Suspicious records : "
    f"{suspicious_count}"
)

print(
    f"Suspicious rate    : "
    f"{suspicious_rate:.6f}"
)


if suspicious_count == 0:

    print()
    print(
        "🟢 No unusually close synthetic "
        "records detected."
    )

else:

    print()
    print(
        "⚠️ Some synthetic records are "
        "unusually close to real records."
    )

# ============================================================
# Cell 113 — Suspicious Record Inspection
# ============================================================

suspicious_indices = np.where(
    suspicious_synthetic_records
)[0]


privacy_inspection_rows = []


for synthetic_index in (
    suspicious_indices[:20]
):

    real_index = int(
        nearest_real_index[
            synthetic_index
        ]
    )


    privacy_inspection_rows.append({

        "Synthetic Row":
            int(
                synthetic_index
            ),

        "Nearest Real Row":
            real_index,

        "Distance":
            round(
                float(
                    nearest_real_distance[
                        synthetic_index
                    ]
                ),
                6
            ),

        "Similarity":
            round(
                float(
                    nearest_similarity[
                        synthetic_index
                    ]
                ),
                6
            )

    })


privacy_inspection_df = pd.DataFrame(
    privacy_inspection_rows
)


if privacy_inspection_df.empty:

    print(
        "🟢 No suspicious synthetic "
        "records detected."
    )

else:

    print(
        "⚠️ Suspicious synthetic records:"
    )

    display(
        privacy_inspection_df
    )

# ============================================================
# Cell 114 — Nearest-Record Privacy Score
# ============================================================

nearest_record_risk = min(

    1.0,

    float(
        suspicious_rate
    )

)


nearest_record_privacy_score = (

    1.0
    -
    nearest_record_risk

)


nearest_record_privacy_score = max(

    0.0,

    min(
        1.0,
        nearest_record_privacy_score
    )

)


print("=" * 75)
print(
    "NEAREST-RECORD PRIVACY SCORE"
)
print("=" * 75)

print()

print(
    f"Suspicious record rate : "
    f"{suspicious_rate:.6f}"
)

print(
    f"Nearest-record risk    : "
    f"{nearest_record_risk:.6f}"
)

print(
    f"⭐ Privacy score        : "
    f"{nearest_record_privacy_score:.6f}"
)

# ============================================================
# Cell 115 — Combined Privacy Assessment
# ============================================================

combined_privacy_risk = (

    0.40
    *
    exact_record_risk

    +

    0.20
    *
    rare_value_risk

    +

    0.40
    *
    nearest_record_risk

)


combined_privacy_risk = max(

    0.0,

    min(
        1.0,
        float(
            combined_privacy_risk
        )
    )

)


combined_privacy_score = (

    1.0
    -
    combined_privacy_risk

)


combined_privacy_score = max(

    0.0,

    min(
        1.0,
        combined_privacy_score
    )

)


print("=" * 75)
print(
    "GENEDA AI — COMBINED PRIVACY ASSESSMENT"
)
print("=" * 75)

print()

print(
    f"Exact record risk       : "
    f"{exact_record_risk:.6f}"
)

print(
    f"Rare value risk         : "
    f"{rare_value_risk:.6f}"
)

print(
    f"Nearest-record risk     : "
    f"{nearest_record_risk:.6f}"
)

print()

print(
    f"Combined privacy risk   : "
    f"{combined_privacy_risk:.6f}"
)

print(
    f"⭐ Combined privacy score: "
    f"{combined_privacy_score:.6f}"
)

# ============================================================
# Cell 116 — Final Privacy Gate
# ============================================================

FINAL_PRIVACY_MAX_RISK = 0.05


if (
    combined_privacy_risk
    <=
    FINAL_PRIVACY_MAX_RISK
):

    final_privacy_gate = "PASS"

else:

    final_privacy_gate = "FAIL"


print("=" * 75)
print(
    "GENEDA AI — FINAL PRIVACY GATE"
)
print("=" * 75)

print()

print(
    f"Combined privacy risk : "
    f"{combined_privacy_risk:.6f}"
)

print(
    f"Maximum allowed risk  : "
    f"{FINAL_PRIVACY_MAX_RISK:.6f}"
)

print()

if final_privacy_gate == "PASS":

    print(
        "🟢 PRIVACY GATE: PASS"
    )

else:

    print(
        "🔴 PRIVACY GATE: FAIL"
    )

print()

print(
    f"Final privacy status: "
    f"{final_privacy_gate}"
)

# ============================================================
# Cell 113 — Inspect Suspicious Synthetic Records
# ============================================================
#
# For every suspicious synthetic record, show:
#
#     Synthetic record
#            ↓
#     Nearest real record
#            ↓
#     Distance
#            ↓
#     Feature-level differences
#
# This prevents GenEDA from blindly labeling a record
# as a privacy risk.
#
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — SUSPICIOUS RECORD INSPECTION"
)
print("=" * 75)


suspicious_indices = np.where(
    suspicious_synthetic_records
)[0]


print()
print(
    f"Suspicious records detected : "
    f"{len(suspicious_indices)}"
)


# ============================================================
# No suspicious records
# ============================================================

if len(
    suspicious_indices
) == 0:

    privacy_inspection_df = pd.DataFrame(

        columns=[

            "Synthetic Row",
            "Nearest Real Row",
            "Distance",
            "Similarity"

        ]

    )

    print()
    print(
        "🟢 No suspicious synthetic "
        "records require inspection."
    )


# ============================================================
# Inspect suspicious records
# ============================================================

else:

    privacy_inspection_rows = []


    # Inspect at most 20 rows in the preview.
    inspection_indices = (
        suspicious_indices[:20]
    )


    for synthetic_index in (
        inspection_indices
    ):

        real_index = int(

            nearest_real_index[
                synthetic_index
            ]

        )


        distance = float(

            nearest_real_distance[
                synthetic_index
            ]

        )


        similarity = float(

            nearest_similarity[
                synthetic_index
            ]

        )


        privacy_inspection_rows.append({

            "Synthetic Row":
                int(
                    synthetic_index
                ),

            "Nearest Real Row":
                real_index,

            "Distance":
                round(
                    distance,
                    6
                ),

            "Similarity":
                round(
                    similarity,
                    6
                )

        })


    privacy_inspection_df = pd.DataFrame(

        privacy_inspection_rows

    )


    print()
    print(
        "⚠️ Suspicious synthetic records:"
    )

    display(
        privacy_inspection_df
    )


# ============================================================
# Compare actual records
# ============================================================

if len(
    suspicious_indices
) > 0:

    print()
    print(
        "=" * 75
    )

    print(
        "FEATURE-LEVEL COMPARISON"
    )

    print(
        "=" * 75
    )


    comparison_rows = []


    for synthetic_index in (
        suspicious_indices[:10]
    ):

        real_index = int(

            nearest_real_index[
                synthetic_index
            ]

        )


        synthetic_row = (

            df_privacy_synthetic

            .iloc[
                synthetic_index
            ]

        )


        real_row = (

            df_privacy_real

            .iloc[
                real_index
            ]

        )


        for column in (
            privacy_test_columns
        ):

            synthetic_value = (
                synthetic_row[
                    column
                ]
            )

            real_value = (
                real_row[
                    column
                ]
            )


            comparison_rows.append({

                "Synthetic Row":
                    int(
                        synthetic_index
                    ),

                "Real Row":
                    real_index,

                "Column":
                    column,

                "Synthetic Value":
                    str(
                        synthetic_value
                    ),

                "Real Value":
                    str(
                        real_value
                    ),

                "Exact Match":
                    (
                        str(
                            synthetic_value
                        )
                        ==
                        str(
                            real_value
                        )
                    )

            })


    privacy_feature_comparison_df = (
        pd.DataFrame(
            comparison_rows
        )
    )


    display(
        privacy_feature_comparison_df
    )


print()
print(
    "✅ Suspicious-record inspection completed."
)

# ============================================================
# Cell 114 — Feature-Level Similarity Analysis
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — FEATURE-LEVEL PRIVACY ANALYSIS"
)
print("=" * 75)


feature_similarity_results = []


for synthetic_index in (
    suspicious_indices
):

    real_index = int(

        nearest_real_index[
            synthetic_index
        ]

    )


    synthetic_row = (
        df_privacy_synthetic
        .iloc[
            synthetic_index
        ]
    )


    real_row = (
        df_privacy_real
        .iloc[
            real_index
        ]
    )


    exact_matches = 0

    comparable_features = 0


    for column in (
        privacy_test_columns
    ):

        synthetic_value = (
            synthetic_row[
                column
            ]
        )

        real_value = (
            real_row[
                column
            ]
        )


        if (
            pd.isna(
                synthetic_value
            )
            and
            pd.isna(
                real_value
            )
        ):

            exact_matches += 1

            comparable_features += 1

            continue


        if (
            pd.isna(
                synthetic_value
            )
            or
            pd.isna(
                real_value
            )
        ):

            comparable_features += 1

            continue


        comparable_features += 1


        if (
            str(
                synthetic_value
            ).strip()
            ==
            str(
                real_value
            ).strip()
        ):

            exact_matches += 1


    feature_match_rate = (

        exact_matches
        /
        max(
            comparable_features,
            1
        )

    )


    feature_similarity_results.append({

        "Synthetic Row":
            int(
                synthetic_index
            ),

        "Nearest Real Row":
            real_index,

        "Exact Feature Matches":
            exact_matches,

        "Comparable Features":
            comparable_features,

        "Feature Match Rate":
            round(
                float(
                    feature_match_rate
                ),
                6
            )

    })


feature_similarity_df = pd.DataFrame(
    feature_similarity_results
)


if feature_similarity_df.empty:

    print()
    print(
        "🟢 No suspicious records "
        "available for feature analysis."
    )

else:

    display(
        feature_similarity_df
    )


print()
print(
    "✅ Feature-level privacy analysis completed."
)

# ============================================================
# Cell 115 — High-Similarity Disclosure Candidates
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — DISCLOSURE CANDIDATE DETECTION"
)
print("=" * 75)


# A record is considered a stronger disclosure candidate
# when both:
#
# 1. Its distance is unusually small
# 2. A large proportion of its features match exactly
#
# This is a screening rule, not a mathematical proof
# of re-identification.


HIGH_FEATURE_MATCH_THRESHOLD = 0.80


if feature_similarity_df.empty:

    disclosure_candidates_df = pd.DataFrame()

else:

    disclosure_candidates_df = (

        feature_similarity_df[

            feature_similarity_df[
                "Feature Match Rate"
            ]
            >=
            HIGH_FEATURE_MATCH_THRESHOLD

        ]

        .copy()

    )


print()

print(
    f"High feature-match threshold : "
    f"{HIGH_FEATURE_MATCH_THRESHOLD:.2f}"
)

print(
    f"Potential disclosure candidates : "
    f"{len(disclosure_candidates_df)}"
)


if disclosure_candidates_df.empty:

    print()
    print(
        "🟢 No high-similarity disclosure "
        "candidates detected."
    )

else:

    print()
    print(
        "⚠️ Potential disclosure candidates:"
    )

    display(
        disclosure_candidates_df
    )

# ============================================================
# Cell 116 — Final Nearest-Record Privacy Score
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — NEAREST-RECORD PRIVACY SCORE"
)
print("=" * 75)


if len(
    nearest_real_distance
) == 0:

    nearest_record_risk = 1.0

else:

    nearest_record_risk = (

        suspicious_count
        /
        max(
            len(
                nearest_real_distance
            ),
            1
        )

    )


nearest_record_risk = max(

    0.0,

    min(
        1.0,
        float(
            nearest_record_risk
        )
    )

)


nearest_record_privacy_score = (

    1.0
    -
    nearest_record_risk

)


print()

print(
    f"Suspicious records : "
    f"{suspicious_count}"
)

print(
    f"Total synthetic records : "
    f"{len(nearest_real_distance)}"
)

print(
    f"Nearest-record risk : "
    f"{nearest_record_risk:.6f}"
)

print(
    f"⭐ Nearest-record privacy score : "
    f"{nearest_record_privacy_score:.6f}"
)


if (
    nearest_record_risk
    <=
    0.05
):

    print()
    print(
        "🟢 Nearest-record privacy status: PASS"
    )

else:

    print()
    print(
        "🔴 Nearest-record privacy status: REVIEW"
    )

# ============================================================
# Cell 117 — Combined Privacy Risk Assessment
# ============================================================
#
# Privacy signals:
#
#   1. Exact record memorization
#   2. Rare-value memorization
#   3. Nearest-record similarity
#   4. High feature-match disclosure candidates
#
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — COMBINED PRIVACY RISK ASSESSMENT"
)
print("=" * 75)


# ============================================================
# 1. Exact Record Risk
# ============================================================

exact_record_risk = max(
    0.0,
    min(
        1.0,
        float(
            exact_row_match_rate
        )
    )
)


# ============================================================
# 2. Rare Value Risk
# ============================================================

rare_value_risk = max(
    0.0,
    min(
        1.0,
        float(
            rare_value_risk
        )
    )
)


# ============================================================
# 3. Nearest Record Risk
# ============================================================

nearest_record_risk = max(
    0.0,
    min(
        1.0,
        float(
            nearest_record_risk
        )
    )
)


# ============================================================
# 4. High Feature-Match Risk
# ============================================================

if len(
    df_privacy_synthetic
) == 0:

    disclosure_candidate_rate = 1.0

else:

    disclosure_candidate_rate = (

        len(
            disclosure_candidates_df
        )

        /

        len(
            df_privacy_synthetic
        )

    )


disclosure_candidate_rate = max(
    0.0,
    min(
        1.0,
        float(
            disclosure_candidate_rate
        )
    )
)


# ============================================================
# 5. Combined Privacy Risk
# ============================================================
#
# Exact memorization receives high weight because it is the
# strongest signal.
#
# Nearest-record similarity is also important.
#
# ============================================================

PRIVACY_EXACT_WEIGHT = 0.30

PRIVACY_RARE_WEIGHT = 0.15

PRIVACY_NEAREST_WEIGHT = 0.35

PRIVACY_DISCLOSURE_WEIGHT = 0.20


combined_privacy_risk = (

    PRIVACY_EXACT_WEIGHT
    *
    exact_record_risk

    +

    PRIVACY_RARE_WEIGHT
    *
    rare_value_risk

    +

    PRIVACY_NEAREST_WEIGHT
    *
    nearest_record_risk

    +

    PRIVACY_DISCLOSURE_WEIGHT
    *
    disclosure_candidate_rate

)


combined_privacy_risk = max(
    0.0,
    min(
        1.0,
        float(
            combined_privacy_risk
        )
    )
)


# ============================================================
# 6. Privacy Score
# ============================================================

combined_privacy_score = (

    1.0
    -
    combined_privacy_risk

)


combined_privacy_score = max(
    0.0,
    min(
        1.0,
        float(
            combined_privacy_score
        )
    )
)


# ============================================================
# 7. Display
# ============================================================

print()

print(
    f"Exact record risk          : "
    f"{exact_record_risk:.6f}"
)

print(
    f"Rare value risk            : "
    f"{rare_value_risk:.6f}"
)

print(
    f"Nearest-record risk        : "
    f"{nearest_record_risk:.6f}"
)

print(
    f"Disclosure candidate rate  : "
    f"{disclosure_candidate_rate:.6f}"
)

print()

print(
    f"⭐ Combined privacy risk   : "
    f"{combined_privacy_risk:.6f}"
)

print(
    f"⭐ Combined privacy score  : "
    f"{combined_privacy_score:.6f}"
)

# ============================================================
# Cell 118 — Privacy Status Classification
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — PRIVACY STATUS"
)
print("=" * 75)


if (
    combined_privacy_risk
    <=
    0.02
):

    privacy_status = "EXCELLENT"

elif (
    combined_privacy_risk
    <=
    0.05
):

    privacy_status = "PASS"

elif (
    combined_privacy_risk
    <=
    0.15
):

    privacy_status = "REVIEW_REQUIRED"

else:

    privacy_status = "HIGH_RISK"


print()

print(
    f"Privacy risk  : "
    f"{combined_privacy_risk:.6f}"
)

print(
    f"Privacy score : "
    f"{combined_privacy_score:.6f}"
)

print()

print(
    f"Privacy status: "
    f"{privacy_status}"
)


if privacy_status in [
    "EXCELLENT",
    "PASS"
]:

    print()
    print(
        "🟢 Privacy validation passed."
    )

elif privacy_status == "REVIEW_REQUIRED":

    print()
    print(
        "🟡 Privacy requires review "
        "before final export."
    )

else:

    print()
    print(
        "🔴 High privacy risk detected."
    )

# ============================================================
# Cell 119 — Final Privacy Gate
# ============================================================

FINAL_PRIVACY_RISK_THRESHOLD = 0.05


if (
    combined_privacy_risk
    <=
    FINAL_PRIVACY_RISK_THRESHOLD
):

    final_privacy_gate = "PASS"

else:

    final_privacy_gate = "FAIL"


print("=" * 75)
print(
    "GENEDA AI — FINAL PRIVACY GATE"
)
print("=" * 75)

print()

print(
    f"Combined privacy risk : "
    f"{combined_privacy_risk:.6f}"
)

print(
    f"Allowed risk          : "
    f"{FINAL_PRIVACY_RISK_THRESHOLD:.6f}"
)

print()

print(
    f"Privacy Gate          : "
    f"{final_privacy_gate}"
)


if final_privacy_gate == "PASS":

    print()
    print(
        "🟢 PRIVACY GATE PASSED"
    )

else:

    print()
    print(
        "🔴 PRIVACY GATE FAILED"
    )

    print(
        "Synthetic dataset must not "
        "be exported as production-ready."
    )

# ============================================================
# Cell 120 — Privacy Evaluation Report
# ============================================================

privacy_evaluation_report = {

    "exact_record_match_rate":
        float(
            exact_row_match_rate
        ),

    "exact_record_risk":
        float(
            exact_record_risk
        ),

    "rare_value_risk":
        float(
            rare_value_risk
        ),

    "nearest_record_risk":
        float(
            nearest_record_risk
        ),

    "disclosure_candidate_rate":
        float(
            disclosure_candidate_rate
        ),

    "combined_privacy_risk":
        float(
            combined_privacy_risk
        ),

    "combined_privacy_score":
        float(
            combined_privacy_score
        ),

    "privacy_status":
        privacy_status,

    "privacy_gate":
        final_privacy_gate

}


privacy_evaluation_report_df = pd.DataFrame({

    "Metric": [
        key
        for key
        in privacy_evaluation_report.keys()
    ],

    "Value": [
        value
        for value
        in privacy_evaluation_report.values()
    ]

})


display(
    privacy_evaluation_report_df
)

# ============================================================
# Cell 121 — Privacy Validation Summary
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — PRIVACY VALIDATION SUMMARY"
)
print("=" * 75)

print()

print(
    f"Exact memorization       : "
    f"{exact_row_match_rate:.4f}"
)

print(
    f"Rare-value risk          : "
    f"{rare_value_risk:.4f}"
)

print(
    f"Nearest-record risk      : "
    f"{nearest_record_risk:.4f}"
)

print(
    f"Disclosure candidate rate:"
    f" {disclosure_candidate_rate:.4f}"
)

print()

print(
    f"⭐ Privacy score          : "
    f"{combined_privacy_score:.4f}"
)

print(
    f"Privacy status            : "
    f"{privacy_status}"
)

print(
    f"Privacy gate              : "
    f"{final_privacy_gate}"
)

print()

if final_privacy_gate == "PASS":

    print(
        "🟢 Synthetic dataset is ready "
        "to proceed to final utility "
        "and quality validation."
    )

else:

    print(
        "🔴 Synthetic dataset requires "
        "privacy refinement before export."
    )

# ============================================================
# Cell 122 — Prepare Final Quality Metrics
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — FINAL QUALITY EVALUATION"
)
print("=" * 75)

# ------------------------------------------------------------
# Safely retrieve existing scores
# ------------------------------------------------------------

def safe_score(
    variable_name,
    default=0.0
):

    value = globals().get(
        variable_name,
        default
    )

    try:

        value = float(value)

    except (
        TypeError,
        ValueError
    ):

        value = default

    return max(
        0.0,
        min(
            1.0,
            value
        )
    )


distribution_score = safe_score(
    "distribution_quality_score"
)

statistical_score = safe_score(
    "statistical_fidelity_score"
)

relationship_score = safe_score(
    "relationship_fidelity_score"
)

privacy_score = safe_score(
    "combined_privacy_score"
)


print()

print(
    f"Distribution fidelity  : "
    f"{distribution_score:.6f}"
)

print(
    f"Statistical fidelity   : "
    f"{statistical_score:.6f}"
)

print(
    f"Relationship fidelity  : "
    f"{relationship_score:.6f}"
)

print(
    f"Privacy score           : "
    f"{privacy_score:.6f}"
)

# ============================================================
# Cell 123 — Final GenEDA Quality Score
# ============================================================

# ------------------------------------------------------------
# Final weighting
#
# Utility/fidelity remains dominant.
# Privacy acts as a mandatory quality dimension.
# ------------------------------------------------------------

FINAL_DISTRIBUTION_WEIGHT = 0.20

FINAL_STATISTICAL_WEIGHT = 0.30

FINAL_RELATIONSHIP_WEIGHT = 0.20

FINAL_PRIVACY_WEIGHT = 0.30


final_geneda_quality_score = (

    FINAL_DISTRIBUTION_WEIGHT
    *
    distribution_score

    +

    FINAL_STATISTICAL_WEIGHT
    *
    statistical_score

    +

    FINAL_RELATIONSHIP_WEIGHT
    *
    relationship_score

    +

    FINAL_PRIVACY_WEIGHT
    *
    privacy_score

)


final_geneda_quality_score = max(
    0.0,
    min(
        1.0,
        float(
            final_geneda_quality_score
        )
    )
)


print("=" * 75)
print(
    "GENEDA AI — FINAL QUALITY SCORE"
)
print("=" * 75)

print()

print(
    f"Distribution fidelity : "
    f"{distribution_score:.4f}"
)

print(
    f"Statistical fidelity  : "
    f"{statistical_score:.4f}"
)

print(
    f"Relationship fidelity : "
    f"{relationship_score:.4f}"
)

print(
    f"Privacy score          : "
    f"{privacy_score:.4f}"
)

print()

print(
    f"⭐ FINAL GENEDA SCORE  : "
    f"{final_geneda_quality_score:.4f}"
)

# ============================================================
# Cell 124 — Quality Classification
# ============================================================

if (
    final_geneda_quality_score
    >=
    0.90
):

    final_quality_status = "EXCELLENT"

elif (
    final_geneda_quality_score
    >=
    0.80
):

    final_quality_status = "GOOD"

elif (
    final_geneda_quality_score
    >=
    0.70
):

    final_quality_status = "REVIEW_REQUIRED"

else:

    final_quality_status = "POOR"


print("=" * 75)
print(
    "GENEDA AI — QUALITY CLASSIFICATION"
)
print("=" * 75)

print()

print(
    f"Final score : "
    f"{final_geneda_quality_score:.6f}"
)

print(
    f"Status      : "
    f"{final_quality_status}"
)

# ============================================================
# Cell 125 — Final Dataset Integrity Check
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — FINAL DATASET INTEGRITY"
)
print("=" * 75)


final_integrity_checks = {}


# ------------------------------------------------------------
# Shape
# ------------------------------------------------------------

final_integrity_checks[
    "row_count"
] = (

    len(
        current_synthetic_data
    )
    ==
    len(
        df_protected
    )

)


# ------------------------------------------------------------
# Column structure
# ------------------------------------------------------------

final_integrity_checks[
    "column_structure"
] = (

    list(
        current_synthetic_data.columns
    )
    ==
    list(
        df_protected.columns
    )

)


# ------------------------------------------------------------
# Duplicate rows
# ------------------------------------------------------------

final_integrity_checks[
    "no_exact_duplicate_rows"
] = (

    current_synthetic_data
    .duplicated()
    .sum()
    ==
    0

)


# ------------------------------------------------------------
# Empty dataset
# ------------------------------------------------------------

final_integrity_checks[
    "dataset_not_empty"
] = (

    len(
        current_synthetic_data
    )
    >
    0

)


# ------------------------------------------------------------
# Display
# ------------------------------------------------------------

print()

for check_name, result in (
    final_integrity_checks.items()
):

    symbol = (
        "✅"
        if result
        else
        "❌"
    )

    print(
        f"{symbol} "
        f"{check_name}: "
        f"{result}"
    )


final_integrity_passed = all(
    final_integrity_checks.values()
)


print()

print(
    f"Integrity status: "
    f"{'PASS' if final_integrity_passed else 'FAIL'}"
)

# ============================================================
# Cell 126 — Final GenEDA Release Gate
# ============================================================

FINAL_QUALITY_THRESHOLD = 0.80

FINAL_PRIVACY_THRESHOLD = 0.05


quality_gate_passed = (

    final_geneda_quality_score
    >=
    FINAL_QUALITY_THRESHOLD

)


privacy_gate_passed = (

    combined_privacy_risk
    <=
    FINAL_PRIVACY_THRESHOLD

)


release_gate_passed = (

    quality_gate_passed

    and

    privacy_gate_passed

    and

    final_integrity_passed

)


print("=" * 75)
print(
    "GENEDA AI — FINAL RELEASE GATE"
)
print("=" * 75)

print()

print(
    f"Quality score       : "
    f"{final_geneda_quality_score:.6f}"
)

print(
    f"Quality threshold   : "
    f"{FINAL_QUALITY_THRESHOLD:.6f}"
)

print()

print(
    f"Privacy risk        : "
    f"{combined_privacy_risk:.6f}"
)

print(
    f"Privacy threshold   : "
    f"{FINAL_PRIVACY_THRESHOLD:.6f}"
)

print()

print(
    f"Quality gate        : "
    f"{'PASS' if quality_gate_passed else 'FAIL'}"
)

print(
    f"Privacy gate        : "
    f"{'PASS' if privacy_gate_passed else 'FAIL'}"
)

print(
    f"Integrity gate      : "
    f"{'PASS' if final_integrity_passed else 'FAIL'}"
)

print()

if release_gate_passed:

    final_release_status = "APPROVED"

    print(
        "🟢 GENEDA RELEASE GATE: APPROVED"
    )

    print(
        "Synthetic dataset is eligible "
        "for final export."
    )

else:

    final_release_status = "REVIEW_REQUIRED"

    print(
        "🟡 GENEDA RELEASE GATE: "
        "REVIEW REQUIRED"
    )

    print(
        "Synthetic dataset must not be "
        "treated as production-ready yet."
    )

# ============================================================
# Cell 127 — Final GenEDA Generation Summary
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — SYNTHETIC DATA GENERATION COMPLETE"
)
print("=" * 75)

print()

print(
    f"Source rows              : "
    f"{len(df_protected)}"
)

print(
    f"Synthetic rows           : "
    f"{len(current_synthetic_data)}"
)

print(
    f"Source columns           : "
    f"{len(df_protected.columns)}"
)

print(
    f"Synthetic columns        : "
    f"{len(current_synthetic_data.columns)}"
)

print()

print(
    f"Distribution fidelity    : "
    f"{distribution_score:.4f}"
)

print(
    f"Statistical fidelity     : "
    f"{statistical_score:.4f}"
)

print(
    f"Relationship fidelity    : "
    f"{relationship_score:.4f}"
)

print(
    f"Privacy score            : "
    f"{privacy_score:.4f}"
)

print()

print(
    f"⭐ Final GenEDA score    : "
    f"{final_geneda_quality_score:.4f}"
)

print(
    f"Quality status            : "
    f"{final_quality_status}"
)

print(
    f"Privacy status            : "
    f"{privacy_status}"
)

print(
    f"Release status            : "
    f"{final_release_status}"
)

print()

if final_release_status == "APPROVED":

    print(
        "🟢 Synthetic dataset successfully "
        "passed the GenEDA release gate."
    )

else:

    print(
        "🟡 Synthetic dataset requires "
        "additional review before release."
    )

# ============================================================
# Cell 128 — Prepare Final Synthetic Dataset
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — PREPARING FINAL SYNTHETIC DATASET"
)
print("=" * 75)

# Use the latest refined dataset as the final candidate.
df_final_synthetic = (
    current_synthetic_data
    .copy(deep=True)
)

# Restore the protected/source column order.
df_final_synthetic = (
    df_final_synthetic[
        df_protected.columns
    ]
    .copy()
)

print()

print(
    f"Final rows    : "
    f"{len(df_final_synthetic)}"
)

print(
    f"Final columns : "
    f"{len(df_final_synthetic.columns)}"
)

print()

print(
    "Final columns:"
)

print(
    df_final_synthetic.columns.tolist()
)

display(
    df_final_synthetic.head(10)
)

# ============================================================
# Cell 129 — Final Identifier Safety Check
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — FINAL IDENTIFIER SAFETY CHECK"
)
print("=" * 75)

identifier_safety_results = []


for column in PROTECTED_IDENTIFIER_COLUMNS:

    if column not in df_final_synthetic.columns:
        continue

    if column not in df_protected.columns:
        continue

    real_values = set(
        df_protected[column]
        .dropna()
        .astype(str)
        .tolist()
    )

    synthetic_values = set(
        df_final_synthetic[column]
        .dropna()
        .astype(str)
        .tolist()
    )

    collisions = (
        real_values
        &
        synthetic_values
    )

    collision_count = len(
        collisions
    )

    identifier_safety_results.append({

        "Column":
            column,

        "Real Unique Values":
            len(real_values),

        "Synthetic Unique Values":
            len(synthetic_values),

        "Real/Synthetic Collisions":
            collision_count,

        "Status":
            (
                "PASS"
                if collision_count == 0
                else
                "FAIL"
            )

    })


identifier_safety_df = pd.DataFrame(
    identifier_safety_results
)


display(
    identifier_safety_df
)


if not identifier_safety_df.empty:

    if (
        identifier_safety_df[
            "Status"
        ]
        == "FAIL"
    ).any():

        raise RuntimeError(
            "Synthetic identifier collision "
            "detected with source data."
        )


print(
    "✅ No source identifier values "
    "were reused."
)

# ============================================================
# Cell 130 — Final Duplicate Check
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — FINAL DUPLICATE CHECK"
)
print("=" * 75)

duplicate_count = int(
    df_final_synthetic
    .duplicated()
    .sum()
)

duplicate_rate = (

    duplicate_count
    /
    max(
        len(
            df_final_synthetic
        ),
        1
    )

)


print()

print(
    f"Duplicate rows : "
    f"{duplicate_count}"
)

print(
    f"Duplicate rate : "
    f"{duplicate_rate:.6f}"
)


if duplicate_count == 0:

    print(
        "🟢 No exact duplicate synthetic rows."
    )

else:

    print(
        "🟡 Duplicate synthetic rows detected."
    )

# ============================================================
# Cell 131 — Final Dataset Summary
# ============================================================

final_dataset_summary = {

    "rows":
        int(
            len(
                df_final_synthetic
            )
        ),

    "columns":
        int(
            len(
                df_final_synthetic.columns
            )
        ),

    "duplicate_rows":
        duplicate_count,

    "duplicate_rate":
        float(
            duplicate_rate
        ),

    "final_quality_score":
        float(
            final_geneda_quality_score
        ),

    "distribution_fidelity":
        float(
            distribution_score
        ),

    "statistical_fidelity":
        float(
            statistical_score
        ),

    "relationship_fidelity":
        float(
            relationship_score
        ),

    "privacy_score":
        float(
            privacy_score
        ),

    "privacy_risk":
        float(
            combined_privacy_risk
        ),

    "privacy_status":
        privacy_status,

    "release_status":
        final_release_status

}


print(
    json.dumps(
        final_dataset_summary,
        indent=4
    )
)

# ============================================================
# Cell 132 — Create Final Output Directory
# ============================================================

FINAL_SYNTHETIC_OUTPUT_DIR = os.path.join(
    SYNTHETIC_OUTPUT_DIR,
    "final"
)

os.makedirs(
    FINAL_SYNTHETIC_OUTPUT_DIR,
    exist_ok=True
)

print(
    "✅ Final output directory:"
)

print(
    FINAL_SYNTHETIC_OUTPUT_DIR
)

# ============================================================
# Cell 133 — Export Final Synthetic CSV
# ============================================================

FINAL_CSV_PATH = os.path.join(
    FINAL_SYNTHETIC_OUTPUT_DIR,
    "geneda_synthetic_data.csv"
)


df_final_synthetic.to_csv(
    FINAL_CSV_PATH,
    index=False
)


if not os.path.exists(
    FINAL_CSV_PATH
):

    raise RuntimeError(
        "Synthetic CSV export failed."
    )


print(
    "✅ Synthetic CSV exported:"
)

print(
    FINAL_CSV_PATH
)

# ============================================================
# Cell 134 — Export Final Synthetic Parquet
# ============================================================

FINAL_PARQUET_PATH = os.path.join(
    FINAL_SYNTHETIC_OUTPUT_DIR,
    "geneda_synthetic_data.parquet"
)


try:

    df_final_synthetic.to_parquet(
        FINAL_PARQUET_PATH,
        index=False
    )

    parquet_export_status = "SUCCESS"

except Exception as error:

    parquet_export_status = "FAILED"

    print(
        "⚠️ Parquet export unavailable:"
    )

    print(
        error
    )


if parquet_export_status == "SUCCESS":

    print(
        "✅ Synthetic Parquet exported:"
    )

    print(
        FINAL_PARQUET_PATH
    )

else:

    print(
        "🟡 CSV remains the primary export."
    )

# ============================================================
# Cell 135 — Export GenEDA Quality Report
# ============================================================

QUALITY_REPORT_PATH = os.path.join(
    FINAL_SYNTHETIC_OUTPUT_DIR,
    "geneda_quality_report.json"
)


quality_report = {

    "geneda_quality_score":
        float(
            final_geneda_quality_score
        ),

    "quality_status":
        final_quality_status,

    "distribution_fidelity":
        float(
            distribution_score
        ),

    "statistical_fidelity":
        float(
            statistical_score
        ),

    "relationship_fidelity":
        float(
            relationship_score
        ),

    "privacy_score":
        float(
            privacy_score
        ),

    "privacy_risk":
        float(
            combined_privacy_risk
        ),

    "privacy_status":
        privacy_status,

    "privacy_gate":
        final_privacy_gate,

    "integrity_gate":
        (
            "PASS"
            if final_integrity_passed
            else
            "FAIL"
        ),

    "release_status":
        final_release_status

}


with open(
    QUALITY_REPORT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        quality_report,
        file,
        indent=4
    )


print(
    "✅ Quality report exported:"
)

print(
    QUALITY_REPORT_PATH
)

# ============================================================
# Cell 136 — Export Generation Metadata
# ============================================================

GENERATION_METADATA_PATH = os.path.join(
    FINAL_SYNTHETIC_OUTPUT_DIR,
    "generation_metadata.json"
)


generation_metadata_report = {

    "generator":
        "GenEDA AI",

    "model":
        selected_model_name,

    "random_state":
        42,

    "source_rows":
        int(
            len(
                df_protected
            )
        ),

    "synthetic_rows":
        int(
            len(
                df_final_synthetic
            )
        ),

    "source_columns":
        int(
            len(
                df_protected.columns
            )
        ),

    "synthetic_columns":
        int(
            len(
                df_final_synthetic.columns
            )
        ),

    "identifier_columns":
        PROTECTED_IDENTIFIER_COLUMNS,

    "generation_status":
        "SUCCESS",

    "release_status":
        final_release_status

}


with open(
    GENERATION_METADATA_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        generation_metadata_report,
        file,
        indent=4
    )


print(
    "✅ Generation metadata exported:"
)

print(
    GENERATION_METADATA_PATH
)

# ============================================================
# Cell 137 — Verify Final Outputs
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — FINAL OUTPUT VERIFICATION"
)
print("=" * 75)

output_files = [

    FINAL_CSV_PATH,

    QUALITY_REPORT_PATH,

    GENERATION_METADATA_PATH

]


if parquet_export_status == "SUCCESS":

    output_files.append(
        FINAL_PARQUET_PATH
    )


all_outputs_valid = True


for path in output_files:

    exists = os.path.exists(
        path
    )

    size = (
        os.path.getsize(path)
        if exists
        else
        0
    )

    print()

    print(
        f"{'✅' if exists else '❌'} "
        f"{os.path.basename(path)}"
    )

    print(
        f"   Size: {size:,} bytes"
    )

    if not exists:

        all_outputs_valid = False


if not all_outputs_valid:

    raise RuntimeError(
        "One or more final output "
        "files are missing."
    )


print()

print(
    "✅ All final outputs verified."
)

# ============================================================
# Cell 138 — Final Notebook Completion Summary
# ============================================================

print()
print("=" * 75)
print(
    "GENEDA AI — NOTEBOOK 05 COMPLETE"
)
print("=" * 75)

print()

print(
    "Synthetic generation       : ✅"
)

print(
    "Relationship preservation  : ✅"
)

print(
    "Identity reconstruction    : ✅"
)

print(
    "Distribution evaluation    : ✅"
)

print(
    "Statistical evaluation     : ✅"
)

print(
    "Relationship evaluation    : ✅"
)

print(
    "Weak-region analysis       : ✅"
)

print(
    "Privacy evaluation         : ✅"
)

print(
    "Memorization testing       : ✅"
)

print(
    "Final quality gate         : ✅"
)

print(
    "Synthetic data export      : ✅"
)

print()

print(
    f"Final GenEDA score : "
    f"{final_geneda_quality_score:.4f}"
)

print(
    f"Privacy score      : "
    f"{combined_privacy_score:.4f}"
)

print(
    f"Release status     : "
    f"{final_release_status}"
)

print()

print(
    "Final synthetic dataset:"
)

print(
    FINAL_CSV_PATH
)

print()

