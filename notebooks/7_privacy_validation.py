import os
import json
import time
import hashlib

import numpy as np
import pandas as pd

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.compose import ColumnTransformer
from sklearn.metrics import pairwise_distances

print("=" * 75)
print("GENEDA AI — PRIVACY VALIDATION")
print("=" * 75)

# ------------------------------------------------------------
# Validate required datasets
# ------------------------------------------------------------

required_datasets = {
    "df_protected": df_protected,
    "df_synthetic": df_synthetic
}

for name, dataset in required_datasets.items():

    if dataset is None:
        raise ValueError(
            f"{name} is None."
        )

    if dataset.empty:
        raise ValueError(
            f"{name} is empty."
        )

    print(
        f"✅ {name}: "
        f"{dataset.shape[0]} rows × "
        f"{dataset.shape[1]} columns"
    )

# ------------------------------------------------------------
# Ensure schemas match
# ------------------------------------------------------------

if list(df_protected.columns) != list(
    df_synthetic.columns
):

    raise ValueError(
        "Real and synthetic datasets "
        "have different column structures."
    )

print(
    "✅ Dataset schemas match"
)

# ------------------------------------------------------------
# Create independent copies
# ------------------------------------------------------------

df_privacy_real = (
    df_protected.copy(
        deep=True
    )
)

df_privacy_synthetic = (
    df_synthetic.copy(
        deep=True
    )
)

# ------------------------------------------------------------
# Privacy report directory
# ------------------------------------------------------------

PRIVACY_REPORT_DIR = (
    "/content/privacy_reports"
)

os.makedirs(
    PRIVACY_REPORT_DIR,
    exist_ok=True
)

print(
    f"✅ Privacy report directory: "
    f"{PRIVACY_REPORT_DIR}"
)

print()
print(
    "Privacy validation environment ready."
)

# ============================================================
# Cell 2 — Identify Sensitive / Identifier Columns
# ============================================================

# Columns that can directly identify or link to an entity.
IDENTIFIER_COLUMNS_PRIVACY = []

# Columns containing potentially sensitive information.
SENSITIVE_COLUMNS_PRIVACY = []

# ------------------------------------------------------------
# 1. Identifier detection
# ------------------------------------------------------------

for column in df_privacy_real.columns:

    column_lower = column.lower()

    # Explicit identifier patterns
    identifier_keywords = [
        "id",
        "identifier",
        "uuid",
        "passport",
        "pan",
        "aadhaar",
        "ssn",
        "license",
        "phone",
        "mobile",
        "email"
    ]

    if any(
        keyword in column_lower
        for keyword in identifier_keywords
    ):

        IDENTIFIER_COLUMNS_PRIVACY.append(
            column
        )

# ------------------------------------------------------------
# 2. Sensitive semantic fields
# ------------------------------------------------------------

sensitive_keywords = [
    "name",
    "address",
    "phone",
    "mobile",
    "email",
    "dob",
    "birth",
    "gender",
    "religion",
    "income",
    "salary",
    "diagnosis",
    "disease",
    "medical",
    "health",
    "prescription",
    "symptom",
    "blood",
    "insurance",
    "pan",
    "aadhaar",
    "passport",
    "ssn"
]

for column in df_privacy_real.columns:

    column_lower = column.lower()

    if any(
        keyword in column_lower
        for keyword in sensitive_keywords
    ):

        SENSITIVE_COLUMNS_PRIVACY.append(
            column
        )

# ------------------------------------------------------------
# Remove duplicates while preserving order
# ------------------------------------------------------------

IDENTIFIER_COLUMNS_PRIVACY = list(
    dict.fromkeys(
        IDENTIFIER_COLUMNS_PRIVACY
    )
)

SENSITIVE_COLUMNS_PRIVACY = list(
    dict.fromkeys(
        SENSITIVE_COLUMNS_PRIVACY
    )
)

# ------------------------------------------------------------
# Display results
# ------------------------------------------------------------

print("=" * 70)
print("GENEDA AI — PRIVACY COLUMN CLASSIFICATION")
print("=" * 70)

print()

print("Identifier / Linkable Columns:")
if IDENTIFIER_COLUMNS_PRIVACY:

    for column in IDENTIFIER_COLUMNS_PRIVACY:
        print(f"  • {column}")

else:

    print("  None detected")

print()

print("Sensitive Columns:")
if SENSITIVE_COLUMNS_PRIVACY:

    for column in SENSITIVE_COLUMNS_PRIVACY:
        print(f"  • {column}")

else:

    print("  None detected")

print()

print(
    f"Total identifier columns : "
    f"{len(IDENTIFIER_COLUMNS_PRIVACY)}"
)

print(
    f"Total sensitive columns  : "
    f"{len(SENSITIVE_COLUMNS_PRIVACY)}"
)

# ============================================================
# Cell 3 — Presidio PII Detection
# ============================================================

from presidio_analyzer import AnalyzerEngine

# ------------------------------------------------------------
# Initialize Presidio
# ------------------------------------------------------------

privacy_analyzer = AnalyzerEngine()

print("✅ Presidio Analyzer initialized")


# ------------------------------------------------------------
# Function to scan one dataframe
# ------------------------------------------------------------

def scan_dataframe_with_presidio(
    dataframe,
    dataset_name,
    max_rows=1000
):
    """
    Scan dataframe values for PII using Presidio.

    Returns a dataframe containing:
        dataset
        column
        row_index
        entity_type
        detected_value
        confidence
    """

    results = []

    rows_to_scan = min(
        len(dataframe),
        max_rows
    )

    for row_index in range(
        rows_to_scan
    ):

        row = dataframe.iloc[row_index]

        for column in dataframe.columns:

            value = row[column]

            if pd.isna(value):
                continue

            text = str(value).strip()

            if not text:
                continue

            try:

                recognitions = (
                    privacy_analyzer.analyze(
                        text=text,
                        language="en"
                    )
                )

            except Exception as error:

                print(
                    f"⚠️ Presidio error "
                    f"at row={row_index}, "
                    f"column={column}: "
                    f"{error}"
                )

                continue

            for recognition in recognitions:

                detected_value = text[
                    recognition.start:
                    recognition.end
                ]

                results.append({

                    "Dataset":
                        dataset_name,

                    "Row Index":
                        int(row_index),

                    "Column":
                        column,

                    "Entity Type":
                        recognition.entity_type,

                    "Detected Value":
                        detected_value,

                    "Confidence":
                        float(
                            recognition.score
                        )

                })

    return pd.DataFrame(
        results
    )


# ------------------------------------------------------------
# Scan REAL dataset
# ------------------------------------------------------------

presidio_start_real = time.time()

presidio_real_results = (
    scan_dataframe_with_presidio(
        df_privacy_real,
        "REAL",
        max_rows=1000
    )
)

presidio_real_time = (
    time.time()
    -
    presidio_start_real
)

print()
print(
    f"✅ Real dataset scanned "
    f"in {presidio_real_time:.2f} seconds"
)

print(
    f"Real PII detections: "
    f"{len(presidio_real_results)}"
)


# ------------------------------------------------------------
# Scan SYNTHETIC dataset
# ------------------------------------------------------------

presidio_start_synthetic = time.time()

presidio_synthetic_results = (
    scan_dataframe_with_presidio(
        df_privacy_synthetic,
        "SYNTHETIC",
        max_rows=1000
    )
)

presidio_synthetic_time = (
    time.time()
    -
    presidio_start_synthetic
)

print()
print(
    f"✅ Synthetic dataset scanned "
    f"in {presidio_synthetic_time:.2f} seconds"
)

print(
    f"Synthetic PII detections: "
    f"{len(presidio_synthetic_results)}"
)

# ============================================================
# Presidio Scan Results
# ============================================================

print("=" * 70)
print("REAL DATASET — PRESIDIO RESULTS")
print("=" * 70)

if presidio_real_results.empty:

    print("No PII detected.")

else:

    display(
        presidio_real_results.head(50)
    )


print()
print("=" * 70)
print("SYNTHETIC DATASET — PRESIDIO RESULTS")
print("=" * 70)

if presidio_synthetic_results.empty:

    print("No PII detected.")

else:

    display(
        presidio_synthetic_results.head(50)
    )

# ============================================================
# Cell 4 — Presidio Detection Summary
# ============================================================

def build_presidio_summary(
    presidio_results
):
    """
    Summarize Presidio detections by:
    - dataset
    - column
    - entity type
    """

    if presidio_results.empty:

        return pd.DataFrame(
            columns=[
                "Dataset",
                "Column",
                "Entity Type",
                "Detection Count",
                "Average Confidence"
            ]
        )

    summary = (
        presidio_results
        .groupby(
            [
                "Dataset",
                "Column",
                "Entity Type"
            ],
            as_index=False
        )
        .agg(
            Detection_Count=(
                "Detected Value",
                "count"
            ),
            Average_Confidence=(
                "Confidence",
                "mean"
            )
        )
    )

    summary = summary.rename(
        columns={
            "Detection_Count":
                "Detection Count",
            "Average_Confidence":
                "Average Confidence"
        }
    )

    summary[
        "Average Confidence"
    ] = (
        summary[
            "Average Confidence"
        ]
        .round(4)
    )

    return summary


# ------------------------------------------------------------
# Build summary
# ------------------------------------------------------------

presidio_real_summary = (
    build_presidio_summary(
        presidio_real_results
    )
)

presidio_synthetic_summary = (
    build_presidio_summary(
        presidio_synthetic_results
    )
)


# ------------------------------------------------------------
# Display REAL summary
# ------------------------------------------------------------

print("=" * 70)
print("REAL DATA — PRESIDIO SUMMARY")
print("=" * 70)

if presidio_real_summary.empty:

    print(
        "No Presidio detections."
    )

else:

    display(
        presidio_real_summary
    )


# ------------------------------------------------------------
# Display SYNTHETIC summary
# ------------------------------------------------------------

print()
print("=" * 70)
print("SYNTHETIC DATA — PRESIDIO SUMMARY")
print("=" * 70)

if presidio_synthetic_summary.empty:

    print(
        "No Presidio detections."
    )

else:

    display(
        presidio_synthetic_summary
    )

# ============================================================
# Cell 4B — Real vs Synthetic PII Counts
# ============================================================

real_pii_count = len(
    presidio_real_results
)

synthetic_pii_count = len(
    presidio_synthetic_results
)

real_unique_pii_values = (
    presidio_real_results[
        "Detected Value"
    ]
    .astype(str)
    .nunique()
    if not presidio_real_results.empty
    else 0
)

synthetic_unique_pii_values = (
    presidio_synthetic_results[
        "Detected Value"
    ]
    .astype(str)
    .nunique()
    if not presidio_synthetic_results.empty
    else 0
)

presidio_comparison = pd.DataFrame({

    "Metric": [
        "Total PII detections",
        "Unique detected values"
    ],

    "Real": [
        real_pii_count,
        real_unique_pii_values
    ],

    "Synthetic": [
        synthetic_pii_count,
        synthetic_unique_pii_values
    ]

})

display(
    presidio_comparison
)

# ============================================================
# Cell 5 — Exact Value Overlap Detection
# ============================================================

exact_overlap_results = []

for column in df_privacy_real.columns:

    # Convert to strings so that values such as
    # numeric IDs and string IDs can be compared consistently.
    real_values = (
        df_privacy_real[column]
        .dropna()
        .astype(str)
        .str.strip()
    )

    synthetic_values = (
        df_privacy_synthetic[column]
        .dropna()
        .astype(str)
        .str.strip()
    )

    real_unique = set(
        real_values.unique()
    )

    synthetic_unique = set(
        synthetic_values.unique()
    )

    overlapping_values = (
        real_unique
        &
        synthetic_unique
    )

    real_count = len(real_unique)

    overlap_count = len(
        overlapping_values
    )

    if real_count > 0:

        overlap_percentage = (
            overlap_count
            /
            real_count
            *
            100
        )

    else:

        overlap_percentage = 0.0

    exact_overlap_results.append({

        "Column":
            column,

        "Real Unique Values":
            real_count,

        "Synthetic Unique Values":
            len(synthetic_unique),

        "Exact Overlap Count":
            overlap_count,

        "Exact Overlap %":
            round(
                overlap_percentage,
                4
            )

    })


exact_overlap_df = pd.DataFrame(
    exact_overlap_results
)


print("=" * 75)
print("GENEDA AI — EXACT VALUE OVERLAP")
print("=" * 75)

display(
    exact_overlap_df
)

# ============================================================
# Cell 5B — Inspect Exact Overlaps
# ============================================================

exact_overlap_values = {}

for column in df_privacy_real.columns:

    real_values = set(
        df_privacy_real[column]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
    )

    synthetic_values = set(
        df_privacy_synthetic[column]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
    )

    overlap = (
        real_values
        &
        synthetic_values
    )

    exact_overlap_values[
        column
    ] = overlap


for column, values in (
    exact_overlap_values.items()
):

    print()
    print(
        f"Column: {column}"
    )

    if values:

        # IMPORTANT:
        # Do not print real sensitive values
        # directly in production reports.
        print(
            f"⚠️ Exact overlaps detected: "
            f"{len(values)}"
        )

    else:

        print(
            "✅ No exact overlap detected"
        )

# ============================================================
# Cell 5C — Exact Overlap Score
# ============================================================

if exact_overlap_df.empty:

    exact_overlap_privacy_score = 1.0

else:

    overlap_rates = (
        exact_overlap_df[
            "Exact Overlap %"
        ]
        / 100.0
    )

    exact_overlap_privacy_score = max(
        0.0,
        1.0
        -
        float(
            overlap_rates.mean()
        )
    )

print(
    f"Exact-overlap privacy score: "
    f"{exact_overlap_privacy_score:.4f}"
)

# ============================================================
# Cell 6 — Nearest-Neighbor Disclosure Risk
# ============================================================

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances

# ------------------------------------------------------------
# Select columns suitable for distance calculation
# ------------------------------------------------------------

distance_columns = [
    column
    for column in df_privacy_real.columns
    if column not in IDENTIFIER_COLUMNS_PRIVACY
]

print(
    "Columns used for nearest-neighbor analysis:"
)

for column in distance_columns:
    print(f"  • {column}")

if not distance_columns:

    raise ValueError(
        "No non-identifier columns available "
        "for nearest-neighbor analysis."
    )

# ============================================================
# Cell 6B — Encode Real and Synthetic Data
# ============================================================

real_distance_df = (
    df_privacy_real[
        distance_columns
    ].copy()
)

synthetic_distance_df = (
    df_privacy_synthetic[
        distance_columns
    ].copy()
)

# ------------------------------------------------------------
# Separate numerical and categorical columns
# ------------------------------------------------------------

distance_numerical_columns = (
    real_distance_df
    .select_dtypes(
        include=np.number
    )
    .columns
    .tolist()
)

distance_categorical_columns = [
    column
    for column in distance_columns
    if column not in distance_numerical_columns
]

print(
    "Numerical columns:"
)

print(
    distance_numerical_columns
)

print()

print(
    "Categorical columns:"
)

print(
    distance_categorical_columns
)

# ============================================================
# Cell 6C — Feature Encoding
# ============================================================

encoded_real_parts = []
encoded_synthetic_parts = []

# ------------------------------------------------------------
# Numerical features
# ------------------------------------------------------------

if distance_numerical_columns:

    real_numeric = (
        real_distance_df[
            distance_numerical_columns
        ]
        .apply(
            pd.to_numeric,
            errors="coerce"
        )
    )

    synthetic_numeric = (
        synthetic_distance_df[
            distance_numerical_columns
        ]
        .apply(
            pd.to_numeric,
            errors="coerce"
        )
    )

    # Use REAL-data statistics for scaling.
    # This prevents the synthetic data from defining
    # its own reference scale.

    real_medians = (
        real_numeric.median()
    )

    real_numeric = (
        real_numeric.fillna(
            real_medians
        )
    )

    synthetic_numeric = (
        synthetic_numeric.fillna(
            real_medians
        )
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

    encoded_real_parts.append(
        real_numeric_scaled
    )

    encoded_synthetic_parts.append(
        synthetic_numeric_scaled
    )


# ------------------------------------------------------------
# Categorical features
# ------------------------------------------------------------

if distance_categorical_columns:

    real_categorical = (
        real_distance_df[
            distance_categorical_columns
        ]
        .fillna("__MISSING__")
        .astype(str)
    )

    synthetic_categorical = (
        synthetic_distance_df[
            distance_categorical_columns
        ]
        .fillna("__MISSING__")
        .astype(str)
    )

    combined_categorical = pd.concat(
        [
            real_categorical,
            synthetic_categorical
        ],
        axis=0
    )

    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    encoder.fit(
        combined_categorical
    )

    real_categorical_encoded = (
        encoder.transform(
            real_categorical
        )
    )

    synthetic_categorical_encoded = (
        encoder.transform(
            synthetic_categorical
        )
    )

    encoded_real_parts.append(
        real_categorical_encoded
    )

    encoded_synthetic_parts.append(
        synthetic_categorical_encoded
    )


# ------------------------------------------------------------
# Combine encoded features
# ------------------------------------------------------------

if not encoded_real_parts:

    raise ValueError(
        "Could not encode any features."
    )

real_matrix = np.hstack(
    encoded_real_parts
)

synthetic_matrix = np.hstack(
    encoded_synthetic_parts
)

print(
    f"Real matrix shape      : "
    f"{real_matrix.shape}"
)

print(
    f"Synthetic matrix shape : "
    f"{synthetic_matrix.shape}"
)

print(
    "✅ Distance representation created"
)

# ============================================================
# Cell 6D — Synthetic → Nearest Real Distance
# ============================================================

distance_matrix = pairwise_distances(
    synthetic_matrix,
    real_matrix,
    metric="euclidean"
)

nearest_real_indices = (
    np.argmin(
        distance_matrix,
        axis=1
    )
)

nearest_real_distances = (
    np.min(
        distance_matrix,
        axis=1
    )
)

nearest_neighbor_results = pd.DataFrame({

    "Synthetic Row":
        np.arange(
            len(
                nearest_real_indices
            )
        ),

    "Nearest Real Row":
        nearest_real_indices,

    "Distance":
        nearest_real_distances

})

print(
    "✅ Nearest real record identified "
    "for every synthetic record"
)

display(
    nearest_neighbor_results.head(10)
)

# ============================================================
# Cell 6E — Nearest-Neighbor Statistics
# ============================================================

nearest_distances = (
    nearest_neighbor_results[
        "Distance"
    ]
)

nn_statistics = {

    "minimum_distance":
        float(
            nearest_distances.min()
        ),

    "maximum_distance":
        float(
            nearest_distances.max()
        ),

    "mean_distance":
        float(
            nearest_distances.mean()
        ),

    "median_distance":
        float(
            nearest_distances.median()
        ),

    "std_distance":
        float(
            nearest_distances.std()
        ),

    "q01_distance":
        float(
            nearest_distances.quantile(
                0.01
            )
        ),

    "q05_distance":
        float(
            nearest_distances.quantile(
                0.05
            )
        ),

    "q10_distance":
        float(
            nearest_distances.quantile(
                0.10
            )
        )

}

print("=" * 70)
print(
    "GENEDA AI — NEAREST-NEIGHBOR RISK"
)
print("=" * 70)

for metric, value in (
    nn_statistics.items()
):

    print(
        f"{metric:<22}: "
        f"{value:.6f}"
    )

# ============================================================
# Cell 7 — Data-Dependent Nearest-Neighbor Privacy Baseline
# ============================================================

print("=" * 75)
print("GENEDA AI — DATA-DEPENDENT PRIVACY BASELINE")
print("=" * 75)

# ------------------------------------------------------------
# 1. Synthetic → Nearest Real
# ------------------------------------------------------------

synthetic_to_real_distances = (
    nearest_real_distances.copy()
)

# ------------------------------------------------------------
# 2. Real → Nearest OTHER Real
# ------------------------------------------------------------

# We already have the real feature matrix.
#
# Calculate pairwise distances between real records.

real_to_real_distance_matrix = pairwise_distances(
    real_matrix,
    real_matrix,
    metric="euclidean"
)

# A record's distance to itself is zero.
# We must exclude that value.

np.fill_diagonal(
    real_to_real_distance_matrix,
    np.inf
)

real_to_other_real_distances = (
    np.min(
        real_to_real_distance_matrix,
        axis=1
    )
)

# ------------------------------------------------------------
# 3. Summary statistics
# ------------------------------------------------------------

baseline_results = {

    "Synthetic → Real": {

        "Minimum":
            float(
                np.min(
                    synthetic_to_real_distances
                )
            ),

        "Mean":
            float(
                np.mean(
                    synthetic_to_real_distances
                )
            ),

        "Median":
            float(
                np.median(
                    synthetic_to_real_distances
                )
            ),

        "Q05":
            float(
                np.quantile(
                    synthetic_to_real_distances,
                    0.05
                )
            )

    },

    "Real → Other Real": {

        "Minimum":
            float(
                np.min(
                    real_to_other_real_distances
                )
            ),

        "Mean":
            float(
                np.mean(
                    real_to_other_real_distances
                )
            ),

        "Median":
            float(
                np.median(
                    real_to_other_real_distances
                )
            ),

        "Q05":
            float(
                np.quantile(
                    real_to_other_real_distances,
                    0.05
                )
            )

    }

}

baseline_df = pd.DataFrame(
    baseline_results
).T

display(
    baseline_df
)

# ============================================================
# Cell 7B — Nearest-Neighbor Risk Ratio
# ============================================================

synthetic_mean_distance = (
    np.mean(
        synthetic_to_real_distances
    )
)

real_baseline_mean_distance = (
    np.mean(
        real_to_other_real_distances
    )
)

synthetic_median_distance = (
    np.median(
        synthetic_to_real_distances
    )
)

real_baseline_median_distance = (
    np.median(
        real_to_other_real_distances
    )
)

# ------------------------------------------------------------
# Risk ratio
# ------------------------------------------------------------

mean_distance_ratio = (
    synthetic_mean_distance
    /
    max(
        real_baseline_mean_distance,
        1e-12
    )
)

median_distance_ratio = (
    synthetic_median_distance
    /
    max(
        real_baseline_median_distance,
        1e-12
    )
)

print(
    f"Synthetic → Real mean distance : "
    f"{synthetic_mean_distance:.6f}"
)

print(
    f"Real → Other Real mean distance: "
    f"{real_baseline_mean_distance:.6f}"
)

print()

print(
    f"Mean distance ratio             : "
    f"{mean_distance_ratio:.6f}"
)

print(
    f"Median distance ratio           : "
    f"{median_distance_ratio:.6f}"
)

# ============================================================
# Cell 7C — Suspicious Nearest-Neighbor Matches
# ============================================================

# Use the 5th percentile of the real-to-other-real
# distances as a data-dependent threshold.

baseline_threshold = np.quantile(
    real_to_other_real_distances,
    0.05
)

suspicious_mask = (
    synthetic_to_real_distances
    <
    baseline_threshold
)

suspicious_count = int(
    suspicious_mask.sum()
)

suspicious_percentage = (
    suspicious_count
    /
    max(
        len(
            synthetic_to_real_distances
        ),
        1
    )
    *
    100
)

print(
    f"Data-dependent threshold: "
    f"{baseline_threshold:.6f}"
)

print(
    f"Suspicious synthetic records: "
    f"{suspicious_count}"
)

print(
    f"Suspicious percentage: "
    f"{suspicious_percentage:.2f}%"
)

# ============================================================
# Cell 7D — Privacy Baseline Interpretation
# ============================================================

if (
    mean_distance_ratio >= 1.0
):

    baseline_interpretation = (
        "LOWER DISCLOSURE SIGNAL"
    )

elif (
    mean_distance_ratio >= 0.75
):

    baseline_interpretation = (
        "MODERATE DISCLOSURE SIGNAL"
    )

else:

    baseline_interpretation = (
        "HIGHER DISCLOSURE SIGNAL"
    )

print("=" * 75)
print(
    "GENEDA AI — PRIVACY BASELINE INTERPRETATION"
)
print("=" * 75)

print()

print(
    f"Mean distance ratio: "
    f"{mean_distance_ratio:.4f}"
)

print(
    f"Interpretation: "
    f"{baseline_interpretation}"
)

print()

print(
    "Important:"
)

print(
    "This is a risk indicator, not a formal "
    "privacy guarantee."
)

# ============================================================
# Cell 8 — Near-Duplicate Synthetic Record Detection
# ============================================================

# ------------------------------------------------------------
# Use the threshold learned from REAL → OTHER REAL distances
# ------------------------------------------------------------

near_duplicate_threshold = (
    baseline_threshold
)

# ------------------------------------------------------------
# Identify suspicious synthetic rows
# ------------------------------------------------------------

near_duplicate_mask = (
    synthetic_to_real_distances
    <=
    near_duplicate_threshold
)

near_duplicate_indices = np.where(
    near_duplicate_mask
)[0]

near_duplicate_count = len(
    near_duplicate_indices
)

near_duplicate_percentage = (
    near_duplicate_count
    /
    max(
        len(df_privacy_synthetic),
        1
    )
    *
    100
)

print("=" * 75)
print(
    "GENEDA AI — NEAR-DUPLICATE ANALYSIS"
)
print("=" * 75)

print()

print(
    f"Threshold                       : "
    f"{near_duplicate_threshold:.6f}"
)

print(
    f"Near-duplicate synthetic rows   : "
    f"{near_duplicate_count}"
)

print(
    f"Near-duplicate percentage       : "
    f"{near_duplicate_percentage:.2f}%"
)

# ============================================================
# Cell 8B — Near-Duplicate Report
# ============================================================

near_duplicate_report = (
    nearest_neighbor_results[
        near_duplicate_mask
    ]
    .copy()
)

if not near_duplicate_report.empty:

    near_duplicate_report[
        "Risk Level"
    ] = "HIGH"

    print(
        "⚠️ Potential near-duplicate "
        "synthetic records detected:"
    )

    display(
        near_duplicate_report.head(20)
    )

else:

    near_duplicate_report = pd.DataFrame(
        columns=[
            "Synthetic Row",
            "Nearest Real Row",
            "Distance",
            "Risk Level"
        ]
    )

    print(
        "✅ No near-duplicate synthetic "
        "records detected."
    )

# ============================================================
# Cell 8C — Feature-Level Similarity
# ============================================================

feature_similarity_results = []

for synthetic_index in (
    near_duplicate_indices
):

    real_index = int(
        nearest_real_indices[
            synthetic_index
        ]
    )

    row_result = {

        "Synthetic Row":
            int(synthetic_index),

        "Nearest Real Row":
            real_index,

        "Distance":
            float(
                synthetic_to_real_distances[
                    synthetic_index
                ]
            )

    }

    # --------------------------------------------------------
    # Count exact feature matches
    # --------------------------------------------------------

    comparable_columns = [
        column
        for column in distance_columns
        if column in df_privacy_real.columns
        and column in df_privacy_synthetic.columns
    ]

    exact_feature_matches = 0
    comparable_feature_count = 0

    for column in comparable_columns:

        real_value = (
            df_privacy_real
            .iloc[real_index][column]
        )

        synthetic_value = (
            df_privacy_synthetic
            .iloc[synthetic_index][column]
        )

        if (
            pd.isna(real_value)
            and
            pd.isna(synthetic_value)
        ):

            exact_feature_matches += 1
            comparable_feature_count += 1

        elif (
            not pd.isna(real_value)
            and
            not pd.isna(synthetic_value)
        ):

            comparable_feature_count += 1

            if str(real_value) == str(
                synthetic_value
            ):

                exact_feature_matches += 1

    if comparable_feature_count > 0:

        exact_match_ratio = (
            exact_feature_matches
            /
            comparable_feature_count
        )

    else:

        exact_match_ratio = 0.0

    row_result[
        "Exact Feature Matches"
    ] = exact_feature_matches

    row_result[
        "Comparable Features"
    ] = comparable_feature_count

    row_result[
        "Exact Feature Match Ratio"
    ] = round(
        exact_match_ratio,
        4
    )

    feature_similarity_results.append(
        row_result
    )


feature_similarity_df = pd.DataFrame(
    feature_similarity_results
)

if feature_similarity_df.empty:

    print(
        "No suspicious records available "
        "for feature-level analysis."
    )

else:

    display(
        feature_similarity_df.head(20)
    )

# ============================================================
# Cell 8D — High Feature Similarity Detection
# ============================================================

HIGH_SIMILARITY_THRESHOLD = 0.80

if not feature_similarity_df.empty:

    high_similarity_mask = (
        feature_similarity_df[
            "Exact Feature Match Ratio"
        ]
        >=
        HIGH_SIMILARITY_THRESHOLD
    )

    high_similarity_records = (
        feature_similarity_df[
            high_similarity_mask
        ]
        .copy()
    )

else:

    high_similarity_records = (
        pd.DataFrame()
    )

print("=" * 75)
print(
    "GENEDA AI — HIGH FEATURE SIMILARITY"
)
print("=" * 75)

print()

print(
    f"Threshold: "
    f"{HIGH_SIMILARITY_THRESHOLD:.2f}"
)

print(
    f"High-similarity records: "
    f"{len(high_similarity_records)}"
)

if not high_similarity_records.empty:

    display(
        high_similarity_records
    )

else:

    print(
        "✅ No synthetic records exceeded "
        "the high-similarity threshold."
    )

# ============================================================
# Cell 8E — Near-Duplicate Privacy Interpretation
# ============================================================

if len(df_privacy_synthetic) == 0:

    near_duplicate_risk_rate = 0.0

else:

    near_duplicate_risk_rate = (
        near_duplicate_count
        /
        len(df_privacy_synthetic)
    )

high_similarity_risk_rate = (
    len(high_similarity_records)
    /
    max(
        len(df_privacy_synthetic),
        1
    )
)

if (
    high_similarity_risk_rate > 0.05
):

    near_duplicate_risk_level = (
        "HIGH"
    )

elif (
    near_duplicate_risk_rate > 0.10
):

    near_duplicate_risk_level = (
        "MODERATE"
    )

else:

    near_duplicate_risk_level = (
        "LOW"
    )

print("=" * 75)
print(
    "GENEDA AI — NEAR-DUPLICATE PRIVACY RESULT"
)
print("=" * 75)

print()

print(
    f"Near-duplicate risk rate : "
    f"{near_duplicate_risk_rate:.4f}"
)

print(
    f"High-similarity rate     : "
    f"{high_similarity_risk_rate:.4f}"
)

print(
    f"Risk level               : "
    f"{near_duplicate_risk_level}"
)

print()

print(
    "⚠️ This is a disclosure-risk indicator, "
    "not a formal privacy guarantee."
)

# ============================================================
# Cell 10 — Rare Record & Uniqueness Risk
# ============================================================

print("=" * 75)
print("GENEDA AI — RARE RECORD / UNIQUENESS RISK")
print("=" * 75)

# ------------------------------------------------------------
# Candidate quasi-identifiers
# ------------------------------------------------------------

QUASI_IDENTIFIER_CANDIDATES = [
    column
    for column in df_privacy_real.columns
    if column not in IDENTIFIER_COLUMNS_PRIVACY
]

print("Candidate quasi-identifiers:")

for column in QUASI_IDENTIFIER_CANDIDATES:
    print(f"  • {column}")

print()

if not QUASI_IDENTIFIER_CANDIDATES:

    raise ValueError(
        "No quasi-identifier columns available."
    )

# ============================================================
# Cell 10B — Select Quasi-Identifiers
# ============================================================

quasi_identifier_columns = []

for column in QUASI_IDENTIFIER_CANDIDATES:

    unique_count = (
        df_privacy_real[column]
        .nunique(
            dropna=True
        )
    )

    row_count = len(
        df_privacy_real
    )

    unique_ratio = (
        unique_count
        /
        max(row_count, 1)
    )

    # Keep columns that contain enough variation
    # to potentially contribute to re-identification.
    if (
        unique_count > 1
        and
        unique_ratio < 0.95
    ):

        quasi_identifier_columns.append(
            column
        )

print(
    "Selected quasi-identifiers:"
)

for column in quasi_identifier_columns:
    print(f"  • {column}")

print()

print(
    f"Total quasi-identifiers: "
    f"{len(quasi_identifier_columns)}"
)

# ============================================================
# Cell 10C — Real Quasi-Identifier Frequencies
# ============================================================

if quasi_identifier_columns:

    real_qi = (
        df_privacy_real[
            quasi_identifier_columns
        ]
        .fillna("__MISSING__")
        .astype(str)
    )

    synthetic_qi = (
        df_privacy_synthetic[
            quasi_identifier_columns
        ]
        .fillna("__MISSING__")
        .astype(str)
    )

    real_qi_frequency = (
        real_qi
        .value_counts(
            dropna=False
        )
        .rename(
            "Real Frequency"
        )
        .reset_index()
    )

    synthetic_qi_frequency = (
        synthetic_qi
        .value_counts(
            dropna=False
        )
        .rename(
            "Synthetic Frequency"
        )
        .reset_index()
    )

    print(
        "✅ Quasi-identifier frequencies calculated"
    )

    display(
        real_qi_frequency.head(10)
    )

else:

    real_qi_frequency = pd.DataFrame()

    synthetic_qi_frequency = pd.DataFrame()

    print(
        "⚠️ No suitable quasi-identifiers."
    )

# ============================================================
# Cell 10D — Real Unique Combination Risk
# ============================================================

if not real_qi_frequency.empty:

    real_unique_combinations = (
        real_qi_frequency[
            real_qi_frequency[
                "Real Frequency"
            ] == 1
        ]
    )

    real_unique_count = len(
        real_unique_combinations
    )

    total_real_combinations = (
        len(real_qi_frequency)
    )

    real_unique_combination_rate = (
        real_unique_count
        /
        max(
            total_real_combinations,
            1
        )
    )

else:

    real_unique_count = 0
    total_real_combinations = 0
    real_unique_combination_rate = 0.0

print(
    f"Unique real combinations : "
    f"{real_unique_count}"
)

print(
    f"Total real combinations  : "
    f"{total_real_combinations}"
)

print(
    f"Real uniqueness rate      : "
    f"{real_unique_combination_rate:.4f}"
)

# ============================================================
# Cell 10E — Synthetic Unique Combination Risk
# ============================================================

if not synthetic_qi_frequency.empty:

    synthetic_unique_combinations = (
        synthetic_qi_frequency[
            synthetic_qi_frequency[
                "Synthetic Frequency"
            ] == 1
        ]
    )

    synthetic_unique_count = len(
        synthetic_unique_combinations
    )

    total_synthetic_combinations = (
        len(
            synthetic_qi_frequency
        )
    )

    synthetic_unique_combination_rate = (
        synthetic_unique_count
        /
        max(
            total_synthetic_combinations,
            1
        )
    )

else:

    synthetic_unique_count = 0
    total_synthetic_combinations = 0
    synthetic_unique_combination_rate = 0.0

print(
    f"Unique synthetic combinations : "
    f"{synthetic_unique_count}"
)

print(
    f"Total synthetic combinations  : "
    f"{total_synthetic_combinations}"
)

print(
    f"Synthetic uniqueness rate      : "
    f"{synthetic_unique_combination_rate:.4f}"
)

# ============================================================
# Cell 10F — Synthetic Unique Combinations
# ============================================================

if (
    not synthetic_qi_frequency.empty
    and
    not real_qi_frequency.empty
):

    # Merge on all quasi-identifier columns.
    uniqueness_comparison = (
        synthetic_qi_frequency.merge(
            real_qi_frequency,
            on=quasi_identifier_columns,
            how="left"
        )
    )

    uniqueness_comparison[
        "Real Frequency"
    ] = (
        uniqueness_comparison[
            "Real Frequency"
        ]
        .fillna(0)
    )

    # Synthetic combinations that occur only once
    # and also correspond to a unique real combination.
    suspicious_unique_combinations = (
        uniqueness_comparison[
            (
                uniqueness_comparison[
                    "Synthetic Frequency"
                ] == 1
            )
            &
            (
                uniqueness_comparison[
                    "Real Frequency"
                ] == 1
            )
        ]
        .copy()
    )

else:

    uniqueness_comparison = pd.DataFrame()

    suspicious_unique_combinations = (
        pd.DataFrame()
    )

print(
    f"Synthetic combinations matching "
    f"unique real combinations: "
    f"{len(suspicious_unique_combinations)}"
)

if not suspicious_unique_combinations.empty:

    display(
        suspicious_unique_combinations.head(20)
    )

else:

    print(
        "✅ No unique synthetic combination "
        "matched a unique real combination."
    )

# ============================================================
# Cell 10G — Uniqueness Privacy Score
# ============================================================

synthetic_record_count = max(
    len(df_privacy_synthetic),
    1
)

suspicious_unique_count = len(
    suspicious_unique_combinations
)

uniqueness_risk_rate = (
    suspicious_unique_count
    /
    synthetic_record_count
)

uniqueness_privacy_score = max(
    0.0,
    1.0
    -
    uniqueness_risk_rate
)

print("=" * 75)
print(
    "GENEDA AI — UNIQUENESS PRIVACY RESULT"
)
print("=" * 75)

print()

print(
    f"Suspicious unique combinations : "
    f"{suspicious_unique_count}"
)

print(
    f"Uniqueness risk rate            : "
    f"{uniqueness_risk_rate:.6f}"
)

print(
    f"Uniqueness privacy score        : "
    f"{uniqueness_privacy_score:.6f}"
)

# ============================================================
# Cell 11D — Normalize Privacy Metrics Before Export
# ============================================================
#
# Purpose:
# Make sure all privacy metrics used by the final report
# exist before exporting the report.
#
# IMPORTANT:
# We never invent a Membership AUC.
# If MIA has not been executed, it is marked as unavailable.
#
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — NORMALIZING PRIVACY METRICS"
)
print("=" * 75)


# ------------------------------------------------------------
# Helper
# ------------------------------------------------------------

def get_existing_metric(
    variable_name,
    default=None
):

    if variable_name in globals():

        value = globals()[
            variable_name
        ]

        try:

            return float(value)

        except (
            TypeError,
            ValueError
        ):

            return default

    return default


# ------------------------------------------------------------
# Exact overlap
# ------------------------------------------------------------

exact_overlap_rate = get_existing_metric(
    "exact_overlap_rate",
    None
)


if exact_overlap_rate is None:

    if "exact_overlap_privacy_score" in globals():

        exact_overlap_rate = (

            1.0
            -
            float(
                exact_overlap_privacy_score
            )

        )

    elif "exact_row_match_rate" in globals():

        exact_overlap_rate = float(
            exact_row_match_rate
        )

    else:

        exact_overlap_rate = 0.0


# ------------------------------------------------------------
# Near duplicate
# ------------------------------------------------------------

near_duplicate_rate = get_existing_metric(
    "near_duplicate_risk_rate",
    None
)


if near_duplicate_rate is None:

    # Fall back to the nearest-record suspicious rate
    # only if the dedicated near-duplicate metric does not
    # exist.

    near_duplicate_rate = get_existing_metric(
        "suspicious_rate",
        0.0
    )


# ------------------------------------------------------------
# High feature similarity
# ------------------------------------------------------------

high_similarity_rate = get_existing_metric(
    "high_similarity_risk_rate",
    None
)


if high_similarity_rate is None:

    high_similarity_rate = get_existing_metric(
        "disclosure_candidate_rate",
        0.0
    )


# ------------------------------------------------------------
# Unique quasi-identifier risk
# ------------------------------------------------------------

unique_combination_risk = get_existing_metric(
    "uniqueness_risk_rate",
    None
)


if unique_combination_risk is None:

    unique_combination_risk = 0.0

    print(
        "⚠️ Unique-combination risk was not "
        "calculated in the current state."
    )


# ------------------------------------------------------------
# Membership AUC
# ------------------------------------------------------------

membership_auc = get_existing_metric(
    "membership_auc",
    None
)


if membership_auc is None:

    # Try common alternative variable names that may have
    # been created by the Membership Inference section.

    for alternative_name in [

        "mia_auc",

        "membership_inference_auc",

        "membership_attack_auc",

        "membership_auc_score"

    ]:

        candidate = get_existing_metric(
            alternative_name,
            None
        )

        if candidate is not None:

            membership_auc = candidate

            print(
                f"✅ Membership AUC recovered from "
                f"'{alternative_name}'"
            )

            break


# ------------------------------------------------------------
# Membership status
# ------------------------------------------------------------

if membership_auc is None:

    membership_auc_status = (
        "NOT_EVALUATED"
    )

else:

    membership_auc_status = (
        "AVAILABLE"
    )


# ------------------------------------------------------------
# Nearest-neighbor ratio
# ------------------------------------------------------------

nearest_neighbor_ratio = get_existing_metric(
    "mean_distance_ratio",
    None
)


if nearest_neighbor_ratio is None:

    nearest_neighbor_ratio = get_existing_metric(
        "nearest_neighbor_ratio",
        None
    )


if nearest_neighbor_ratio is None:

    nearest_neighbor_ratio = np.nan


# ------------------------------------------------------------
# Display normalized metrics
# ------------------------------------------------------------

print()

print(
    f"Exact overlap rate       : "
    f"{exact_overlap_rate:.6f}"
)

print(
    f"Near-duplicate rate      : "
    f"{near_duplicate_rate:.6f}"
)

print(
    f"High similarity rate     : "
    f"{high_similarity_rate:.6f}"
)

print(
    f"Unique combination risk  : "
    f"{unique_combination_risk:.6f}"
)

if membership_auc is None:

    print(
        "Membership AUC           : "
        "NOT EVALUATED"
    )

else:

    print(
        f"Membership AUC           : "
        f"{membership_auc:.6f}"
    )


if np.isnan(
    nearest_neighbor_ratio
):

    print(
        "Nearest-neighbor ratio   : "
        "NOT AVAILABLE"
    )

else:

    print(
        f"Nearest-neighbor ratio   : "
        f"{nearest_neighbor_ratio:.6f}"
    )


print()
print(
    "✅ Privacy metrics normalized."
)

# ============================================================
# Cell 11E — Rebuild Combined Privacy Risk Report
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — COMPREHENSIVE PRIVACY RISK REPORT"
)
print("=" * 75)


privacy_report_rows = [

    {
        "Privacy Test":
            "Exact Value Overlap",

        "Result":
            float(
                exact_overlap_rate
            ),

        "Interpretation":
            "Lower is better"

    },

    {
        "Privacy Test":
            "Near-Duplicate Records",

        "Result":
            float(
                near_duplicate_rate
            ),

        "Interpretation":
            "Lower is better"

    },

    {
        "Privacy Test":
            "High Feature Similarity",

        "Result":
            float(
                high_similarity_rate
            ),

        "Interpretation":
            "Lower is better"

    },

    {
        "Privacy Test":
            "Unique Quasi-Identifier Match",

        "Result":
            float(
                unique_combination_risk
            ),

        "Interpretation":
            "Lower is better"

    },

    {
        "Privacy Test":
            "Membership Distinguishability",

        "Result":
            (
                float(
                    membership_auc
                )
                if membership_auc is not None
                else
                np.nan
            ),

        "Interpretation":
            (
                "Closer to 0.50 is better"
                if membership_auc is not None
                else
                "Not evaluated"
            )

    },

    {
        "Privacy Test":
            "Nearest-Neighbor Distance Ratio",

        "Result":
            (
                float(
                    nearest_neighbor_ratio
                )
                if not np.isnan(
                    nearest_neighbor_ratio
                )
                else
                np.nan
            ),

        "Interpretation":
            (
                "Closer to or above 1.00 is generally less concerning"
                if not np.isnan(
                    nearest_neighbor_ratio
                )
                else
                "Not available"
            )

    }

]


privacy_report = pd.DataFrame(
    privacy_report_rows
)


display(
    privacy_report
)


print()
print(
    "✅ Combined privacy report created."
)

# ============================================================
# Cell 11F — Corrected Privacy Risk Analysis
# ============================================================
#
# IMPORTANT:
#
# We do NOT treat every exact value overlap as a privacy
# violation.
#
# Common categorical values are expected to overlap.
#
# Privacy risk becomes meaningful when:
#
#   1. A complete real feature combination is reproduced
#   2. That combination is rare in the real dataset
#   3. A rare quasi-identifier combination appears in synthetic
#   4. Synthetic records are unusually close to real records
#
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CORRECTED PRIVACY RISK ANALYSIS"
)
print("=" * 75)


# ============================================================
# 1. Define Privacy-Relevant Columns
# ============================================================

PRIVACY_EXCLUDED_COLUMNS = {

    "appointment_id",

    "patient_id",

    "doctor_id"

}


privacy_candidate_columns = [

    column

    for column
    in df_protected.columns

    if column
    in df_final_synthetic.columns

    and column
    not in PRIVACY_EXCLUDED_COLUMNS

]


print()
print(
    "Privacy candidate columns:"
)

for column in privacy_candidate_columns:

    print(
        f"  • {column}"
    )


# ============================================================
# 2. Identify Low-Cardinality Columns
# ============================================================
#
# Common fields such as:
#
#   status
#   reason_for_visit
#
# should NOT independently create privacy risk.
#
# ============================================================

low_cardinality_columns = []

for column in privacy_candidate_columns:

    unique_count = (

        df_protected[
            column
        ]
        .dropna()
        .nunique()

    )

    if unique_count <= 10:

        low_cardinality_columns.append(
            column
        )


print()
print(
    "Low-cardinality/common columns:"
)

print(
    low_cardinality_columns
)


# ============================================================
# 3. Build Quasi-Identifier Columns
# ============================================================
#
# We keep columns that can contribute to distinguishing
# individual records.
#
# ============================================================

quasi_identifier_columns = [

    column

    for column
    in privacy_candidate_columns

    if column
    not in low_cardinality_columns

]


# If too few columns remain, use all non-ID columns.
# This prevents an empty privacy feature space.

if len(
    quasi_identifier_columns
) == 0:

    quasi_identifier_columns = (
        privacy_candidate_columns.copy()
    )


print()
print(
    "Privacy-relevant quasi-identifiers:"
)

for column in quasi_identifier_columns:

    print(
        f"  • {column}"
    )


# ============================================================
# 4. Build Real and Synthetic Combinations
# ============================================================

real_quasi = (

    df_protected[
        quasi_identifier_columns
    ]

    .fillna(
        "__MISSING__"
    )

    .astype(str)

)


synthetic_quasi = (

    df_final_synthetic[
        quasi_identifier_columns
    ]

    .fillna(
        "__MISSING__"
    )

    .astype(str)

)


real_signatures = (

    real_quasi

    .apply(
        lambda row:
        "||".join(
            row.tolist()
        ),
        axis=1
    )

)


synthetic_signatures = (

    synthetic_quasi

    .apply(
        lambda row:
        "||".join(
            row.tolist()
        ),
        axis=1
    )

)


# ============================================================
# 5. Frequency of Real Combinations
# ============================================================

real_signature_counts = (

    real_signatures
    .value_counts()

)


# ============================================================
# 6. Detect ONLY Rare Real Combinations
# ============================================================
#
# A combination occurring only once or twice in the real
# dataset is much more privacy-sensitive than:
#
#     Scheduled
#     Checkup
#
# ============================================================

RARE_COMBINATION_THRESHOLD = 2


rare_real_signatures = set(

    real_signature_counts[
        real_signature_counts
        <=
        RARE_COMBINATION_THRESHOLD
    ]

    .index

)


print()
print(
    f"Rare real combinations: "
    f"{len(rare_real_signatures)}"
)


# ============================================================
# 7. Synthetic Rare Combination Matches
# ============================================================

rare_combination_matches = (

    synthetic_signatures
    .isin(
        rare_real_signatures
    )

)


rare_combination_match_count = int(

    rare_combination_matches.sum()

)


rare_combination_match_rate = (

    rare_combination_match_count
    /
    max(
        len(
            synthetic_signatures
        ),
        1
    )

)


# ============================================================
# 8. Exact Complete-Combination Matching
# ============================================================

exact_combination_matches = (

    synthetic_signatures
    .isin(
        set(
            real_signatures
        )
    )

)


exact_combination_match_count = int(

    exact_combination_matches.sum()

)


exact_combination_match_rate = (

    exact_combination_match_count
    /
    max(
        len(
            synthetic_signatures
        ),
        1
    )

)


# ============================================================
# 9. Privacy-Relevant Exact Match
# ============================================================
#
# IMPORTANT:
#
# Exact overlap is NOT automatically treated as risk.
#
# Only exact matches involving a rare real combination
# contribute to the privacy risk.
#
# ============================================================

privacy_relevant_exact_matches = (

    exact_combination_matches

    &

    rare_combination_matches

)


privacy_relevant_exact_count = int(

    privacy_relevant_exact_matches.sum()

)


privacy_relevant_exact_rate = (

    privacy_relevant_exact_count
    /
    max(
        len(
            synthetic_signatures
        ),
        1
    )

)


print()
print("=" * 75)
print(
    "COMBINATION MEMORIZATION ANALYSIS"
)
print("=" * 75)

print()

print(
    f"All exact combination matches : "
    f"{exact_combination_match_count}"
)

print(
    f"All exact match rate           : "
    f"{exact_combination_match_rate:.6f}"
)

print()

print(
    f"Rare combination matches      : "
    f"{rare_combination_match_count}"
)

print(
    f"Rare combination match rate   : "
    f"{rare_combination_match_rate:.6f}"
)

print()

print(
    f"Privacy-relevant exact matches: "
    f"{privacy_relevant_exact_count}"
)

print(
    f"Privacy-relevant exact rate   : "
    f"{privacy_relevant_exact_rate:.6f}"
)


# ============================================================
# 10. Correct Risk Signals
# ============================================================

privacy_flags = []


# ------------------------------------------------------------
# Strong exact memorization
# ------------------------------------------------------------

if (
    privacy_relevant_exact_rate
    >
    0.05
):

    privacy_flags.append(
        "RARE_EXACT_COMBINATION_OVERLAP"
    )


# ------------------------------------------------------------
# Rare combination risk
# ------------------------------------------------------------

if (
    rare_combination_match_rate
    >
    0.05
):

    privacy_flags.append(
        "RARE_COMBINATION_RISK"
    )


# ------------------------------------------------------------
# Near duplicate risk
# ------------------------------------------------------------

if (
    near_duplicate_rate
    >
    0.05
):

    privacy_flags.append(
        "NEAR_DUPLICATES"
    )


# ------------------------------------------------------------
# High similarity
# ------------------------------------------------------------

if (
    high_similarity_rate
    >
    0.05
):

    privacy_flags.append(
        "HIGH_FEATURE_SIMILARITY"
    )


# ------------------------------------------------------------
# Membership inference
# ------------------------------------------------------------

if membership_auc is not None:

    if (
        membership_auc
        >
        0.75
    ):

        privacy_flags.append(
            "HIGH_MEMBERSHIP_DISTINGUISHABILITY"
        )


# ------------------------------------------------------------
# Nearest-neighbor ratio
# ------------------------------------------------------------

if not np.isnan(
    nearest_neighbor_ratio
):

    if (
        nearest_neighbor_ratio
        <
        0.75
    ):

        privacy_flags.append(
            "LOW_NEAREST_NEIGHBOR_RATIO"
        )


print()
print(
    "Privacy risk signals:"
)

if privacy_flags:

    for flag in privacy_flags:

        print(
            f"  ⚠️ {flag}"
        )

else:

    print(
        "  🟢 No strong privacy risk signals."
    )

# ============================================================
# Cell 11G — Corrected Overall Privacy Risk
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — OVERALL PRIVACY RISK"
)
print("=" * 75)


# ============================================================
# 1. Risk Components
# ============================================================

risk_components = {

    "Rare Exact Combination":
        privacy_relevant_exact_rate,

    "Rare Combination":
        rare_combination_match_rate,

    "Near Duplicate":
        near_duplicate_rate,

    "High Feature Similarity":
        high_similarity_rate

}


# ============================================================
# 2. Membership Risk
# ============================================================

if membership_auc is not None:

    membership_risk = max(

        0.0,

        min(

            1.0,

            (
                abs(
                    membership_auc
                    -
                    0.50
                )
                /
                0.50
            )

        )

    )

else:

    membership_risk = 0.0


risk_components[
    "Membership"
] = membership_risk


# ============================================================
# 3. Nearest Neighbor Risk
# ============================================================

if not np.isnan(
    nearest_neighbor_ratio
):

    nearest_neighbor_risk = max(

        0.0,

        min(

            1.0,

            1.0
            -
            nearest_neighbor_ratio

        )

    )

else:

    nearest_neighbor_risk = 0.0


risk_components[
    "Nearest Neighbor"
] = nearest_neighbor_risk


# ============================================================
# 4. Weighted Privacy Risk
# ============================================================

privacy_risk_score = (

    0.30
    *
    privacy_relevant_exact_rate

    +

    0.20
    *
    rare_combination_match_rate

    +

    0.20
    *
    near_duplicate_rate

    +

    0.15
    *
    high_similarity_rate

    +

    0.10
    *
    membership_risk

    +

    0.05
    *
    nearest_neighbor_risk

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


privacy_score = (

    1.0
    -
    privacy_risk_score

)


# ============================================================
# 5. Classification
# ============================================================

if (
    privacy_risk_score
    <=
    0.05
):

    overall_privacy_risk = (
        "LOW"
    )

elif (
    privacy_risk_score
    <=
    0.15
):

    overall_privacy_risk = (
        "LOW-MODERATE"
    )

elif (
    privacy_risk_score
    <=
    0.30
):

    overall_privacy_risk = (
        "MODERATE"
    )

else:

    overall_privacy_risk = (
        "HIGH"
    )


print()

print(
    f"Privacy risk score : "
    f"{privacy_risk_score:.6f}"
)

print(
    f"Privacy score      : "
    f"{privacy_score:.6f}"
)

print(
    f"Overall risk       : "
    f"{overall_privacy_risk}"
)

print()

print(
    "Risk components:"
)

for name, value in (
    risk_components.items()
):

    print(
        f"  {name:30s}: "
        f"{value:.6f}"
)

# ============================================================
# Cell 11H — Corrected Privacy Gate
# ============================================================
#
# This gate evaluates actual privacy-relevant evidence rather
# than treating ordinary categorical overlap as memorization.
#
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CORRECTED PRIVACY GATE"
)
print("=" * 75)


# ------------------------------------------------------------
# Mandatory failure conditions
# ------------------------------------------------------------

mandatory_privacy_failure = (

    privacy_relevant_exact_rate
    >
    0.05

    or

    (
        membership_auc is not None
        and
        membership_auc > 0.80
    )

)


# ------------------------------------------------------------
# Final gate
# ------------------------------------------------------------

if mandatory_privacy_failure:

    privacy_gate_status = (
        "FAIL"
    )

elif (
    overall_privacy_risk
    ==
    "HIGH"
):

    privacy_gate_status = (
        "FAIL"
    )

elif (
    overall_privacy_risk
    ==
    "MODERATE"
):

    privacy_gate_status = (
        "REVIEW"
    )

else:

    privacy_gate_status = (
        "PASS"
    )


print()

print(
    f"Privacy risk score : "
    f"{privacy_risk_score:.6f}"
)

print(
    f"Privacy score      : "
    f"{privacy_score:.6f}"
)

print(
    f"Overall risk       : "
    f"{overall_privacy_risk}"
)

print(
    f"Gate status        : "
    f"{privacy_gate_status}"
)

print()


if privacy_gate_status == "PASS":

    print(
        "🟢 PRIVACY GATE: PASS"
    )

    print(
        "No strong evidence of "
        "privacy-relevant memorization "
        "was detected."
    )


elif privacy_gate_status == "REVIEW":

    print(
        "🟡 PRIVACY GATE: REVIEW"
    )

    print(
        "Some privacy signals require "
        "additional investigation."
    )


else:

    print(
        "🔴 PRIVACY GATE: FAIL"
    )

    print(
        "Strong privacy-risk evidence "
        "was detected."
    )


print()

print(
    "Note: This is an engineering disclosure-risk "
    "assessment, not a formal differential-privacy guarantee."
)

# ============================================================
# Cell 11I — Updated Privacy Risk Report
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — UPDATED PRIVACY RISK REPORT"
)
print("=" * 75)


privacy_report = pd.DataFrame({

    "Privacy Test": [

        "All Exact Combination Overlap",

        "Privacy-Relevant Exact Overlap",

        "Rare Combination Match",

        "Near-Duplicate Records",

        "High Feature Similarity",

        "Membership Distinguishability",

        "Nearest-Neighbor Ratio"

    ],

    "Result": [

        exact_combination_match_rate,

        privacy_relevant_exact_rate,

        rare_combination_match_rate,

        near_duplicate_rate,

        high_similarity_rate,

        (
            membership_auc
            if membership_auc is not None
            else np.nan
        ),

        (
            nearest_neighbor_ratio
            if not np.isnan(
                nearest_neighbor_ratio
            )
            else np.nan
        )

    ],

    "Interpretation": [

        "Informational — overlap alone is not a privacy failure",

        "Lower is better",

        "Lower is better",

        "Lower is better",

        "Lower is better",

        "Closer to 0.50 is better",

        "Closer to or above 1.00 is generally less concerning"

    ]

})


display(
    privacy_report
)


print()

print(
    f"⭐ Privacy score : "
    f"{privacy_score:.6f}"
)

print(
    f"Risk level       : "
    f"{overall_privacy_risk}"
)

print(
    f"Gate             : "
    f"{privacy_gate_status}"
)

# ============================================================
# Cell 13 — Detailed Column-Level Privacy Results
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — COLUMN-LEVEL PRIVACY ANALYSIS"
)
print("=" * 75)


column_privacy_results = []


# ------------------------------------------------------------
# Columns to evaluate
# ------------------------------------------------------------

privacy_columns = [

    column

    for column
    in df_privacy_real.columns

    if column
    in df_privacy_synthetic.columns

]


# ------------------------------------------------------------
# Analyze each column
# ------------------------------------------------------------

for column in privacy_columns:

    real_series = (
        df_privacy_real[column]
        .dropna()
        .astype(str)
    )

    synthetic_series = (
        df_privacy_synthetic[column]
        .dropna()
        .astype(str)
    )


    if len(real_series) == 0:

        continue


    real_values = set(
        real_series
    )

    synthetic_values = set(
        synthetic_series
    )


    # --------------------------------------------------------
    # Exact value overlap
    # --------------------------------------------------------

    overlapping_values = (

        real_values
        &
        synthetic_values

    )


    overlap_count = len(
        overlapping_values
    )


    overlap_rate = (

        overlap_count
        /
        max(
            len(
                synthetic_values
            ),
            1
        )

    )


    # --------------------------------------------------------
    # Real value frequencies
    # --------------------------------------------------------

    real_value_counts = (
        real_series
        .value_counts()
    )


    # --------------------------------------------------------
    # Rare overlapping values
    # --------------------------------------------------------
    #
    # A common value appearing in both datasets is normal.
    #
    # A rare value appearing in both is more interesting.
    #
    # --------------------------------------------------------

    rare_overlapping_values = [

        value

        for value
        in overlapping_values

        if (
            real_value_counts
            .get(
                value,
                0
            )
            <=
            RARE_COMBINATION_THRESHOLD
        )

    ]


    rare_overlap_count = len(
        rare_overlapping_values
    )


    rare_overlap_rate = (

        rare_overlap_count
        /
        max(
            len(
                synthetic_values
            ),
            1
        )

    )


    # --------------------------------------------------------
    # Uniqueness
    # --------------------------------------------------------

    real_unique_count = (
        real_series
        .nunique()
    )

    synthetic_unique_count = (
        synthetic_series
        .nunique()
    )


    real_unique_ratio = (

        real_unique_count
        /
        max(
            len(
                real_series
            ),
            1
        )

    )


    synthetic_unique_ratio = (

        synthetic_unique_count
        /
        max(
            len(
                synthetic_series
            ),
            1
        )

    )


    # --------------------------------------------------------
    # Risk classification
    # --------------------------------------------------------

    if rare_overlap_rate > 0.10:

        column_risk = "HIGH"

    elif rare_overlap_rate > 0.05:

        column_risk = "MODERATE"

    elif overlap_rate > 0.50:

        column_risk = "LOW-MODERATE"

    else:

        column_risk = "LOW"


    column_privacy_results.append({

        "Column":
            column,

        "Real Unique Values":
            int(
                real_unique_count
            ),

        "Synthetic Unique Values":
            int(
                synthetic_unique_count
            ),

        "Exact Overlapping Values":
            int(
                overlap_count
            ),

        "Exact Overlap Rate":
            round(
                float(
                    overlap_rate
                ),
                6
            ),

        "Rare Overlapping Values":
            int(
                rare_overlap_count
            ),

        "Rare Overlap Rate":
            round(
                float(
                    rare_overlap_rate
                ),
                6
            ),

        "Real Unique Ratio":
            round(
                float(
                    real_unique_ratio
                ),
                6
            ),

        "Synthetic Unique Ratio":
            round(
                float(
                    synthetic_unique_ratio
                ),
                6
            ),

        "Privacy Risk":
            column_risk

    })


column_privacy_df = pd.DataFrame(
    column_privacy_results
)


display(
    column_privacy_df
)

# ============================================================
# Cell 14 — Identify Privacy-Sensitive Columns
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — PRIVACY-SENSITIVE COLUMNS"
)
print("=" * 75)


high_risk_columns = (
    column_privacy_df[
        column_privacy_df[
            "Privacy Risk"
        ]
        ==
        "HIGH"
    ]
    ["Column"]
    .tolist()
)


moderate_risk_columns = (
    column_privacy_df[
        column_privacy_df[
            "Privacy Risk"
        ]
        ==
        "MODERATE"
    ]
    ["Column"]
    .tolist()
)


low_moderate_columns = (
    column_privacy_df[
        column_privacy_df[
            "Privacy Risk"
        ]
        ==
        "LOW-MODERATE"
    ]
    ["Column"]
    .tolist()
)


print()

print(
    "🔴 High-risk columns:"
)

if high_risk_columns:

    for column in high_risk_columns:

        print(
            f"  • {column}"
        )

else:

    print(
        "  None"
    )


print()

print(
    "🟡 Moderate-risk columns:"
)

if moderate_risk_columns:

    for column in moderate_risk_columns:

        print(
            f"  • {column}"
        )

else:

    print(
        "  None"
    )


print()

print(
    "🟠 Low-moderate columns:"
)

if low_moderate_columns:

    for column in low_moderate_columns:

        print(
            f"  • {column}"
        )

else:

    print(
        "  None"
    )


print()

if (
    not high_risk_columns
    and
    not moderate_risk_columns
):

    print(
        "🟢 No privacy-sensitive columns "
        "requiring immediate intervention."
    )

# ============================================================
# Cell 15 — Column-Level Privacy Summary
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — COLUMN PRIVACY SUMMARY"
)
print("=" * 75)


column_privacy_summary = {

    "total_columns_evaluated":
        int(
            len(
                column_privacy_df
            )
        ),

    "high_risk_columns":
        int(
            len(
                high_risk_columns
            )
        ),

    "moderate_risk_columns":
        int(
            len(
                moderate_risk_columns
            )
        ),

    "low_moderate_columns":
        int(
            len(
                low_moderate_columns
            )
        ),

    "high_risk_column_names":
        high_risk_columns,

    "moderate_risk_column_names":
        moderate_risk_columns,

    "low_moderate_column_names":
        low_moderate_columns

}


print()

print(
    json.dumps(
        column_privacy_summary,
        indent=4
    )
)

# ============================================================
# Cell 16 — Save Column-Level Privacy Results
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — SAVING COLUMN PRIVACY RESULTS"
)
print("=" * 75)


# ------------------------------------------------------------
# Ensure output directory exists
# ------------------------------------------------------------

if "PRIVACY_REPORT_DIR" not in globals():

    PRIVACY_REPORT_DIR = (
        "/content/privacy_reports"
    )


os.makedirs(
    PRIVACY_REPORT_DIR,
    exist_ok=True
)


# ------------------------------------------------------------
# CSV output
# ------------------------------------------------------------

column_privacy_csv_path = os.path.join(

    PRIVACY_REPORT_DIR,

    "column_level_privacy_results.csv"

)


column_privacy_df.to_csv(

    column_privacy_csv_path,

    index=False

)


# ------------------------------------------------------------
# JSON output
# ------------------------------------------------------------

column_privacy_json_path = os.path.join(

    PRIVACY_REPORT_DIR,

    "column_level_privacy_results.json"

)


column_privacy_export = {

    "project":
        "GenEDA AI",

    "notebook":
        "06_privacy_validation.ipynb",

    "columns_evaluated":
        int(
            len(
                column_privacy_df
            )
        ),

    "high_risk_columns":
        high_risk_columns,

    "moderate_risk_columns":
        moderate_risk_columns,

    "low_moderate_columns":
        low_moderate_columns,

    "results":
        column_privacy_df
        .replace(
            {
                np.nan:
                    None
            }
        )
        .to_dict(
            orient="records"
        )

}


with open(

    column_privacy_json_path,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        column_privacy_export,

        file,

        indent=4

    )


print()

print(
    "✅ Column-level CSV saved:"
)

print(
    column_privacy_csv_path
)

print()

print(
    "✅ Column-level JSON saved:"
)

print(
    column_privacy_json_path
)

# ============================================================
# Cell 17 — Corrected Update Main Privacy Validation Report
# ============================================================

import os
import json

print("=" * 75)
print(
    "GENEDA AI — UPDATING PRIVACY VALIDATION REPORT"
)
print("=" * 75)


# ============================================================
# 1. Ensure Privacy Report Directory Exists
# ============================================================

if "PRIVACY_REPORT_DIR" not in globals():

    PRIVACY_REPORT_DIR = (
        "/content/privacy_reports"
    )


os.makedirs(
    PRIVACY_REPORT_DIR,
    exist_ok=True
)


# ============================================================
# 2. Define Privacy Report Path
# ============================================================

privacy_report_path = os.path.join(
    PRIVACY_REPORT_DIR,
    "privacy_validation_report.json"
)


print()

print(
    f"Report path:"
)

print(
    privacy_report_path
)


# ============================================================
# 3. Recover Existing Report If Available
# ============================================================

if os.path.exists(
    privacy_report_path
):

    try:

        with open(
            privacy_report_path,
            "r",
            encoding="utf-8"
        ) as file:

            privacy_validation_report = (
                json.load(file)
            )

        print(
            "✅ Existing privacy report loaded."
        )

    except Exception as error:

        print(
            "⚠️ Existing report could not be loaded."
        )

        print(
            f"Reason: {error}"
        )

        privacy_validation_report = {}

else:

    print(
        "ℹ️ No existing privacy report found."
    )

    print(
        "Creating a new report."
    )

    privacy_validation_report = {}


# ============================================================
# 4. Add Column-Level Analysis
# ============================================================

privacy_validation_report[
    "column_level_analysis"
] = {

    "columns_evaluated":
        int(
            len(
                column_privacy_df
            )
        ),

    "high_risk_columns":
        list(
            high_risk_columns
        ),

    "moderate_risk_columns":
        list(
            moderate_risk_columns
        ),

    "low_moderate_columns":
        list(
            low_moderate_columns
        ),

    "column_results_file":
        str(
            column_privacy_json_path
        )

}


# ============================================================
# 5. Update Overall Assessment
# ============================================================

privacy_validation_report[
    "overall_assessment"
] = {

    "privacy_risk":
        str(
            overall_privacy_risk
        ),

    "gate_status":
        str(
            privacy_gate_status
        ),

    "risk_signals":
        list(
            privacy_flags
        ),

    "privacy_score":
        float(
            privacy_score
        ),

    "privacy_risk_score":
        float(
            privacy_risk_score
        )

}


# ============================================================
# 6. Add Corrected Privacy Metrics
# ============================================================

privacy_validation_report[
    "corrected_privacy_metrics"
] = {

    "exact_combination_match_rate":
        float(
            exact_combination_match_rate
        ),

    "rare_combination_match_rate":
        float(
            rare_combination_match_rate
        ),

    "privacy_relevant_exact_rate":
        float(
            privacy_relevant_exact_rate
        ),

    "near_duplicate_rate":
        float(
            near_duplicate_rate
        ),

    "high_similarity_rate":
        float(
            high_similarity_rate
        ),

    "privacy_score":
        float(
            privacy_score
        ),

    "privacy_risk_score":
        float(
            privacy_risk_score
        )

}


# ============================================================
# 7. Membership Inference Result
# ============================================================

if membership_auc is not None:

    privacy_validation_report[
        "membership_test"
    ] = {

        "roc_auc":
            float(
                membership_auc
            ),

        "status":
            "EVALUATED"

    }

else:

    privacy_validation_report[
        "membership_test"
    ] = {

        "roc_auc":
            None,

        "status":
            "NOT_EVALUATED"

    }


# ============================================================
# 8. Save Updated Report
# ============================================================

with open(

    privacy_report_path,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        privacy_validation_report,

        file,

        indent=4,

        allow_nan=False

    )


# ============================================================
# 9. Verify File
# ============================================================

if not os.path.exists(
    privacy_report_path
):

    raise RuntimeError(
        "Privacy validation report "
        "was not created."
    )


file_size = os.path.getsize(
    privacy_report_path
)


print()

print(
    "✅ Main privacy validation report updated."
)

print()

print(
    f"📄 {privacy_report_path}"
)

print(
    f"📦 File size: {file_size:,} bytes"
)

print()

print(
    "Privacy Risk : "
    f"{overall_privacy_risk}"
)

print(
    "Privacy Score: "
    f"{privacy_score:.6f}"
)

print(
    "Gate Status  : "
    f"{privacy_gate_status}"
)

# ============================================================
# Cell 18 — Verify Complete Privacy Report
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — VERIFYING COMPLETE PRIVACY REPORT"
)
print("=" * 75)


with open(
    privacy_report_path,
    "r",
    encoding="utf-8"
) as file:

    verified_privacy_report = json.load(
        file
    )


required_sections = [

    "column_level_analysis",

    "overall_assessment",

    "corrected_privacy_metrics",

    "membership_test"

]


missing_sections = [

    section

    for section
    in required_sections

    if section
    not in verified_privacy_report

]


if missing_sections:

    raise RuntimeError(
        "Privacy report is missing sections: "
        f"{missing_sections}"
    )


print()

print(
    "✅ Privacy report structure verified."
)

print()

print(
    "Sections present:"
)

for section in verified_privacy_report:

    print(
        f"  ✓ {section}"
    )


print()

print(
    "Final privacy status:"
)

print(
    f"  Risk  : "
    f"{verified_privacy_report['overall_assessment']['privacy_risk']}"
)

print(
    f"  Score : "
    f"{verified_privacy_report['overall_assessment']['privacy_score']:.6f}"
)

print(
    f"  Gate  : "
    f"{verified_privacy_report['overall_assessment']['gate_status']}"
)

print()

print(
    "🎉 Privacy validation report successfully "
    "saved and verified."
)

