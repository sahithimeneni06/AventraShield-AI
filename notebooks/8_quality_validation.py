# ============================================================
# Cell 1 — Quality Validation Setup
# ============================================================

import os
import json
import time

import numpy as np
import pandas as pd

from scipy.stats import (
    ks_2samp,
    wasserstein_distance
)

from scipy.spatial.distance import (
    jensenshannon
)

print("=" * 75)
print("GENEDA AI — QUALITY VALIDATION")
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
# Make independent copies
# ------------------------------------------------------------

df_quality_real = (
    df_protected.copy(
        deep=True
    )
)

df_quality_synthetic = (
    df_synthetic.copy(
        deep=True
    )
)

# ------------------------------------------------------------
# Schema validation
# ------------------------------------------------------------

real_columns = list(
    df_quality_real.columns
)

synthetic_columns = list(
    df_quality_synthetic.columns
)

if real_columns != synthetic_columns:

    missing_in_synthetic = (
        set(real_columns)
        -
        set(synthetic_columns)
    )

    extra_in_synthetic = (
        set(synthetic_columns)
        -
        set(real_columns)
    )

    raise ValueError(
        "Schema mismatch detected.\n"
        f"Missing in synthetic: "
        f"{missing_in_synthetic}\n"
        f"Extra in synthetic: "
        f"{extra_in_synthetic}"
    )

print(
    "✅ Column schemas match"
)

# ------------------------------------------------------------
# Create output directory
# ------------------------------------------------------------

QUALITY_REPORT_DIR = (
    "/content/quality_reports"
)

os.makedirs(
    QUALITY_REPORT_DIR,
    exist_ok=True
)

print(
    f"✅ Quality report directory: "
    f"{QUALITY_REPORT_DIR}"
)

print()
print(
    "Quality validation environment ready."
)

# ============================================================
# Cell 2 — Automatic Column-Type Detection
# ============================================================

quality_columns = list(
    df_quality_real.columns
)

quality_numerical_columns = []
quality_categorical_columns = []
quality_datetime_columns = []
quality_identifier_columns = []

# ------------------------------------------------------------
# Identifier columns
# ------------------------------------------------------------

for column in quality_columns:

    column_lower = column.lower()

    identifier_keywords = [
        "id",
        "identifier",
        "uuid",
        "pan",
        "aadhaar",
        "passport",
        "ssn",
        "license"
    ]

    if any(
        keyword in column_lower
        for keyword in identifier_keywords
    ):

        quality_identifier_columns.append(
            column
        )


# ------------------------------------------------------------
# Detect remaining column types
# ------------------------------------------------------------

for column in quality_columns:

    # Identifier columns are handled separately
    if column in quality_identifier_columns:
        continue

    real_series = (
        df_quality_real[column]
    )

    synthetic_series = (
        df_quality_synthetic[column]
    )

    # --------------------------------------------------------
    # Datetime detection
    # --------------------------------------------------------

    if (
        pd.api.types.is_datetime64_any_dtype(
            real_series
        )
    ):

        quality_datetime_columns.append(
            column
        )

        continue

    # --------------------------------------------------------
    # Numeric detection
    # --------------------------------------------------------

    if pd.api.types.is_numeric_dtype(
        real_series
    ):

        quality_numerical_columns.append(
            column
        )

        continue

    # --------------------------------------------------------
    # Try datetime conversion for object columns
    # --------------------------------------------------------

    if (
        real_series.dtype == "object"
    ):

        parsed_dates = pd.to_datetime(
            real_series,
            errors="coerce"
        )

        # Only classify as datetime if
        # most non-null values can be parsed.
        non_null_count = (
            real_series.notna().sum()
        )

        parsed_count = (
            parsed_dates.notna().sum()
        )

        if (
            non_null_count > 0
            and
            parsed_count
            /
            non_null_count
            >= 0.90
        ):

            quality_datetime_columns.append(
                column
            )

            continue

    # --------------------------------------------------------
    # Everything else is categorical
    # --------------------------------------------------------

    quality_categorical_columns.append(
        column
    )


# ------------------------------------------------------------
# Remove duplicate classifications
# ------------------------------------------------------------

quality_numerical_columns = list(
    dict.fromkeys(
        quality_numerical_columns
    )
)

quality_categorical_columns = list(
    dict.fromkeys(
        quality_categorical_columns
    )
)

quality_datetime_columns = list(
    dict.fromkeys(
        quality_datetime_columns
    )

)

quality_identifier_columns = list(
    dict.fromkeys(
        quality_identifier_columns
    )
)


# ------------------------------------------------------------
# Display classification
# ------------------------------------------------------------

print("=" * 75)
print(
    "GENEDA AI — QUALITY VALIDATION SCHEMA"
)
print("=" * 75)

print()

print("Identifier columns:")
for column in quality_identifier_columns:
    print(f"  • {column}")

if not quality_identifier_columns:
    print("  None")

print()

print("Numerical columns:")
for column in quality_numerical_columns:
    print(f"  • {column}")

if not quality_numerical_columns:
    print("  None")

print()

print("Categorical columns:")
for column in quality_categorical_columns:
    print(f"  • {column}")

if not quality_categorical_columns:
    print("  None")

print()

print("Datetime columns:")
for column in quality_datetime_columns:
    print(f"  • {column}")

if not quality_datetime_columns:
    print("  None")

print()

print("=" * 75)
print("COLUMN TYPE COUNTS")
print("=" * 75)

print(
    f"Identifiers : "
    f"{len(quality_identifier_columns)}"
)

print(
    f"Numerical   : "
    f"{len(quality_numerical_columns)}"
)

print(
    f"Categorical : "
    f"{len(quality_categorical_columns)}"
)

print(
    f"Datetime    : "
    f"{len(quality_datetime_columns)}"
)

# ============================================================
# Cell 3 — Structural Consistency Validation
# ============================================================

print("=" * 75)
print("GENEDA AI — STRUCTURAL CONSISTENCY")
print("=" * 75)

# ------------------------------------------------------------
# 1. Row count
# ------------------------------------------------------------

real_row_count = len(
    df_quality_real
)

synthetic_row_count = len(
    df_quality_synthetic
)

row_count_difference = (
    synthetic_row_count
    -
    real_row_count
)

print()
print("ROW COUNTS")
print(
    f"Real rows      : {real_row_count}"
)

print(
    f"Synthetic rows : {synthetic_row_count}"
)

print(
    f"Difference     : {row_count_difference}"
)


# ------------------------------------------------------------
# 2. Column count
# ------------------------------------------------------------

real_column_count = len(
    df_quality_real.columns
)

synthetic_column_count = len(
    df_quality_synthetic.columns
)

print()
print("COLUMN COUNTS")

print(
    f"Real columns      : "
    f"{real_column_count}"
)

print(
    f"Synthetic columns : "
    f"{synthetic_column_count}"
)


# ------------------------------------------------------------
# 3. Column order
# ------------------------------------------------------------

column_order_match = (
    list(
        df_quality_real.columns
    )
    ==
    list(
        df_quality_synthetic.columns
    )
)

print()
print(
    f"Column order match : "
    f"{column_order_match}"
)


# ------------------------------------------------------------
# 4. Missing / extra columns
# ------------------------------------------------------------

missing_columns = sorted(
    set(
        df_quality_real.columns
    )
    -
    set(
        df_quality_synthetic.columns
    )
)

extra_columns = sorted(
    set(
        df_quality_synthetic.columns
    )
    -
    set(
        df_quality_real.columns
    )
)

print()
print("Missing in synthetic:")

if missing_columns:
    for column in missing_columns:
        print(f"  ❌ {column}")
else:
    print("  None")


print()
print("Extra in synthetic:")

if extra_columns:
    for column in extra_columns:
        print(f"  ⚠️ {column}")
else:
    print("  None")


# ------------------------------------------------------------
# 5. Data type comparison
# ------------------------------------------------------------

dtype_comparison = []

for column in df_quality_real.columns:

    real_dtype = str(
        df_quality_real[
            column
        ].dtype
    )

    synthetic_dtype = str(
        df_quality_synthetic[
            column
        ].dtype
    )

    dtype_match = (
        real_dtype
        ==
        synthetic_dtype
    )

    dtype_comparison.append({

        "Column":
            column,

        "Real dtype":
            real_dtype,

        "Synthetic dtype":
            synthetic_dtype,

        "Match":
            dtype_match

    })


dtype_comparison_df = pd.DataFrame(
    dtype_comparison
)

print()
print("=" * 75)
print("DATA TYPE COMPARISON")
print("=" * 75)

display(
    dtype_comparison_df
)


# ------------------------------------------------------------
# 6. Duplicate rows
# ------------------------------------------------------------

real_duplicate_count = int(
    df_quality_real.duplicated()
    .sum()
)

synthetic_duplicate_count = int(
    df_quality_synthetic.duplicated()
    .sum()
)

real_duplicate_rate = (
    real_duplicate_count
    /
    max(
        real_row_count,
        1
    )
)

synthetic_duplicate_rate = (
    synthetic_duplicate_count
    /
    max(
        synthetic_row_count,
        1
    )
)

print()
print("=" * 75)
print("DUPLICATE ANALYSIS")
print("=" * 75)

print(
    f"Real duplicate rows      : "
    f"{real_duplicate_count}"
)

print(
    f"Synthetic duplicate rows : "
    f"{synthetic_duplicate_count}"
)

print(
    f"Real duplicate rate      : "
    f"{real_duplicate_rate:.4f}"
)

print(
    f"Synthetic duplicate rate : "
    f"{synthetic_duplicate_rate:.4f}"
)


# ------------------------------------------------------------
# 7. Structural validation score
# ------------------------------------------------------------

structure_checks = {

    "column_count":
        real_column_count
        ==
        synthetic_column_count,

    "column_order":
        column_order_match,

    "missing_columns":
        len(missing_columns) == 0,

    "extra_columns":
        len(extra_columns) == 0

}

structural_quality_score = (
    sum(
        structure_checks.values()
    )
    /
    len(structure_checks)
)

print()
print("=" * 75)
print(
    "STRUCTURAL QUALITY SCORE"
)
print("=" * 75)

print(
    f"{structural_quality_score:.4f}"
)

# ============================================================
# Cell 4 — Completeness & Missing-Value Fidelity
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — COMPLETENESS & MISSINGNESS FIDELITY"
)
print("=" * 75)


# ============================================================
# 1. Calculate Missingness Statistics
# ============================================================

missingness_results = []


for column in df_quality_real.columns:

    real_missing_count = int(
        df_quality_real[
            column
        ].isna().sum()
    )

    synthetic_missing_count = int(
        df_quality_synthetic[
            column
        ].isna().sum()
    )


    real_missing_rate = (
        real_missing_count
        /
        max(
            len(df_quality_real),
            1
        )
    )

    synthetic_missing_rate = (
        synthetic_missing_count
        /
        max(
            len(df_quality_synthetic),
            1
        )
    )


    missingness_difference = abs(
        real_missing_rate
        -
        synthetic_missing_rate
    )


    # --------------------------------------------------------
    # Similarity
    # --------------------------------------------------------

    missingness_similarity = max(
        0.0,
        1.0
        -
        missingness_difference
    )


    missingness_results.append({

        "Column":
            column,

        "Real Missing Count":
            real_missing_count,

        "Synthetic Missing Count":
            synthetic_missing_count,

        "Real Missing Rate":
            round(
                float(
                    real_missing_rate
                ),
                6
            ),

        "Synthetic Missing Rate":
            round(
                float(
                    synthetic_missing_rate
                ),
                6
            ),

        "Missingness Difference":
            round(
                float(
                    missingness_difference
                ),
                6
            ),

        "Missingness Similarity":
            round(
                float(
                    missingness_similarity
                ),
                6
            )

    })


missingness_fidelity_df = pd.DataFrame(
    missingness_results
)


# ============================================================
# 2. Display Results
# ============================================================

print()

display(
    missingness_fidelity_df
)


# ============================================================
# 3. Overall Missingness Fidelity
# ============================================================

if (
    not missingness_fidelity_df.empty
):

    completeness_fidelity_score = float(
        missingness_fidelity_df[
            "Missingness Similarity"
        ].mean()
    )

else:

    completeness_fidelity_score = 1.0


print()

print("=" * 75)
print(
    "COMPLETENESS FIDELITY SCORE"
)
print("=" * 75)

print()

print(
    f"⭐ Completeness fidelity : "
    f"{completeness_fidelity_score:.4f}"
)

# ============================================================
# Cell 5 — Semantic Data-Type Compatibility
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — SEMANTIC DATA-TYPE COMPATIBILITY"
)
print("=" * 75)


semantic_dtype_results = []


for column in df_quality_real.columns:

    real_series = (
        df_quality_real[column]
    )

    synthetic_series = (
        df_quality_synthetic[column]
    )


    # --------------------------------------------------------
    # Identifier
    # --------------------------------------------------------

    if column in quality_identifier_columns:

        semantic_type = "IDENTIFIER"

        compatible = (
            real_series.dtype == object
            and
            synthetic_series.dtype == object
        )


    # --------------------------------------------------------
    # Datetime
    # --------------------------------------------------------

    elif column in quality_datetime_columns:

        semantic_type = "DATETIME"


        real_parsed = pd.to_datetime(
            real_series,
            errors="coerce"
        )

        synthetic_parsed = pd.to_datetime(
            synthetic_series,
            errors="coerce"
        )


        real_valid_ratio = (
            real_parsed.notna().mean()
        )

        synthetic_valid_ratio = (
            synthetic_parsed.notna().mean()
        )


        compatible = (
            real_valid_ratio >= 0.90
            and
            synthetic_valid_ratio >= 0.90
        )


    # --------------------------------------------------------
    # Numerical
    # --------------------------------------------------------

    elif column in quality_numerical_columns:

        semantic_type = "NUMERICAL"

        compatible = (
            pd.api.types.is_numeric_dtype(
                real_series
            )
            and
            pd.api.types.is_numeric_dtype(
                synthetic_series
            )
        )


    # --------------------------------------------------------
    # Categorical
    # --------------------------------------------------------

    else:

        semantic_type = "CATEGORICAL"

        compatible = (
            synthetic_series.dtype
            == object
            or
            pd.api.types.is_categorical_dtype(
                synthetic_series
            )
        )


    semantic_dtype_results.append({

        "Column":
            column,

        "Expected Semantic Type":
            semantic_type,

        "Real Pandas Type":
            str(
                real_series.dtype
            ),

        "Synthetic Pandas Type":
            str(
                synthetic_series.dtype
            ),

        "Semantic Compatible":
            bool(
                compatible
            )

    })


semantic_dtype_df = pd.DataFrame(
    semantic_dtype_results
)


display(
    semantic_dtype_df
)


# ============================================================
# Semantic Type Score
# ============================================================

semantic_dtype_score = float(
    semantic_dtype_df[
        "Semantic Compatible"
    ].mean()
)


print()

print(
    f"⭐ Semantic dtype compatibility : "
    f"{semantic_dtype_score:.4f}"
)

# ============================================================
# Cell 6 — Normalize Datetime Columns for Evaluation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — EVALUATION DATETIME NORMALIZATION"
)
print("=" * 75)


df_quality_real_eval = (
    df_quality_real.copy(
        deep=True
    )
)

df_quality_synthetic_eval = (
    df_quality_synthetic.copy(
        deep=True
    )
)


for column in quality_datetime_columns:

    # --------------------------------------------------------
    # Real
    # --------------------------------------------------------

    df_quality_real_eval[
        column
    ] = pd.to_datetime(

        df_quality_real_eval[
            column
        ],

        errors="coerce"

    )


    # --------------------------------------------------------
    # Synthetic
    # --------------------------------------------------------

    df_quality_synthetic_eval[
        column
    ] = pd.to_datetime(

        df_quality_synthetic_eval[
            column
        ],

        errors="coerce"

    )


    print(
        f"✅ Normalized for evaluation: "
        f"{column}"
    )


print()

print(
    "Evaluation copies created."
)

print(
    "Original datasets were not modified."
)

# ============================================================
# Cell 7 — Datetime Parsing Validation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — DATETIME PARSING VALIDATION"
)
print("=" * 75)


datetime_validation_results = []


for column in quality_datetime_columns:

    real_valid = int(
        df_quality_real_eval[
            column
        ].notna().sum()
    )

    synthetic_valid = int(
        df_quality_synthetic_eval[
            column
        ].notna().sum()
    )


    real_total = len(
        df_quality_real_eval
    )

    synthetic_total = len(
        df_quality_synthetic_eval
    )


    real_valid_ratio = (
        real_valid
        /
        max(
            real_total,
            1
        )
    )

    synthetic_valid_ratio = (
        synthetic_valid
        /
        max(
            synthetic_total,
            1
        )
    )


    datetime_similarity = max(
        0.0,
        1.0
        -
        abs(
            real_valid_ratio
            -
            synthetic_valid_ratio
        )
    )


    datetime_validation_results.append({

        "Column":
            column,

        "Real Valid Dates":
            real_valid,

        "Synthetic Valid Dates":
            synthetic_valid,

        "Real Valid Ratio":
            round(
                real_valid_ratio,
                6
            ),

        "Synthetic Valid Ratio":
            round(
                synthetic_valid_ratio,
                6
            ),

        "Datetime Similarity":
            round(
                datetime_similarity,
                6
            )

    })


datetime_validation_df = pd.DataFrame(
    datetime_validation_results
)


display(
    datetime_validation_df
)


if not datetime_validation_df.empty:

    datetime_fidelity_score = float(
        datetime_validation_df[
            "Datetime Similarity"
        ].mean()
    )

else:

    datetime_fidelity_score = 1.0


print()

print(
    f"⭐ Datetime fidelity score : "
    f"{datetime_fidelity_score:.4f}"
)

# ============================================================
# Cell 8 — Completeness Validation Summary
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — COMPLETENESS VALIDATION SUMMARY"
)
print("=" * 75)

print()

print(
    f"Completeness fidelity : "
    f"{completeness_fidelity_score:.4f}"
)

print(
    f"Semantic dtype score  : "
    f"{semantic_dtype_score:.4f}"
)

print(
    f"Datetime fidelity     : "
    f"{datetime_fidelity_score:.4f}"
)


# ------------------------------------------------------------
# Combined completeness score
# ------------------------------------------------------------

completeness_quality_score = (

    0.50
    *
    completeness_fidelity_score

    +

    0.25
    *
    semantic_dtype_score

    +

    0.25
    *
    datetime_fidelity_score

)


print()

print(
    f"⭐ COMPLETENESS QUALITY SCORE : "
    f"{completeness_quality_score:.4f}"
)


if completeness_quality_score >= 0.90:

    print(
        "🟢 Completeness quality: EXCELLENT"
    )

elif completeness_quality_score >= 0.75:

    print(
        "🟡 Completeness quality: ACCEPTABLE"
    )

else:

    print(
        "🔴 Completeness quality: NEEDS IMPROVEMENT"
    )

# ============================================================
# Cell 8 — Completeness Validation Summary
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — COMPLETENESS VALIDATION SUMMARY"
)
print("=" * 75)

print()

print(
    f"Completeness fidelity : "
    f"{completeness_fidelity_score:.4f}"
)

print(
    f"Semantic dtype score  : "
    f"{semantic_dtype_score:.4f}"
)

print(
    f"Datetime fidelity     : "
    f"{datetime_fidelity_score:.4f}"
)


# ------------------------------------------------------------
# Combined completeness score
# ------------------------------------------------------------

completeness_quality_score = (

    0.50
    *
    completeness_fidelity_score

    +

    0.25
    *
    semantic_dtype_score

    +

    0.25
    *
    datetime_fidelity_score

)


print()

print(
    f"⭐ COMPLETENESS QUALITY SCORE : "
    f"{completeness_quality_score:.4f}"
)


if completeness_quality_score >= 0.90:

    print(
        "🟢 Completeness quality: EXCELLENT"
    )

elif completeness_quality_score >= 0.75:

    print(
        "🟡 Completeness quality: ACCEPTABLE"
    )

else:

    print(
        "🔴 Completeness quality: NEEDS IMPROVEMENT"
    )

# ============================================================
# Cell 9 — Numerical Distribution Fidelity
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — NUMERICAL DISTRIBUTION FIDELITY"
)
print("=" * 75)


numerical_distribution_results = []


# ============================================================
# 1. Check whether numerical columns exist
# ============================================================

if not quality_numerical_columns:

    print()
    print(
        "ℹ️ No numerical columns detected."
    )

    print(
        "Numerical distribution evaluation "
        "will be skipped."
    )

    numerical_fidelity_score = 1.0


else:

    # ========================================================
    # 2. Evaluate each numerical column
    # ========================================================

    for column in quality_numerical_columns:

        real_values = pd.to_numeric(

            df_quality_real_eval[
                column
            ],

            errors="coerce"

        ).dropna().to_numpy()


        synthetic_values = pd.to_numeric(

            df_quality_synthetic_eval[
                column
            ],

            errors="coerce"

        ).dropna().to_numpy()


        # ----------------------------------------------------
        # Empty-column protection
        # ----------------------------------------------------

        if (
            len(real_values) == 0
            or
            len(synthetic_values) == 0
        ):

            numerical_distribution_results.append({

                "Column":
                    column,

                "Real Count":
                    int(
                        len(real_values)
                    ),

                "Synthetic Count":
                    int(
                        len(synthetic_values)
                    ),

                "KS Statistic":
                    None,

                "KS Similarity":
                    0.0,

                "Wasserstein Distance":
                    None,

                "Wasserstein Similarity":
                    0.0,

                "Distribution Similarity":
                    0.0

            })

            continue


        # ----------------------------------------------------
        # KS test
        # ----------------------------------------------------

        ks_result = ks_2samp(

            real_values,

            synthetic_values

        )


        ks_statistic = float(
            ks_result.statistic
        )


        ks_similarity = max(

            0.0,

            1.0
            -
            ks_statistic

        )


        # ----------------------------------------------------
        # Wasserstein distance
        # ----------------------------------------------------

        wasserstein_value = float(

            wasserstein_distance(

                real_values,

                synthetic_values

            )

        )


        # ----------------------------------------------------
        # Normalize Wasserstein distance
        #
        # We use the real distribution range so that
        # columns with different scales remain comparable.
        # ----------------------------------------------------

        real_range = (

            float(
                np.max(real_values)
            )
            -
            float(
                np.min(real_values)
            )

        )


        if real_range > 0:

            normalized_wasserstein = (

                wasserstein_value
                /
                real_range

            )

        else:

            normalized_wasserstein = (

                0.0
                if np.isclose(
                    wasserstein_value,
                    0.0
                )
                else 1.0

            )


        wasserstein_similarity = max(

            0.0,

            1.0
            -
            min(
                normalized_wasserstein,
                1.0
            )

        )


        # ----------------------------------------------------
        # Combined distribution similarity
        # ----------------------------------------------------

        distribution_similarity = (

            0.50
            *
            ks_similarity

            +

            0.50
            *
            wasserstein_similarity

        )


        numerical_distribution_results.append({

            "Column":
                column,

            "Real Count":
                int(
                    len(real_values)
                ),

            "Synthetic Count":
                int(
                    len(synthetic_values)
                ),

            "KS Statistic":
                round(
                    ks_statistic,
                    6
                ),

            "KS Similarity":
                round(
                    ks_similarity,
                    6
                ),

            "Wasserstein Distance":
                round(
                    wasserstein_value,
                    6
                ),

            "Normalized Wasserstein":
                round(
                    normalized_wasserstein,
                    6
                ),

            "Wasserstein Similarity":
                round(
                    wasserstein_similarity,
                    6
                ),

            "Distribution Similarity":
                round(
                    distribution_similarity,
                    6
                )

        })


    # ========================================================
    # 3. Build results dataframe
    # ========================================================

    numerical_distribution_df = pd.DataFrame(

        numerical_distribution_results

    )


    print()

    display(
        numerical_distribution_df
    )


    # ========================================================
    # 4. Overall numerical fidelity
    # ========================================================

    if (
        not numerical_distribution_df.empty
    ):

        numerical_fidelity_score = float(

            numerical_distribution_df[
                "Distribution Similarity"
            ]
            .dropna()
            .mean()

        )

    else:

        numerical_fidelity_score = 1.0


# ============================================================
# 5. Final score
# ============================================================

print()

print("=" * 75)
print(
    "NUMERICAL FIDELITY SCORE"
)
print("=" * 75)

print()

print(
    f"⭐ Numerical fidelity : "
    f"{numerical_fidelity_score:.4f}"
)

# ============================================================
# Cell 10 — Numerical Distribution Quality Classification
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — NUMERICAL QUALITY CLASSIFICATION"
)
print("=" * 75)

print()


if numerical_fidelity_score >= 0.90:

    numerical_quality_status = (
        "EXCELLENT"
    )

    print(
        "🟢 Numerical distribution quality: "
        "EXCELLENT"
    )


elif numerical_fidelity_score >= 0.75:

    numerical_quality_status = (
        "GOOD"
    )

    print(
        "🟢 Numerical distribution quality: "
        "GOOD"
    )


elif numerical_fidelity_score >= 0.60:

    numerical_quality_status = (
        "MODERATE"
    )

    print(
        "🟡 Numerical distribution quality: "
        "MODERATE"
    )


else:

    numerical_quality_status = (
        "WEAK"
    )

    print(
        "🔴 Numerical distribution quality: "
        "WEAK"
    )


print()

print(
    f"Score : "
    f"{numerical_fidelity_score:.4f}"
)

print(
    f"Status: "
    f"{numerical_quality_status}"
)

# ============================================================
# Cell 11 — Save Numerical Evaluation
# ============================================================

numerical_report_path = os.path.join(

    QUALITY_REPORT_DIR,

    "numerical_distribution_fidelity.csv"

)


if (
    "numerical_distribution_df"
    in globals()
):

    numerical_distribution_df.to_csv(

        numerical_report_path,

        index=False

    )

else:

    # Create an empty but valid report when
    # the dataset has no numerical columns.

    pd.DataFrame({

        "Column": [],

        "Distribution Similarity": []

    }).to_csv(

        numerical_report_path,

        index=False

    )


print(
    "✅ Numerical fidelity report saved:"
)

print(
    numerical_report_path
)

# ============================================================
# Cell 12 — Numerical Evaluation Summary
# ============================================================

numerical_evaluation_summary = {

    "columns_evaluated":
        int(
            len(
                quality_numerical_columns
            )
        ),

    "fidelity_score":
        float(
            numerical_fidelity_score
        ),

    "quality_status":
        numerical_quality_status,

    "report":
        numerical_report_path

}


print("=" * 75)
print(
    "GENEDA AI — NUMERICAL EVALUATION SUMMARY"
)
print("=" * 75)

print()

print(
    json.dumps(
        numerical_evaluation_summary,
        indent=4
    )
)

# ============================================================
# Cell 13 — Categorical Distribution Fidelity
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CATEGORICAL DISTRIBUTION FIDELITY"
)
print("=" * 75)


categorical_distribution_results = []


# ============================================================
# 1. Evaluate each categorical column
# ============================================================

for column in quality_categorical_columns:

    real_series = (
        df_quality_real_eval[column]
        .fillna("__MISSING__")
        .astype(str)
    )

    synthetic_series = (
        df_quality_synthetic_eval[column]
        .fillna("__MISSING__")
        .astype(str)
    )


    # --------------------------------------------------------
    # Obtain all categories from both datasets
    # --------------------------------------------------------

    categories = sorted(
        set(real_series.unique())
        |
        set(synthetic_series.unique())
    )


    if not categories:

        continue


    # --------------------------------------------------------
    # Frequency distributions
    # --------------------------------------------------------

    real_counts = (
        real_series
        .value_counts()
        .reindex(
            categories,
            fill_value=0
        )
    )

    synthetic_counts = (
        synthetic_series
        .value_counts()
        .reindex(
            categories,
            fill_value=0
        )
    )


    real_probabilities = (
        real_counts
        /
        max(
            real_counts.sum(),
            1
        )
    ).to_numpy(
        dtype=float
    )


    synthetic_probabilities = (
        synthetic_counts
        /
        max(
            synthetic_counts.sum(),
            1
        )
    ).to_numpy(
        dtype=float
    )


    # --------------------------------------------------------
    # Jensen-Shannon divergence
    # --------------------------------------------------------

    js_divergence = float(

        jensenshannon(
            real_probabilities,
            synthetic_probabilities
        )

    )


    # scipy returns distance in [0, 1]
    # for probability distributions.
    js_similarity = max(

        0.0,

        1.0
        -
        js_divergence

    )


    # --------------------------------------------------------
    # Total variation similarity
    # --------------------------------------------------------

    total_variation_distance = (

        0.5
        *
        np.sum(
            np.abs(
                real_probabilities
                -
                synthetic_probabilities
            )
        )

    )


    frequency_similarity = max(

        0.0,

        1.0
        -
        total_variation_distance

    )


    # --------------------------------------------------------
    # Combined categorical fidelity
    # --------------------------------------------------------

    categorical_similarity = (

        0.50
        *
        js_similarity

        +

        0.50
        *
        frequency_similarity

    )


    # --------------------------------------------------------
    # New-category detection
    # --------------------------------------------------------

    real_categories = set(
        real_series.unique()
    )

    synthetic_categories = set(
        synthetic_series.unique()
    )


    unseen_synthetic_categories = (
        synthetic_categories
        -
        real_categories
    )


    unseen_category_rate = (

        len(
            unseen_synthetic_categories
        )
        /
        max(
            len(
                synthetic_categories
            ),
            1
        )

    )


    categorical_distribution_results.append({

        "Column":
            column,

        "Real Categories":
            int(
                len(
                    real_categories
                )
            ),

        "Synthetic Categories":
            int(
                len(
                    synthetic_categories
                )
            ),

        "Jensen-Shannon Divergence":
            round(
                js_divergence,
                6
            ),

        "JS Similarity":
            round(
                js_similarity,
                6
            ),

        "Total Variation Distance":
            round(
                total_variation_distance,
                6
            ),

        "Frequency Similarity":
            round(
                frequency_similarity,
                6
            ),

        "Categorical Similarity":
            round(
                categorical_similarity,
                6
            ),

        "Unseen Synthetic Categories":
            int(
                len(
                    unseen_synthetic_categories
                )
            ),

        "Unseen Category Rate":
            round(
                unseen_category_rate,
                6
            )

    })


# ============================================================
# 2. Build Results DataFrame
# ============================================================

categorical_distribution_df = pd.DataFrame(

    categorical_distribution_results

)


print()

if (
    categorical_distribution_df.empty
):

    print(
        "ℹ️ No categorical columns available "
        "for evaluation."
    )

else:

    display(
        categorical_distribution_df
    )


# ============================================================
# 3. Overall Categorical Fidelity
# ============================================================

if (
    not categorical_distribution_df.empty
):

    categorical_fidelity_score = float(

        categorical_distribution_df[
            "Categorical Similarity"
        ]
        .mean()

    )

else:

    categorical_fidelity_score = 1.0


print()

print("=" * 75)
print(
    "CATEGORICAL FIDELITY SCORE"
)
print("=" * 75)

print()

print(
    f"⭐ Categorical fidelity : "
    f"{categorical_fidelity_score:.4f}"
)

# ============================================================
# Cell 14 — Category Frequency Comparison
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CATEGORY FREQUENCY COMPARISON"
)
print("=" * 75)


category_frequency_results = []


for column in quality_categorical_columns:

    real_counts = (

        df_quality_real_eval[
            column
        ]

        .fillna("__MISSING__")

        .astype(str)

        .value_counts(
            normalize=True
        )

    )


    synthetic_counts = (

        df_quality_synthetic_eval[
            column
        ]

        .fillna("__MISSING__")

        .astype(str)

        .value_counts(
            normalize=True
        )

    )


    all_categories = sorted(

        set(
            real_counts.index
        )

        |

        set(
            synthetic_counts.index
        )

    )


    for category in all_categories:

        real_frequency = float(

            real_counts.get(
                category,
                0.0
            )

        )


        synthetic_frequency = float(

            synthetic_counts.get(
                category,
                0.0
            )

        )


        frequency_difference = abs(

            real_frequency
            -
            synthetic_frequency

        )


        category_frequency_results.append({

            "Column":
                column,

            "Category":
                category,

            "Real Frequency":
                round(
                    real_frequency,
                    6
                ),

            "Synthetic Frequency":
                round(
                    synthetic_frequency,
                    6
                ),

            "Absolute Difference":
                round(
                    frequency_difference,
                    6
                )

        })


category_frequency_df = pd.DataFrame(

    category_frequency_results

)


display(
    category_frequency_df
)

# ============================================================
# Cell 15 — Weak Categorical Regions
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — WEAK CATEGORICAL REGIONS"
)
print("=" * 75)


WEAK_CATEGORY_THRESHOLD = 0.15


weak_categorical_regions = []


if not category_frequency_df.empty:

    for _, row in (
        category_frequency_df.iterrows()
    ):

        difference = float(

            row[
                "Absolute Difference"
            ]

        )


        if (
            difference
            >=
            WEAK_CATEGORY_THRESHOLD
        ):

            weak_categorical_regions.append({

                "Column":
                    row["Column"],

                "Category":
                    row["Category"],

                "Real Frequency":
                    row[
                        "Real Frequency"
                    ],

                "Synthetic Frequency":
                    row[
                        "Synthetic Frequency"
                    ],

                "Absolute Difference":
                    difference,

                "Region Type":
                    "CATEGORICAL_DISTRIBUTION"

            })


weak_categorical_regions_df = pd.DataFrame(

    weak_categorical_regions

)


print()

if (
    weak_categorical_regions_df.empty
):

    print(
        "🟢 No weak categorical regions detected."
    )

else:

    print(
        f"⚠️ Weak categorical regions: "
        f"{len(weak_categorical_regions_df)}"
    )

    display(
        weak_categorical_regions_df
    )

# ============================================================
# Cell 16 — Categorical Quality Classification
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CATEGORICAL QUALITY CLASSIFICATION"
)
print("=" * 75)

print()


if categorical_fidelity_score >= 0.90:

    categorical_quality_status = (
        "EXCELLENT"
    )

elif categorical_fidelity_score >= 0.75:

    categorical_quality_status = (
        "GOOD"
    )

elif categorical_fidelity_score >= 0.60:

    categorical_quality_status = (
        "MODERATE"
    )

else:

    categorical_quality_status = (
        "WEAK"
    )


print(
    f"Categorical fidelity : "
    f"{categorical_fidelity_score:.4f}"
)

print(
    f"Quality status       : "
    f"{categorical_quality_status}"
)

print()

if (
    categorical_quality_status
    ==
    "EXCELLENT"
):

    print(
        "🟢 Categorical distributions "
        "are highly consistent."
    )

elif (
    categorical_quality_status
    ==
    "GOOD"
):

    print(
        "🟢 Categorical distributions "
        "are sufficiently consistent."
    )

elif (
    categorical_quality_status
    ==
    "MODERATE"
):

    print(
        "🟡 Some categorical distributions "
        "may require refinement."
    )

else:

    print(
        "🔴 Significant categorical "
        "distribution differences detected."
    )

# ============================================================
# Cell 17 — Save Categorical Evaluation
# ============================================================

categorical_report_path = os.path.join(

    QUALITY_REPORT_DIR,

    "categorical_distribution_fidelity.csv"

)


categorical_distribution_df.to_csv(

    categorical_report_path,

    index=False

)


category_frequency_report_path = os.path.join(

    QUALITY_REPORT_DIR,

    "category_frequency_comparison.csv"

)


category_frequency_df.to_csv(

    category_frequency_report_path,

    index=False

)


print(
    "✅ Categorical fidelity report saved:"
)

print(
    categorical_report_path
)

print()

print(
    "✅ Category frequency report saved:"
)

print(
    category_frequency_report_path
)

# ============================================================
# Cell 18 — Categorical Evaluation Summary
# ============================================================

categorical_evaluation_summary = {

    "columns_evaluated":
        int(
            len(
                quality_categorical_columns
            )
        ),

    "fidelity_score":
        float(
            categorical_fidelity_score
        ),

    "quality_status":
        categorical_quality_status,

    "weak_regions":
        int(
            len(
                weak_categorical_regions_df
            )
        ),

    "categorical_report":
        categorical_report_path,

    "frequency_report":
        category_frequency_report_path

}


print("=" * 75)
print(
    "GENEDA AI — CATEGORICAL EVALUATION SUMMARY"
)
print("=" * 75)

print()

print(
    json.dumps(
        categorical_evaluation_summary,
        indent=4
    )
)

# ============================================================
# Cell 19 — Datetime Distribution Fidelity
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — DATETIME DISTRIBUTION FIDELITY"
)
print("=" * 75)


datetime_distribution_results = []


# ============================================================
# 1. Evaluate each datetime column
# ============================================================

for column in quality_datetime_columns:

    real_dates = (
        pd.to_datetime(
            df_quality_real_eval[column],
            errors="coerce"
        )
        .dropna()
    )

    synthetic_dates = (
        pd.to_datetime(
            df_quality_synthetic_eval[column],
            errors="coerce"
        )
        .dropna()
    )


    # --------------------------------------------------------
    # Empty protection
    # --------------------------------------------------------

    if (
        len(real_dates) == 0
        or
        len(synthetic_dates) == 0
    ):

        continue


    # ========================================================
    # 2. Date Range Similarity
    # ========================================================

    real_min = real_dates.min()
    real_max = real_dates.max()

    synthetic_min = synthetic_dates.min()
    synthetic_max = synthetic_dates.max()


    real_span = (
        real_max
        -
        real_min
    ).total_seconds()


    synthetic_span = (
        synthetic_max
        -
        synthetic_min
    ).total_seconds()


    if real_span > 0:

        range_similarity = max(

            0.0,

            1.0
            -
            abs(
                real_span
                -
                synthetic_span
            )
            /
            real_span

        )

    else:

        range_similarity = (

            1.0
            if synthetic_span == 0
            else 0.0

        )


    # ========================================================
    # 3. Weekday Distribution
    # ========================================================

    real_weekday = (
        real_dates
        .dt.dayofweek
        .value_counts(
            normalize=True
        )
        .reindex(
            range(7),
            fill_value=0
        )
        .to_numpy()
    )


    synthetic_weekday = (
        synthetic_dates
        .dt.dayofweek
        .value_counts(
            normalize=True
        )
        .reindex(
            range(7),
            fill_value=0
        )
        .to_numpy()
    )


    weekday_difference = (

        0.5
        *
        np.sum(
            np.abs(
                real_weekday
                -
                synthetic_weekday
            )
        )

    )


    weekday_similarity = max(

        0.0,

        1.0
        -
        weekday_difference

    )


    # ========================================================
    # 4. Month Distribution
    # ========================================================

    real_month = (
        real_dates
        .dt.month
        .value_counts(
            normalize=True
        )
        .reindex(
            range(1, 13),
            fill_value=0
        )
        .to_numpy()
    )


    synthetic_month = (
        synthetic_dates
        .dt.month
        .value_counts(
            normalize=True
        )
        .reindex(
            range(1, 13),
            fill_value=0
        )
        .to_numpy()
    )


    month_difference = (

        0.5
        *
        np.sum(
            np.abs(
                real_month
                -
                synthetic_month
            )
        )

    )


    month_similarity = max(

        0.0,

        1.0
        -
        month_difference

    )


    # ========================================================
    # 5. Year Distribution
    # ========================================================

    real_year = (
        real_dates
        .dt.year
        .value_counts(
            normalize=True
        )
    )


    synthetic_year = (
        synthetic_dates
        .dt.year
        .value_counts(
            normalize=True
        )
    )


    all_years = sorted(

        set(
            real_year.index
        )
        |
        set(
            synthetic_year.index
        )

    )


    real_year_probs = (
        real_year
        .reindex(
            all_years,
            fill_value=0
        )
        .to_numpy()
    )


    synthetic_year_probs = (
        synthetic_year
        .reindex(
            all_years,
            fill_value=0
        )
        .to_numpy()
    )


    if len(all_years) > 1:

        year_js = float(

            jensenshannon(
                real_year_probs,
                synthetic_year_probs
            )

        )

        year_similarity = max(
            0.0,
            1.0 - year_js
        )

    else:

        year_similarity = 1.0


    # ========================================================
    # 6. Combined Datetime Fidelity
    # ========================================================

    datetime_similarity = (

        0.30
        *
        range_similarity

        +

        0.25
        *
        weekday_similarity

        +

        0.25
        *
        month_similarity

        +

        0.20
        *
        year_similarity

    )


    datetime_distribution_results.append({

        "Column":
            column,

        "Real Minimum":
            str(
                real_min
            ),

        "Real Maximum":
            str(
                real_max
            ),

        "Synthetic Minimum":
            str(
                synthetic_min
            ),

        "Synthetic Maximum":
            str(
                synthetic_max
            ),

        "Range Similarity":
            round(
                float(
                    range_similarity
                ),
                6
            ),

        "Weekday Similarity":
            round(
                float(
                    weekday_similarity
                ),
                6
            ),

        "Month Similarity":
            round(
                float(
                    month_similarity
                ),
                6
            ),

        "Year Similarity":
            round(
                float(
                    year_similarity
                ),
                6
            ),

        "Datetime Similarity":
            round(
                float(
                    datetime_similarity
                ),
                6
            )

    })


# ============================================================
# 7. Results DataFrame
# ============================================================

datetime_distribution_df = pd.DataFrame(
    datetime_distribution_results
)


print()

if datetime_distribution_df.empty:

    print(
        "ℹ️ No datetime columns available "
        "for evaluation."
    )

    datetime_distribution_fidelity_score = 1.0

else:

    display(
        datetime_distribution_df
    )

    datetime_distribution_fidelity_score = float(

        datetime_distribution_df[
            "Datetime Similarity"
        ]
        .mean()

    )


# ============================================================
# 8. Final Score
# ============================================================

print()

print("=" * 75)
print(
    "DATETIME FIDELITY SCORE"
)
print("=" * 75)

print()

print(
    f"⭐ Datetime distribution fidelity : "
    f"{datetime_distribution_fidelity_score:.4f}"
)

# ============================================================
# Cell 20 — Datetime Weak-Region Detection
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — WEAK DATETIME REGIONS"
)
print("=" * 75)


DATETIME_WEAK_THRESHOLD = 0.75


weak_datetime_regions = []


if not datetime_distribution_df.empty:

    for _, row in (
        datetime_distribution_df.iterrows()
    ):

        score = float(
            row[
                "Datetime Similarity"
            ]
        )


        if score < DATETIME_WEAK_THRESHOLD:

            weak_datetime_regions.append({

                "Column":
                    row["Column"],

                "Region Type":
                    "DATETIME_DISTRIBUTION",

                "Datetime Similarity":
                    score,

                "Range Similarity":
                    row[
                        "Range Similarity"
                    ],

                "Weekday Similarity":
                    row[
                        "Weekday Similarity"
                    ],

                "Month Similarity":
                    row[
                        "Month Similarity"
                    ],

                "Year Similarity":
                    row[
                        "Year Similarity"
                    ]

            })


weak_datetime_regions_df = pd.DataFrame(
    weak_datetime_regions
)


print()

if weak_datetime_regions_df.empty:

    print(
        "🟢 No weak datetime regions detected."
    )

else:

    print(
        f"⚠️ Weak datetime regions: "
        f"{len(weak_datetime_regions_df)}"
    )

    display(
        weak_datetime_regions_df
    )

# ============================================================
# Cell 21 — Time-of-Day Distribution Fidelity
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — TIME-OF-DAY DISTRIBUTION FIDELITY"
)
print("=" * 75)


time_distribution_results = []


for column in quality_datetime_columns:

    # This block is primarily for true datetime columns.
    # appointment_time is handled separately below.

    continue


# ============================================================
# Find time-like columns
# ============================================================

time_like_columns = []


for column in df_quality_real.columns:

    if column in quality_datetime_columns:
        continue

    real_sample = (
        df_quality_real[
            column
        ]
        .dropna()
        .astype(str)
        .head(100)
    )


    if real_sample.empty:
        continue


    parsed_time = pd.to_datetime(
        real_sample,
        errors="coerce"
    )


    valid_ratio = (
        parsed_time.notna().mean()
    )


    if valid_ratio >= 0.80:

        time_like_columns.append(
            column
        )


print()

print(
    "Time-like columns detected:"
)

if time_like_columns:

    for column in time_like_columns:

        print(
            f"  • {column}"
        )

else:

    print(
        "  None"
    )

# ============================================================
# Cell 22 — Evaluate Time-of-Day Patterns
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — TIME PATTERN ANALYSIS"
)
print("=" * 75)


time_pattern_results = []


for column in time_like_columns:

    real_time = pd.to_datetime(

        df_quality_real[
            column
        ],

        errors="coerce"

    )


    synthetic_time = pd.to_datetime(

        df_quality_synthetic[
            column
        ],

        errors="coerce"

    )


    real_time = real_time.dropna()
    synthetic_time = synthetic_time.dropna()


    if (
        len(real_time) == 0
        or
        len(synthetic_time) == 0
    ):

        continue


    # --------------------------------------------------------
    # Convert time to minutes from midnight
    # --------------------------------------------------------

    real_minutes = (

        real_time.dt.hour * 60

        +

        real_time.dt.minute

        +

        real_time.dt.second / 60.0

    )


    synthetic_minutes = (

        synthetic_time.dt.hour * 60

        +

        synthetic_time.dt.minute

        +

        synthetic_time.dt.second / 60.0

    )


    # --------------------------------------------------------
    # Mean time
    # --------------------------------------------------------

    real_mean_time = float(
        real_minutes.mean()
    )

    synthetic_mean_time = float(
        synthetic_minutes.mean()
    )


    mean_difference = abs(

        real_mean_time
        -
        synthetic_mean_time

    )


    mean_time_similarity = max(

        0.0,

        1.0
        -
        (
            mean_difference
            /
            720.0
        )

    )


    # --------------------------------------------------------
    # Hour distribution
    # --------------------------------------------------------

    real_hours = (
        real_time.dt.hour
        .value_counts(
            normalize=True
        )
        .reindex(
            range(24),
            fill_value=0
        )
        .to_numpy()
    )


    synthetic_hours = (
        synthetic_time.dt.hour
        .value_counts(
            normalize=True
        )
        .reindex(
            range(24),
            fill_value=0
        )
        .to_numpy()
    )


    hour_difference = (

        0.5
        *
        np.sum(
            np.abs(
                real_hours
                -
                synthetic_hours
            )
        )

    )


    hour_similarity = max(

        0.0,

        1.0
        -
        hour_difference

    )


    # --------------------------------------------------------
    # Combined time fidelity
    # --------------------------------------------------------

    time_similarity = (

        0.40
        *
        mean_time_similarity

        +

        0.60
        *
        hour_similarity

    )


    time_pattern_results.append({

        "Column":
            column,

        "Real Mean Minute":
            round(
                real_mean_time,
                2
            ),

        "Synthetic Mean Minute":
            round(
                synthetic_mean_time,
                2
            ),

        "Mean Time Similarity":
            round(
                mean_time_similarity,
                6
            ),

        "Hour Distribution Similarity":
            round(
                hour_similarity,
                6
            ),

        "Time Pattern Similarity":
            round(
                time_similarity,
                6
            )

    })


time_pattern_df = pd.DataFrame(
    time_pattern_results
)


if time_pattern_df.empty:

    time_pattern_fidelity_score = 1.0

    print()
    print(
        "ℹ️ No time-of-day columns available."
    )

else:

    display(
        time_pattern_df
    )

    time_pattern_fidelity_score = float(

        time_pattern_df[
            "Time Pattern Similarity"
        ]
        .mean()

    )


print()

print(
    f"⭐ Time-pattern fidelity : "
    f"{time_pattern_fidelity_score:.4f}"
)

# ============================================================
# Cell 23 — Save Datetime Evaluation
# ============================================================

datetime_report_path = os.path.join(

    QUALITY_REPORT_DIR,

    "datetime_distribution_fidelity.csv"

)


datetime_distribution_df.to_csv(

    datetime_report_path,

    index=False

)


time_pattern_report_path = os.path.join(

    QUALITY_REPORT_DIR,

    "time_pattern_fidelity.csv"

)


time_pattern_df.to_csv(

    time_pattern_report_path,

    index=False

)


print(
    "✅ Datetime distribution report saved:"
)

print(
    datetime_report_path
)

print()

print(
    "✅ Time-pattern report saved:"
)

print(
    time_pattern_report_path
)

# ============================================================
# Cell 24 — Datetime Evaluation Summary
# ============================================================

datetime_evaluation_summary = {

    "datetime_columns_evaluated":
        int(
            len(
                quality_datetime_columns
            )
        ),

    "datetime_fidelity_score":
        float(
            datetime_distribution_fidelity_score
        ),

    "time_like_columns_evaluated":
        int(
            len(
                time_like_columns
            )
        ),

    "time_pattern_fidelity_score":
        float(
            time_pattern_fidelity_score
        ),

    "weak_datetime_regions":
        int(
            len(
                weak_datetime_regions_df
            )
        ),

    "datetime_report":
        datetime_report_path,

    "time_pattern_report":
        time_pattern_report_path

}


print("=" * 75)
print(
    "GENEDA AI — DATETIME EVALUATION SUMMARY"
)
print("=" * 75)

print()

print(
    json.dumps(
        datetime_evaluation_summary,
        indent=4
    )
)

# ============================================================
# Cell 19A — Robust Datetime / Time Column Detection
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — ROBUST DATETIME/TIME DETECTION"
)
print("=" * 75)


# ============================================================
# 1. Start with existing detected columns
# ============================================================

quality_datetime_columns = list(
    dict.fromkeys(
        quality_datetime_columns
        if "quality_datetime_columns" in globals()
        else []
    )
)


# ============================================================
# 2. Detect datetime columns from column names + values
# ============================================================

datetime_name_keywords = [

    "date",

    "datetime",

    "timestamp",

    "created_at",

    "updated_at",

    "birth_date",

    "dob",

    "appointment_date"

]


time_name_keywords = [

    "time",

    "appointment_time",

    "start_time",

    "end_time",

    "timestamp"

]


detected_datetime_columns = []

detected_time_columns = []


for column in df_quality_real.columns:

    column_lower = str(
        column
    ).strip().lower()


    # --------------------------------------------------------
    # Column-name evidence
    # --------------------------------------------------------

    datetime_name_match = any(

        keyword
        in
        column_lower

        for keyword
        in
        datetime_name_keywords

    )


    time_name_match = any(

        keyword
        in
        column_lower

        for keyword
        in
        time_name_keywords

    )


    # --------------------------------------------------------
    # Value-based parsing
    # --------------------------------------------------------

    sample = (

        df_quality_real[
            column
        ]

        .dropna()

        .astype(str)

        .head(200)

    )


    if sample.empty:

        continue


    # --------------------------------------------------------
    # Date parsing
    # --------------------------------------------------------

    parsed_datetime = pd.to_datetime(

        sample,

        errors="coerce"

    )


    datetime_parse_ratio = (

        parsed_datetime.notna().mean()

    )


    # --------------------------------------------------------
    # Time parsing
    # --------------------------------------------------------

    parsed_time = pd.to_datetime(

        sample,

        format="%H:%M:%S",

        errors="coerce"

    )


    time_parse_ratio = (

        parsed_time.notna().mean()

    )


    # --------------------------------------------------------
    # Datetime decision
    # --------------------------------------------------------

    if (

        datetime_name_match

        and

        datetime_parse_ratio >= 0.50

    ):

        detected_datetime_columns.append(
            column
        )


    elif (

        datetime_parse_ratio >= 0.90

        and

        not time_name_match

    ):

        detected_datetime_columns.append(
            column
        )


    # --------------------------------------------------------
    # Time decision
    # --------------------------------------------------------

    if (

        time_name_match

        and

        time_parse_ratio >= 0.50

    ):

        detected_time_columns.append(
            column
        )


# ============================================================
# 3. Merge with existing detection
# ============================================================

quality_datetime_columns = list(

    dict.fromkeys(

        quality_datetime_columns

        +

        detected_datetime_columns

    )

)


time_like_columns = list(

    dict.fromkeys(

        detected_time_columns

    )

)


# ============================================================
# 4. Remove time columns from datetime columns
# ============================================================

quality_datetime_columns = [

    column

    for column
    in quality_datetime_columns

    if column
    not in time_like_columns

]


# ============================================================
# 5. Display Detection
# ============================================================

print()

print(
    "Datetime columns detected:"
)

if quality_datetime_columns:

    for column in quality_datetime_columns:

        print(
            f"  ✓ {column}"
        )

else:

    print(
        "  None"
    )


print()

print(
    "Time-like columns detected:"
)

if time_like_columns:

    for column in time_like_columns:

        print(
            f"  ✓ {column}"
        )

else:

    print(
        "  None"
    )


# ============================================================
# 6. Safety Check
# ============================================================

if (

    "appointment_date"
    in
    df_quality_real.columns

):

    if (
        "appointment_date"
        not in
        quality_datetime_columns
    ):

        print()

        print(
            "⚠️ appointment_date exists "
            "but was not detected."
        )


if (

    "appointment_time"
    in
    df_quality_real.columns

):

    if (
        "appointment_time"
        not in
        time_like_columns
    ):

        print()

        print(
            "⚠️ appointment_time exists "
            "but was not detected."
        )

# ============================================================
# Cell 19A — Fixed Robust Datetime / Time Column Detection
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — ROBUST DATETIME/TIME DETECTION"
)
print("=" * 75)


# ============================================================
# 1. Initialize
# ============================================================

quality_datetime_columns = []
time_like_columns = []


datetime_detection_evidence = []


# ============================================================
# 2. Detection Keywords
# ============================================================

datetime_name_keywords = [

    "date",

    "datetime",

    "timestamp",

    "created_at",

    "updated_at",

    "birth_date",

    "dob",

    "appointment_date",

    "event_date",

    "visit_date",

    "start_date",

    "end_date"

]


time_name_keywords = [

    "time",

    "appointment_time",

    "start_time",

    "end_time",

    "visit_time"

]


# ============================================================
# 3. Placeholder Values
# ============================================================
#
# Privacy protection may replace actual values with tokens
# such as:
#
#     <DATE_TIME>
#     <DATE>
#     <TIME>
#
# Therefore value parsing alone cannot be trusted.
#
# ============================================================

placeholder_tokens = {

    "<DATE_TIME>",

    "<DATE>",

    "<DATETIME>",

    "<TIME>",

    "<TIMESTAMP>",

    "[DATE_TIME]",

    "[DATE]",

    "[TIME]",

    "DATE_TIME",

    "DATETIME",

    "TIMESTAMP"

}


# ============================================================
# 4. Scan Columns
# ============================================================

for column in df_quality_real.columns:

    column_name = str(
        column
    ).strip()

    column_lower = (
        column_name.lower()
    )


    # --------------------------------------------------------
    # Name-based evidence
    # --------------------------------------------------------

    datetime_name_match = any(

        keyword
        in
        column_lower

        for keyword
        in
        datetime_name_keywords

    )


    time_name_match = any(

        keyword
        in
        column_lower

        for keyword
        in
        time_name_keywords

    )


    # --------------------------------------------------------
    # Sample values
    # --------------------------------------------------------

    sample = (

        df_quality_real[
            column
        ]

        .dropna()

        .astype(str)

        .str.strip()

        .head(200)

    )


    datetime_parse_ratio = 0.0
    time_parse_ratio = 0.0

    placeholder_ratio = 0.0


    if not sample.empty:

        # ----------------------------------------------------
        # Placeholder detection
        # ----------------------------------------------------

        placeholder_ratio = (

            sample
            .isin(
                placeholder_tokens
            )
            .mean()

        )


        # ----------------------------------------------------
        # Date parsing
        # ----------------------------------------------------

        parsed_datetime = pd.to_datetime(

            sample,

            errors="coerce"

        )


        datetime_parse_ratio = (

            parsed_datetime
            .notna()
            .mean()

        )


        # ----------------------------------------------------
        # Time parsing
        # ----------------------------------------------------

        parsed_time = pd.to_datetime(

            sample,

            format="%H:%M:%S",

            errors="coerce"

        )


        time_parse_ratio = (

            parsed_time
            .notna()
            .mean()

        )


    # ========================================================
    # 5. Determine DATETIME
    # ========================================================
    #
    # Name evidence is sufficient when the column clearly
    # represents a date and values may have been protected.
    #
    # ========================================================

    datetime_detected = False
    datetime_reason = None


    if (

        datetime_name_match

        and

        placeholder_ratio >= 0.50

    ):

        datetime_detected = True

        datetime_reason = (
            "COLUMN_NAME + PROTECTED_PLACEHOLDER"
        )


    elif (

        datetime_name_match

        and

        datetime_parse_ratio >= 0.50

    ):

        datetime_detected = True

        datetime_reason = (
            "COLUMN_NAME + VALUE_PARSING"
        )


    elif (

        datetime_parse_ratio >= 0.90

        and

        not time_name_match

    ):

        datetime_detected = True

        datetime_reason = (
            "VALUE_PARSING"
        )


    # ========================================================
    # 6. Determine TIME
    # ========================================================

    time_detected = False
    time_reason = None


    if (

        time_name_match

        and

        time_parse_ratio >= 0.50

    ):

        time_detected = True

        time_reason = (
            "COLUMN_NAME + VALUE_PARSING"
        )


    elif (

        time_name_match

        and

        placeholder_ratio >= 0.50

    ):

        time_detected = True

        time_reason = (
            "COLUMN_NAME + PROTECTED_PLACEHOLDER"
        )


    # ========================================================
    # 7. Explicit appointment column handling
    # ========================================================
    #
    # This is important for the current dataset.
    #
    # ========================================================

    if column_lower == "appointment_date":

        datetime_detected = True

        datetime_reason = (
            "EXPLICIT_APPOINTMENT_DATE"
        )


    if column_lower == "appointment_time":

        time_detected = True

        time_reason = (
            "EXPLICIT_APPOINTMENT_TIME"
        )


    # ========================================================
    # 8. Store Detection Evidence
    # ========================================================

    datetime_detection_evidence.append({

        "Column":
            column,

        "Datetime Name Match":
            bool(
                datetime_name_match
            ),

        "Time Name Match":
            bool(
                time_name_match
            ),

        "Datetime Parse Ratio":
            round(
                float(
                    datetime_parse_ratio
                ),
                4
            ),

        "Time Parse Ratio":
            round(
                float(
                    time_parse_ratio
                ),
                4
            ),

        "Placeholder Ratio":
            round(
                float(
                    placeholder_ratio
                ),
                4
            ),

        "Datetime Detected":
            bool(
                datetime_detected
            ),

        "Datetime Reason":
            datetime_reason,

        "Time Detected":
            bool(
                time_detected
            ),

        "Time Reason":
            time_reason

    })


    # ========================================================
    # 9. Add to Final Groups
    # ========================================================

    if datetime_detected:

        quality_datetime_columns.append(
            column
        )


    if time_detected:

        time_like_columns.append(
            column
        )


# ============================================================
# 10. Remove Time Columns from Datetime Group
# ============================================================

quality_datetime_columns = [

    column

    for column
    in quality_datetime_columns

    if column
    not in time_like_columns

]


# ============================================================
# 11. Detection Evidence DataFrame
# ============================================================

datetime_detection_df = pd.DataFrame(

    datetime_detection_evidence

)


print()

display(
    datetime_detection_df
)


# ============================================================
# 12. Final Detection
# ============================================================

print()

print(
    "Datetime columns detected:"
)

if quality_datetime_columns:

    for column in quality_datetime_columns:

        print(
            f"  ✓ {column}"
        )

else:

    print(
        "  None"
    )


print()

print(
    "Time-like columns detected:"
)

if time_like_columns:

    for column in time_like_columns:

        print(
            f"  ✓ {column}"
        )

else:

    print(
        "  None"
    )


# ============================================================
# 13. Current Dataset Safety Check
# ============================================================

if (
    "appointment_date"
    in
    df_quality_real.columns
):

    if (
        "appointment_date"
        in
        quality_datetime_columns
    ):

        print()

        print(
            "✅ appointment_date correctly "
            "classified as DATETIME."
        )

    else:

        raise RuntimeError(
            "appointment_date exists but "
            "was not classified as DATETIME."
        )


if (
    "appointment_time"
    in
    df_quality_real.columns
):

    if (
        "appointment_time"
        in
        time_like_columns
    ):

        print(
            "✅ appointment_time correctly "
            "classified as TIME."
        )

    else:

        raise RuntimeError(
            "appointment_time exists but "
            "was not classified as TIME."
        )

# ============================================================
# Cell 19B — Check Actual Temporal Values
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — TEMPORAL VALUE AVAILABILITY CHECK"
)
print("=" * 75)


for column in quality_datetime_columns:

    sample = (

        df_quality_real[
            column
        ]

        .dropna()

        .astype(str)

        .head(20)

    )


    print()
    print(
        f"Column: {column}"
    )

    print(
        "Sample values:"
    )

    print(
        sample.tolist()
    )


    parsed = pd.to_datetime(

        sample,

        errors="coerce"

    )


    valid_ratio = (

        parsed.notna().mean()

        if len(sample) > 0

        else 0.0

    )


    print(
        f"Parse ratio: "
        f"{valid_ratio:.4f}"
    )


    if valid_ratio >= 0.90:

        print(
            "🟢 Actual temporal values available."
        )

    elif valid_ratio > 0:

        print(
            "🟡 Partially available temporal values."
        )

    else:

        print(
            "🔴 Actual temporal values unavailable "
            "or protected by placeholders."
        )

# ============================================================
# Cell 19C — Temporal Evaluation Status
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — TEMPORAL EVALUATION STATUS"
)
print("=" * 75)


temporal_values_available = True


for column in quality_datetime_columns:

    sample = (

        df_quality_real[
            column
        ]

        .dropna()

        .astype(str)

    )


    if sample.empty:

        temporal_values_available = False

        break


    parsed = pd.to_datetime(

        sample,

        errors="coerce"

    )


    parse_ratio = (
        parsed.notna().mean()
    )


    if parse_ratio < 0.90:

        temporal_values_available = False

        break


# ============================================================
# Time availability
# ============================================================

time_values_available = True


for column in time_like_columns:

    sample = (

        df_quality_real[
            column
        ]

        .dropna()

        .astype(str)

    )


    if sample.empty:

        time_values_available = False

        break


    parsed = pd.to_datetime(

        sample,

        format="%H:%M:%S",

        errors="coerce"

    )


    parse_ratio = (
        parsed.notna().mean()
    )


    if parse_ratio < 0.90:

        time_values_available = False

        break


# ============================================================
# Final status
# ============================================================

if temporal_values_available:

    datetime_evaluation_status = (
        "EVALUATED"
    )

else:

    datetime_evaluation_status = (
        "NOT_EVALUATED_PROTECTED_VALUES"
    )


if time_values_available:

    time_evaluation_status = (
        "EVALUATED"
    )

else:

    time_evaluation_status = (
        "NOT_EVALUATED_PROTECTED_VALUES"
    )


print()

print(
    f"Datetime evaluation status : "
    f"{datetime_evaluation_status}"
)

print(
    f"Time evaluation status     : "
    f"{time_evaluation_status}"
)

# ============================================================
# Cell 25 — Cross-Column Dependency Fidelity
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CROSS-COLUMN DEPENDENCY FIDELITY"
)
print("=" * 75)


dependency_results = []


# ============================================================
# 1. Prepare comparable columns
# ============================================================

dependency_columns = [

    column

    for column
    in df_quality_real.columns

    if column
    in df_quality_synthetic.columns

]


# ============================================================
# 2. Remove identifiers from ordinary dependency analysis
# ============================================================
#
# Raw identifiers such as:
#
# appointment_id
# patient_id
# doctor_id
#
# should not be treated as ordinary categorical features.
#
# Their relationships are evaluated separately by the
# relationship-fidelity module.
#
# ============================================================

dependency_analysis_columns = [

    column

    for column
    in dependency_columns

    if column
    not in identifier_like_columns

]


print()

print(
    "Columns used for dependency analysis:"
)

if dependency_analysis_columns:

    for column in dependency_analysis_columns:

        print(
            f"  • {column}"
        )

else:

    print(
        "  None"
    )


# ============================================================
# 3. Pairwise dependency evaluation
# ============================================================

for i in range(
    len(
        dependency_analysis_columns
    )
):

    column_a = (
        dependency_analysis_columns[i]
    )


    for j in range(
        i + 1,
        len(
            dependency_analysis_columns
        )
    ):

        column_b = (
            dependency_analysis_columns[j]
        )


        real_pair = (

            df_quality_real[
                [
                    column_a,
                    column_b
                ]
            ]

            .fillna("__MISSING__")

            .astype(str)

        )


        synthetic_pair = (

            df_quality_synthetic[
                [
                    column_a,
                    column_b
                ]
            ]

            .fillna("__MISSING__")

            .astype(str)

        )


        # ----------------------------------------------------
        # Joint distribution
        # ----------------------------------------------------

        real_joint = (

            real_pair
            .value_counts(
                normalize=True
            )

        )


        synthetic_joint = (

            synthetic_pair
            .value_counts(
                normalize=True
            )

        )


        all_pairs = sorted(

            set(
                real_joint.index
            )

            |

            set(
                synthetic_joint.index
            ),

            key=str

        )


        real_probabilities = np.array(

            [

                real_joint.get(
                    pair,
                    0.0
                )

                for pair
                in all_pairs

            ],

            dtype=float

        )


        synthetic_probabilities = np.array(

            [

                synthetic_joint.get(
                    pair,
                    0.0
                )

                for pair
                in all_pairs

            ],

            dtype=float

        )


        # ----------------------------------------------------
        # Jensen-Shannon dependency similarity
        # ----------------------------------------------------

        if len(all_pairs) > 0:

            js_distance = float(

                jensenshannon(

                    real_probabilities,

                    synthetic_probabilities

                )

            )

        else:

            js_distance = 0.0


        js_similarity = max(

            0.0,

            1.0
            -
            js_distance

        )


        # ----------------------------------------------------
        # Total variation similarity
        # ----------------------------------------------------

        total_variation = (

            0.5
            *
            np.sum(

                np.abs(

                    real_probabilities
                    -
                    synthetic_probabilities

                )

            )

        )


        frequency_similarity = max(

            0.0,

            1.0
            -
            total_variation

        )


        # ----------------------------------------------------
        # Combined dependency similarity
        # ----------------------------------------------------

        dependency_similarity = (

            0.50
            *
            js_similarity

            +

            0.50
            *
            frequency_similarity

        )


        dependency_results.append({

            "Column A":
                column_a,

            "Column B":
                column_b,

            "Real Joint States":
                int(
                    len(
                        real_joint
                    )
                ),

            "Synthetic Joint States":
                int(
                    len(
                        synthetic_joint
                    )
                ),

            "JS Distance":
                round(
                    js_distance,
                    6
                ),

            "JS Similarity":
                round(
                    js_similarity,
                    6
                ),

            "Total Variation":
                round(
                    total_variation,
                    6
                ),

            "Frequency Similarity":
                round(
                    frequency_similarity,
                    6
                ),

            "Dependency Similarity":
                round(
                    dependency_similarity,
                    6
                )

        })


# ============================================================
# 4. Results DataFrame
# ============================================================

dependency_fidelity_df = pd.DataFrame(

    dependency_results

)


print()

if dependency_fidelity_df.empty:

    print(
        "ℹ️ No cross-column dependencies "
        "available for evaluation."
    )

    dependency_fidelity_score = 1.0

else:

    display(
        dependency_fidelity_df
    )


    dependency_fidelity_score = float(

        dependency_fidelity_df[
            "Dependency Similarity"
        ]
        .mean()

    )


# ============================================================
# 5. Final score
# ============================================================

print()

print("=" * 75)
print(
    "CROSS-COLUMN DEPENDENCY SCORE"
)
print("=" * 75)

print()

print(
    f"⭐ Dependency fidelity : "
    f"{dependency_fidelity_score:.4f}"
)

# ============================================================
# Cell 26 — Weak Dependency Detection
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — WEAK CROSS-COLUMN DEPENDENCIES"
)
print("=" * 75)


DEPENDENCY_WEAK_THRESHOLD = 0.75


if dependency_fidelity_df.empty:

    weak_dependency_df = pd.DataFrame(

        columns=[
            "Column A",
            "Column B",
            "Dependency Similarity"
        ]

    )

else:

    weak_dependency_df = (

        dependency_fidelity_df[

            dependency_fidelity_df[
                "Dependency Similarity"
            ]
            <
            DEPENDENCY_WEAK_THRESHOLD

        ]

        .copy()

    )


print()

if weak_dependency_df.empty:

    print(
        "🟢 No weak cross-column dependencies detected."
    )

else:

    print(
        f"⚠️ Weak dependencies detected: "
        f"{len(weak_dependency_df)}"
    )

    display(
        weak_dependency_df
    )

# ============================================================
# Cell 27 — Unified Distribution & Dependency Fidelity
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — UNIFIED FIDELITY EVALUATION"
)
print("=" * 75)


# ============================================================
# Individual components
# ============================================================

distribution_components = {

    "Numerical":
        float(
            numerical_fidelity_score
        ),

    "Categorical":
        float(
            categorical_fidelity_score
        ),

    "Datetime":
        float(
            datetime_distribution_fidelity_score
        ),

    "Time Pattern":
        float(
            time_pattern_fidelity_score
        )

}


# ============================================================
# Distribution fidelity
# ============================================================

distribution_quality_score = float(

    np.mean(

        list(
            distribution_components.values()
        )

    )

)


# ============================================================
# Overall statistical fidelity
# ============================================================

STATISTICAL_DISTRIBUTION_WEIGHT = 0.70
DEPENDENCY_WEIGHT = 0.30


statistical_fidelity_score = (

    STATISTICAL_DISTRIBUTION_WEIGHT
    *
    distribution_quality_score

    +

    DEPENDENCY_WEIGHT
    *
    dependency_fidelity_score

)


# ============================================================
# Display
# ============================================================

print()

for name, score in (
    distribution_components.items()
):

    print(
        f"{name:<15} : "
        f"{score:.4f}"
    )


print()

print(
    f"Distribution quality : "
    f"{distribution_quality_score:.4f}"
)

print(
    f"Dependency fidelity  : "
    f"{dependency_fidelity_score:.4f}"
)

print()

print(
    f"⭐ Statistical fidelity : "
    f"{statistical_fidelity_score:.4f}"
)

# ============================================================
# Cell 28 — Correlation / Association Fidelity
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CORRELATION / ASSOCIATION FIDELITY"
)
print("=" * 75)


# ============================================================
# 1. Association helper functions
# ============================================================

def cramers_v(x, y):

    table = pd.crosstab(
        x,
        y
    )

    if (
        table.shape[0] < 2
        or
        table.shape[1] < 2
    ):
        return 0.0

    chi2 = chi2_contingency(
        table
    )[0]

    n = table.to_numpy().sum()

    if n == 0:
        return 0.0

    phi2 = chi2 / n

    rows, cols = table.shape

    denominator = min(
        cols - 1,
        rows - 1
    )

    if denominator <= 0:
        return 0.0

    return float(
        np.sqrt(
            phi2 / denominator
        )
    )


def correlation_ratio(categories, values):

    categories = np.asarray(
        categories
    )

    values = np.asarray(
        values,
        dtype=float
    )

    valid_mask = (
        pd.notna(categories)
        &
        np.isfinite(values)
    )

    categories = categories[
        valid_mask
    ]

    values = values[
        valid_mask
    ]

    if (
        len(values) == 0
        or
        len(np.unique(categories)) < 2
    ):
        return 0.0

    grand_mean = np.mean(
        values
    )

    numerator = 0.0

    denominator = np.sum(
        (
            values
            -
            grand_mean
        ) ** 2
    )

    if denominator == 0:
        return 0.0

    for category in np.unique(
        categories
    ):

        group = values[
            categories == category
        ]

        numerator += (

            len(group)
            *
            (
                np.mean(group)
                -
                grand_mean
            ) ** 2

        )

    return float(
        np.sqrt(
            numerator
            /
            denominator
        )
    )


# ============================================================
# 2. Prepare feature groups
# ============================================================

association_numeric_columns = []

association_categorical_columns = []


for column in dependency_analysis_columns:

    if (
        column
        in
        quality_datetime_columns
    ):

        continue

    if (
        column
        in
        time_like_columns
    ):

        continue


    if pd.api.types.is_numeric_dtype(

        df_quality_real[
            column
        ]

    ):

        association_numeric_columns.append(
            column
        )

    else:

        association_categorical_columns.append(
            column
        )


# ============================================================
# 3. Convert datetime columns to useful numeric features
# ============================================================

real_association_df = pd.DataFrame(
    index=df_quality_real.index
)

synthetic_association_df = pd.DataFrame(
    index=df_quality_synthetic.index
)


for column in quality_datetime_columns:

    real_association_df[
        column
    ] = (

        pd.to_datetime(
            df_quality_real[
                column
            ],
            errors="coerce"
        )
        .map(
            lambda x:
            x.timestamp()
            if pd.notna(x)
            else np.nan
        )

    )


    synthetic_association_df[
        column
    ] = (

        pd.to_datetime(
            df_quality_synthetic[
                column
            ],
            errors="coerce"
        )
        .map(
            lambda x:
            x.timestamp()
            if pd.notna(x)
            else np.nan
        )

    )


# ============================================================
# 4. Convert time columns to minutes
# ============================================================

for column in time_like_columns:

    real_time = pd.to_datetime(

        df_quality_real[
            column
        ],

        format="%H:%M:%S",

        errors="coerce"

    )


    synthetic_time = pd.to_datetime(

        df_quality_synthetic[
            column
        ],

        format="%H:%M:%S",

        errors="coerce"

    )


    real_association_df[
        column
    ] = (

        real_time.dt.hour * 60
        +
        real_time.dt.minute
        +
        real_time.dt.second / 60.0

    )


    synthetic_association_df[
        column
    ] = (

        synthetic_time.dt.hour * 60
        +
        synthetic_time.dt.minute
        +
        synthetic_time.dt.second / 60.0

    )


# ============================================================
# 5. Add numerical columns
# ============================================================

for column in association_numeric_columns:

    real_association_df[
        column
    ] = pd.to_numeric(

        df_quality_real[
            column
        ],

        errors="coerce"

    )


    synthetic_association_df[
        column
    ] = pd.to_numeric(

        df_quality_synthetic[
            column
        ],

        errors="coerce"

    )


# ============================================================
# 6. Association evaluation
# ============================================================

association_results = []


all_association_columns = [

    column

    for column
    in dependency_analysis_columns

]


for i in range(
    len(
        all_association_columns
    )
):

    column_a = (
        all_association_columns[i]
    )


    for j in range(
        i + 1,
        len(
            all_association_columns
        )
    ):

        column_b = (
            all_association_columns[j]
        )


        # ----------------------------------------------------
        # Determine variable types
        # ----------------------------------------------------

        a_is_numeric = (
            column_a
            in
            association_numeric_columns
            or
            column_a
            in
            quality_datetime_columns
            or
            column_a
            in
            time_like_columns
        )


        b_is_numeric = (
            column_b
            in
            association_numeric_columns
            or
            column_b
            in
            quality_datetime_columns
            or
            column_b
            in
            time_like_columns
        )


        # ----------------------------------------------------
        # Numeric ↔ Numeric
        # ----------------------------------------------------

        if (
            a_is_numeric
            and
            b_is_numeric
        ):

            real_pair = pd.DataFrame({

                "A":
                    real_association_df[
                        column_a
                    ],

                "B":
                    real_association_df[
                        column_b
                    ]

            }).dropna()


            synthetic_pair = pd.DataFrame({

                "A":
                    synthetic_association_df[
                        column_a
                    ],

                "B":
                    synthetic_association_df[
                        column_b
                    ]

            }).dropna()


            if (
                len(real_pair) < 3
                or
                len(synthetic_pair) < 3
            ):
                continue


            real_corr = abs(

                float(

                    spearmanr(
                        real_pair["A"],
                        real_pair["B"]
                    ).statistic

                )

            )


            synthetic_corr = abs(

                float(

                    spearmanr(
                        synthetic_pair["A"],
                        synthetic_pair["B"]
                    ).statistic

                )

            )


            association_type = (
                "NUMERICAL_NUMERICAL"
            )


        # ----------------------------------------------------
        # Categorical ↔ Categorical
        # ----------------------------------------------------

        elif (
            not a_is_numeric
            and
            not b_is_numeric
        ):

            real_pair = pd.DataFrame({

                "A":
                    df_quality_real[
                        column_a
                    ]
                    .fillna(
                        "__MISSING__"
                    )
                    .astype(str),

                "B":
                    df_quality_real[
                        column_b
                    ]
                    .fillna(
                        "__MISSING__"
                    )
                    .astype(str)

            })


            synthetic_pair = pd.DataFrame({

                "A":
                    df_quality_synthetic[
                        column_a
                    ]
                    .fillna(
                        "__MISSING__"
                    )
                    .astype(str),

                "B":
                    df_quality_synthetic[
                        column_b
                    ]
                    .fillna(
                        "__MISSING__"
                    )
                    .astype(str)

            })


            real_corr = cramers_v(
                real_pair["A"],
                real_pair["B"]
            )


            synthetic_corr = cramers_v(
                synthetic_pair["A"],
                synthetic_pair["B"]
            )


            association_type = (
                "CATEGORICAL_CATEGORICAL"
            )


        # ----------------------------------------------------
        # Categorical ↔ Numerical
        # ----------------------------------------------------

        else:

            if a_is_numeric:

                numeric_column = (
                    column_a
                )

                categorical_column = (
                    column_b
                )

            else:

                numeric_column = (
                    column_b
                )

                categorical_column = (
                    column_a
                )


            real_values = pd.to_numeric(

                real_association_df[
                    numeric_column
                ],

                errors="coerce"

            )


            synthetic_values = pd.to_numeric(

                synthetic_association_df[
                    numeric_column
                ],

                errors="coerce"

            )


            real_categories = (

                df_quality_real[
                    categorical_column
                ]
                .fillna(
                    "__MISSING__"
                )
                .astype(str)

            )


            synthetic_categories = (

                df_quality_synthetic[
                    categorical_column
                ]
                .fillna(
                    "__MISSING__"
                )
                .astype(str)

            )


            real_corr = correlation_ratio(

                real_categories,
                real_values

            )


            synthetic_corr = correlation_ratio(

                synthetic_categories,
                synthetic_values

            )


            association_type = (
                "CATEGORICAL_NUMERICAL"
            )


        # ----------------------------------------------------
        # Association preservation
        # ----------------------------------------------------

        association_difference = abs(

            real_corr
            -
            synthetic_corr

        )


        association_similarity = max(

            0.0,

            1.0
            -
            association_difference

        )


        association_results.append({

            "Column A":
                column_a,

            "Column B":
                column_b,

            "Association Type":
                association_type,

            "Real Association":
                round(
                    real_corr,
                    6
                ),

            "Synthetic Association":
                round(
                    synthetic_corr,
                    6
                ),

            "Absolute Difference":
                round(
                    association_difference,
                    6
                ),

            "Association Similarity":
                round(
                    association_similarity,
                    6
                )

        })


# ============================================================
# 7. Results
# ============================================================

association_fidelity_df = pd.DataFrame(
    association_results
)


print()

if association_fidelity_df.empty:

    print(
        "ℹ️ No valid associations "
        "available for evaluation."
    )

    association_fidelity_score = 1.0

else:

    display(
        association_fidelity_df
    )


    association_fidelity_score = float(

        association_fidelity_df[
            "Association Similarity"
        ]
        .mean()

    )


# ============================================================
# 8. Final score
# ============================================================

print()

print("=" * 75)
print(
    "ASSOCIATION FIDELITY SCORE"
)
print("=" * 75)

print()

print(
    f"⭐ Association fidelity : "
    f"{association_fidelity_score:.4f}"
)

# ============================================================
# Cell 29 — Weak Association Detection
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — WEAK ASSOCIATIONS"
)
print("=" * 75)


ASSOCIATION_WEAK_THRESHOLD = 0.75


if association_fidelity_df.empty:

    weak_association_df = pd.DataFrame()

else:

    weak_association_df = (

        association_fidelity_df[

            association_fidelity_df[
                "Association Similarity"
            ]
            <
            ASSOCIATION_WEAK_THRESHOLD

        ]

        .sort_values(
            "Association Similarity"
        )

        .copy()

    )


if weak_association_df.empty:

    print()
    print(
        "🟢 No weak associations detected."
    )

else:

    print()
    print(
        f"⚠️ Weak associations: "
        f"{len(weak_association_df)}"
    )

    display(
        weak_association_df
    )

# ============================================================
# Cell 30 — Combined Statistical Fidelity
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — COMBINED STATISTICAL FIDELITY"
)
print("=" * 75)


# ============================================================
# Components
# ============================================================

fidelity_components = {

    "Distribution":
        float(
            distribution_quality_score
        ),

    "Dependency":
        float(
            dependency_fidelity_score
        ),

    "Association":
        float(
            association_fidelity_score
        )

}


# ============================================================
# Weights
# ============================================================

DISTRIBUTION_WEIGHT = 0.40

DEPENDENCY_WEIGHT = 0.30

ASSOCIATION_WEIGHT = 0.30


statistical_fidelity_score = (

    DISTRIBUTION_WEIGHT
    *
    fidelity_components[
        "Distribution"
    ]

    +

    DEPENDENCY_WEIGHT
    *
    fidelity_components[
        "Dependency"
    ]

    +

    ASSOCIATION_WEIGHT
    *
    fidelity_components[
        "Association"
    ]

)


# ============================================================
# Display
# ============================================================

print()

for name, score in (
    fidelity_components.items()
):

    print(
        f"{name:<15} : "
        f"{score:.4f}"
    )


print()

print(
    f"⭐ Statistical fidelity : "
    f"{statistical_fidelity_score:.4f}"
)


# ============================================================
# Quality classification
# ============================================================

if statistical_fidelity_score >= 0.90:

    statistical_quality_status = (
        "EXCELLENT"
    )

elif statistical_fidelity_score >= 0.75:

    statistical_quality_status = (
        "GOOD"
    )

elif statistical_fidelity_score >= 0.60:

    statistical_quality_status = (
        "MODERATE"
    )

else:

    statistical_quality_status = (
        "WEAK"
    )


print()

print(
    f"Status : "
    f"{statistical_quality_status}"
)

# ============================================================
# Cell 31 — Save Association Evaluation
# ============================================================

association_report_path = os.path.join(

    QUALITY_REPORT_DIR,

    "association_fidelity.csv"

)


association_fidelity_df.to_csv(

    association_report_path,

    index=False

)


weak_association_report_path = os.path.join(

    QUALITY_REPORT_DIR,

    "weak_associations.csv"

)


weak_association_df.to_csv(

    weak_association_report_path,

    index=False

)


print(
    "✅ Association report saved:"
)

print(
    association_report_path
)

print()

print(
    "✅ Weak association report saved:"
)

print(
    weak_association_report_path
)

# ============================================================
# Cell 32 — Statistical Evaluation Summary
# ============================================================

statistical_evaluation_summary = {

    "distribution_score":
        float(
            distribution_quality_score
        ),

    "dependency_score":
        float(
            dependency_fidelity_score
        ),

    "association_score":
        float(
            association_fidelity_score
        ),

    "statistical_fidelity_score":
        float(
            statistical_fidelity_score
        ),

    "quality_status":
        statistical_quality_status,

    "weak_dependencies":
        int(
            len(
                weak_dependency_df
            )
        ),

    "weak_associations":
        int(
            len(
                weak_association_df
            )
        ),

    "association_report":
        association_report_path

}


print("=" * 75)
print(
    "GENEDA AI — STATISTICAL EVALUATION SUMMARY"
)
print("=" * 75)

print()

print(
    json.dumps(
        statistical_evaluation_summary,
        indent=4
    )
)

# ============================================================
# Cell 33 — ML Utility Evaluation Setup
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — ML UTILITY EVALUATION"
)
print("=" * 75)

print()
print(
    "Evaluation strategy:"
)
print(
    "TSTR — Train on Synthetic, Test on Real"
)
print()


# ============================================================
# 1. Identify candidate target columns
# ============================================================

ML_EXCLUDED_COLUMNS = set(
    identifier_like_columns
)

ml_candidate_columns = [

    column

    for column
    in df_quality_real.columns

    if column
    not in ML_EXCLUDED_COLUMNS

]


print(
    "Candidate ML columns:"
)

for column in ml_candidate_columns:

    print(
        f"  • {column}"
    )


# ============================================================
# 2. Automatically identify reasonable target
# ============================================================

target_candidates = [

    column

    for column
    in ml_candidate_columns

    if (
        df_quality_real[column]
        .nunique(
            dropna=True
        )
        >= 2
    )

    and

    (
        df_quality_real[column]
        .nunique(
            dropna=True
        )
        <= 20
    )

]


print()

print(
    "Candidate target columns:"
)

for column in target_candidates:

    print(
        f"  • {column}"
    )


# ============================================================
# 3. Prefer meaningful business targets
# ============================================================

preferred_target_names = [

    "status",

    "outcome",

    "target",

    "label",

    "class",

    "diagnosis",

    "category",

    "result"

]


selected_ml_target = None


for preferred_name in (
    preferred_target_names
):

    for candidate in target_candidates:

        if (
            candidate.lower()
            ==
            preferred_name
        ):

            selected_ml_target = (
                candidate
            )

            break

    if selected_ml_target is not None:

        break


# ============================================================
# 4. Fallback
# ============================================================

if selected_ml_target is None:

    if target_candidates:

        selected_ml_target = (
            target_candidates[0]
        )


# ============================================================
# 5. Validate target
# ============================================================

if selected_ml_target is None:

    print()

    print(
        "⚠️ No suitable ML target "
        "was automatically identified."
    )

    ml_utility_status = (
        "NOT_EVALUATED"
    )

else:

    ml_utility_status = (
        "READY"
    )

    print()

    print(
        f"Selected ML target: "
        f"{selected_ml_target}"
    )


print()

print(
    f"ML utility status: "
    f"{ml_utility_status}"
)

# ============================================================
# Cell 34 — Prepare ML Evaluation Data
# ============================================================

if ml_utility_status != "READY":

    print(
        "⏭️ ML evaluation preparation skipped."
    )

else:

    ml_real_df = (
        df_quality_real
        .copy()
    )

    ml_synthetic_df = (
        df_quality_synthetic
        .copy()
    )


    # ========================================================
    # Remove identifiers
    # ========================================================

    ml_feature_columns = [

        column

        for column
        in ml_candidate_columns

        if column
        != selected_ml_target

    ]


    # --------------------------------------------------------
    # Keep only columns available in both datasets
    # --------------------------------------------------------

    ml_feature_columns = [

        column

        for column
        in ml_feature_columns

        if (
            column
            in
            ml_synthetic_df.columns
        )

    ]


    print(
        "ML feature columns:"
    )

    for column in ml_feature_columns:

        print(
            f"  • {column}"
        )


    print()

    print(
        f"Target: "
        f"{selected_ml_target}"
    )

# ============================================================
# Cell 35 — ML Feature Validation
# ============================================================

if ml_utility_status == "READY":

    valid_ml_features = []


    for column in ml_feature_columns:

        real_non_null = (
            ml_real_df[column]
            .notna()
            .sum()
        )

        synthetic_non_null = (
            ml_synthetic_df[column]
            .notna()
            .sum()
        )


        if (
            real_non_null == 0
            or
            synthetic_non_null == 0
        ):

            print(
                f"⚠️ Excluding empty feature: "
                f"{column}"
            )

            continue


        valid_ml_features.append(
            column
        )


    ml_feature_columns = (
        valid_ml_features
    )


    if not ml_feature_columns:

        print(
            "⚠️ No usable ML features "
            "available."
        )

        ml_utility_status = (
            "NOT_EVALUATED"
        )


    else:

        print()

        print(
            "✅ Valid ML features:"
        )

        for column in (
            ml_feature_columns
        ):

            print(
                f"  ✓ {column}"
            )

# ============================================================
# Cell 36 — Real Train/Test Split
# ============================================================
from sklearn.model_selection import train_test_split
if ml_utility_status == "READY":

    X_real = (
        ml_real_df[
            ml_feature_columns
        ]
        .copy()
    )

    y_real = (
        ml_real_df[
            selected_ml_target
        ]
        .copy()
    )


    # --------------------------------------------------------
    # Remove missing target rows
    # --------------------------------------------------------

    valid_target_mask = (
        y_real.notna()
    )


    X_real = (
        X_real[
            valid_target_mask
        ]
        .reset_index(
            drop=True
        )
    )

    y_real = (
        y_real[
            valid_target_mask
        ]
        .reset_index(
            drop=True
        )
    )


    # --------------------------------------------------------
    # Stratification only when possible
    # --------------------------------------------------------

    target_counts = (
        y_real
        .value_counts()
    )


    can_stratify = (

        len(target_counts) >= 2

        and

        target_counts.min() >= 2

    )


    if can_stratify:

        stratify_value = y_real

    else:

        stratify_value = None


    X_real_train, X_real_test, \
    y_real_train, y_real_test = (
        train_test_split(

            X_real,

            y_real,

            test_size=0.25,

            random_state=42,

            stratify=stratify_value

        )
    )


    print("=" * 75)
    print(
        "REAL DATA TRAIN/TEST SPLIT"
    )
    print("=" * 75)

    print()

    print(
        f"Real training rows : "
        f"{len(X_real_train)}"
    )

    print(
        f"Real testing rows  : "
        f"{len(X_real_test)}"
    )

    print(
        f"Target classes     : "
        f"{y_real.nunique()}"
    )

# ============================================================
# Cell 37 — Train ML Model on Synthetic Data
# ============================================================

if ml_utility_status == "READY":

    X_synthetic = (
        ml_synthetic_df[
            ml_feature_columns
        ]
        .copy()
    )

    y_synthetic = (
        ml_synthetic_df[
            selected_ml_target
        ]
        .copy()
    )


    # --------------------------------------------------------
    # Remove missing synthetic targets
    # --------------------------------------------------------

    synthetic_target_mask = (
        y_synthetic.notna()
    )


    X_synthetic = (
        X_synthetic[
            synthetic_target_mask
        ]
        .reset_index(
            drop=True
        )
    )

    y_synthetic = (
        y_synthetic[
            synthetic_target_mask
        ]
        .reset_index(
            drop=True
        )
    )


    print("=" * 75)
    print(
        "TSTR — TRAIN MODEL ON SYNTHETIC DATA"
    )
    print("=" * 75)

    print()

    print(
        f"Synthetic training rows : "
        f"{len(X_synthetic)}"
    )

    print(
        f"Synthetic target classes: "
        f"{y_synthetic.nunique()}"
    )

# ============================================================
# Cell 37A — ML Preprocessing Imports
# ============================================================

from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.compose import ColumnTransformer

print("✅ ML preprocessing imports loaded")

# ============================================================
# Cell 38 — ML Preprocessing Pipeline
# ============================================================

if ml_utility_status == "READY":

    numeric_features = [

        column

        for column
        in ml_feature_columns

        if pd.api.types.is_numeric_dtype(

            ml_real_df[
                column
            ]

        )

    ]


    categorical_features = [

        column

        for column
        in ml_feature_columns

        if column
        not in numeric_features

    ]


    print(
        "Numerical features:"
    )

    print(
        numeric_features
    )


    print()

    print(
        "Categorical features:"
    )

    print(
        categorical_features
    )


    # ========================================================
    # Numeric pipeline
    # ========================================================

    numeric_pipeline = Pipeline([

        (
            "imputer",

            SimpleImputer(
                strategy="median"
            )

        ),

        (
            "scaler",

            StandardScaler()

        )

    ])


    # ========================================================
    # Categorical pipeline
    # ========================================================

    categorical_pipeline = Pipeline([

        (
            "imputer",

            SimpleImputer(
                strategy="most_frequent"
            )

        ),

        (
            "encoder",

            OneHotEncoder(
                handle_unknown="ignore"
            )

        )

    ])


    # ========================================================
    # Combined preprocessing
    # ========================================================

    ml_preprocessor = ColumnTransformer([

        (
            "numeric",

            numeric_pipeline,

            numeric_features

        ),

        (
            "categorical",

            categorical_pipeline,

            categorical_features

        )

    ])

from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression

# ============================================================
# Cell 39 — TSTR Model Training
# ============================================================

if ml_utility_status == "READY":

    tstr_model = Pipeline([

        (
            "preprocessor",

            ml_preprocessor

        ),

        (
            "classifier",

            LogisticRegression(

                max_iter=1000,

                random_state=42

            )

        )

    ])


    tstr_training_start = time.time()


    tstr_model.fit(

        X_synthetic,

        y_synthetic

    )


    tstr_training_time = (

        time.time()
        -
        tstr_training_start

    )


    print("=" * 75)
    print(
        "GENEDA AI — TSTR MODEL TRAINED"
    )
    print("=" * 75)

    print()

    print(
        f"Training time: "
        f"{tstr_training_time:.4f} seconds"
    )

    print(
        "✅ Model trained exclusively "
        "on synthetic data."
    )

from sklearn.metrics import *

# ============================================================
# Cell 40 — TSTR Evaluation
# ============================================================

if ml_utility_status == "READY":

    y_real_pred = (
        tstr_model.predict(
            X_real_test
        )
    )


    tstr_accuracy = float(

        accuracy_score(

            y_real_test,

            y_real_pred

        )

    )


    tstr_macro_f1 = float(

        f1_score(

            y_real_test,

            y_real_pred,

            average="macro",

            zero_division=0

        )

    )


    print("=" * 75)
    print(
        "GENEDA AI — TSTR RESULTS"
    )
    print("=" * 75)

    print()

    print(
        f"Accuracy : "
        f"{tstr_accuracy:.4f}"
    )

    print(
        f"Macro F1 : "
        f"{tstr_macro_f1:.4f}"
    )


    print()

    print(
        "Classification report:"
    )

    print(

        classification_report(

            y_real_test,

            y_real_pred,

            zero_division=0

        )

    )

# ============================================================
# Cell 41 — Real-to-Real ML Baseline
# ============================================================

if ml_utility_status == "READY":

    real_baseline_model = Pipeline([

        (
            "preprocessor",

            ml_preprocessor

        ),

        (
            "classifier",

            LogisticRegression(

                max_iter=1000,

                random_state=42

            )

        )

    ])


    real_baseline_model.fit(

        X_real_train,

        y_real_train

    )


    real_baseline_pred = (

        real_baseline_model.predict(

            X_real_test

        )

    )


    real_baseline_accuracy = float(

        accuracy_score(

            y_real_test,

            real_baseline_pred

        )

    )


    real_baseline_macro_f1 = float(

        f1_score(

            y_real_test,

            real_baseline_pred,

            average="macro",

            zero_division=0

        )

    )


    print("=" * 75)
    print(
        "GENEDA AI — REAL DATA BASELINE"
    )
    print("=" * 75)

    print()

    print(
        f"Real → Real Accuracy : "
        f"{real_baseline_accuracy:.4f}"
    )

    print(
        f"Real → Real Macro F1 : "
        f"{real_baseline_macro_f1:.4f}"
    )

# ============================================================
# Cell 42 — ML Utility Score
# ============================================================

if ml_utility_status == "READY":

    if real_baseline_macro_f1 > 0:

        ml_utility_score = (

            tstr_macro_f1
            /
            real_baseline_macro_f1

        )

        ml_utility_score = min(

            max(
                ml_utility_score,
                0.0
            ),

            1.0

        )

    else:

        ml_utility_score = 0.0


    utility_gap = (

        real_baseline_macro_f1
        -
        tstr_macro_f1

    )


    print("=" * 75)
    print(
        "GENEDA AI — ML UTILITY SCORE"
    )
    print("=" * 75)

    print()

    print(
        f"Real → Real Macro F1 : "
        f"{real_baseline_macro_f1:.4f}"
    )

    print(
        f"Synthetic → Real F1  : "
        f"{tstr_macro_f1:.4f}"
    )

    print(
        f"Performance gap      : "
        f"{utility_gap:.4f}"
    )

    print()

    print(
        f"⭐ ML utility score   : "
        f"{ml_utility_score:.4f}"
    )

# ============================================================
# Cell 43 — TRTS Evaluation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — TRTS EVALUATION"
)
print("=" * 75)


if ml_utility_status != "READY":

    print(
        "⏭️ TRTS evaluation skipped because "
        "ML utility evaluation is not available."
    )

else:

    # ========================================================
    # 1. Prepare synthetic evaluation data
    # ========================================================

    X_synthetic_test = (
        ml_synthetic_df[
            ml_feature_columns
        ]
        .copy()
    )

    y_synthetic_test = (
        ml_synthetic_df[
            selected_ml_target
        ]
        .copy()
    )


    # --------------------------------------------------------
    # Remove missing synthetic targets
    # --------------------------------------------------------

    synthetic_valid_mask = (
        y_synthetic_test.notna()
    )


    X_synthetic_test = (
        X_synthetic_test[
            synthetic_valid_mask
        ]
        .reset_index(
            drop=True
        )
    )

    y_synthetic_test = (
        y_synthetic_test[
            synthetic_valid_mask
        ]
        .reset_index(
            drop=True
        )
    )


    # ========================================================
    # 2. Train model exclusively on REAL training data
    # ========================================================

    trts_model = Pipeline([

        (
            "preprocessor",

            ml_preprocessor
        ),

        (
            "classifier",

            LogisticRegression(

                max_iter=1000,

                random_state=42

            )
        )

    ])


    trts_training_start = time.time()


    trts_model.fit(

        X_real_train,

        y_real_train

    )


    trts_training_time = (

        time.time()
        -
        trts_training_start

    )


    # ========================================================
    # 3. Predict synthetic data
    # ========================================================

    y_synthetic_pred = (

        trts_model.predict(

            X_synthetic_test

        )

    )


    # ========================================================
    # 4. TRTS metrics
    # ========================================================

    trts_accuracy = float(

        accuracy_score(

            y_synthetic_test,

            y_synthetic_pred

        )

    )


    trts_macro_f1 = float(

        f1_score(

            y_synthetic_test,

            y_synthetic_pred,

            average="macro",

            zero_division=0

        )

    )


    print()

    print(
        f"Real training rows     : "
        f"{len(X_real_train)}"
    )

    print(
        f"Synthetic test rows    : "
        f"{len(X_synthetic_test)}"
    )

    print()

    print(
        f"TRTS Accuracy          : "
        f"{trts_accuracy:.4f}"
    )

    print(
        f"TRTS Macro F1          : "
        f"{trts_macro_f1:.4f}"
    )

    print()

    print(
        "Classification report:"
    )

    print(

        classification_report(

            y_synthetic_test,

            y_synthetic_pred,

            zero_division=0

        )

    )

# ============================================================
# Cell 44 — TSTR vs TRTS Comparison
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — TSTR vs TRTS"
)
print("=" * 75)


if ml_utility_status != "READY":

    print(
        "⏭️ ML comparison skipped."
    )

else:

    ml_direction_results = pd.DataFrame({

        "Evaluation":

            [

                "TSTR",
                "TRTS"

            ],

        "Training Data":

            [

                "Synthetic",
                "Real"

            ],

        "Test Data":

            [

                "Real",
                "Synthetic"

            ],

        "Accuracy":

            [

                tstr_accuracy,
                trts_accuracy

            ],

        "Macro F1":

            [

                tstr_macro_f1,
                trts_macro_f1

            ]

    })


    display(
        ml_direction_results
    )


    print()

    print(
        f"TSTR Macro F1 : "
        f"{tstr_macro_f1:.4f}"
    )

    print(
        f"TRTS Macro F1 : "
        f"{trts_macro_f1:.4f}"
    )

# ============================================================
# Cell 45 — Bidirectional ML Utility Score
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — BIDIRECTIONAL ML UTILITY"
)
print("=" * 75)


if ml_utility_status != "READY":

    ml_bidirectional_utility_score = None

    print(
        "⏭️ Bidirectional utility cannot "
        "be calculated."
    )

else:

    # --------------------------------------------------------
    # Normalize TSTR against Real → Real baseline
    # --------------------------------------------------------

    if real_baseline_macro_f1 > 0:

        tstr_relative_score = (

            tstr_macro_f1
            /
            real_baseline_macro_f1

        )

    else:

        tstr_relative_score = 0.0


    # --------------------------------------------------------
    # TRTS uses the synthetic dataset as the test distribution.
    #
    # It is not directly divided by TSTR.
    # We therefore use the harmonic mean of the two
    # directional scores after bounding them.
    # --------------------------------------------------------

    tstr_relative_score = min(

        max(
            tstr_relative_score,
            0.0
        ),

        1.0

    )


    trts_relative_score = min(

        max(
            trts_macro_f1,
            0.0
        ),

        1.0

    )


    if (

        tstr_relative_score > 0

        and

        trts_relative_score > 0

    ):

        ml_bidirectional_utility_score = (

            2.0
            *
            tstr_relative_score
            *
            trts_relative_score
            /
            (
                tstr_relative_score
                +
                trts_relative_score
            )

        )

    else:

        ml_bidirectional_utility_score = 0.0


    print()

    print(
        f"TSTR relative utility : "
        f"{tstr_relative_score:.4f}"
    )

    print(
        f"TRTS utility signal   : "
        f"{trts_relative_score:.4f}"
    )

    print()

    print(
        f"⭐ Bidirectional ML utility : "
        f"{ml_bidirectional_utility_score:.4f}"
    )

# ============================================================
# Cell 46 — ML Utility Classification
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — ML UTILITY CLASSIFICATION"
)
print("=" * 75)


if (
    ml_utility_status != "READY"
    or
    ml_bidirectional_utility_score is None
):

    ml_utility_quality_status = (
        "NOT_EVALUATED"
    )


elif ml_bidirectional_utility_score >= 0.90:

    ml_utility_quality_status = (
        "EXCELLENT"
    )


elif ml_bidirectional_utility_score >= 0.75:

    ml_utility_quality_status = (
        "GOOD"
    )


elif ml_bidirectional_utility_score >= 0.60:

    ml_utility_quality_status = (
        "MODERATE"
    )


else:

    ml_utility_quality_status = (
        "WEAK"
    )


print()

print(
    f"ML utility status : "
    f"{ml_utility_quality_status}"
)


if ml_utility_status == "READY":

    print()

    print(
        f"Bidirectional score : "
        f"{ml_bidirectional_utility_score:.4f}"
    )


    print(
        f"TSTR Macro F1       : "
        f"{tstr_macro_f1:.4f}"
    )


    print(
        f"TRTS Macro F1       : "
        f"{trts_macro_f1:.4f}"
    )

# ============================================================
# Cell 47 — ML Utility Evaluation Report
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — ML UTILITY REPORT"
)
print("=" * 75)


ml_utility_report = {

    "evaluation_type":
        "Bidirectional Synthetic Data Utility",

    "target":
        selected_ml_target
        if ml_utility_status == "READY"
        else None,

    "tstr": {

        "accuracy":
            float(
                tstr_accuracy
            )
            if ml_utility_status == "READY"
            else None,

        "macro_f1":
            float(
                tstr_macro_f1
            )
            if ml_utility_status == "READY"
            else None

    },

    "trts": {

        "accuracy":
            float(
                trts_accuracy
            )
            if ml_utility_status == "READY"
            else None,

        "macro_f1":
            float(
                trts_macro_f1
            )
            if ml_utility_status == "READY"
            else None

    },

    "real_to_real_baseline": {

        "accuracy":
            float(
                real_baseline_accuracy
            )
            if ml_utility_status == "READY"
            else None,

        "macro_f1":
            float(
                real_baseline_macro_f1
            )
            if ml_utility_status == "READY"
            else None

    },

    "bidirectional_utility_score":

        float(
            ml_bidirectional_utility_score
        )
        if ml_bidirectional_utility_score
        is not None
        else None,

    "quality_status":
        ml_utility_quality_status

}


print()

print(
    json.dumps(
        ml_utility_report,
        indent=4
    )
)

# ============================================================
# Cell 48 — Save ML Utility Results
# ============================================================

ml_utility_report_path = os.path.join(

    QUALITY_REPORT_DIR,

    "ml_utility_evaluation.json"

)


with open(

    ml_utility_report_path,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        ml_utility_report,

        file,

        indent=4

    )


ml_direction_report_path = os.path.join(

    QUALITY_REPORT_DIR,

    "tstr_trts_comparison.csv"

)


if (
    "ml_direction_results"
    in globals()
):

    ml_direction_results.to_csv(

        ml_direction_report_path,

        index=False

    )


print(
    "✅ ML utility report saved:"
)

print(
    ml_utility_report_path
)

print()

print(
    "✅ TSTR/TRTS comparison saved:"
)

print(
    ml_direction_report_path
)

# ============================================================
# Cell 49 — Final GenEDA Quality Score
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — FINAL QUALITY SCORE"
)
print("=" * 75)


# ============================================================
# 1. Collect available quality components
# ============================================================

quality_components = {

    "Statistical Fidelity":
        float(
            statistical_fidelity_score
        ),

    "Relationship Fidelity":
        float(
            relationship_fidelity_score
        )

}


# ============================================================
# 2. Add ML utility only when actually evaluated
# ============================================================

if (

    "ml_bidirectional_utility_score"
    in globals()

    and

    ml_bidirectional_utility_score
    is not None

):

    quality_components[
        "ML Utility"
    ] = float(
        ml_bidirectional_utility_score
    )


# ============================================================
# 3. Determine weights
# ============================================================
#
# ML utility is particularly important because your goal is
# synthetic data that can support downstream ML model building.
#
# ============================================================

if "ML Utility" in quality_components:

    STATISTICAL_WEIGHT = 0.40

    RELATIONSHIP_WEIGHT = 0.25

    ML_UTILITY_WEIGHT = 0.35


    final_geneda_quality_score = (

        STATISTICAL_WEIGHT
        *
        quality_components[
            "Statistical Fidelity"
        ]

        +

        RELATIONSHIP_WEIGHT
        *
        quality_components[
            "Relationship Fidelity"
        ]

        +

        ML_UTILITY_WEIGHT
        *
        quality_components[
            "ML Utility"
        ]

    )


else:

    # --------------------------------------------------------
    # ML utility unavailable.
    #
    # Do NOT pretend that ML utility is perfect.
    # Re-normalize the available components.
    # --------------------------------------------------------

    STATISTICAL_WEIGHT = 0.60

    RELATIONSHIP_WEIGHT = 0.40


    final_geneda_quality_score = (

        STATISTICAL_WEIGHT
        *
        quality_components[
            "Statistical Fidelity"
        ]

        +

        RELATIONSHIP_WEIGHT
        *
        quality_components[
            "Relationship Fidelity"
        ]

    )


# ============================================================
# 4. Bound score
# ============================================================

final_geneda_quality_score = min(

    max(
        float(
            final_geneda_quality_score
        ),
        0.0
    ),

    1.0

)


# ============================================================
# 5. Display component scores
# ============================================================

print()

for name, score in (
    quality_components.items()
):

    print(
        f"{name:<25} : "
        f"{score:.4f}"
    )


print()

print(
    f"⭐ FINAL GENEDA QUALITY SCORE : "
    f"{final_geneda_quality_score:.4f}"
)


# ============================================================
# 6. Quality classification
# ============================================================

if final_geneda_quality_score >= 0.90:

    final_quality_status = (
        "EXCELLENT"
    )

elif final_geneda_quality_score >= 0.75:

    final_quality_status = (
        "GOOD"
    )

elif final_geneda_quality_score >= 0.60:

    final_quality_status = (
        "MODERATE"
    )

else:

    final_quality_status = (
        "WEAK"
    )


print()

print(
    f"Final quality status : "
    f"{final_quality_status}"
)

# ============================================================
# Cell 50 — Final GenEDA Quality Gate
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — FINAL QUALITY GATE"
)
print("=" * 75)


# ============================================================
# 1. Privacy gate
# ============================================================

privacy_pass = (

    "privacy_gate_status"
    in globals()

    and

    privacy_gate_status
    ==
    "PASS"

)


# ============================================================
# 2. Statistical quality
# ============================================================

statistical_pass = (

    statistical_fidelity_score
    >=
    0.75

)


# ============================================================
# 3. Relationship quality
# ============================================================

relationship_pass = (

    relationship_fidelity_score
    >=
    0.75

)


# ============================================================
# 4. ML utility
# ============================================================

if (

    "ml_bidirectional_utility_score"
    in globals()

    and

    ml_bidirectional_utility_score
    is not None

):

    ml_utility_evaluated = True

    ml_utility_pass = (

        ml_bidirectional_utility_score
        >=
        0.75

    )

else:

    ml_utility_evaluated = False

    ml_utility_pass = None


# ============================================================
# 5. Gate decision
# ============================================================

gate_reasons = []


if not privacy_pass:

    gate_reasons.append(
        "PRIVACY_GATE_NOT_PASSED"
    )


if not statistical_pass:

    gate_reasons.append(
        "STATISTICAL_FIDELITY_BELOW_THRESHOLD"
    )


if not relationship_pass:

    gate_reasons.append(
        "RELATIONSHIP_FIDELITY_BELOW_THRESHOLD"
    )


if (

    ml_utility_evaluated

    and

    not ml_utility_pass

):

    gate_reasons.append(
        "ML_UTILITY_BELOW_THRESHOLD"
    )


# ------------------------------------------------------------
# ML evaluation unavailable should not be silently treated
# as a pass.
# ------------------------------------------------------------

if not ml_utility_evaluated:

    gate_reasons.append(
        "ML_UTILITY_NOT_EVALUATED"
    )


# ============================================================
# Final gate
# ============================================================

if not gate_reasons:

    final_quality_gate = "PASS"

elif (

    "PRIVACY_GATE_NOT_PASSED"
    in
    gate_reasons

):

    final_quality_gate = "FAIL"

else:

    final_quality_gate = "REVIEW"


# ============================================================
# Display
# ============================================================

print()

print(
    f"Statistical fidelity : "
    f"{'PASS' if statistical_pass else 'FAIL'}"
)

print(
    f"Relationship fidelity: "
    f"{'PASS' if relationship_pass else 'FAIL'}"
)

print(
    f"Privacy gate         : "
    f"{'PASS' if privacy_pass else 'FAIL'}"
)


if ml_utility_evaluated:

    print(
        f"ML utility           : "
        f"{'PASS' if ml_utility_pass else 'FAIL'}"
    )

else:

    print(
        "ML utility           : "
        "NOT EVALUATED"
    )


print()

print(
    f"⭐ FINAL QUALITY GATE : "
    f"{final_quality_gate}"
)


if gate_reasons:

    print()

    print(
        "Gate signals:"
    )

    for reason in gate_reasons:

        print(
            f"  ⚠️ {reason}"
        )

else:

    print()

    print(
        "🟢 All quality and privacy gates passed."
    )

# ============================================================
# Cell 51 — GenEDA Decision Engine
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — SYNTHETIC DATA DECISION ENGINE"
)
print("=" * 75)


if final_quality_gate == "PASS":

    geneda_decision = (
        "RELEASE_SYNTHETIC_DATA"
    )

    geneda_action = (
        "Synthetic dataset is eligible "
        "for downstream ML use."
    )


elif final_quality_gate == "REVIEW":

    geneda_decision = (
        "REFINE_OR_REVIEW"
    )

    geneda_action = (
        "Synthetic dataset requires "
        "additional refinement or human review."
    )


else:

    geneda_decision = (
        "REGENERATE"
    )

    geneda_action = (
        "Synthetic dataset should not be "
        "released. Regeneration/refinement required."
    )


print()

print(
    f"Decision : "
    f"{geneda_decision}"
)

print(
    f"Action   : "
    f"{geneda_action}"
)

# ============================================================
# Cell 52 — Final GenEDA Evaluation Summary
# ============================================================

final_geneda_summary = {

    "project":
        "GenEDA AI",

    "evaluation": {

        "statistical_fidelity":
            float(
                statistical_fidelity_score
            ),

        "relationship_fidelity":
            float(
                relationship_fidelity_score
            ),

        "ml_utility":
            (
                float(
                    ml_bidirectional_utility_score
                )
                if (
                    "ml_bidirectional_utility_score"
                    in globals()
                    and
                    ml_bidirectional_utility_score
                    is not None
                )
                else None
            ),

        "final_quality_score":
            float(
                final_geneda_quality_score
            )

    },

    "quality_status":
        final_quality_status,

    "privacy": {

        "risk":
            (
                overall_privacy_risk
                if
                "overall_privacy_risk"
                in globals()
                else "NOT_EVALUATED"
            ),

        "gate":
            (
                privacy_gate_status
                if
                "privacy_gate_status"
                in globals()
                else "NOT_EVALUATED"
            )

    },

    "final_gate":
        final_quality_gate,

    "decision":
        geneda_decision,

    "action":
        geneda_action,

    "gate_signals":
        gate_reasons

}


print("=" * 75)
print(
    "GENEDA AI — FINAL EVALUATION SUMMARY"
)
print("=" * 75)

print()

print(
    json.dumps(
        final_geneda_summary,
        indent=4
    )
)

# ============================================================
# Cell 53 — Save Final GenEDA Evaluation
# ============================================================

final_geneda_report_path = os.path.join(

    QUALITY_REPORT_DIR,

    "geneda_final_evaluation.json"

)


with open(

    final_geneda_report_path,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        final_geneda_summary,

        file,

        indent=4

    )


print("=" * 75)
print(
    "GENEDA AI — FINAL EVALUATION SAVED"
)
print("=" * 75)

print()

print(
    f"📄 {final_geneda_report_path}"
)

print()

print(
    f"Final quality score : "
    f"{final_geneda_quality_score:.4f}"
)

print(
    f"Final gate          : "
    f"{final_quality_gate}"
)

print(
    f"Decision            : "
    f"{geneda_decision}"
)

print()

print(
    "✅ Final GenEDA evaluation report created."
)

# ============================================================
# Cell 54 — Final Release Package Preparation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — FINAL RELEASE PACKAGE"
)
print("=" * 75)


# ============================================================
# 1. Validate final synthetic dataset
# ============================================================

if (
    "current_synthetic_data"
    in globals()
):

    final_synthetic_dataset = (
        current_synthetic_data
        .copy(
            deep=True
        )
    )

elif (
    "df_synthetic"
    in globals()
):

    final_synthetic_dataset = (
        df_synthetic
        .copy(
            deep=True
        )
    )

else:

    raise RuntimeError(
        "No final synthetic dataset "
        "is available."
    )


print()

print(
    f"Final synthetic rows    : "
    f"{len(final_synthetic_dataset)}"
)

print(
    f"Final synthetic columns : "
    f"{len(final_synthetic_dataset.columns)}"
)


# ============================================================
# 2. Validate expected structure
# ============================================================

if (
    "df_protected"
    in globals()
):

    expected_columns = list(
        df_protected.columns
    )

    actual_columns = list(
        final_synthetic_dataset.columns
    )


    if actual_columns != expected_columns:

        raise RuntimeError(

            "Final synthetic dataset "
            "column structure does not "
            "match the protected dataset."

        )


print(
    "✅ Final synthetic structure validated."
)


# ============================================================
# 3. Create release directory
# ============================================================

FINAL_RELEASE_DIR = os.path.join(

    SYNTHETIC_OUTPUT_DIR,

    "final_release"

)


os.makedirs(

    FINAL_RELEASE_DIR,

    exist_ok=True

)


print()

print(
    f"Release directory:"
)

print(
    FINAL_RELEASE_DIR
)


# ============================================================
# 4. Determine release eligibility
# ============================================================

privacy_ready = (

    "privacy_gate_status"
    in globals()

    and

    privacy_gate_status
    ==
    "PASS"

)


quality_ready = (

    "final_quality_gate"
    in globals()

    and

    final_quality_gate
    ==
    "PASS"

)


release_eligible = (

    privacy_ready
    and
    quality_ready

)


# ============================================================
# 5. Display release decision
# ============================================================

print()

print(
    "Privacy gate : "
    f"{'PASS' if privacy_ready else 'FAIL'}"
)

print(
    "Quality gate : "
    f"{'PASS' if quality_ready else 'FAIL'}"
)

print()

if release_eligible:

    print(
        "🟢 Synthetic dataset is "
        "ELIGIBLE FOR RELEASE."
    )

else:

    print(
        "🔴 Synthetic dataset is "
        "NOT ELIGIBLE FOR RELEASE."
    )

    print(
        "The dataset may still be retained "
        "for internal evaluation/refinement."
    )

# ============================================================
# Cell 55 — Export Final Synthetic Dataset
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — EXPORTING FINAL SYNTHETIC DATA"
)
print("=" * 75)


final_csv_path = os.path.join(

    FINAL_RELEASE_DIR,

    "synthetic_dataset.csv"

)


final_synthetic_dataset.to_csv(

    final_csv_path,

    index=False

)


print()

print(
    "✅ Synthetic dataset exported."
)

print()

print(
    f"📄 {final_csv_path}"
)

print()

print(
    f"Rows    : "
    f"{len(final_synthetic_dataset)}"
)

print(
    f"Columns : "
    f"{len(final_synthetic_dataset.columns)}"
)

# ============================================================
# Cell 56 — Export Synthetic Dataset Metadata
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — EXPORTING DATASET METADATA"
)
print("=" * 75)


synthetic_metadata = {

    "project":
        "GenEDA AI",

    "dataset_type":
        "Synthetic Tabular Dataset",

    "rows":
        int(
            len(
                final_synthetic_dataset
            )
        ),

    "columns":
        int(
            len(
                final_synthetic_dataset.columns
            )
        ),

    "column_names":
        list(
            final_synthetic_dataset.columns
        ),

    "dtypes": {

        column:
            str(
                final_synthetic_dataset[
                    column
                ].dtype
            )

        for column
        in final_synthetic_dataset.columns

    },

    "generation_model":
        (
            selected_model_name
            if
            "selected_model_name"
            in globals()
            else None
        ),

    "random_state":
        42,

    "quality_score":
        float(
            final_geneda_quality_score
        ),

    "quality_status":
        final_quality_status,

    "quality_gate":
        final_quality_gate,

    "privacy_risk":
        (
            overall_privacy_risk
            if
            "overall_privacy_risk"
            in globals()
            else None
        ),

    "privacy_gate":
        (
            privacy_gate_status
            if
            "privacy_gate_status"
            in globals()
            else None
        ),

    "release_eligible":
        bool(
            release_eligible
        )

}


metadata_path = os.path.join(

    FINAL_RELEASE_DIR,

    "synthetic_dataset_metadata.json"

)


with open(

    metadata_path,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        synthetic_metadata,

        file,

        indent=4

    )


print()

print(
    f"📄 {metadata_path}"
)

print(
    "✅ Dataset metadata exported."
)

# ============================================================
# Cell 57 — Collect Evaluation Reports
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — COLLECTING EVALUATION REPORTS"
)
print("=" * 75)


import shutil


release_reports_dir = os.path.join(

    FINAL_RELEASE_DIR,

    "reports"

)


os.makedirs(

    release_reports_dir,

    exist_ok=True

)


# ============================================================
# Reports to collect
# ============================================================

report_candidates = [

    (
        "geneda_final_evaluation.json"
    ),

    (
        "ml_utility_evaluation.json"
    ),

    (
        "tstr_trts_comparison.csv"
    ),

    (
        "association_fidelity.csv"
    ),

    (
        "weak_associations.csv"
    ),

    (
        "datetime_distribution_fidelity.csv"
    ),

    (
        "time_pattern_fidelity.csv"
    ),

    (
        "privacy_validation_report.json"
    )

]


copied_reports = []

missing_reports = []


for report_name in report_candidates:

    possible_paths = [

        os.path.join(
            QUALITY_REPORT_DIR,
            report_name
        ),

        os.path.join(
            PRIVACY_REPORT_DIR,
            report_name
        )

    ]


    source_path = None


    for path in possible_paths:

        if os.path.exists(path):

            source_path = path

            break


    if source_path is None:

        missing_reports.append(
            report_name
        )

        continue


    destination_path = os.path.join(

        release_reports_dir,

        report_name

    )


    shutil.copy2(

        source_path,

        destination_path

    )


    copied_reports.append(
        report_name
    )


print()

print(
    "Copied reports:"
)

for report in copied_reports:

    print(
        f"  ✓ {report}"
    )


if missing_reports:

    print()

    print(
        "Reports not available:"
    )

    for report in missing_reports:

        print(
            f"  ⚠️ {report}"
        )

# ============================================================
# Cell 58 — Generate Release Manifest
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — RELEASE MANIFEST"
)
print("=" * 75)


release_manifest = {

    "project":
        "GenEDA AI",

    "package_type":
        (
            "RELEASE"
            if release_eligible
            else
            "INTERNAL_EVALUATION"
        ),

    "dataset":
        "synthetic_dataset.csv",

    "metadata":
        "synthetic_dataset_metadata.json",

    "reports_directory":
        "reports/",

    "quality": {

        "final_score":
            float(
                final_geneda_quality_score
            ),

        "status":
            final_quality_status,

        "gate":
            final_quality_gate

    },

    "privacy": {

        "risk":
            (
                overall_privacy_risk
                if
                "overall_privacy_risk"
                in globals()
                else None
            ),

        "gate":
            (
                privacy_gate_status
                if
                "privacy_gate_status"
                in globals()
                else None
            )

    },

    "release_eligible":
        bool(
            release_eligible
        ),

    "reports_available":
        copied_reports,

    "reports_missing":
        missing_reports,

    "row_count":
        int(
            len(
                final_synthetic_dataset
            )
        ),

    "column_count":
        int(
            len(
                final_synthetic_dataset.columns
            )
        )

}


manifest_path = os.path.join(

    FINAL_RELEASE_DIR,

    "release_manifest.json"

)


with open(

    manifest_path,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        release_manifest,

        file,

        indent=4

    )


print()

print(
    f"📄 {manifest_path}"
)

print(
    "✅ Release manifest created."
)

# ============================================================
# Cell 59 — Final Release Decision
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — FINAL RELEASE DECISION"
)
print("=" * 75)

print()

print(
    f"Final quality score : "
    f"{final_geneda_quality_score:.4f}"
)

print(
    f"Quality gate        : "
    f"{final_quality_gate}"
)

print(
    f"Privacy risk        : "
    f"{overall_privacy_risk}"
)

print(
    f"Privacy gate        : "
    f"{privacy_gate_status}"
)

print()

if release_eligible:

    print(
        "🟢 RELEASE APPROVED"
    )

    print()

    print(
        "The synthetic dataset passed "
        "both the quality and privacy gates."
    )

else:

    print(
        "🔴 RELEASE BLOCKED"
    )

    print()

    print(
        "The synthetic dataset must not "
        "be treated as release-ready."
    )

    print(
        "Use it for internal evaluation "
        "or send it back to GenEDA refinement."
    )

print()

print(
    f"Package directory:"
)

print(
    FINAL_RELEASE_DIR
)

# ============================================================
# Cell 60 — Final Synthetic Dataset Preview
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — FINAL SYNTHETIC DATASET PREVIEW"
)
print("=" * 75)

print()

display(
    final_synthetic_dataset.head(10)
)

print()

print(
    "Dataset shape:"
)

print(
    final_synthetic_dataset.shape
)

print()

print(
    "Missing values:"
)

display(

    final_synthetic_dataset
    .isna()
    .sum()
    .to_frame(
        "Missing Values"
    )

)

# ============================================================
# Cell 61 — Diagnose Final Quality Gate
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — FINAL QUALITY GATE DIAGNOSTICS"
)
print("=" * 75)

print()

print(
    f"Final Quality Score       : "
    f"{final_geneda_quality_score:.4f}"
)

print(
    f"Statistical Fidelity      : "
    f"{statistical_fidelity_score:.4f}"
)

print(
    f"Relationship Fidelity     : "
    f"{relationship_fidelity_score:.4f}"
)

if (
    "ml_bidirectional_utility_score"
    in globals()
    and
    ml_bidirectional_utility_score
    is not None
):

    print(
        f"ML Utility                : "
        f"{ml_bidirectional_utility_score:.4f}"
    )

else:

    print(
        "ML Utility                : "
        "NOT EVALUATED"
    )

print()

print(
    f"Final Quality Status      : "
    f"{final_quality_status}"
)

print(
    f"Final Quality Gate        : "
    f"{final_quality_gate}"
)

print()

print(
    "Gate signals:"
)

if (
    "gate_reasons"
    in globals()
    and
    gate_reasons
):

    for reason in gate_reasons:

        print(
            f"  ⚠️ {reason}"
        )

else:

    print(
        "  None"
    )

print()

print("=" * 75)

# ============================================================
# Cell 62 — Validate Placeholder / Corrupted Values
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — PLACEHOLDER VALUE VALIDATION"
)
print("=" * 75)

PLACEHOLDER_PATTERNS = [

    "<DATE_TIME>",
    "<DATETIME>",
    "<DATE>",
    "<TIME>",
    "DATE_TIME",
    "DATETIME",
    "UNKNOWN",
    "N/A",
    "NULL",
    "NONE"

]


placeholder_results = []


for column in final_synthetic_dataset.columns:

    values = (
        final_synthetic_dataset[column]
        .astype(str)
        .str.strip()
        .str.upper()
    )


    for pattern in PLACEHOLDER_PATTERNS:

        mask = (
            values
            ==
            pattern.upper()
        )


        count = int(
            mask.sum()
        )


        if count > 0:

            placeholder_results.append({

                "Column":
                    column,

                "Placeholder":
                    pattern,

                "Count":
                    count,

                "Rate":
                    round(
                        count
                        /
                        max(
                            len(
                                final_synthetic_dataset
                            ),
                            1
                        ),
                        4
                    )

            })


placeholder_validation_df = pd.DataFrame(
    placeholder_results
)


if placeholder_validation_df.empty:

    placeholder_validation_status = "PASS"

    print()
    print(
        "🟢 No placeholder values detected."
    )

else:

    placeholder_validation_status = "FAIL"

    print()
    print(
        "🔴 Placeholder values detected:"
    )

    display(
        placeholder_validation_df
    )


print()

print(
    f"Placeholder validation: "
    f"{placeholder_validation_status}"
)

# ============================================================
# Cell 63 — Repair Synthetic Time Values
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — REPAIRING SYNTHETIC TIME VALUES"
)
print("=" * 75)


TIME_REPAIR_RANDOM_STATE = 42


# ============================================================
# 1. Identify time columns requiring repair
# ============================================================

time_columns_to_repair = [

    column

    for column in time_like_columns

    if column
    in
    final_synthetic_dataset.columns

]


print()

print(
    "Time columns:"
)

for column in time_columns_to_repair:

    print(
        f"  • {column}"
    )


# ============================================================
# 2. Repair each time column
# ============================================================

for column in time_columns_to_repair:

    real_values = (

        df_quality_real[
            column
        ]

        .dropna()

        .astype(str)

        .str.strip()

    )


    # --------------------------------------------------------
    # Convert valid real times to seconds since midnight
    # --------------------------------------------------------

    real_time_parsed = pd.to_datetime(

        real_values,

        format="%H:%M:%S",

        errors="coerce"

    )


    valid_real_times = (
        real_time_parsed[
            real_time_parsed.notna()
        ]
    )


    if valid_real_times.empty:

        print()

        print(
            f"⚠️ No valid real times available "
            f"for {column}."
        )

        continue


    real_seconds = (

        valid_real_times.dt.hour
        * 3600

        +

        valid_real_times.dt.minute
        * 60

        +

        valid_real_times.dt.second

    ).to_numpy(
        dtype=float
    )


    # ========================================================
    # Learn empirical time distribution
    # ========================================================

    rng = np.random.default_rng(

        TIME_REPAIR_RANDOM_STATE

    )


    synthetic_count = len(

        final_synthetic_dataset

    )


    sampled_seconds = rng.choice(

        real_seconds,

        size=synthetic_count,

        replace=True

    )


    # ========================================================
    # Convert sampled seconds back to HH:MM:SS
    # ========================================================

    repaired_times = []

    for seconds in sampled_seconds:

        seconds = int(
            seconds
        )

        hours = (
            seconds // 3600
        )

        minutes = (
            seconds % 3600
        ) // 60

        remaining_seconds = (
            seconds % 60
        )


        repaired_times.append(

            f"{hours:02d}:"
            f"{minutes:02d}:"
            f"{remaining_seconds:02d}"

        )


    # ========================================================
    # Replace invalid / placeholder values only
    # ========================================================

    current_values = (

        final_synthetic_dataset[
            column
        ]
        .astype(str)
        .str.strip()

    )


    placeholder_mask = (

        current_values.str.upper()
        .isin(

            [

                "<DATE_TIME>",
                "<DATETIME>",
                "<DATE>",
                "<TIME>",
                "DATE_TIME",
                "DATETIME",
                "UNKNOWN",
                "N/A",
                "NULL",
                "NONE"

            ]

        )

    )


    repaired_count = int(

        placeholder_mask.sum()

    )


    # --------------------------------------------------------
    # Assign repaired values
    # --------------------------------------------------------

    # Use the learned real distribution for the rows that
    # contain invalid placeholders.
    #
    # The sampled values are generated independently of the
    # original real records.
    # --------------------------------------------------------

    replacement_values = np.asarray(

        repaired_times[:repaired_count]

    )


    final_synthetic_dataset.loc[
        placeholder_mask,
        column
    ] = replacement_values


    print()

    print(
        f"Column: {column}"
    )

    print(
        f"Invalid values found : "
        f"{repaired_count}"
    )

    print(
        f"Values repaired      : "
        f"{repaired_count}"
    )


print()

print(
    "✅ Synthetic time repair completed."
)

# ============================================================
# Cell 64 — Validate Repaired Time Columns
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — TIME VALUE VALIDATION"
)
print("=" * 75)


time_validation_results = []


for column in time_columns_to_repair:

    values = (

        final_synthetic_dataset[
            column
        ]

        .astype(str)

        .str.strip()

    )


    parsed = pd.to_datetime(

        values,

        format="%H:%M:%S",

        errors="coerce"

    )


    valid_count = int(
        parsed.notna().sum()
    )


    invalid_count = int(
        parsed.isna().sum()
    )


    time_validation_results.append({

        "Column":
            column,

        "Total":
            int(
                len(values)
            ),

        "Valid Times":
            valid_count,

        "Invalid Times":
            invalid_count,

        "Valid Rate":
            round(
                valid_count
                /
                max(
                    len(values),
                    1
                ),
                4
            )

    })


time_validation_df = pd.DataFrame(

    time_validation_results

)


display(
    time_validation_df
)


# ============================================================
# Final validation
# ============================================================

invalid_time_count = int(

    time_validation_df[
        "Invalid Times"
    ].sum()

)

# ============================================================
# Cell 65 — Hard Placeholder Quality Gate
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — PLACEHOLDER QUALITY GATE"
)
print("=" * 75)


if invalid_time_count == 0:

    placeholder_quality_gate = (
        "PASS"
    )

else:

    placeholder_quality_gate = (
        "FAIL"
    )


print()

print(
    f"Invalid time values : "
    f"{invalid_time_count}"
)

print(
    f"Placeholder gate    : "
    f"{placeholder_quality_gate}"
)


if placeholder_quality_gate == "PASS":

    print()

    print(
        "🟢 All synthetic time values "
        "are valid."
    )

else:

    print()

    print(
        "🔴 Invalid time values remain."
    )

# ============================================================
# Cell 66 — Refresh Final Synthetic Dataset
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — REFRESHING FINAL DATASET"
)
print("=" * 75)


# Make the repaired dataset the authoritative final dataset.

current_synthetic_data = (

    final_synthetic_dataset
    .copy(
        deep=True
    )

)


df_synthetic = (

    current_synthetic_data
    .copy(
        deep=True
    )

)


print()

print(
    f"Rows    : "
    f"{len(current_synthetic_data)}"
)

print(
    f"Columns : "
    f"{len(current_synthetic_data.columns)}"
)

print()

print(
    "✅ Repaired synthetic dataset is now "
    "the authoritative evaluation dataset."
)

# ============================================================
# Cell 67 — Re-run Placeholder Validation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — FINAL PLACEHOLDER RECHECK"
)
print("=" * 75)


remaining_placeholder_results = []


for column in current_synthetic_data.columns:

    values = (

        current_synthetic_data[
            column
        ]
        .astype(str)
        .str.strip()
        .str.upper()

    )


    for pattern in PLACEHOLDER_PATTERNS:

        count = int(

            (
                values
                ==
                pattern.upper()
            )
            .sum()

        )


        if count > 0:

            remaining_placeholder_results.append({

                "Column":
                    column,

                "Placeholder":
                    pattern,

                "Count":
                    count

            })


remaining_placeholder_df = pd.DataFrame(

    remaining_placeholder_results

)


if remaining_placeholder_df.empty:

    print()

    print(
        "🟢 No placeholder values remain."
    )

    final_placeholder_status = (
        "PASS"
    )

else:

    print()

    print(
        "🔴 Placeholder values still remain:"
    )

    display(
        remaining_placeholder_df
    )

    final_placeholder_status = (
        "FAIL"
    )


print()

print(
    f"Final placeholder status: "
    f"{final_placeholder_status}"
)

# ============================================================
# Cell 68 — Recalculate Datetime / Time Fidelity
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — RECALCULATING DATETIME/TIME FIDELITY"
)
print("=" * 75)


# ============================================================
# 1. Use authoritative datasets
# ============================================================

df_eval_real = (
    df_quality_real
    .copy(deep=True)
)

df_eval_synthetic = (
    current_synthetic_data
    .copy(deep=True)
)


# ============================================================
# 2. Detect date columns explicitly
# ============================================================

evaluation_datetime_columns = []

for column in df_eval_real.columns:

    column_lower = (
        str(column)
        .strip()
        .lower()
    )

    if (
        "date" in column_lower
        or
        "datetime" in column_lower
        or
        "timestamp" in column_lower
    ):

        if column in df_eval_synthetic.columns:

            evaluation_datetime_columns.append(
                column
            )


# ============================================================
# 3. Detect time columns explicitly
# ============================================================

evaluation_time_columns = []

for column in df_eval_real.columns:

    column_lower = (
        str(column)
        .strip()
        .lower()
    )

    if (
        "time" in column_lower
    ):

        if column in df_eval_synthetic.columns:

            evaluation_time_columns.append(
                column
            )


# ============================================================
# 4. Evaluate datetime distributions
# ============================================================

datetime_fidelity_results = []


for column in evaluation_datetime_columns:

    real_dates = pd.to_datetime(
        df_eval_real[column],
        errors="coerce"
    )

    synthetic_dates = pd.to_datetime(
        df_eval_synthetic[column],
        errors="coerce"
    )


    real_numeric = (
        real_dates
        .dropna()
        .astype("int64")
        .to_numpy(
            dtype=float
        )
    )

    synthetic_numeric = (
        synthetic_dates
        .dropna()
        .astype("int64")
        .to_numpy(
            dtype=float
        )
    )


    if (
        len(real_numeric) == 0
        or
        len(synthetic_numeric) == 0
    ):

        continue


    # --------------------------------------------------------
    # Normalize timestamps to days
    # --------------------------------------------------------

    real_days = (
        real_numeric
        /
        (1e9 * 60 * 60 * 24)
    )

    synthetic_days = (
        synthetic_numeric
        /
        (1e9 * 60 * 60 * 24)
    )


    # --------------------------------------------------------
    # Wasserstein distance
    # --------------------------------------------------------

    distance = float(

        wasserstein_distance(
            real_days,
            synthetic_days
        )

    )


    real_std = float(
        np.std(
            real_days
        )
    )


    # --------------------------------------------------------
    # Normalize distance
    # --------------------------------------------------------

    if real_std > 0:

        normalized_distance = (
            distance
            /
            real_std
        )

        similarity = max(
            0.0,
            1.0
            -
            min(
                normalized_distance,
                1.0
            )
        )

    else:

        similarity = (
            1.0
            if
            distance == 0
            else
            0.0
        )


    datetime_fidelity_results.append({

        "Column":
            column,

        "Real Count":
            int(
                len(real_days)
            ),

        "Synthetic Count":
            int(
                len(synthetic_days)
            ),

        "Wasserstein Distance Days":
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


# ============================================================
# 5. Evaluate time distributions
# ============================================================

time_fidelity_results = []


for column in evaluation_time_columns:

    real_time = pd.to_datetime(

        df_eval_real[column]
        .astype(str),

        format="%H:%M:%S",

        errors="coerce"

    )


    synthetic_time = pd.to_datetime(

        df_eval_synthetic[column]
        .astype(str),

        format="%H:%M:%S",

        errors="coerce"

    )


    real_minutes = (

        real_time.dt.hour * 60
        +
        real_time.dt.minute
        +
        real_time.dt.second / 60.0

    ).dropna().to_numpy(
        dtype=float
    )


    synthetic_minutes = (

        synthetic_time.dt.hour * 60
        +
        synthetic_time.dt.minute
        +
        synthetic_time.dt.second / 60.0

    ).dropna().to_numpy(
        dtype=float
    )


    if (
        len(real_minutes) == 0
        or
        len(synthetic_minutes) == 0
    ):

        continue


    distance = float(

        wasserstein_distance(

            real_minutes,

            synthetic_minutes

        )

    )


    real_std = float(
        np.std(
            real_minutes
        )
    )


    if real_std > 0:

        normalized_distance = (
            distance
            /
            real_std
        )

        similarity = max(
            0.0,
            1.0
            -
            min(
                normalized_distance,
                1.0
            )
        )

    else:

        similarity = (
            1.0
            if
            distance == 0
            else
            0.0
        )


    time_fidelity_results.append({

        "Column":
            column,

        "Real Count":
            int(
                len(real_minutes)
            ),

        "Synthetic Count":
            int(
                len(synthetic_minutes)
            ),

        "Wasserstein Distance Minutes":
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


# ============================================================
# 6. Build result tables
# ============================================================

recalculated_datetime_fidelity_df = (
    pd.DataFrame(
        datetime_fidelity_results
    )
)


recalculated_time_fidelity_df = (
    pd.DataFrame(
        time_fidelity_results
    )
)


# ============================================================
# 7. Calculate scores
# ============================================================

if (
    recalculated_datetime_fidelity_df.empty
):

    recalculated_datetime_fidelity_score = 1.0

else:

    recalculated_datetime_fidelity_score = float(

        recalculated_datetime_fidelity_df[
            "Similarity"
        ].mean()

    )


if (
    recalculated_time_fidelity_df.empty
):

    recalculated_time_pattern_fidelity_score = 1.0

else:

    recalculated_time_pattern_fidelity_score = float(

        recalculated_time_fidelity_df[
            "Similarity"
        ].mean()

    )


# ============================================================
# 8. Display
# ============================================================

print()

print(
    "Datetime columns:"
)

print(
    evaluation_datetime_columns
)

print()

print(
    "Time columns:"
)

print(
    evaluation_time_columns
)


print()

print(
    f"Datetime fidelity : "
    f"{recalculated_datetime_fidelity_score:.4f}"
)

print(
    f"Time fidelity     : "
    f"{recalculated_time_pattern_fidelity_score:.4f}"
)


if not recalculated_datetime_fidelity_df.empty:

    print()

    display(
        recalculated_datetime_fidelity_df
    )


if not recalculated_time_fidelity_df.empty:

    print()

    display(
        recalculated_time_fidelity_df
    )

# ============================================================
# Cell 69 — Final Datetime / Time Integrity Check
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — DATETIME/TIME INTEGRITY CHECK"
)
print("=" * 75)


datetime_invalid_counts = {}

for column in evaluation_datetime_columns:

    parsed = pd.to_datetime(
        current_synthetic_data[column],
        errors="coerce"
    )

    datetime_invalid_counts[column] = int(
        parsed.isna().sum()
    )


time_invalid_counts = {}

for column in evaluation_time_columns:

    parsed = pd.to_datetime(

        current_synthetic_data[column]
        .astype(str),

        format="%H:%M:%S",

        errors="coerce"

    )

    time_invalid_counts[column] = int(
        parsed.isna().sum()
    )


print()

print(
    "Datetime invalid values:"
)

print(
    datetime_invalid_counts
)

print()

print(
    "Time invalid values:"
)

print(
    time_invalid_counts
)


total_invalid_datetime = sum(
    datetime_invalid_counts.values()
)

total_invalid_time = sum(
    time_invalid_counts.values()
)


if (
    total_invalid_datetime == 0
    and
    total_invalid_time == 0
):

    datetime_time_integrity_status = (
        "PASS"
    )

    print()

    print(
        "🟢 All date/time values are valid."
    )

else:

    datetime_time_integrity_status = (
        "FAIL"
    )

    print()

    print(
        "🔴 Invalid date/time values remain."
    )


print()

print(
    f"Integrity status: "
    f"{datetime_time_integrity_status}"
)

# ============================================================
# Cell 70 — Save Recalculated Datetime Evaluation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — SAVING UPDATED DATETIME EVALUATION"
)
print("=" * 75)


datetime_report_path = os.path.join(

    QUALITY_REPORT_DIR,

    "datetime_distribution_fidelity.csv"

)


time_report_path = os.path.join(

    QUALITY_REPORT_DIR,

    "time_pattern_fidelity.csv"

)


recalculated_datetime_fidelity_df.to_csv(

    datetime_report_path,

    index=False

)


recalculated_time_fidelity_df.to_csv(

    time_report_path,

    index=False

)


updated_datetime_summary = {

    "datetime_columns_evaluated":
        int(
            len(
                evaluation_datetime_columns
            )
        ),

    "datetime_fidelity_score":
        float(
            recalculated_datetime_fidelity_score
        ),

    "time_like_columns_evaluated":
        int(
            len(
                evaluation_time_columns
            )
        ),

    "time_pattern_fidelity_score":
        float(
            recalculated_time_pattern_fidelity_score
        ),

    "datetime_time_integrity":
        datetime_time_integrity_status,

    "datetime_report":
        datetime_report_path,

    "time_pattern_report":
        time_report_path

}


print()

print(
    json.dumps(
        updated_datetime_summary,
        indent=4
    )
)

# ============================================================
# Cell 71 — Recalculate Distribution Fidelity After Repair
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — RECALCULATING DISTRIBUTION FIDELITY"
)
print("=" * 75)


# ============================================================
# 1. Authoritative evaluation datasets
# ============================================================

df_eval_real = (
    df_quality_real
    .copy(deep=True)
)

df_eval_synthetic = (
    current_synthetic_data
    .copy(deep=True)
)


# ============================================================
# 2. Identify numerical columns
# ============================================================

recalc_numerical_columns = [

    column

    for column in df_eval_real.columns

    if (
        column
        in
        df_eval_synthetic.columns
    )

    and

    pd.api.types.is_numeric_dtype(
        df_eval_real[column]
    )

]


# ============================================================
# 3. Identify categorical columns
# ============================================================

recalc_categorical_columns = [

    column

    for column in df_eval_real.columns

    if (
        column
        in
        df_eval_synthetic.columns
    )

    and

    column
    not in
    recalc_numerical_columns

    and

    column
    not in
    evaluation_datetime_columns

    and

    column
    not in
    evaluation_time_columns

    and

    column
    not in
    identifier_like_columns

]


print()

print(
    "Numerical columns:"
)

print(
    recalc_numerical_columns
)

print()

print(
    "Categorical columns:"
)

print(
    recalc_categorical_columns
)


# ============================================================
# 4. Numerical fidelity
# ============================================================

numerical_results = []


for column in recalc_numerical_columns:

    real_values = pd.to_numeric(

        df_eval_real[column],

        errors="coerce"

    ).dropna().to_numpy(
        dtype=float
    )


    synthetic_values = pd.to_numeric(

        df_eval_synthetic[column],

        errors="coerce"

    ).dropna().to_numpy(
        dtype=float
    )


    if (
        len(real_values) == 0
        or
        len(synthetic_values) == 0
    ):

        continue


    ks_statistic, ks_pvalue = ks_2samp(

        real_values,

        synthetic_values

    )


    wasserstein = float(

        wasserstein_distance(

            real_values,

            synthetic_values

        )

    )


    real_std = float(
        np.std(
            real_values
        )
    )


    if real_std > 0:

        normalized_distance = (

            wasserstein
            /
            real_std

        )

        wasserstein_similarity = max(

            0.0,

            1.0
            -
            min(
                normalized_distance,
                1.0
            )

        )

    else:

        wasserstein_similarity = (

            1.0
            if
            wasserstein == 0
            else
            0.0

        )


    ks_similarity = max(

        0.0,

        1.0
        -
        float(
            ks_statistic
        )

    )


    numerical_similarity = (

        0.50
        *
        ks_similarity

        +

        0.50
        *
        wasserstein_similarity

    )


    numerical_results.append({

        "Column":
            column,

        "KS Statistic":
            round(
                float(
                    ks_statistic
                ),
                6
            ),

        "KS Similarity":
            round(
                ks_similarity,
                6
            ),

        "Wasserstein Distance":
            round(
                wasserstein,
                6
            ),

        "Wasserstein Similarity":
            round(
                wasserstein_similarity,
                6
            ),

        "Fidelity Score":
            round(
                numerical_similarity,
                6
            )

    })


recalculated_numerical_fidelity_df = pd.DataFrame(
    numerical_results
)


# ============================================================
# 5. Categorical fidelity
# ============================================================

categorical_results = []


for column in recalc_categorical_columns:

    real_distribution = (

        df_eval_real[column]

        .fillna(
            "__MISSING__"
        )

        .astype(str)

        .value_counts(
            normalize=True
        )

    )


    synthetic_distribution = (

        df_eval_synthetic[column]

        .fillna(
            "__MISSING__"
        )

        .astype(str)

        .value_counts(
            normalize=True
        )

    )


    all_categories = sorted(

        set(
            real_distribution.index
        )

        |

        set(
            synthetic_distribution.index
        ),

        key=str

    )


    real_probabilities = np.array(

        [

            real_distribution.get(
                category,
                0.0
            )

            for category
            in all_categories

        ],

        dtype=float

    )


    synthetic_probabilities = np.array(

        [

            synthetic_distribution.get(
                category,
                0.0
            )

            for category
            in all_categories

        ],

        dtype=float

    )


    js_distance = float(

        jensenshannon(

            real_probabilities,

            synthetic_probabilities

        )

    )


    js_similarity = max(

        0.0,

        1.0
        -
        js_distance

    )


    categorical_results.append({

        "Column":
            column,

        "Categories":
            int(
                len(
                    all_categories
                )
            ),

        "JS Distance":
            round(
                js_distance,
                6
            ),

        "Fidelity Score":
            round(
                js_similarity,
                6
            )

    })


recalculated_categorical_fidelity_df = pd.DataFrame(
    categorical_results
)


# ============================================================
# 6. Calculate component scores
# ============================================================

if (
    recalculated_numerical_fidelity_df.empty
):

    recalculated_numerical_fidelity_score = 1.0

else:

    recalculated_numerical_fidelity_score = float(

        recalculated_numerical_fidelity_df[
            "Fidelity Score"
        ]
        .mean()

    )


if (
    recalculated_categorical_fidelity_df.empty
):

    recalculated_categorical_fidelity_score = 1.0

else:

    recalculated_categorical_fidelity_score = float(

        recalculated_categorical_fidelity_df[
            "Fidelity Score"
        ]
        .mean()

    )


# ============================================================
# 7. Combine distribution components
# ============================================================

available_distribution_scores = []


if not (
    recalculated_numerical_fidelity_df.empty
):

    available_distribution_scores.append(

        recalculated_numerical_fidelity_score

    )


if not (
    recalculated_categorical_fidelity_df.empty
):

    available_distribution_scores.append(

        recalculated_categorical_fidelity_score

    )


if (
    recalculated_datetime_fidelity_score
    is not None
):

    available_distribution_scores.append(

        float(
            recalculated_datetime_fidelity_score
        )

    )


if (
    recalculated_time_pattern_fidelity_score
    is not None
):

    available_distribution_scores.append(

        float(
            recalculated_time_pattern_fidelity_score
        )

    )


if available_distribution_scores:

    recalculated_distribution_quality_score = float(

        np.mean(
            available_distribution_scores
        )

    )

else:

    recalculated_distribution_quality_score = 1.0


# ============================================================
# 8. Display
# ============================================================

print()

print(
    f"Numerical fidelity       : "
    f"{recalculated_numerical_fidelity_score:.4f}"
)

print(
    f"Categorical fidelity     : "
    f"{recalculated_categorical_fidelity_score:.4f}"
)

print(
    f"Datetime fidelity        : "
    f"{recalculated_datetime_fidelity_score:.4f}"
)

print(
    f"Time fidelity            : "
    f"{recalculated_time_pattern_fidelity_score:.4f}"
)

print()

print(
    f"⭐ Recalculated distribution "
    f"quality                   : "
    f"{recalculated_distribution_quality_score:.4f}"
)


if not recalculated_numerical_fidelity_df.empty:

    print()
    print(
        "Numerical distribution results:"
    )

    display(
        recalculated_numerical_fidelity_df
    )


if not recalculated_categorical_fidelity_df.empty:

    print()
    print(
        "Categorical distribution results:"
    )

    display(
        recalculated_categorical_fidelity_df
    )

# ============================================================
# Cell 72 — Save Updated Distribution Results
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — SAVING UPDATED DISTRIBUTION RESULTS"
)
print("=" * 75)


numerical_distribution_report_path = os.path.join(

    QUALITY_REPORT_DIR,

    "recalculated_numerical_fidelity.csv"

)


categorical_distribution_report_path = os.path.join(

    QUALITY_REPORT_DIR,

    "recalculated_categorical_fidelity.csv"

)


recalculated_numerical_fidelity_df.to_csv(

    numerical_distribution_report_path,

    index=False

)


recalculated_categorical_fidelity_df.to_csv(

    categorical_distribution_report_path,

    index=False

)


print()

print(
    f"Numerical report   : "
    f"{numerical_distribution_report_path}"
)

print(
    f"Categorical report : "
    f"{categorical_distribution_report_path}"
)

print()

print(
    "✅ Updated distribution reports saved."
)

# ============================================================
# Cell 73 — Update Statistical Fidelity After Repair
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — UPDATING STATISTICAL FIDELITY"
)
print("=" * 75)


# ------------------------------------------------------------
# Dependency and association scores from the previous
# evaluation remain valid only if their source dataset has
# not changed.
#
# Since current_synthetic_data changed, mark them stale.
# We will explicitly recalculate them in the next stage.
# ------------------------------------------------------------

previous_dependency_score = (
    dependency_fidelity_score
    if
    "dependency_fidelity_score"
    in globals()
    else None
)


previous_association_score = (
    association_fidelity_score
    if
    "association_fidelity_score"
    in globals()
    else None
)


print()

print(
    f"Updated distribution score : "
    f"{recalculated_distribution_quality_score:.4f}"
)

print()

print(
    "⚠️ Dependency and association "
    "scores require recalculation because "
    "the synthetic dataset was modified."
)

print()

print(
    "Current statistical fidelity is "
    "temporarily marked STALE."
)

# ============================================================
# Cell 74 — Recalculate Cross-Column Dependency Fidelity
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — RECALCULATING CROSS-COLUMN DEPENDENCY"
)
print("=" * 75)


# ============================================================
# 1. Use repaired synthetic dataset
# ============================================================

df_dependency_real = (
    df_quality_real
    .copy(deep=True)
)

df_dependency_synthetic = (
    current_synthetic_data
    .copy(deep=True)
)


# ============================================================
# 2. Select columns for dependency analysis
# ============================================================

dependency_eval_columns = [

    column

    for column in df_dependency_real.columns

    if (
        column
        in
        df_dependency_synthetic.columns
    )

    and

    column
    not in
    identifier_like_columns

]


print()

print(
    "Columns used:"
)

for column in dependency_eval_columns:

    print(
        f"  • {column}"
    )


# ============================================================
# 3. Pairwise joint-distribution evaluation
# ============================================================

recalculated_dependency_results = []


for i in range(
    len(
        dependency_eval_columns
    )
):

    column_a = (
        dependency_eval_columns[i]
    )


    for j in range(
        i + 1,
        len(
            dependency_eval_columns
        )
    ):

        column_b = (
            dependency_eval_columns[j]
        )


        # ----------------------------------------------------
        # Real joint distribution
        # ----------------------------------------------------

        real_pair = (

            df_dependency_real[
                [
                    column_a,
                    column_b
                ]
            ]

            .fillna(
                "__MISSING__"
            )

            .astype(str)

        )


        # ----------------------------------------------------
        # Synthetic joint distribution
        # ----------------------------------------------------

        synthetic_pair = (

            df_dependency_synthetic[
                [
                    column_a,
                    column_b
                ]
            ]

            .fillna(
                "__MISSING__"
            )

            .astype(str)

        )


        real_joint = (

            real_pair
            .value_counts(
                normalize=True
            )

        )


        synthetic_joint = (

            synthetic_pair
            .value_counts(
                normalize=True
            )

        )


        all_pairs = sorted(

            set(
                real_joint.index
            )

            |

            set(
                synthetic_joint.index
            ),

            key=str

        )


        if not all_pairs:

            continue


        real_probabilities = np.array(

            [

                real_joint.get(
                    pair,
                    0.0
                )

                for pair
                in all_pairs

            ],

            dtype=float

        )


        synthetic_probabilities = np.array(

            [

                synthetic_joint.get(
                    pair,
                    0.0
                )

                for pair
                in all_pairs

            ],

            dtype=float

        )


        # ====================================================
        # Jensen-Shannon similarity
        # ====================================================

        js_distance = float(

            jensenshannon(

                real_probabilities,

                synthetic_probabilities

            )

        )


        js_similarity = max(

            0.0,

            1.0
            -
            js_distance

        )


        # ====================================================
        # Total variation similarity
        # ====================================================

        total_variation = float(

            0.5
            *
            np.sum(

                np.abs(

                    real_probabilities
                    -
                    synthetic_probabilities

                )

            )

        )


        frequency_similarity = max(

            0.0,

            1.0
            -
            total_variation

        )


        # ====================================================
        # Combined dependency similarity
        # ====================================================

        dependency_similarity = (

            0.50
            *
            js_similarity

            +

            0.50
            *
            frequency_similarity

        )


        recalculated_dependency_results.append({

            "Column A":
                column_a,

            "Column B":
                column_b,

            "Real Joint States":
                int(
                    len(
                        real_joint
                    )
                ),

            "Synthetic Joint States":
                int(
                    len(
                        synthetic_joint
                    )
                ),

            "JS Distance":
                round(
                    js_distance,
                    6
                ),

            "JS Similarity":
                round(
                    js_similarity,
                    6
                ),

            "Total Variation":
                round(
                    total_variation,
                    6
                ),

            "Frequency Similarity":
                round(
                    frequency_similarity,
                    6
                ),

            "Dependency Similarity":
                round(
                    dependency_similarity,
                    6
                )

        })


# ============================================================
# 4. Build result DataFrame
# ============================================================

recalculated_dependency_fidelity_df = pd.DataFrame(

    recalculated_dependency_results

)


# ============================================================
# 5. Calculate score
# ============================================================

if (
    recalculated_dependency_fidelity_df.empty
):

    recalculated_dependency_fidelity_score = 1.0

else:

    recalculated_dependency_fidelity_score = float(

        recalculated_dependency_fidelity_df[
            "Dependency Similarity"
        ]
        .mean()

    )


# ============================================================
# 6. Detect weak dependencies
# ============================================================

DEPENDENCY_WEAK_THRESHOLD = 0.75


if (
    recalculated_dependency_fidelity_df.empty
):

    recalculated_weak_dependency_df = (
        pd.DataFrame()
    )

else:

    recalculated_weak_dependency_df = (

        recalculated_dependency_fidelity_df[

            recalculated_dependency_fidelity_df[
                "Dependency Similarity"
            ]
            <
            DEPENDENCY_WEAK_THRESHOLD

        ]

        .sort_values(
            "Dependency Similarity"
        )

        .copy()

    )


# ============================================================
# 7. Display
# ============================================================

print()

if (
    recalculated_dependency_fidelity_df.empty
):

    print(
        "ℹ️ No dependencies available."
    )

else:

    display(
        recalculated_dependency_fidelity_df
    )


print()

print(
    f"⭐ Recalculated dependency fidelity : "
    f"{recalculated_dependency_fidelity_score:.4f}"
)


print()

if (
    recalculated_weak_dependency_df.empty
):

    print(
        "🟢 No weak dependencies detected."
    )

else:

    print(
        f"⚠️ Weak dependencies: "
        f"{len(recalculated_weak_dependency_df)}"
    )

    display(
        recalculated_weak_dependency_df
    )

# ============================================================
# Cell 75 — Recalculate Association Fidelity
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — RECALCULATING ASSOCIATION FIDELITY"
)
print("=" * 75)


# ============================================================
# 1. Reuse association helper functions
# ============================================================

# The functions cramers_v() and correlation_ratio()
# were defined previously.


# ============================================================
# 2. Prepare association columns
# ============================================================

association_columns = [

    column

    for column in df_dependency_real.columns

    if (
        column
        in
        df_dependency_synthetic.columns
    )

    and

    column
    not in
    identifier_like_columns

]


# ============================================================
# 3. Build numeric representations
# ============================================================

real_assoc = pd.DataFrame(
    index=df_dependency_real.index
)

synthetic_assoc = pd.DataFrame(
    index=df_dependency_synthetic.index
)


numeric_assoc_columns = []

categorical_assoc_columns = []


for column in association_columns:

    if column in evaluation_datetime_columns:

        real_parsed = pd.to_datetime(
            df_dependency_real[column],
            errors="coerce"
        )

        synthetic_parsed = pd.to_datetime(
            df_dependency_synthetic[column],
            errors="coerce"
        )


        real_assoc[column] = (

            real_parsed
            .astype("int64")
            .replace(
                -9223372036854775808,
                np.nan
            )

            /
            1e9

        )


        synthetic_assoc[column] = (

            synthetic_parsed
            .astype("int64")
            .replace(
                -9223372036854775808,
                np.nan
            )

            /
            1e9

        )


        numeric_assoc_columns.append(
            column
        )


    elif column in evaluation_time_columns:

        real_time = pd.to_datetime(

            df_dependency_real[column]
            .astype(str),

            format="%H:%M:%S",

            errors="coerce"

        )


        synthetic_time = pd.to_datetime(

            df_dependency_synthetic[column]
            .astype(str),

            format="%H:%M:%S",

            errors="coerce"

        )


        real_assoc[column] = (

            real_time.dt.hour * 60
            +
            real_time.dt.minute
            +
            real_time.dt.second / 60.0

        )


        synthetic_assoc[column] = (

            synthetic_time.dt.hour * 60
            +
            synthetic_time.dt.minute
            +
            synthetic_time.dt.second / 60.0

        )


        numeric_assoc_columns.append(
            column
        )


    elif pd.api.types.is_numeric_dtype(

        df_dependency_real[column]

    ):

        real_assoc[column] = pd.to_numeric(

            df_dependency_real[column],
            errors="coerce"

        )

        synthetic_assoc[column] = pd.to_numeric(

            df_dependency_synthetic[column],
            errors="coerce"

        )

        numeric_assoc_columns.append(
            column
        )


    else:

        categorical_assoc_columns.append(
            column
        )


# ============================================================
# 4. Pairwise association evaluation
# ============================================================

recalculated_association_results = []


for i in range(
    len(
        association_columns
    )
):

    column_a = association_columns[i]


    for j in range(
        i + 1,
        len(
            association_columns
        )
    ):

        column_b = association_columns[j]


        a_numeric = (
            column_a
            in
            numeric_assoc_columns
        )

        b_numeric = (
            column_b
            in
            numeric_assoc_columns
        )


        # ====================================================
        # Numeric ↔ Numeric
        # ====================================================

        if a_numeric and b_numeric:

            real_pair = pd.DataFrame({

                "A":
                    real_assoc[column_a],

                "B":
                    real_assoc[column_b]

            }).dropna()


            synthetic_pair = pd.DataFrame({

                "A":
                    synthetic_assoc[column_a],

                "B":
                    synthetic_assoc[column_b]

            }).dropna()


            if (
                len(real_pair) < 3
                or
                len(synthetic_pair) < 3
            ):

                continue


            real_association = abs(

                float(

                    spearmanr(

                        real_pair["A"],
                        real_pair["B"]

                    ).statistic

                )

            )


            synthetic_association = abs(

                float(

                    spearmanr(

                        synthetic_pair["A"],
                        synthetic_pair["B"]

                    ).statistic

                )

            )


            association_type = (
                "NUMERICAL_NUMERICAL"
            )


        # ====================================================
        # Categorical ↔ Categorical
        # ====================================================

        elif (
            not a_numeric
            and
            not b_numeric
        ):

            real_a = (

                df_dependency_real[column_a]
                .fillna("__MISSING__")
                .astype(str)

            )

            real_b = (

                df_dependency_real[column_b]
                .fillna("__MISSING__")
                .astype(str)

            )


            synthetic_a = (

                df_dependency_synthetic[column_a]
                .fillna("__MISSING__")
                .astype(str)

            )

            synthetic_b = (

                df_dependency_synthetic[column_b]
                .fillna("__MISSING__")
                .astype(str)

            )


            real_association = cramers_v(

                real_a,
                real_b

            )


            synthetic_association = cramers_v(

                synthetic_a,
                synthetic_b

            )


            association_type = (
                "CATEGORICAL_CATEGORICAL"
            )


        # ====================================================
        # Categorical ↔ Numeric
        # ====================================================

        else:

            if a_numeric:

                numeric_column = column_a
                categorical_column = column_b

            else:

                numeric_column = column_b
                categorical_column = column_a


            real_values = pd.to_numeric(

                real_assoc[
                    numeric_column
                ],

                errors="coerce"

            )


            synthetic_values = pd.to_numeric(

                synthetic_assoc[
                    numeric_column
                ],

                errors="coerce"

            )


            real_categories = (

                df_dependency_real[
                    categorical_column
                ]

                .fillna("__MISSING__")
                .astype(str)

            )


            synthetic_categories = (

                df_dependency_synthetic[
                    categorical_column
                ]

                .fillna("__MISSING__")
                .astype(str)

            )


            real_association = correlation_ratio(

                real_categories,
                real_values

            )


            synthetic_association = correlation_ratio(

                synthetic_categories,
                synthetic_values

            )


            association_type = (
                "CATEGORICAL_NUMERICAL"
            )


        # ====================================================
        # Similarity
        # ====================================================

        absolute_difference = abs(

            real_association
            -
            synthetic_association

        )


        association_similarity = max(

            0.0,

            1.0
            -
            absolute_difference

        )


        recalculated_association_results.append({

            "Column A":
                column_a,

            "Column B":
                column_b,

            "Association Type":
                association_type,

            "Real Association":
                round(
                    real_association,
                    6
                ),

            "Synthetic Association":
                round(
                    synthetic_association,
                    6
                ),

            "Absolute Difference":
                round(
                    absolute_difference,
                    6
                ),

            "Association Similarity":
                round(
                    association_similarity,
                    6
                )

        })


# ============================================================
# 5. Results
# ============================================================

recalculated_association_fidelity_df = pd.DataFrame(

    recalculated_association_results

)


if (
    recalculated_association_fidelity_df.empty
):

    recalculated_association_fidelity_score = 1.0

else:

    recalculated_association_fidelity_score = float(

        recalculated_association_fidelity_df[
            "Association Similarity"
        ]
        .mean()

    )


# ============================================================
# 6. Weak associations
# ============================================================

ASSOCIATION_WEAK_THRESHOLD = 0.75


if (
    recalculated_association_fidelity_df.empty
):

    recalculated_weak_association_df = (
        pd.DataFrame()
    )

else:

    recalculated_weak_association_df = (

        recalculated_association_fidelity_df[

            recalculated_association_fidelity_df[
                "Association Similarity"
            ]
            <
            ASSOCIATION_WEAK_THRESHOLD

        ]

        .sort_values(
            "Association Similarity"
        )

        .copy()

    )


# ============================================================
# 7. Display
# ============================================================

print()

if (
    recalculated_association_fidelity_df.empty
):

    print(
        "ℹ️ No associations available."
    )

else:

    display(
        recalculated_association_fidelity_df
    )


print()

print(
    f"⭐ Recalculated association fidelity : "
    f"{recalculated_association_fidelity_score:.4f}"
)


print()

if (
    recalculated_weak_association_df.empty
):

    print(
        "🟢 No weak associations detected."
    )

else:

    print(
        f"⚠️ Weak associations: "
        f"{len(recalculated_weak_association_df)}"
    )

    display(
        recalculated_weak_association_df
    )

# ============================================================
# Cell 76 — Rebuild Statistical Fidelity
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — REBUIL​DING STATISTICAL FIDELITY"
)
print("=" * 75)


# ============================================================
# Use ONLY recalculated scores
# ============================================================

statistical_components_after_repair = {

    "Distribution":
        float(
            recalculated_distribution_quality_score
        ),

    "Dependency":
        float(
            recalculated_dependency_fidelity_score
        ),

    "Association":
        float(
            recalculated_association_fidelity_score
        )

}


# ============================================================
# Weights
# ============================================================

DISTRIBUTION_WEIGHT = 0.40

DEPENDENCY_WEIGHT = 0.30

ASSOCIATION_WEIGHT = 0.30


statistical_fidelity_score = (

    DISTRIBUTION_WEIGHT
    *
    statistical_components_after_repair[
        "Distribution"
    ]

    +

    DEPENDENCY_WEIGHT
    *
    statistical_components_after_repair[
        "Dependency"
    ]

    +

    ASSOCIATION_WEIGHT
    *
    statistical_components_after_repair[
        "Association"
    ]

)


statistical_fidelity_score = min(

    max(
        float(
            statistical_fidelity_score
        ),
        0.0
    ),

    1.0

)


print()

for name, score in (
    statistical_components_after_repair.items()
):

    print(
        f"{name:<15} : "
        f"{score:.4f}"
    )


print()

print(
    f"⭐ Updated statistical fidelity : "
    f"{statistical_fidelity_score:.4f}"
)

# ============================================================
# Cell 77 — Re-run ML Utility Evaluation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — RE-RUNNING ML UTILITY EVALUATION"
)
print("=" * 75)


# ============================================================
# 1. Authoritative datasets
# ============================================================

df_ml_real = (
    df_quality_real
    .copy(deep=True)
)

df_ml_synthetic = (
    current_synthetic_data
    .copy(deep=True)
)


print()

print(
    f"Real rows      : {len(df_ml_real)}"
)

print(
    f"Synthetic rows : {len(df_ml_synthetic)}"
)


# ============================================================
# 2. Determine target column
# ============================================================

candidate_target_columns = [

    "status",
    "target",
    "label",
    "outcome",
    "class"

]


ml_target_column = None


for column in candidate_target_columns:

    if (
        column
        in
        df_ml_real.columns
    ):

        ml_target_column = column

        break


if ml_target_column is None:

    print()

    print(
        "⚠️ No predefined ML target column "
        "was found."
    )

    ml_utility_status = (
        "NOT_EVALUATED"
    )

else:

    print()

    print(
        f"ML target column: "
        f"{ml_target_column}"
    )

    ml_utility_status = (
        "READY"
    )


# ============================================================
# 3. Prepare ML features
# ============================================================

if ml_target_column is not None:

    feature_columns = [

        column

        for column
        in df_ml_real.columns

        if column
        !=
        ml_target_column

        and

        column
        not in
        identifier_like_columns

    ]


    # --------------------------------------------------------
    # Remove unsupported high-cardinality raw text fields
    # --------------------------------------------------------

    feature_columns = [

        column

        for column
        in feature_columns

        if (

            df_ml_real[column]
            .nunique(
                dropna=True
            )

            <=

            max(
                50,
                int(
                    0.50
                    *
                    len(
                        df_ml_real
                    )
                )
            )

        )

    ]


    print()

    print(
        "ML feature columns:"
    )

    for column in feature_columns:

        print(
            f"  • {column}"
        )


# ============================================================
# 4. Build combined preprocessing dataset
# ============================================================

if ml_target_column is not None:

    real_ml = (
        df_ml_real[
            feature_columns
            +
            [ml_target_column]
        ]
        .copy()
    )

    synthetic_ml = (
        df_ml_synthetic[
            feature_columns
            +
            [ml_target_column]
        ]
        .copy()
    )


    # --------------------------------------------------------
    # Normalize datetime features
    # --------------------------------------------------------

    for column in evaluation_datetime_columns:

        if column in feature_columns:

            real_ml[column] = pd.to_datetime(

                real_ml[column],

                errors="coerce"

            ).astype("int64") / 1e9


            synthetic_ml[column] = pd.to_datetime(

                synthetic_ml[column],

                errors="coerce"

            ).astype("int64") / 1e9


    # --------------------------------------------------------
    # Normalize time features
    # --------------------------------------------------------

    for column in evaluation_time_columns:

        if column in feature_columns:

            real_time = pd.to_datetime(

                real_ml[column]
                .astype(str),

                format="%H:%M:%S",

                errors="coerce"

            )


            synthetic_time = pd.to_datetime(

                synthetic_ml[column]
                .astype(str),

                format="%H:%M:%S",

                errors="coerce"

            )


            real_ml[column] = (

                real_time.dt.hour * 60
                +
                real_time.dt.minute
                +
                real_time.dt.second / 60.0

            )


            synthetic_ml[column] = (

                synthetic_time.dt.hour * 60
                +
                synthetic_time.dt.minute
                +
                synthetic_time.dt.second / 60.0

            )


    # ========================================================
    # 5. Combine real + synthetic for consistent encoding
    # ========================================================

    combined_features = pd.concat(

        [

            real_ml[
                feature_columns
            ],

            synthetic_ml[
                feature_columns
            ]

        ],

        axis=0,

        ignore_index=True

    )


    categorical_features = [

        column

        for column
        in feature_columns

        if (

            not
            pd.api.types.is_numeric_dtype(
                combined_features[column]
            )

        )

    ]


    numerical_features = [

        column

        for column
        in feature_columns

        if column
        not in
        categorical_features

    ]


    # ========================================================
    # 6. Preprocess
    # ========================================================

    preprocessor = ColumnTransformer(

        transformers=[

            (

                "numeric",

                Pipeline([

                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median"
                        )
                    ),

                    (
                        "scaler",
                        StandardScaler()
                    )

                ]),

                numerical_features

            ),

            (

                "categorical",

                Pipeline([

                    (
                        "imputer",
                        SimpleImputer(
                            strategy="most_frequent"
                        )
                    ),

                    (
                        "encoder",
                        OneHotEncoder(
                            handle_unknown="ignore"
                        )
                    )

                ]),

                categorical_features

            )

        ],

        remainder="drop"

    )


    # ========================================================
    # 7. Encode features
    # ========================================================

    X_real = preprocessor.fit_transform(

        real_ml[
            feature_columns
        ]

    )

    X_synthetic = preprocessor.transform(

        synthetic_ml[
            feature_columns
        ]

    )


    y_real = (

        real_ml[
            ml_target_column
        ]

        .fillna(
            "__MISSING__"
        )

        .astype(str)

    )


    y_synthetic = (

        synthetic_ml[
            ml_target_column
        ]

        .fillna(
            "__MISSING__"
        )

        .astype(str)

    )


    # ========================================================
    # 8. Train model on synthetic data
    # ========================================================

    if y_synthetic.nunique() < 2:

        print()

        print(
            "⚠️ Synthetic target contains "
            "fewer than two classes."
        )

        tstr_accuracy = np.nan

        tstr_f1 = np.nan

        tstr_auc = np.nan

    else:

        X_train, X_test, y_train, y_test = (

            train_test_split(

                X_synthetic,

                y_synthetic,

                test_size=0.25,

                random_state=42,

                stratify=y_synthetic

            )

        )


        utility_model = LogisticRegression(

            max_iter=2000,

            random_state=42

        )


        utility_model.fit(

            X_train,

            y_train

        )


        # ----------------------------------------------------
        # Evaluate synthetic-trained model on REAL data
        # ----------------------------------------------------

        real_predictions = (

            utility_model.predict(
                X_real
            )

        )


        tstr_accuracy = float(

            accuracy_score(

                y_real,

                real_predictions

            )

        )


        tstr_f1 = float(

            f1_score(

                y_real,

                real_predictions,

                average="weighted"

            )

        )


        # ----------------------------------------------------
        # AUC where applicable
        # ----------------------------------------------------

        if (
            y_real.nunique() == 2
            and
            hasattr(
                utility_model,
                "predict_proba"
            )
        ):

            real_probabilities = (

                utility_model
                .predict_proba(
                    X_real
                )[:, 1]

            )


            positive_class = (

                utility_model
                .classes_[1]

            )


            binary_real_target = (

                y_real
                ==
                positive_class

            ).astype(int)


            tstr_auc = float(

                roc_auc_score(

                    binary_real_target,

                    real_probabilities

                )

            )

        else:

            tstr_auc = np.nan


# ============================================================
# 9. Utility score
# ============================================================

if (
    ml_target_column is None
):

    ml_bidirectional_utility_score = np.nan

elif np.isnan(
    tstr_accuracy
):

    ml_bidirectional_utility_score = np.nan

else:

    utility_components = [

        tstr_accuracy,

        tstr_f1

    ]


    if not np.isnan(
        tstr_auc
    ):

        utility_components.append(
            tstr_auc
        )


    ml_bidirectional_utility_score = float(

        np.mean(
            utility_components
        )

    )


# ============================================================
# 10. Display results
# ============================================================

print()
print("=" * 75)
print(
    "GENEDA AI — ML UTILITY RESULTS"
)
print("=" * 75)

print()

if ml_target_column is None:

    print(
        "ML Utility : NOT EVALUATED"
    )

else:

    print(
        f"Target     : "
        f"{ml_target_column}"
    )

    print(
        f"TSTR Accuracy : "
        f"{tstr_accuracy:.4f}"
    )

    print(
        f"TSTR F1       : "
        f"{tstr_f1:.4f}"
    )

    if not np.isnan(
        tstr_auc
    ):

        print(
            f"TSTR AUC      : "
            f"{tstr_auc:.4f}"
        )

    else:

        print(
            "TSTR AUC      : N/A"
        )

    print()

    print(
        f"⭐ ML Utility Score : "
        f"{ml_bidirectional_utility_score:.4f}"
    )

# ============================================================
# Cell 78 — Save Updated ML Utility Evaluation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — SAVING UPDATED ML UTILITY"
)
print("=" * 75)


ml_utility_report = {

    "target_column":
        ml_target_column,

    "status":
        ml_utility_status,

    "tstr_accuracy":
        (
            None
            if np.isnan(tstr_accuracy)
            else float(tstr_accuracy)
        ),

    "tstr_f1":
        (
            None
            if np.isnan(tstr_f1)
            else float(tstr_f1)
        ),

    "tstr_auc":
        (
            None
            if np.isnan(tstr_auc)
            else float(tstr_auc)
        ),

    "ml_utility_score":
        (
            None
            if np.isnan(
                ml_bidirectional_utility_score
            )
            else float(
                ml_bidirectional_utility_score
            )

        ),

    "dataset_rows":
        int(
            len(
                current_synthetic_data
            )
        )

}


ml_utility_report_path = os.path.join(

    QUALITY_REPORT_DIR,

    "recalculated_ml_utility.json"

)


with open(

    ml_utility_report_path,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        ml_utility_report,

        file,

        indent=4

    )


print()

print(
    f"📄 {ml_utility_report_path}"
)

print(
    "✅ Updated ML utility evaluation saved."
)

# ============================================================
# Cell 79 — Recalculate Combined GenEDA Quality Score
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — RECALCULATING FINAL QUALITY SCORE"
)
print("=" * 75)


# ============================================================
# 1. Collect current evaluation scores
# ============================================================

current_distribution_score = float(
    recalculated_distribution_quality_score
)

current_statistical_score = float(
    statistical_fidelity_score
)

current_relationship_score = float(
    relationship_fidelity_score
)


# ============================================================
# 2. ML utility
# ============================================================

if (
    "ml_bidirectional_utility_score"
    in globals()
    and
    not np.isnan(
        ml_bidirectional_utility_score
    )
):

    current_ml_utility_score = float(
        ml_bidirectional_utility_score
    )

else:

    current_ml_utility_score = None


# ============================================================
# 3. Display current components
# ============================================================

print()

print(
    f"Distribution fidelity  : "
    f"{current_distribution_score:.4f}"
)

print(
    f"Statistical fidelity   : "
    f"{current_statistical_score:.4f}"
)

print(
    f"Relationship fidelity  : "
    f"{current_relationship_score:.4f}"
)

if current_ml_utility_score is not None:

    print(
        f"ML utility             : "
        f"{current_ml_utility_score:.4f}"
    )

else:

    print(
        "ML utility             : NOT AVAILABLE"
    )


# ============================================================
# 4. Final quality weighting
# ============================================================

# Statistical fidelity already contains
# distribution + dependency + association.
#
# Therefore distribution is NOT added again here.
#
# This avoids double-counting the same information.

STATISTICAL_FINAL_WEIGHT = 0.50

RELATIONSHIP_FINAL_WEIGHT = 0.25

ML_UTILITY_FINAL_WEIGHT = 0.25


if current_ml_utility_score is not None:

    final_geneda_quality_score = (

        STATISTICAL_FINAL_WEIGHT
        *
        current_statistical_score

        +

        RELATIONSHIP_FINAL_WEIGHT
        *
        current_relationship_score

        +

        ML_UTILITY_FINAL_WEIGHT
        *
        current_ml_utility_score

    )

else:

    # If ML utility cannot be evaluated,
    # renormalize the available components.

    available_scores = [

        (
            STATISTICAL_FINAL_WEIGHT,
            current_statistical_score
        ),

        (
            RELATIONSHIP_FINAL_WEIGHT,
            current_relationship_score
        )

    ]

    total_weight = sum(

        weight

        for weight, score
        in available_scores

    )


    final_geneda_quality_score = (

        sum(

            weight * score

            for weight, score
            in available_scores

        )

        /

        max(
            total_weight,
            1e-12
        )

    )


final_geneda_quality_score = float(

    np.clip(
        final_geneda_quality_score,
        0.0,
        1.0
    )

)


# ============================================================
# 5. Quality status
# ============================================================

if final_geneda_quality_score >= 0.90:

    final_quality_status = (
        "EXCELLENT"
    )

elif final_geneda_quality_score >= 0.80:

    final_quality_status = (
        "GOOD"
    )

elif final_geneda_quality_score >= 0.70:

    final_quality_status = (
        "MODERATE"
    )

else:

    final_quality_status = (
        "WEAK"
    )


# ============================================================
# 6. Display
# ============================================================

print()

print("=" * 75)

print(
    f"⭐ FINAL GENEDA QUALITY SCORE : "
    f"{final_geneda_quality_score:.4f}"
)

print(
    f"Quality status                : "
    f"{final_quality_status}"
)

print("=" * 75)

# ============================================================
# Cell 80 — Final Quality Gate
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — FINAL QUALITY GATE"
)
print("=" * 75)


# ============================================================
# Quality thresholds
# ============================================================

QUALITY_RELEASE_THRESHOLD = 0.80

QUALITY_REVIEW_THRESHOLD = 0.70


# ============================================================
# Critical integrity conditions
# ============================================================

structure_pass = (

    current_synthetic_data.shape
    ==
    df_quality_real.shape

)


columns_pass = (

    list(
        current_synthetic_data.columns
    )

    ==

    list(
        df_quality_real.columns
    )

)


datetime_time_pass = (

    datetime_time_integrity_status
    ==
    "PASS"

)


placeholder_pass = (

    final_placeholder_status
    ==
    "PASS"

)


# ============================================================
# Quality score condition
# ============================================================

quality_score_pass = (

    final_geneda_quality_score
    >=
    QUALITY_RELEASE_THRESHOLD

)


quality_review = (

    final_geneda_quality_score
    >=
    QUALITY_REVIEW_THRESHOLD

    and

    final_geneda_quality_score
    <
    QUALITY_RELEASE_THRESHOLD

)


# ============================================================
# Gate decision
# ============================================================

quality_gate_reasons = []


if not structure_pass:

    quality_gate_reasons.append(
        "STRUCTURE_MISMATCH"
    )


if not columns_pass:

    quality_gate_reasons.append(
        "COLUMN_STRUCTURE_MISMATCH"
    )


if not datetime_time_pass:

    quality_gate_reasons.append(
        "INVALID_DATETIME_OR_TIME_VALUES"
    )


if not placeholder_pass:

    quality_gate_reasons.append(
        "PLACEHOLDER_VALUES_REMAIN"
    )


if not quality_score_pass:

    quality_gate_reasons.append(
        "QUALITY_SCORE_BELOW_RELEASE_THRESHOLD"
    )


if (
    structure_pass
    and
    columns_pass
    and
    datetime_time_pass
    and
    placeholder_pass
    and
    quality_score_pass
):

    final_quality_gate = (
        "PASS"
    )

elif (

    structure_pass
    and
    columns_pass
    and
    datetime_time_pass
    and
    placeholder_pass
    and
    quality_review

):

    final_quality_gate = (
        "REVIEW"
    )

else:

    final_quality_gate = (
        "FAIL"
    )


# ============================================================
# Display
# ============================================================

print()

print(
    f"Quality score       : "
    f"{final_geneda_quality_score:.4f}"
)

print(
    f"Release threshold   : "
    f"{QUALITY_RELEASE_THRESHOLD:.2f}"
)

print()

print(
    f"Structure           : "
    f"{'PASS' if structure_pass else 'FAIL'}"
)

print(
    f"Columns             : "
    f"{'PASS' if columns_pass else 'FAIL'}"
)

print(
    f"Datetime/time       : "
    f"{'PASS' if datetime_time_pass else 'FAIL'}"
)

print(
    f"Placeholders        : "
    f"{'PASS' if placeholder_pass else 'FAIL'}"
)

print()

print(
    f"⭐ FINAL QUALITY GATE : "
    f"{final_quality_gate}"
)


if quality_gate_reasons:

    print()

    print(
        "Gate signals:"
    )

    for reason in quality_gate_reasons:

        print(
            f"  ⚠️ {reason}"
        )

else:

    print()

    print(
        "🟢 No quality-gate failures detected."
    )

# ============================================================
# Cell 81 — Combined Quality + Privacy Release Gate
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — COMBINED RELEASE GATE"
)
print("=" * 75)


# ============================================================
# Privacy gate
# ============================================================

privacy_pass = (

    "privacy_gate_status"
    in globals()

    and

    privacy_gate_status
    ==
    "PASS"

)


# ============================================================
# Combined decision
# ============================================================

if (

    final_quality_gate
    ==
    "PASS"

    and

    privacy_pass

    and

    final_placeholder_status
    ==
    "PASS"

):

    combined_release_gate = (
        "PASS"
    )

elif (

    final_quality_gate
    ==
    "REVIEW"

    or

    (
        "privacy_gate_status"
        in globals()

        and

        privacy_gate_status
        ==
        "REVIEW"
    )

):

    combined_release_gate = (
        "REVIEW"
    )

else:

    combined_release_gate = (
        "FAIL"
    )


# ============================================================
# Display
# ============================================================

print()

print(
    f"Quality gate : "
    f"{final_quality_gate}"
)

print(
    f"Privacy gate : "
    f"{privacy_gate_status}"
)

print()

print(
    f"⭐ COMBINED RELEASE GATE : "
    f"{combined_release_gate}"
)


if combined_release_gate == "PASS":

    print()

    print(
        "🟢 SYNTHETIC DATASET IS RELEASE-ELIGIBLE."
    )

elif combined_release_gate == "REVIEW":

    print()

    print(
        "🟡 SYNTHETIC DATASET REQUIRES REVIEW."
    )

else:

    print()

    print(
        "🔴 SYNTHETIC DATASET RELEASE BLOCKED."
    )

# ============================================================
# Cell 82 — Final GenEDA Evaluation Report
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — FINAL EVALUATION REPORT"
)
print("=" * 75)


# ============================================================
# 1. Safe helper
# ============================================================

def safe_float(value):

    try:

        if value is None:
            return None

        value = float(value)

        if np.isnan(value):
            return None

        return value

    except Exception:

        return None


# ============================================================
# 2. Dataset information
# ============================================================

final_dataset_rows = int(
    len(
        current_synthetic_data
    )
)

final_dataset_columns = int(
    len(
        current_synthetic_data.columns
    )
)


# ============================================================
# 3. Quality metrics
# ============================================================

final_evaluation_report = {

    "project":
        "GenEDA AI",

    "stage":
        "FINAL_SYNTHETIC_DATASET_EVALUATION",

    "dataset": {

        "real_rows":
            int(
                len(
                    df_quality_real
                )
            ),

        "synthetic_rows":
            final_dataset_rows,

        "real_columns":
            int(
                len(
                    df_quality_real.columns
                )
            ),

        "synthetic_columns":
            final_dataset_columns

    },

    "quality": {

        "distribution_fidelity":
            safe_float(
                recalculated_distribution_quality_score
            ),

        "dependency_fidelity":
            safe_float(
                recalculated_dependency_fidelity_score
            ),

        "association_fidelity":
            safe_float(
                recalculated_association_fidelity_score
            ),

        "statistical_fidelity":
            safe_float(
                statistical_fidelity_score
            ),

        "relationship_fidelity":
            safe_float(
                relationship_fidelity_score
            ),

        "datetime_fidelity":
            safe_float(
                recalculated_datetime_fidelity_score
            ),

        "time_fidelity":
            safe_float(
                recalculated_time_pattern_fidelity_score
            ),

        "ml_utility":
            safe_float(
                ml_bidirectional_utility_score
            ),

        "overall_quality_score":
            safe_float(
                final_geneda_quality_score
            ),

        "quality_status":
            final_quality_status,

        "quality_gate":
            final_quality_gate

    },

    # ========================================================
    # Privacy
    # ========================================================

    "privacy": {

        "privacy_risk":
            (
                overall_privacy_risk
                if
                "overall_privacy_risk"
                in globals()
                else "UNKNOWN"
            ),

        "privacy_gate":
            (
                privacy_gate_status
                if
                "privacy_gate_status"
                in globals()
                else "UNKNOWN"
            ),

        "privacy_flags":
            (
                list(
                    privacy_flags
                )
                if
                "privacy_flags"
                in globals()
                else []
            )

    },

    # ========================================================
    # Integrity
    # ========================================================

    "integrity": {

        "datetime_time_integrity":
            datetime_time_integrity_status,

        "placeholder_validation":
            final_placeholder_status,

        "column_structure_match":
            bool(
                list(
                    current_synthetic_data.columns
                )
                ==
                list(
                    df_quality_real.columns
                )
            ),

        "row_count_match":
            bool(
                len(
                    current_synthetic_data
                )
                ==
                len(
                    df_quality_real
                )
            )

    },

    # ========================================================
    # Release
    # ========================================================

    "release": {

        "combined_release_gate":
            combined_release_gate,

        "eligible_for_release":
            bool(
                combined_release_gate
                ==
                "PASS"
            )

    }

}


# ============================================================
# 4. Display summary
# ============================================================

print()

print(
    "DATASET"
)

print(
    f"  Real rows       : "
    f"{final_evaluation_report['dataset']['real_rows']}"
)

print(
    f"  Synthetic rows  : "
    f"{final_evaluation_report['dataset']['synthetic_rows']}"
)

print(
    f"  Columns         : "
    f"{final_evaluation_report['dataset']['synthetic_columns']}"
)


print()

print(
    "QUALITY"
)

print(
    f"  Distribution     : "
    f"{recalculated_distribution_quality_score:.4f}"
)

print(
    f"  Dependency       : "
    f"{recalculated_dependency_fidelity_score:.4f}"
)

print(
    f"  Association      : "
    f"{recalculated_association_fidelity_score:.4f}"
)

print(
    f"  Statistical      : "
    f"{statistical_fidelity_score:.4f}"
)

print(
    f"  Relationship     : "
    f"{relationship_fidelity_score:.4f}"
)

print(
    f"  Datetime         : "
    f"{recalculated_datetime_fidelity_score:.4f}"
)

print(
    f"  Time             : "
    f"{recalculated_time_pattern_fidelity_score:.4f}"
)

print(
    f"  ML Utility       : "
    f"{safe_float(ml_bidirectional_utility_score)}"
)

print(
    f"  Overall Quality  : "
    f"{final_geneda_quality_score:.4f}"
)


print()

print(
    "PRIVACY"
)

print(
    f"  Risk             : "
    f"{final_evaluation_report['privacy']['privacy_risk']}"
)

print(
    f"  Gate             : "
    f"{final_evaluation_report['privacy']['privacy_gate']}"
)


print()

print(
    "INTEGRITY"
)

print(
    f"  Date/time        : "
    f"{datetime_time_integrity_status}"
)

print(
    f"  Placeholders     : "
    f"{final_placeholder_status}"
)

print(
    f"  Structure        : "
    f"{'PASS' if final_evaluation_report['integrity']['column_structure_match'] else 'FAIL'}"
)


print()

print(
    "RELEASE"
)

print(
    f"  Quality Gate     : "
    f"{final_quality_gate}"
)

print(
    f"  Privacy Gate     : "
    f"{privacy_gate_status}"
)

print(
    f"  Combined Gate    : "
    f"{combined_release_gate}"
)

print()

print("=" * 75)

# ============================================================
# Cell 83 — Save Final Evaluation Report
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — SAVING FINAL EVALUATION REPORT"
)
print("=" * 75)


FINAL_EVALUATION_REPORT_PATH = os.path.join(

    QUALITY_REPORT_DIR,

    "final_geneda_evaluation_report.json"

)


with open(

    FINAL_EVALUATION_REPORT_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        final_evaluation_report,

        file,

        indent=4

    )


print()

print(
    f"📄 Report saved:"
)

print(
    FINAL_EVALUATION_REPORT_PATH
)

print()

print(
    "✅ Final GenEDA evaluation report saved."
)

# ============================================================
# Cell 84 — Final Dataset Integrity Validation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — FINAL DATASET INTEGRITY VALIDATION"
)
print("=" * 75)


integrity_errors = []


# ============================================================
# 1. Row count
# ============================================================

if (

    len(
        current_synthetic_data
    )

    !=

    len(
        df_quality_real
    )

):

    integrity_errors.append(
        "ROW_COUNT_MISMATCH"
    )


# ============================================================
# 2. Column count
# ============================================================

if (

    len(
        current_synthetic_data.columns
    )

    !=

    len(
        df_quality_real.columns
    )

):

    integrity_errors.append(
        "COLUMN_COUNT_MISMATCH"
    )


# ============================================================
# 3. Column names
# ============================================================

if (

    list(
        current_synthetic_data.columns
    )

    !=

    list(
        df_quality_real.columns
    )

):

    integrity_errors.append(
        "COLUMN_ORDER_OR_NAME_MISMATCH"
    )


# ============================================================
# 4. Missing values
# ============================================================

total_missing_values = int(

    current_synthetic_data
    .isna()
    .sum()
    .sum()

)


if total_missing_values > 0:

    integrity_errors.append(
        "MISSING_VALUES_PRESENT"
    )


# ============================================================
# 5. Placeholder values
# ============================================================

if (

    final_placeholder_status
    !=
    "PASS"

):

    integrity_errors.append(
        "PLACEHOLDER_VALUES_PRESENT"
    )


# ============================================================
# 6. Date/time validity
# ============================================================

if (

    datetime_time_integrity_status
    !=
    "PASS"

):

    integrity_errors.append(
        "INVALID_DATETIME_OR_TIME_VALUES"
    )


# ============================================================
# 7. Duplicate rows
# ============================================================

synthetic_duplicate_count = int(

    current_synthetic_data
    .duplicated()
    .sum()

)


if synthetic_duplicate_count > 0:

    integrity_errors.append(
        "DUPLICATE_ROWS_PRESENT"
    )


# ============================================================
# 8. Final status
# ============================================================

if integrity_errors:

    final_integrity_status = (
        "FAIL"
    )

else:

    final_integrity_status = (
        "PASS"
    )


# ============================================================
# 9. Display
# ============================================================

print()

print(
    f"Rows              : "
    f"{len(current_synthetic_data)}"
)

print(
    f"Columns           : "
    f"{len(current_synthetic_data.columns)}"
)

print(
    f"Missing values    : "
    f"{total_missing_values}"
)

print(
    f"Duplicate rows    : "
    f"{synthetic_duplicate_count}"
)

print()

print(
    f"Final integrity   : "
    f"{final_integrity_status}"
)


if integrity_errors:

    print()

    print(
        "Integrity errors:"
    )

    for error in integrity_errors:

        print(
            f"  🔴 {error}"
        )

else:

    print()

    print(
        "🟢 Final synthetic dataset "
        "passed integrity validation."
    )

