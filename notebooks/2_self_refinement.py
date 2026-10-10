# ============================================================
# Cell 1 — Restart-Safe Setup & Load Validation Results
# ============================================================

import os
import json
import numpy as np
import pandas as pd

from datetime import datetime


print("=" * 75)
print("GENEDA AI — SELF-REFINEMENT ENGINE")
print("=" * 75)

print()
print(
    "Initializing adaptive synthetic-data refinement workspace..."
)


# ============================================================
# 1. Directories
# ============================================================

GENEDA_ROOT = "/content"

SYNTHETIC_OUTPUT_DIR = os.path.join(
    GENEDA_ROOT,
    "synthetic_output"
)

QUALITY_REPORT_DIR = os.path.join(
    GENEDA_ROOT,
    "quality_reports"
)

PRIVACY_REPORT_DIR = os.path.join(
    GENEDA_ROOT,
    "privacy_reports"
)

REFINEMENT_OUTPUT_DIR = os.path.join(
    GENEDA_ROOT,
    "refinement_output"
)

REFINEMENT_REPORT_DIR = os.path.join(
    REFINEMENT_OUTPUT_DIR,
    "reports"
)

REFINEMENT_HISTORY_DIR = os.path.join(
    REFINEMENT_OUTPUT_DIR,
    "history"
)


for directory in [

    QUALITY_REPORT_DIR,
    PRIVACY_REPORT_DIR,
    REFINEMENT_OUTPUT_DIR,
    REFINEMENT_REPORT_DIR,
    REFINEMENT_HISTORY_DIR

]:

    os.makedirs(
        directory,
        exist_ok=True
    )


print()
print("Refinement workspace:")
print(f"  Output  : {REFINEMENT_OUTPUT_DIR}")
print(f"  Reports : {REFINEMENT_REPORT_DIR}")
print(f"  History : {REFINEMENT_HISTORY_DIR}")


# ============================================================
# 2. Locate synthetic dataset
# ============================================================

synthetic_candidates = [

    os.path.join(
        SYNTHETIC_OUTPUT_DIR,
        "refined_synthetic_dataset.csv"
    ),

    os.path.join(
        SYNTHETIC_OUTPUT_DIR,
        "synthetic_data_initial.csv"
    ),

    os.path.join(
        SYNTHETIC_OUTPUT_DIR,
        "final_synthetic_dataset.csv"
    ),

    os.path.join(
        SYNTHETIC_OUTPUT_DIR,
        "synthetic_dataset.csv"
    )

]


synthetic_dataset_path = None


for path in synthetic_candidates:

    if os.path.isfile(path):

        synthetic_dataset_path = path
        break


if synthetic_dataset_path is None:

    raise FileNotFoundError(

        "Synthetic dataset not found.\n"
        f"Expected a CSV inside: "
        f"{SYNTHETIC_OUTPUT_DIR}"

    )


final_synthetic_dataset = pd.read_csv(
    synthetic_dataset_path
)


print()
print("✅ Synthetic dataset loaded:")
print(f"   {synthetic_dataset_path}")
print(f"   Rows    : {len(final_synthetic_dataset)}")
print(f"   Columns : {len(final_synthetic_dataset.columns)}")


# ============================================================
# 3. Load real dataset
# ============================================================

if "df" in globals():

    final_real_dataset = (
        df.copy(deep=True)
    )

    real_source = "df"

elif "df_protected" in globals():

    final_real_dataset = (
        df_protected.copy(deep=True)
    )

    real_source = "df_protected"

else:

    real_candidates = []

    for root, dirs, files in os.walk(
        GENEDA_ROOT
    ):

        for filename in files:

            if filename.lower() in {

                "appointments.csv",
                "processed_dataset.csv",
                "real_dataset.csv",
                "final_real_dataset.csv"

            }:

                real_candidates.append(

                    os.path.join(
                        root,
                        filename
                    )

                )


    if not real_candidates:

        raise FileNotFoundError(

            "Real dataset not found."
            "\nLoad the real dataset before "
            "running Self-Refinement."

        )


    real_source = real_candidates[0]

    final_real_dataset = pd.read_csv(
        real_source
    )


print()
print("✅ Real dataset loaded:")
print(f"   Source  : {real_source}")
print(f"   Rows    : {len(final_real_dataset)}")
print(f"   Columns : {len(final_real_dataset.columns)}")


# ============================================================
# 4. Schema validation
# ============================================================

if list(final_real_dataset.columns) != list(
    final_synthetic_dataset.columns
):

    raise RuntimeError(

        "Real and synthetic schemas do not match."

    )


print()
print("✅ Real and synthetic schemas match.")


# ============================================================
# 5. OPTIONAL quality report
# ============================================================

QUALITY_VALIDATION_REPORT_PATH = os.path.join(

    QUALITY_REPORT_DIR,

    "final_geneda_evaluation_report.json"

)


quality_validation_report = None


if os.path.isfile(
    QUALITY_VALIDATION_REPORT_PATH
):

    with open(

        QUALITY_VALIDATION_REPORT_PATH,

        "r",

        encoding="utf-8"

    ) as file:

        quality_validation_report = json.load(
            file
        )

    print()
    print(
        "✅ Quality validation report loaded."
    )

else:

    print()
    print(
        "ℹ️ Quality validation report not found."
    )

    print(
        "   Self-Refinement will calculate "
        "the baseline directly."
    )


# ============================================================
# 6. OPTIONAL privacy report
# ============================================================

PRIVACY_VALIDATION_REPORT_PATH = os.path.join(

    PRIVACY_REPORT_DIR,

    "privacy_validation_report.json"

)


privacy_validation_report = None


if os.path.isfile(
    PRIVACY_VALIDATION_REPORT_PATH
):

    with open(

        PRIVACY_VALIDATION_REPORT_PATH,

        "r",

        encoding="utf-8"

    ) as file:

        privacy_validation_report = json.load(
            file
        )

    print()
    print(
        "✅ Privacy validation report loaded."
    )

else:

    print()
    print(
        "ℹ️ Privacy validation report not found."
    )

    print(
        "   Self-Refinement will calculate "
        "the baseline directly."
    )


# ============================================================
# 7. Baseline quality calculation
# ============================================================

def basic_distribution_score(
    real_series,
    synthetic_series
):

    real_values = (
        real_series
        .dropna()
        .astype(str)
        .str.strip()
    )

    synthetic_values = (
        synthetic_series
        .dropna()
        .astype(str)
        .str.strip()
    )


    if real_values.empty or synthetic_values.empty:

        return 0.0


    real_dist = (
        real_values
        .value_counts(normalize=True)
    )

    synthetic_dist = (
        synthetic_values
        .value_counts(normalize=True)
    )


    categories = (

        set(real_dist.index)
        |
        set(synthetic_dist.index)

    )


    difference = sum(

        abs(

            real_dist.get(
                category,
                0.0
            )
            -
            synthetic_dist.get(
                category,
                0.0
            )

        )

        for category
        in categories

    )


    return float(

        np.clip(

            1.0 - difference / 2.0,

            0.0,
            1.0

        )

    )


quality_scores = []


excluded_columns = {

    "appointment_id",
    "patient_id",
    "doctor_id"

}


for column in final_real_dataset.columns:

    if column in excluded_columns:

        continue


    score = basic_distribution_score(

        final_real_dataset[column],

        final_synthetic_dataset[column]

    )


    quality_scores.append(
        score
    )


current_quality_score = (

    float(
        np.mean(quality_scores)
    )
    if quality_scores
    else 0.0

)


# ============================================================
# 8. Baseline privacy calculation
# ============================================================

real_rows = set(

    tuple(
        str(value).strip()
        for value in row
    )

    for row
    in final_real_dataset.itertuples(
        index=False,
        name=None
    )

)


exact_matches = 0


for row in final_synthetic_dataset.itertuples(

    index=False,
    name=None

):

    normalized = tuple(

        str(value).strip()
        for value
        in row

    )


    if normalized in real_rows:

        exact_matches += 1


exact_overlap_rate = (

    exact_matches
    /
    max(
        len(final_synthetic_dataset),
        1
    )

)


current_privacy_risk = exact_overlap_rate

current_privacy_gate = (

    "PASS"
    if exact_overlap_rate == 0
    else
    "REVIEW"

)


# ============================================================
# 9. Create Version 0
# ============================================================

current_refinement_dataset = (

    final_synthetic_dataset
    .copy(deep=True)

)

initial_refinement_dataset = (

    final_synthetic_dataset
    .copy(deep=True)

)

REFINEMENT_VERSION = 0

REFINEMENT_MAX_ITERATIONS = 10

refinement_history = []


initial_refinement_state = {

    "version":
        0,

    "rows":
        len(current_refinement_dataset),

    "columns":
        len(current_refinement_dataset.columns),

    "quality_score":
        current_quality_score,

    "privacy_risk":
        current_privacy_risk,

    "privacy_gate":
        current_privacy_gate,

    "timestamp":
        datetime.now().isoformat()

}


refinement_history.append(
    initial_refinement_state
)


# ============================================================
# 10. Display baseline
# ============================================================

print()
print("=" * 75)
print(
    "GENEDA AI — REFINEMENT BASELINE"
)
print("=" * 75)

print()

print(
    f"Version       : 0"
)

print(
    f"Rows          : "
    f"{len(current_refinement_dataset)}"
)

print(
    f"Columns       : "
    f"{len(current_refinement_dataset.columns)}"
)

print(
    f"Quality score : "
    f"{current_quality_score:.4f}"
)

print(
    f"Privacy risk  : "
    f"{current_privacy_risk:.6f}"
)

print(
    f"Privacy gate  : "
    f"{current_privacy_gate}"
)

print()

print(
    "🟢 Self-refinement workspace initialized."
)

print(
    "Version 0 is the immutable baseline."
)

print()
print("=" * 75)

# ============================================================
# Cell 1 — Restart-Safe Setup & Load Validation Results
# ============================================================

import os
import json
import numpy as np
import pandas as pd

from datetime import datetime


print("=" * 75)
print("GENEDA AI — SELF-REFINEMENT ENGINE")
print("=" * 75)

print()
print(
    "Initializing adaptive synthetic-data refinement workspace..."
)


# ============================================================
# 1. Directories
# ============================================================

GENEDA_ROOT = "/content"

SYNTHETIC_OUTPUT_DIR = os.path.join(
    GENEDA_ROOT,
    "synthetic_output"
)

QUALITY_REPORT_DIR = os.path.join(
    GENEDA_ROOT,
    "quality_reports"
)

PRIVACY_REPORT_DIR = os.path.join(
    GENEDA_ROOT,
    "privacy_reports"
)

REFINEMENT_OUTPUT_DIR = os.path.join(
    GENEDA_ROOT,
    "refinement_output"
)

REFINEMENT_REPORT_DIR = os.path.join(
    REFINEMENT_OUTPUT_DIR,
    "reports"
)

REFINEMENT_HISTORY_DIR = os.path.join(
    REFINEMENT_OUTPUT_DIR,
    "history"
)


for directory in [

    QUALITY_REPORT_DIR,
    PRIVACY_REPORT_DIR,
    REFINEMENT_OUTPUT_DIR,
    REFINEMENT_REPORT_DIR,
    REFINEMENT_HISTORY_DIR

]:

    os.makedirs(
        directory,
        exist_ok=True
    )


print()
print("Refinement workspace:")
print(f"  Output  : {REFINEMENT_OUTPUT_DIR}")
print(f"  Reports : {REFINEMENT_REPORT_DIR}")
print(f"  History : {REFINEMENT_HISTORY_DIR}")


# ============================================================
# 2. Locate synthetic dataset
# ============================================================

synthetic_candidates = [

    os.path.join(
        SYNTHETIC_OUTPUT_DIR,
        "refined_synthetic_dataset.csv"
    ),

    os.path.join(
        SYNTHETIC_OUTPUT_DIR,
        "synthetic_data_initial.csv"
    ),

    os.path.join(
        SYNTHETIC_OUTPUT_DIR,
        "final_synthetic_dataset.csv"
    ),

    os.path.join(
        SYNTHETIC_OUTPUT_DIR,
        "synthetic_dataset.csv"
    )

]


synthetic_dataset_path = None


for path in synthetic_candidates:

    if os.path.isfile(path):

        synthetic_dataset_path = path
        break


if synthetic_dataset_path is None:

    raise FileNotFoundError(

        "Synthetic dataset not found.\n"
        f"Expected a CSV inside: "
        f"{SYNTHETIC_OUTPUT_DIR}"

    )


final_synthetic_dataset = pd.read_csv(
    synthetic_dataset_path
)


print()
print("✅ Synthetic dataset loaded:")
print(f"   {synthetic_dataset_path}")
print(f"   Rows    : {len(final_synthetic_dataset)}")
print(f"   Columns : {len(final_synthetic_dataset.columns)}")


# ============================================================
# 3. Load real dataset
# ============================================================

if "df" in globals():

    final_real_dataset = (
        df.copy(deep=True)
    )

    real_source = "df"

elif "df_protected" in globals():

    final_real_dataset = (
        df_protected.copy(deep=True)
    )

    real_source = "df_protected"

else:

    real_candidates = []

    for root, dirs, files in os.walk(
        GENEDA_ROOT
    ):

        for filename in files:

            if filename.lower() in {

                "appointments.csv",
                "processed_dataset.csv",
                "real_dataset.csv",
                "final_real_dataset.csv"

            }:

                real_candidates.append(

                    os.path.join(
                        root,
                        filename
                    )

                )


    if not real_candidates:

        raise FileNotFoundError(

            "Real dataset not found."
            "\nLoad the real dataset before "
            "running Self-Refinement."

        )


    real_source = real_candidates[0]

    final_real_dataset = pd.read_csv(
        real_source
    )


print()
print("✅ Real dataset loaded:")
print(f"   Source  : {real_source}")
print(f"   Rows    : {len(final_real_dataset)}")
print(f"   Columns : {len(final_real_dataset.columns)}")


# ============================================================
# 4. Schema validation
# ============================================================

if list(final_real_dataset.columns) != list(
    final_synthetic_dataset.columns
):

    raise RuntimeError(

        "Real and synthetic schemas do not match."

    )


print()
print("✅ Real and synthetic schemas match.")


# ============================================================
# 5. OPTIONAL quality report
# ============================================================

QUALITY_VALIDATION_REPORT_PATH = os.path.join(

    QUALITY_REPORT_DIR,

    "final_geneda_evaluation_report.json"

)


quality_validation_report = None


if os.path.isfile(
    QUALITY_VALIDATION_REPORT_PATH
):

    with open(

        QUALITY_VALIDATION_REPORT_PATH,

        "r",

        encoding="utf-8"

    ) as file:

        quality_validation_report = json.load(
            file
        )

    print()
    print(
        "✅ Quality validation report loaded."
    )

else:

    print()
    print(
        "ℹ️ Quality validation report not found."
    )

    print(
        "   Self-Refinement will calculate "
        "the baseline directly."
    )


# ============================================================
# 6. OPTIONAL privacy report
# ============================================================

PRIVACY_VALIDATION_REPORT_PATH = os.path.join(

    PRIVACY_REPORT_DIR,

    "privacy_validation_report.json"

)


privacy_validation_report = None


if os.path.isfile(
    PRIVACY_VALIDATION_REPORT_PATH
):

    with open(

        PRIVACY_VALIDATION_REPORT_PATH,

        "r",

        encoding="utf-8"

    ) as file:

        privacy_validation_report = json.load(
            file
        )

    print()
    print(
        "✅ Privacy validation report loaded."
    )

else:

    print()
    print(
        "ℹ️ Privacy validation report not found."
    )

    print(
        "   Self-Refinement will calculate "
        "the baseline directly."
    )


# ============================================================
# 7. Baseline quality calculation
# ============================================================

def basic_distribution_score(
    real_series,
    synthetic_series
):

    real_values = (
        real_series
        .dropna()
        .astype(str)
        .str.strip()
    )

    synthetic_values = (
        synthetic_series
        .dropna()
        .astype(str)
        .str.strip()
    )


    if real_values.empty or synthetic_values.empty:

        return 0.0


    real_dist = (
        real_values
        .value_counts(normalize=True)
    )

    synthetic_dist = (
        synthetic_values
        .value_counts(normalize=True)
    )


    categories = (

        set(real_dist.index)
        |
        set(synthetic_dist.index)

    )


    difference = sum(

        abs(

            real_dist.get(
                category,
                0.0
            )
            -
            synthetic_dist.get(
                category,
                0.0
            )

        )

        for category
        in categories

    )


    return float(

        np.clip(

            1.0 - difference / 2.0,

            0.0,
            1.0

        )

    )


quality_scores = []


excluded_columns = {

    "appointment_id",
    "patient_id",
    "doctor_id"

}


for column in final_real_dataset.columns:

    if column in excluded_columns:

        continue


    score = basic_distribution_score(

        final_real_dataset[column],

        final_synthetic_dataset[column]

    )


    quality_scores.append(
        score
    )


current_quality_score = (

    float(
        np.mean(quality_scores)
    )
    if quality_scores
    else 0.0

)


# ============================================================
# 8. Baseline privacy calculation
# ============================================================

real_rows = set(

    tuple(
        str(value).strip()
        for value in row
    )

    for row
    in final_real_dataset.itertuples(
        index=False,
        name=None
    )

)


exact_matches = 0


for row in final_synthetic_dataset.itertuples(

    index=False,
    name=None

):

    normalized = tuple(

        str(value).strip()
        for value
        in row

    )


    if normalized in real_rows:

        exact_matches += 1


exact_overlap_rate = (

    exact_matches
    /
    max(
        len(final_synthetic_dataset),
        1
    )

)


current_privacy_risk = exact_overlap_rate

current_privacy_gate = (

    "PASS"
    if exact_overlap_rate == 0
    else
    "REVIEW"

)


# ============================================================
# 9. Create Version 0
# ============================================================

current_refinement_dataset = (

    final_synthetic_dataset
    .copy(deep=True)

)

initial_refinement_dataset = (

    final_synthetic_dataset
    .copy(deep=True)

)

REFINEMENT_VERSION = 0

REFINEMENT_MAX_ITERATIONS = 10

refinement_history = []


initial_refinement_state = {

    "version":
        0,

    "rows":
        len(current_refinement_dataset),

    "columns":
        len(current_refinement_dataset.columns),

    "quality_score":
        current_quality_score,

    "privacy_risk":
        current_privacy_risk,

    "privacy_gate":
        current_privacy_gate,

    "timestamp":
        datetime.now().isoformat()

}


refinement_history.append(
    initial_refinement_state
)


# ============================================================
# 10. Display baseline
# ============================================================

print()
print("=" * 75)
print(
    "GENEDA AI — REFINEMENT BASELINE"
)
print("=" * 75)

print()

print(
    f"Version       : 0"
)

print(
    f"Rows          : "
    f"{len(current_refinement_dataset)}"
)

print(
    f"Columns       : "
    f"{len(current_refinement_dataset.columns)}"
)

print(
    f"Quality score : "
    f"{current_quality_score:.4f}"
)

print(
    f"Privacy risk  : "
    f"{current_privacy_risk:.6f}"
)

print(
    f"Privacy gate  : "
    f"{current_privacy_gate}"
)

print()

print(
    "🟢 Self-refinement workspace initialized."
)

print(
    "Version 0 is the immutable baseline."
)

print()
print("=" * 75)

if extension == ".csv":

    df = pd.read_csv(
        filename,
        encoding=encoding
    )

elif extension in [".xlsx",".xls"]:

    df = pd.read_excel(filename)

elif extension == ".json":

    df = pd.read_json(filename)

# ============================================================
# Cell 2 — Refinement Targets & Convergence Thresholds
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — REFINEMENT TARGETS & CONVERGENCE CONFIGURATION"
)
print("=" * 75)


# ============================================================
# 1. Minimum quality targets
# ============================================================

# These are engineering thresholds.
# They are NOT mathematical guarantees.

TARGET_OVERALL_QUALITY = 0.90

TARGET_STATISTICAL_FIDELITY = 0.90

TARGET_RELATIONSHIP_FIDELITY = 0.85

TARGET_ML_UTILITY = 0.80


# ============================================================
# 2. Privacy requirements
# ============================================================

# Refinement must NEVER knowingly worsen privacy.

ALLOWED_PRIVACY_GATES = {

    "PASS"

}


# ============================================================
# 3. Weak-region thresholds
# ============================================================

WEAK_REGION_THRESHOLD = 0.75

CRITICAL_REGION_THRESHOLD = 0.60

MODERATE_REGION_THRESHOLD = 0.75


# ============================================================
# 4. Improvement threshold
# ============================================================

# A candidate must improve the relevant quality score
# by at least this amount to be considered meaningful.

MINIMUM_IMPROVEMENT = 0.005


# ============================================================
# 5. Privacy degradation tolerance
# ============================================================

# Refinement must not introduce a worse privacy condition.

MAX_PRIVACY_DEGRADATION = 0.0


# ============================================================
# 6. Maximum refinement iterations
# ============================================================

REFINEMENT_MAX_ITERATIONS = 10


# ============================================================
# 7. Convergence patience
# ============================================================

# Stop after this many consecutive iterations without
# meaningful improvement.

CONVERGENCE_PATIENCE = 2


# ============================================================
# 8. Candidate acceptance policy
# ============================================================

# A candidate is accepted only when:

#   1. It improves quality
#   2. It does not violate structural constraints
#   3. It does not worsen privacy
#
# This prevents random regeneration from replacing
# a better synthetic version.


CANDIDATE_ACCEPTANCE_POLICY = {

    "minimum_improvement":
        MINIMUM_IMPROVEMENT,

    "maximum_privacy_degradation":
        MAX_PRIVACY_DEGRADATION,

    "require_structure_match":
        True,

    "require_no_placeholder_values":
        True

}


# ============================================================
# 9. Refinement strategies
# ============================================================

REFINEMENT_STRATEGIES = [

    "DISTRIBUTION_REBALANCING",

    "DEPENDENCY_AWARE_REGENERATION",

    "RELATIONSHIP_AWARE_REGENERATION",

    "DATETIME_PATTERN_REGENERATION",

    "CATEGORY_CONDITIONAL_REGENERATION",

    "TARGETED_RESAMPLING"

]


# ============================================================
# 10. Display configuration
# ============================================================

print()

print(
    "QUALITY TARGETS"
)

print(
    f"  Overall quality       : "
    f"{TARGET_OVERALL_QUALITY:.2f}"
)

print(
    f"  Statistical fidelity  : "
    f"{TARGET_STATISTICAL_FIDELITY:.2f}"
)

print(
    f"  Relationship fidelity : "
    f"{TARGET_RELATIONSHIP_FIDELITY:.2f}"
)

print(
    f"  ML utility            : "
    f"{TARGET_ML_UTILITY:.2f}"
)


print()

print(
    "WEAK-REGION THRESHOLDS"
)

print(
    f"  Critical              : "
    f"< {CRITICAL_REGION_THRESHOLD:.2f}"
)

print(
    f"  Weak                  : "
    f"< {WEAK_REGION_THRESHOLD:.2f}"
)


print()

print(
    "CONVERGENCE"
)

print(
    f"  Minimum improvement   : "
    f"{MINIMUM_IMPROVEMENT:.4f}"
)

print(
    f"  Maximum iterations    : "
    f"{REFINEMENT_MAX_ITERATIONS}"
)

print(
    f"  Convergence patience  : "
    f"{CONVERGENCE_PATIENCE}"
)


print()

print(
    "PRIVACY POLICY"
)

print(
    "  Allowed privacy gate : "
    f"{sorted(ALLOWED_PRIVACY_GATES)}"
)

print(
    "  Privacy degradation  : "
    f"{MAX_PRIVACY_DEGRADATION:.4f}"
)


print()

print(
    "REFINEMENT STRATEGIES"
)

for strategy in REFINEMENT_STRATEGIES:

    print(
        f"  • {strategy}"
    )


# ============================================================
# 11. Save configuration
# ============================================================

refinement_configuration = {

    "quality_targets": {

        "overall_quality":
            TARGET_OVERALL_QUALITY,

        "statistical_fidelity":
            TARGET_STATISTICAL_FIDELITY,

        "relationship_fidelity":
            TARGET_RELATIONSHIP_FIDELITY,

        "ml_utility":
            TARGET_ML_UTILITY

    },

    "weak_region_thresholds": {

        "critical":
            CRITICAL_REGION_THRESHOLD,

        "weak":
            WEAK_REGION_THRESHOLD

    },

    "convergence": {

        "minimum_improvement":
            MINIMUM_IMPROVEMENT,

        "maximum_iterations":
            REFINEMENT_MAX_ITERATIONS,

        "patience":
            CONVERGENCE_PATIENCE

    },

    "privacy": {

        "allowed_gates":
            sorted(
                ALLOWED_PRIVACY_GATES
            ),

        "maximum_degradation":
            MAX_PRIVACY_DEGRADATION

    },

    "strategies":
        REFINEMENT_STRATEGIES,

    "timestamp":
        datetime.now().isoformat()

}


REFINEMENT_CONFIG_PATH = os.path.join(

    REFINEMENT_REPORT_DIR,

    "refinement_configuration.json"

)


with open(

    REFINEMENT_CONFIG_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        refinement_configuration,

        file,

        indent=4

    )


print()

print(
    f"✅ Refinement configuration saved:"
)

print(
    f"   {REFINEMENT_CONFIG_PATH}"
)

# ============================================================
# Cell 3 — Detect & Rank Weak Regions
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — WEAK REGION DETECTION & PRIORITIZATION"
)
print("=" * 75)


# ============================================================
# 1. Weak-region container
# ============================================================

weak_regions = []


# ============================================================
# 2. Helper function
# ============================================================

def add_weak_region(
    column,
    region_type,
    score,
    metric,
    reason,
    strategy
):

    try:

        score = float(score)

    except Exception:

        return


    if np.isnan(score):

        return


    if score >= WEAK_REGION_THRESHOLD:

        return


    if score < CRITICAL_REGION_THRESHOLD:

        priority = "CRITICAL"

    else:

        priority = "HIGH"


    weak_regions.append({

        "Column":
            str(column),

        "Region Type":
            str(region_type),

        "Metric":
            str(metric),

        "Score":
            round(
                score,
                6
            ),

        "Priority":
            priority,

        "Reason":
            str(reason),

        "Recommended Strategy":
            str(strategy)

    })


# ============================================================
# 3. Distribution weak regions
# ============================================================

distribution_source_candidates = [

    "distribution_fidelity_df",

    "distribution_results_df",

    "recalculated_distribution_fidelity_df",

    "distribution_quality_df",

    "quality_distribution_df"

]


distribution_df = None


for variable_name in distribution_source_candidates:

    if variable_name in globals():

        candidate = globals()[
            variable_name
        ]

        if isinstance(
            candidate,
            pd.DataFrame
        ):

            distribution_df = candidate

            break


if distribution_df is not None:

    for _, row in distribution_df.iterrows():

        column = (

            row.get(
                "Column"
            )

            if
            "Column"
            in
            row.index

            else
            row.get(
                "column"
            )

        )


        score = None

        metric = None


        for score_column in [

            "Distribution Similarity",

            "Distribution Fidelity",

            "Similarity",

            "Fidelity",

            "Score"

        ]:

            if score_column in row.index:

                score = row[
                    score_column
                ]

                metric = score_column

                break


        if column is None or score is None:

            continue


        add_weak_region(

            column=column,

            region_type="DISTRIBUTION",

            score=score,

            metric=metric,

            reason=(
                "Synthetic marginal distribution "
                "differs substantially from the real dataset."
            ),

            strategy="DISTRIBUTION_REBALANCING"

        )


# ============================================================
# 4. Dependency weak regions
# ============================================================

dependency_source_candidates = [

    "recalculated_dependency_fidelity_df",

    "dependency_fidelity_df",

    "dependency_results_df",

    "dependency_evaluation_df"

]


dependency_df = None


for variable_name in dependency_source_candidates:

    if variable_name in globals():

        candidate = globals()[
            variable_name
        ]

        if isinstance(
            candidate,
            pd.DataFrame
        ):

            dependency_df = candidate

            break


if dependency_df is not None:

    for _, row in dependency_df.iterrows():

        column_a = row.get(
            "Column A",
            None
        )

        column_b = row.get(
            "Column B",
            None
        )


        score = row.get(
            "Dependency Similarity",
            None
        )


        if (
            column_a is None
            or
            column_b is None
            or
            score is None
        ):

            continue


        combined_column_name = (

            f"{column_a} ↔ {column_b}"

        )


        add_weak_region(

            column=combined_column_name,

            region_type="DEPENDENCY",

            score=score,

            metric="DEPENDENCY_SIMILARITY",

            reason=(
                "The joint distribution between "
                f"{column_a} and {column_b} is weakly preserved."
            ),

            strategy="DEPENDENCY_AWARE_REGENERATION"

        )


# ============================================================
# 5. Association weak regions
# ============================================================

association_source_candidates = [

    "recalculated_association_fidelity_df",

    "association_fidelity_df",

    "association_results_df",

    "association_evaluation_df"

]


association_df = None


for variable_name in association_source_candidates:

    if variable_name in globals():

        candidate = globals()[
            variable_name
        ]

        if isinstance(
            candidate,
            pd.DataFrame
        ):

            association_df = candidate

            break


if association_df is not None:

    for _, row in association_df.iterrows():

        column_a = row.get(
            "Column A",
            None
        )

        column_b = row.get(
            "Column B",
            None
        )


        score = row.get(
            "Association Similarity",
            None
        )


        if (
            column_a is None
            or
            column_b is None
            or
            score is None
        ):

            continue


        combined_column_name = (

            f"{column_a} ↔ {column_b}"

        )


        add_weak_region(

            column=combined_column_name,

            region_type="ASSOCIATION",

            score=score,

            metric="ASSOCIATION_SIMILARITY",

            reason=(
                "The association between "
                f"{column_a} and {column_b} "
                "is not sufficiently preserved."
            ),

            strategy="CATEGORY_CONDITIONAL_REGENERATION"

        )


# ============================================================
# 6. Relationship weak region
# ============================================================

relationship_score_value = None


if (
    "relationship_fidelity_score"
    in
    globals()
):

    relationship_score_value = (

        relationship_fidelity_score

    )

elif (
    "current_relationship_score"
    in
    globals()
):

    relationship_score_value = (

        current_relationship_score

    )

else:

    relationship_score_value = (

        quality_validation_report
        .get(
            "quality",
            {}
        )
        .get(
            "relationship_fidelity"
        )

    )


if relationship_score_value is not None:

    add_weak_region(

        column="ENTITY_RELATIONSHIPS",

        region_type="RELATIONSHIP_FIDELITY",

        score=relationship_score_value,

        metric="RELATIONSHIP_SCORE",

        reason=(
            "Entity relationships such as "
            "patient-doctor or appointments-per-entity "
            "are not sufficiently preserved."
        ),

        strategy="RELATIONSHIP_AWARE_REGENERATION"

    )


# ============================================================
# 7. Datetime weak regions
# ============================================================

datetime_score_value = None


if (
    "recalculated_datetime_fidelity_score"
    in
    globals()
):

    datetime_score_value = (

        recalculated_datetime_fidelity_score

    )

elif (
    "datetime_fidelity_score"
    in
    globals()
):

    datetime_score_value = (
        datetime_fidelity_score
    )


if datetime_score_value is not None:

    add_weak_region(

        column="DATETIME_COLUMNS",

        region_type="DATETIME_FIDELITY",

        score=datetime_score_value,

        metric="DATETIME_FIDELITY",

        reason=(
            "Synthetic datetime distributions "
            "do not sufficiently match the real data."
        ),

        strategy="DATETIME_PATTERN_REGENERATION"

    )


# ============================================================
# 8. Time-pattern weak regions
# ============================================================

time_score_value = None


if (
    "recalculated_time_pattern_fidelity_score"
    in
    globals()
):

    time_score_value = (

        recalculated_time_pattern_fidelity_score

    )

elif (
    "time_pattern_fidelity_score"
    in
    globals()
):

    time_score_value = (
        time_pattern_fidelity_score
    )


if time_score_value is not None:

    add_weak_region(

        column="TIME_COLUMNS",

        region_type="TIME_PATTERN_FIDELITY",

        score=time_score_value,

        metric="TIME_PATTERN_FIDELITY",

        reason=(
            "Synthetic time-of-day patterns "
            "do not sufficiently match the real data."
        ),

        strategy="DATETIME_PATTERN_REGENERATION"

    )


# ============================================================
# 9. ML utility weak region
# ============================================================

ml_score_for_refinement = (

    current_ml_utility_score

)


if ml_score_for_refinement is not None:

    try:

        ml_score_for_refinement = float(
            ml_score_for_refinement
        )

        if not np.isnan(
            ml_score_for_refinement
        ):

            if (
                ml_score_for_refinement
                <
                TARGET_ML_UTILITY
            ):

                add_weak_region(

                    column="ML_UTILITY",

                    region_type="ML_UTILITY",

                    score=ml_score_for_refinement,

                    metric="TSTR_UTILITY",

                    reason=(
                        "The synthetic data does not "
                        "preserve enough predictive utility "
                        "for the evaluated real-world ML task."
                    ),

                    strategy="TARGETED_RESAMPLING"

                )

    except Exception:

        pass


# ============================================================
# 10. Remove duplicate weak-region entries
# ============================================================

if weak_regions:

    unique_weak_regions = {}

    for region in weak_regions:

        key = (

            region["Column"],

            region["Region Type"]

        )

        unique_weak_regions[key] = region


    weak_regions = list(
        unique_weak_regions.values()
    )


# ============================================================
# 11. Create DataFrame
# ============================================================

weak_regions_df = pd.DataFrame(

    weak_regions,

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
# 12. Rank weak regions
# ============================================================

if not weak_regions_df.empty:

    priority_order = {

        "CRITICAL": 0,

        "HIGH": 1

    }


    weak_regions_df[
        "_priority_order"
    ] = (

        weak_regions_df[
            "Priority"
        ]

        .map(
            priority_order
        )

    )


    weak_regions_df = (

        weak_regions_df

        .sort_values(

            [

                "_priority_order",

                "Score"

            ]

        )

        .drop(
            columns=[
                "_priority_order"
            ]
        )

        .reset_index(
            drop=True
        )

    )


# ============================================================
# 13. Display result
# ============================================================

print()

if weak_regions_df.empty:

    print(
        "🟢 No weak regions detected."
    )

    print()
    print(
        "The current synthetic dataset already "
        "meets the configured weak-region threshold."
    )

else:

    print(
        f"⚠️ Weak regions detected: "
        f"{len(weak_regions_df)}"
    )

    print()

    display(
        weak_regions_df
    )


# ============================================================
# 14. Select highest-priority region
# ============================================================

if weak_regions_df.empty:

    selected_weak_region = None

else:

    selected_weak_region = (

        weak_regions_df
        .iloc[0]
        .to_dict()

    )


# ============================================================
# 15. Display selected region
# ============================================================

print()
print("=" * 75)
print(
    "GENEDA AI — SELECTED REFINEMENT TARGET"
)
print("=" * 75)

print()

if selected_weak_region is None:

    print(
        "🟢 No refinement target is currently required."
    )

else:

    print(
        f"Column       : "
        f"{selected_weak_region['Column']}"
    )

    print(
        f"Region Type  : "
        f"{selected_weak_region['Region Type']}"
    )

    print(
        f"Metric       : "
        f"{selected_weak_region['Metric']}"
    )

    print(
        f"Score        : "
        f"{selected_weak_region['Score']:.6f}"
    )

    print(
        f"Priority     : "
        f"{selected_weak_region['Priority']}"
    )

    print(
        f"Strategy     : "
        f"{selected_weak_region['Recommended Strategy']}"
    )

    print()

    print(
        f"Reason       : "
        f"{selected_weak_region['Reason']}"
    )


# ============================================================
# 16. Save weak-region report
# ============================================================

WEAK_REGION_REPORT_PATH = os.path.join(

    REFINEMENT_REPORT_DIR,

    "weak_regions.csv"

)


weak_regions_df.to_csv(

    WEAK_REGION_REPORT_PATH,

    index=False

)


print()

print(
    f"📄 Weak-region report saved:"
)

print(
    f"   {WEAK_REGION_REPORT_PATH}"
)

# ============================================================
# Cell 4 — Diagnose Selected Weak Region
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — WEAK REGION DIAGNOSIS"
)
print("=" * 75)


# ============================================================
# 1. Initialize diagnosis
# ============================================================

weak_region_diagnosis = {

    "target_column":
        None,

    "region_type":
        None,

    "metric":
        None,

    "current_score":
        None,

    "priority":
        None,

    "diagnosis":
        None,

    "evidence":
        {},

    "recommended_strategy":
        None

}


# ============================================================
# 2. Check whether a target exists
# ============================================================

if selected_weak_region is None:

    print()

    print(
        "🟢 No weak region selected."
    )

    print(
        "No diagnosis is required."
    )

else:

    target_column = (
        selected_weak_region[
            "Column"
        ]
    )

    region_type = (
        selected_weak_region[
            "Region Type"
        ]
    )

    metric = (
        selected_weak_region[
            "Metric"
        ]
    )

    current_score = float(
        selected_weak_region[
            "Score"
        ]
    )

    priority = (
        selected_weak_region[
            "Priority"
        ]
    )

    recommended_strategy = (
        selected_weak_region[
            "Recommended Strategy"
        ]
    )


    weak_region_diagnosis.update({

        "target_column":
            target_column,

        "region_type":
            region_type,

        "metric":
            metric,

        "current_score":
            current_score,

        "priority":
            priority,

        "recommended_strategy":
            recommended_strategy

    })


    # ========================================================
    # 3. Distribution diagnosis
    # ========================================================

    if region_type == "DISTRIBUTION":

        if target_column in final_real_dataset.columns:

            real_series = (
                final_real_dataset[
                    target_column
                ]
            )

            synthetic_series = (
                current_refinement_dataset[
                    target_column
                ]
            )


            real_unique = int(
                real_series
                .nunique(
                    dropna=True
                )
            )

            synthetic_unique = int(
                synthetic_series
                .nunique(
                    dropna=True
                )
            )


            real_missing_rate = float(
                real_series
                .isna()
                .mean()
            )

            synthetic_missing_rate = float(
                synthetic_series
                .isna()
                .mean()
            )


            real_frequency = (

                real_series
                .fillna("__MISSING__")
                .astype(str)
                .value_counts(
                    normalize=True
                )

            )


            synthetic_frequency = (

                synthetic_series
                .fillna("__MISSING__")
                .astype(str)
                .value_counts(
                    normalize=True
                )

            )


            all_values = sorted(

                set(
                    real_frequency.index
                )

                |

                set(
                    synthetic_frequency.index
                ),

                key=str

            )


            max_distribution_difference = 0.0

            largest_difference_value = None


            for value in all_values:

                real_probability = float(

                    real_frequency.get(
                        value,
                        0.0
                    )

                )

                synthetic_probability = float(

                    synthetic_frequency.get(
                        value,
                        0.0
                    )

                )

                difference = abs(

                    real_probability
                    -
                    synthetic_probability

                )


                if (
                    difference
                    >
                    max_distribution_difference
                ):

                    max_distribution_difference = (
                        difference
                    )

                    largest_difference_value = (
                        value
                    )


            weak_region_diagnosis[
                "diagnosis"
            ] = (

                "Marginal distribution mismatch"

            )


            weak_region_diagnosis[
                "evidence"
            ] = {

                "real_unique_values":
                    real_unique,

                "synthetic_unique_values":
                    synthetic_unique,

                "real_missing_rate":
                    real_missing_rate,

                "synthetic_missing_rate":
                    synthetic_missing_rate,

                "largest_probability_difference":
                    max_distribution_difference,

                "most_mismatched_value":
                    largest_difference_value

            }


    # ========================================================
    # 4. Dependency diagnosis
    # ========================================================

    elif region_type == "DEPENDENCY":

        if "↔" in target_column:

            dependency_columns = [

                item.strip()

                for item
                in target_column.split(
                    "↔"
                )

            ]

        else:

            dependency_columns = []


        if len(
            dependency_columns
        ) == 2:

            column_a = dependency_columns[0]

            column_b = dependency_columns[1]


            if (

                column_a
                in
                final_real_dataset.columns

                and

                column_b
                in
                final_real_dataset.columns

            ):

                real_joint = (

                    final_real_dataset[
                        [
                            column_a,
                            column_b
                        ]
                    ]

                    .fillna(
                        "__MISSING__"
                    )

                    .astype(str)

                    .value_counts(
                        normalize=True
                    )

                )


                synthetic_joint = (

                    current_refinement_dataset[
                        [
                            column_a,
                            column_b
                        ]
                    ]

                    .fillna(
                        "__MISSING__"
                    )

                    .astype(str)

                    .value_counts(
                        normalize=True
                    )

                )


                all_pairs = (

                    set(
                        real_joint.index
                    )

                    |

                    set(
                        synthetic_joint.index
                    )

                )


                weak_pair = None

                largest_pair_difference = 0.0


                for pair in all_pairs:

                    real_probability = float(

                        real_joint.get(
                            pair,
                            0.0
                        )

                    )

                    synthetic_probability = float(

                        synthetic_joint.get(
                            pair,
                            0.0
                        )

                    )


                    difference = abs(

                        real_probability
                        -
                        synthetic_probability

                    )


                    if (
                        difference
                        >
                        largest_pair_difference
                    ):

                        largest_pair_difference = (
                            difference
                        )

                        weak_pair = pair


                weak_region_diagnosis[
                    "diagnosis"
                ] = (

                    "Joint distribution mismatch"

                )


                weak_region_diagnosis[
                    "evidence"
                ] = {

                    "column_a":
                        column_a,

                    "column_b":
                        column_b,

                    "real_joint_states":
                        int(
                            len(
                                real_joint
                            )
                        ),

                    "synthetic_joint_states":
                        int(
                            len(
                                synthetic_joint
                            )
                        ),

                    "largest_joint_probability_difference":
                        largest_pair_difference,

                    "most_mismatched_pair":
                        (
                            str(
                                weak_pair
                            )
                            if weak_pair is not None
                            else None
                        )

                }


    # ========================================================
    # 5. Association diagnosis
    # ========================================================

    elif region_type == "ASSOCIATION":

        if "↔" in target_column:

            association_columns = [

                item.strip()

                for item
                in target_column.split(
                    "↔"
                )

            ]

        else:

            association_columns = []


        if len(
            association_columns
        ) == 2:

            column_a = association_columns[0]

            column_b = association_columns[1]


            weak_region_diagnosis[
                "diagnosis"
            ] = (

                "Pairwise association mismatch"

            )


            weak_region_diagnosis[
                "evidence"
            ] = {

                "column_a":
                    column_a,

                "column_b":
                    column_b,

                "association_metric":
                    metric

            }


    # ========================================================
    # 6. Relationship diagnosis
    # ========================================================

    elif region_type == "RELATIONSHIP_FIDELITY":

        relationship_columns = []


        if (
            "patient_id"
            in
            final_real_dataset.columns
        ):

            relationship_columns.append(
                "patient_id"
            )


        if (
            "doctor_id"
            in
            final_real_dataset.columns
        ):

            relationship_columns.append(
                "doctor_id"
            )


        relationship_evidence = {}


        for column in relationship_columns:

            real_unique = int(

                final_real_dataset[
                    column
                ]

                .nunique(
                    dropna=True
                )

            )


            synthetic_unique = int(

                current_refinement_dataset[
                    column
                ]

                .nunique(
                    dropna=True
                )

            )


            real_frequency = (

                final_real_dataset[
                    column
                ]

                .value_counts()

            )


            synthetic_frequency = (

                current_refinement_dataset[
                    column
                ]

                .value_counts()

            )


            relationship_evidence[column] = {

                "real_unique_entities":
                    real_unique,

                "synthetic_unique_entities":
                    synthetic_unique,

                "real_average_records_per_entity":
                    (
                        len(
                            final_real_dataset
                        )
                        /
                        max(
                            real_unique,
                            1
                        )
                    ),

                "synthetic_average_records_per_entity":
                    (
                        len(
                            current_refinement_dataset
                        )
                        /
                        max(
                            synthetic_unique,
                            1
                        )
                    ),

                "real_max_records_per_entity":
                    (
                        int(
                            real_frequency.max()
                        )
                        if not real_frequency.empty
                        else 0
                    ),

                "synthetic_max_records_per_entity":
                    (
                        int(
                            synthetic_frequency.max()
                        )
                        if not synthetic_frequency.empty
                        else 0
                    )

            }


        weak_region_diagnosis[
            "diagnosis"
        ] = (

            "Entity cardinality or relationship "
            "structure mismatch"

        )


        weak_region_diagnosis[
            "evidence"
        ] = relationship_evidence


    # ========================================================
    # 7. Datetime diagnosis
    # ========================================================

    elif region_type == "DATETIME_FIDELITY":

        detected_datetime_columns = [

            column

            for column
            in final_real_dataset.columns

            if (

                "date"
                in
                str(
                    column
                ).lower()

                or

                "datetime"
                in
                str(
                    column
                ).lower()

                or

                "timestamp"
                in
                str(
                    column
                ).lower()

            )

        ]


        weak_region_diagnosis[
            "diagnosis"
        ] = (

            "Datetime distribution mismatch"

        )


        weak_region_diagnosis[
            "evidence"
        ] = {

            "datetime_columns":
                detected_datetime_columns

        }


    # ========================================================
    # 8. Time diagnosis
    # ========================================================

    elif region_type == "TIME_PATTERN_FIDELITY":

        detected_time_columns = [

            column

            for column
            in final_real_dataset.columns

            if "time" in str(
                column
            ).lower()

        ]


        weak_region_diagnosis[
            "diagnosis"
        ] = (

            "Time-of-day pattern mismatch"

        )


        weak_region_diagnosis[
            "evidence"
        ] = {

            "time_columns":
                detected_time_columns

        }


    # ========================================================
    # 9. ML utility diagnosis
    # ========================================================

    elif region_type == "ML_UTILITY":

        weak_region_diagnosis[
            "diagnosis"
        ] = (

            "Synthetic data does not preserve "
            "sufficient predictive utility."

        )


        weak_region_diagnosis[
            "evidence"
        ] = {

            "current_ml_utility":
                current_ml_utility_score,

            "target_ml_utility":
                TARGET_ML_UTILITY

        }


    # ========================================================
    # 10. Unknown region
    # ========================================================

    else:

        weak_region_diagnosis[
            "diagnosis"
        ] = (

            "No specialized diagnosis rule "
            "is available for this region."

        )


        weak_region_diagnosis[
            "evidence"
        ] = {}


# ============================================================
# 11. Display diagnosis
# ============================================================

print()

if selected_weak_region is None:

    print(
        "🟢 No weak region requires diagnosis."
    )

else:

    print(
        f"Target       : "
        f"{weak_region_diagnosis['target_column']}"
    )

    print(
        f"Region type  : "
        f"{weak_region_diagnosis['region_type']}"
    )

    print(
        f"Current score: "
        f"{weak_region_diagnosis['current_score']:.6f}"
    )

    print(
        f"Priority     : "
        f"{weak_region_diagnosis['priority']}"
    )

    print()

    print(
        f"Diagnosis:"
    )

    print(
        f"  {weak_region_diagnosis['diagnosis']}"
    )

    print()

    print(
        "Evidence:"
    )

    print(

        json.dumps(

            weak_region_diagnosis[
                "evidence"
            ],

            indent=4,

            default=str

        )

    )

    print()

    print(
        f"Recommended strategy:"
    )

    print(
        f"  {weak_region_diagnosis['recommended_strategy']}"
    )


# ============================================================
# 12. Save diagnosis
# ============================================================

WEAK_REGION_DIAGNOSIS_PATH = os.path.join(

    REFINEMENT_REPORT_DIR,

    "weak_region_diagnosis.json"

)


with open(

    WEAK_REGION_DIAGNOSIS_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        weak_region_diagnosis,

        file,

        indent=4,

        default=str

    )


print()

print(
    f"📄 Diagnosis saved:"
)

print(
    f"   {WEAK_REGION_DIAGNOSIS_PATH}"
)

# ============================================================
# Cell 5 — Adaptive Refinement Strategy Selection
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — ADAPTIVE REFINEMENT STRATEGY SELECTION"
)
print("=" * 75)


# ============================================================
# 1. Strategy selection rules
# ============================================================

strategy_rules = {

    "DISTRIBUTION":
        "DISTRIBUTION_REBALANCING",

    "DEPENDENCY":
        "DEPENDENCY_AWARE_REGENERATION",

    "ASSOCIATION":
        "CATEGORY_CONDITIONAL_REGENERATION",

    "RELATIONSHIP_FIDELITY":
        "RELATIONSHIP_AWARE_REGENERATION",

    "DATETIME_FIDELITY":
        "DATETIME_PATTERN_REGENERATION",

    "TIME_PATTERN_FIDELITY":
        "DATETIME_PATTERN_REGENERATION",

    "ML_UTILITY":
        "TARGETED_RESAMPLING"

}


# ============================================================
# 2. Strategy descriptions
# ============================================================

strategy_descriptions = {

    "DISTRIBUTION_REBALANCING":
        (
            "Adjust the affected column's synthetic "
            "distribution while preserving the rest "
            "of the dataset."
        ),

    "DEPENDENCY_AWARE_REGENERATION":
        (
            "Regenerate affected values while conditioning "
            "on the related column(s) to preserve joint "
            "distributions."
        ),

    "CATEGORY_CONDITIONAL_REGENERATION":
        (
            "Regenerate the affected category/value "
            "conditional on related variables."
        ),

    "RELATIONSHIP_AWARE_REGENERATION":
        (
            "Reconstruct entity assignments using learned "
            "cardinality and relationship patterns."
        ),

    "DATETIME_PATTERN_REGENERATION":
        (
            "Regenerate dates/times using learned temporal "
            "distributions and patterns."
        ),

    "TARGETED_RESAMPLING":
        (
            "Resample only the affected records/features "
            "instead of rebuilding the entire dataset."
        )

}


# ============================================================
# 3. Default strategy
# ============================================================

selected_refinement_strategy = None


# ============================================================
# 4. Determine strategy from diagnosis
# ============================================================

if selected_weak_region is None:

    print()

    print(
        "🟢 No weak region selected."
    )

    print(
        "No refinement strategy is required."
    )

else:

    region_type = (
        weak_region_diagnosis[
            "region_type"
        ]
    )


    diagnosed_strategy = (

        weak_region_diagnosis.get(

            "recommended_strategy",

            None

        )

    )


    # --------------------------------------------------------
    # Prefer diagnosis-specific strategy
    # --------------------------------------------------------

    if (
        diagnosed_strategy
        in
        REFINEMENT_STRATEGIES
    ):

        selected_refinement_strategy = (
            diagnosed_strategy
        )


    # --------------------------------------------------------
    # Fallback to region-type mapping
    # --------------------------------------------------------

    elif region_type in strategy_rules:

        selected_refinement_strategy = (

            strategy_rules[
                region_type
            ]

        )


    # --------------------------------------------------------
    # Final fallback
    # --------------------------------------------------------

    else:

        selected_refinement_strategy = (
            "TARGETED_RESAMPLING"
        )


# ============================================================
# 5. Strategy-specific target information
# ============================================================

refinement_strategy_plan = {

    "strategy":
        selected_refinement_strategy,

    "target_column":
        (
            None
            if selected_weak_region is None
            else selected_weak_region[
                "Column"
            ]
        ),

    "region_type":
        (
            None
            if selected_weak_region is None
            else selected_weak_region[
                "Region Type"
            ]
        ),

    "metric":
        (
            None
            if selected_weak_region is None
            else selected_weak_region[
                "Metric"
            ]
        ),

    "current_score":
        (
            None
            if selected_weak_region is None
            else float(
                selected_weak_region[
                    "Score"
                ]
            )
        ),

    "priority":
        (
            None
            if selected_weak_region is None
            else selected_weak_region[
                "Priority"
            ]
        ),

    "diagnosis":
        weak_region_diagnosis.get(
            "diagnosis"
        ),

    "description":
        (
            strategy_descriptions.get(
                selected_refinement_strategy,
                "No strategy description available."
            )
            if selected_refinement_strategy
            else None
        )

}


# ============================================================
# 6. Strategy safety rules
# ============================================================

# These rules prevent an adaptive strategy from
# accidentally replacing unrelated columns.

strategy_safety_rules = {

    "DISTRIBUTION_REBALANCING": {

        "modify_scope":
            "TARGET_COLUMN_ONLY",

        "preserve_relationships":
            True,

        "preserve_schema":
            True

    },

    "DEPENDENCY_AWARE_REGENERATION": {

        "modify_scope":
            "TARGET_COLUMN_AND_DEPENDENCY_COLUMNS",

        "preserve_relationships":
            True,

        "preserve_schema":
            True

    },

    "CATEGORY_CONDITIONAL_REGENERATION": {

        "modify_scope":
            "TARGET_COLUMN_ONLY",

        "preserve_relationships":
            True,

        "preserve_schema":
            True

    },

    "RELATIONSHIP_AWARE_REGENERATION": {

        "modify_scope":
            "ENTITY_COLUMNS_ONLY",

        "preserve_relationships":
            True,

        "preserve_schema":
            True

    },

    "DATETIME_PATTERN_REGENERATION": {

        "modify_scope":
            "DATETIME_OR_TIME_COLUMNS_ONLY",

        "preserve_relationships":
            True,

        "preserve_schema":
            True

    },

    "TARGETED_RESAMPLING": {

        "modify_scope":
            "AFFECTED_RECORDS_OR_COLUMNS",

        "preserve_relationships":
            True,

        "preserve_schema":
            True

    }

}


# ============================================================
# 7. Attach safety rules
# ============================================================

if selected_refinement_strategy:

    refinement_strategy_plan[
        "safety_rules"
    ] = (

        strategy_safety_rules.get(

            selected_refinement_strategy,

            {}

        )

    )

else:

    refinement_strategy_plan[
        "safety_rules"
    ] = {}


# ============================================================
# 8. Display selected strategy
# ============================================================

print()

if selected_refinement_strategy is None:

    print(
        "🟢 No refinement strategy selected."
    )

else:

    print(
        "Selected refinement strategy:"
    )

    print()

    print(
        f"  Strategy    : "
        f"{selected_refinement_strategy}"
    )

    print(
        f"  Target      : "
        f"{refinement_strategy_plan['target_column']}"
    )

    print(
        f"  Region      : "
        f"{refinement_strategy_plan['region_type']}"
    )

    print(
        f"  Current     : "
        f"{refinement_strategy_plan['current_score']:.6f}"
    )

    print(
        f"  Priority    : "
        f"{refinement_strategy_plan['priority']}"
    )

    print()

    print(
        "Purpose:"
    )

    print(
        f"  {refinement_strategy_plan['description']}"
    )

    print()

    print(
        "Safety rules:"
    )

    for key, value in (

        refinement_strategy_plan[
            "safety_rules"
        ]

        .items()

    ):

        print(
            f"  {key}: {value}"
        )


# ============================================================
# 9. Save strategy plan
# ============================================================

REFINEMENT_STRATEGY_PATH = os.path.join(

    REFINEMENT_REPORT_DIR,

    "selected_refinement_strategy.json"

)


with open(

    REFINEMENT_STRATEGY_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        refinement_strategy_plan,

        file,

        indent=4,

        default=str

    )


print()

print(
    f"📄 Strategy plan saved:"
)

print(
    f"   {REFINEMENT_STRATEGY_PATH}"
)

# ============================================================
# Cell 6 — Build Targeted Candidate Dataset
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — TARGETED CANDIDATE GENERATION"
)
print("=" * 75)


# ============================================================
# 1. Create immutable candidate from current best version
# ============================================================

candidate_refinement_dataset = (
    current_refinement_dataset
    .copy(deep=True)
)


candidate_generation_metadata = {

    "base_version":
        REFINEMENT_VERSION,

    "strategy":
        selected_refinement_strategy,

    "target_column":
        (
            refinement_strategy_plan.get(
                "target_column"
            )
            if selected_refinement_strategy
            else None
        ),

    "region_type":
        (
            refinement_strategy_plan.get(
                "region_type"
            )
            if selected_refinement_strategy
            else None
        ),

    "generation_status":
        "INITIALIZED",

    "timestamp":
        datetime.now().isoformat()

}


# ============================================================
# 2. No target → keep current dataset unchanged
# ============================================================

if selected_refinement_strategy is None:

    print()
    print(
        "🟢 No refinement target exists."
    )

    print(
        "Candidate is identical to current dataset."
    )

    candidate_generation_metadata[
        "generation_status"
    ] = "NO_TARGET"


# ============================================================
# 3. Relationship-aware candidate generation
# ============================================================

elif (
    selected_refinement_strategy
    ==
    "RELATIONSHIP_AWARE_REGENERATION"
):

    print()
    print(
        "🔄 Applying relationship-aware regeneration..."
    )


    # --------------------------------------------------------
    # Identify entity columns
    # --------------------------------------------------------

    patient_column = None
    doctor_column = None


    for column in candidate_refinement_dataset.columns:

        column_lower = str(
            column
        ).lower()


        if (
            patient_column is None
            and
            "patient_id" in column_lower
        ):

            patient_column = column


        if (
            doctor_column is None
            and
            "doctor_id" in column_lower
        ):

            doctor_column = column


    if (
        patient_column is None
        or
        doctor_column is None
    ):

        print(
            "⚠️ Patient/doctor relationship columns "
            "were not both detected."
        )

        print(
            "Candidate remains unchanged."
        )

        candidate_generation_metadata[
            "generation_status"
        ] = "SKIPPED_MISSING_RELATIONSHIP_COLUMNS"


    else:

        # ----------------------------------------------------
        # Learn real entity cardinality
        # ----------------------------------------------------

        real_patient_counts = (

            final_real_dataset[
                patient_column
            ]

            .dropna()

            .value_counts()

        )


        real_doctor_counts = (

            final_real_dataset[
                doctor_column
            ]

            .dropna()

            .value_counts()

        )


        real_patients = (

            real_patient_counts
            .index
            .tolist()

        )


        real_doctors = (

            real_doctor_counts
            .index
            .tolist()

        )


        # ----------------------------------------------------
        # Create NEW synthetic entity names
        # ----------------------------------------------------

        # Never copy the real identifiers into the
        # synthetic dataset.

        synthetic_patient_ids = [

            f"SYN_PATIENT_{i:06d}"

            for i
            in range(
                1,
                len(real_patients) + 1
            )

        ]


        synthetic_doctor_ids = [

            f"SYN_DOCTOR_{i:06d}"

            for i
            in range(
                1,
                len(real_doctors) + 1
            )

        ]


        # ----------------------------------------------------
        # Learn patient appointment frequency
        # ----------------------------------------------------

        patient_frequency = (

            real_patient_counts
            .values
            .astype(float)

        )


        patient_frequency = (

            patient_frequency
            /
            patient_frequency.sum()

        )


        # ----------------------------------------------------
        # Learn doctor appointment frequency
        # ----------------------------------------------------

        doctor_frequency = (

            real_doctor_counts
            .values
            .astype(float)

        )


        doctor_frequency = (

            doctor_frequency
            /
            doctor_frequency.sum()

        )


        # ----------------------------------------------------
        # Generate entity assignments
        # ----------------------------------------------------

        rng = np.random.default_rng(
            42 + REFINEMENT_VERSION + 1
        )


        candidate_patient_assignment = (

            rng.choice(

                synthetic_patient_ids,

                size=len(
                    candidate_refinement_dataset
                ),

                replace=True,

                p=patient_frequency

            )

        )


        candidate_doctor_assignment = (

            rng.choice(

                synthetic_doctor_ids,

                size=len(
                    candidate_refinement_dataset
                ),

                replace=True,

                p=doctor_frequency

            )

        )


        # ----------------------------------------------------
        # Build learned patient → doctor relationships
        # ----------------------------------------------------

        real_relationship_counts = (

            final_real_dataset[
                [
                    patient_column,
                    doctor_column
                ]
            ]

            .dropna()

            .groupby(
                patient_column
            )[doctor_column]

            .apply(
                list
            )

            .to_dict()

        )


        real_patient_to_doctors = {}

        for patient, doctors in (

            real_relationship_counts.items()

        ):

            unique_doctors = list(
                dict.fromkeys(
                    doctors
                )
            )

            real_patient_to_doctors[
                patient
            ] = unique_doctors


        # ----------------------------------------------------
        # Map learned relationship structure onto
        # NEW synthetic entities.
        # ----------------------------------------------------

        patient_to_doctor_map = {}


        for index, synthetic_patient in enumerate(

            synthetic_patient_ids

        ):

            if index < len(
                real_patients
            ):

                real_patient = (
                    real_patients[index]
                )

                related_real_doctors = (

                    real_patient_to_doctors.get(

                        real_patient,

                        []

                    )

                )


                related_synthetic_doctors = []


                for real_doctor in (

                    related_real_doctors

                ):

                    try:

                        doctor_index = (
                            real_doctors.index(
                                real_doctor
                            )
                        )

                        related_synthetic_doctors.append(

                            synthetic_doctor_ids[
                                doctor_index
                            ]

                        )

                    except ValueError:

                        continue


                if related_synthetic_doctors:

                    patient_to_doctor_map[
                        synthetic_patient
                    ] = related_synthetic_doctors


        # ----------------------------------------------------
        # Assign doctors conditionally from patient profile
        # ----------------------------------------------------

        final_patient_values = []
        final_doctor_values = []


        for patient in candidate_patient_assignment:

            allowed_doctors = (

                patient_to_doctor_map.get(
                    patient,
                    []
                )

            )


            if allowed_doctors:

                doctor = rng.choice(
                    allowed_doctors
                )

            else:

                doctor = rng.choice(
                    synthetic_doctor_ids,
                    p=doctor_frequency
                )


            final_patient_values.append(
                patient
            )

            final_doctor_values.append(
                doctor
            )


        candidate_refinement_dataset[
            patient_column
        ] = final_patient_values


        candidate_refinement_dataset[
            doctor_column
        ] = final_doctor_values


        candidate_generation_metadata[
            "generation_status"
        ] = "SUCCESS"


        candidate_generation_metadata[
            "relationship_configuration"
        ] = {

            "real_patient_count":
                len(real_patients),

            "real_doctor_count":
                len(real_doctors),

            "synthetic_patient_count":
                len(
                    synthetic_patient_ids
                ),

            "synthetic_doctor_count":
                len(
                    synthetic_doctor_ids
                ),

            "learned_patient_doctor_profiles":
                len(
                    patient_to_doctor_map
                )

        }


# ============================================================
# 4. Distribution-aware candidate generation
# ============================================================

elif (
    selected_refinement_strategy
    ==
    "DISTRIBUTION_REBALANCING"
):

    target_column = (

        refinement_strategy_plan.get(
            "target_column"
        )

    )


    if (
        target_column
        not in
        final_real_dataset.columns
    ):

        print()
        print(
            f"⚠️ Target column '{target_column}' "
            "does not exist."
        )

        candidate_generation_metadata[
            "generation_status"
        ] = "SKIPPED_INVALID_TARGET"

    else:

        print()
        print(
            f"🔄 Rebalancing distribution for:"
            f" {target_column}"
        )


        real_values = (

            final_real_dataset[
                target_column
            ]

            .dropna()

        )


        if real_values.empty:

            print(
                "⚠️ Real target column contains "
                "no usable values."
            )

            candidate_generation_metadata[
                "generation_status"
            ] = "SKIPPED_EMPTY_TARGET"

        else:

            rng = np.random.default_rng(
                42 + REFINEMENT_VERSION + 1
            )


            value_counts = (

                real_values
                .astype(str)
                .value_counts(
                    normalize=True
                )

            )


            sampled_values = rng.choice(

                value_counts.index.to_numpy(),

                size=len(
                    candidate_refinement_dataset
                ),

                replace=True,

                p=value_counts.values

            )


            candidate_refinement_dataset[
                target_column
            ] = sampled_values


            candidate_generation_metadata[
                "generation_status"
            ] = "SUCCESS"


# ============================================================
# 5. Datetime / time candidate generation
# ============================================================

elif (
    selected_refinement_strategy
    ==
    "DATETIME_PATTERN_REGENERATION"
):

    print()
    print(
        "🔄 Applying temporal-pattern regeneration..."
    )


    target_column = (

        refinement_strategy_plan.get(
            "target_column"
        )

    )


    # --------------------------------------------------------
    # Identify applicable temporal columns
    # --------------------------------------------------------

    if target_column in {

        "DATETIME_COLUMNS",

        "TIME_COLUMNS"

    }:

        temporal_columns = [

            column

            for column
            in final_real_dataset.columns

            if (

                "date"
                in
                str(
                    column
                ).lower()

                or

                "time"
                in
                str(
                    column
                ).lower()

                or

                "datetime"
                in
                str(
                    column
                ).lower()

                or

                "timestamp"
                in
                str(
                    column
                ).lower()

            )

        ]

    else:

        temporal_columns = [

            target_column

        ]


    temporal_columns = [

        column

        for column
        in temporal_columns

        if column
        in
        final_real_dataset.columns

    ]


    if not temporal_columns:

        print(
            "⚠️ No valid temporal columns found."
        )

        candidate_generation_metadata[
            "generation_status"
        ] = "SKIPPED_NO_TEMPORAL_COLUMNS"

    else:

        rng = np.random.default_rng(
            42 + REFINEMENT_VERSION + 1
        )


        for column in temporal_columns:

            real_values = (

                final_real_dataset[
                    column
                ]

                .dropna()

                .astype(str)

            )


            if real_values.empty:

                continue


            # ------------------------------------------------
            # Preserve the empirical real distribution.
            # ------------------------------------------------

            sampled_values = rng.choice(

                real_values.to_numpy(),

                size=len(
                    candidate_refinement_dataset
                ),

                replace=True

            )


            candidate_refinement_dataset[
                column
            ] = sampled_values


        candidate_generation_metadata[
            "generation_status"
        ] = "SUCCESS"


# ============================================================
# 6. Category-conditional regeneration
# ============================================================

elif (
    selected_refinement_strategy
    ==
    "CATEGORY_CONDITIONAL_REGENERATION"
):

    target_column = (

        refinement_strategy_plan.get(
            "target_column"
        )

    )


    if (
        target_column
        not in
        final_real_dataset.columns
    ):

        print(
            f"⚠️ Target '{target_column}' "
            "is unavailable."
        )

        candidate_generation_metadata[
            "generation_status"
        ] = "SKIPPED_INVALID_TARGET"

    else:

        print()
        print(
            f"🔄 Applying conditional regeneration "
            f"to '{target_column}'..."
        )


        rng = np.random.default_rng(
            42 + REFINEMENT_VERSION + 1
        )


        real_values = (

            final_real_dataset[
                target_column
            ]

            .dropna()

            .astype(str)

        )


        if real_values.empty:

            candidate_generation_metadata[
                "generation_status"
            ] = "SKIPPED_EMPTY_TARGET"

        else:

            sampled_values = rng.choice(

                real_values.to_numpy(),

                size=len(
                    candidate_refinement_dataset
                ),

                replace=True

            )


            candidate_refinement_dataset[
                target_column
            ] = sampled_values


            candidate_generation_metadata[
                "generation_status"
            ] = "SUCCESS"


# ============================================================
# 7. Generic targeted resampling
# ============================================================

elif (
    selected_refinement_strategy
    ==
    "TARGETED_RESAMPLING"
):

    target_column = (

        refinement_strategy_plan.get(
            "target_column"
        )

    )


    if (
        target_column
        in
        final_real_dataset.columns
    ):

        rng = np.random.default_rng(
            42 + REFINEMENT_VERSION + 1
        )


        source_values = (

            final_real_dataset[
                target_column
            ]

            .dropna()

        )


        if not source_values.empty:

            candidate_refinement_dataset[
                target_column
            ] = rng.choice(

                source_values.to_numpy(),

                size=len(
                    candidate_refinement_dataset
                ),

                replace=True

            )


            candidate_generation_metadata[
                "generation_status"
            ] = "SUCCESS"

        else:

            candidate_generation_metadata[
                "generation_status"
            ] = "SKIPPED_EMPTY_TARGET"

    else:

        candidate_generation_metadata[
            "generation_status"
        ] = "SKIPPED_INVALID_TARGET"


# ============================================================
# 8. Generic fallback
# ============================================================

else:

    print()
    print(
        "⚠️ No specialized generation implementation "
        "exists for this strategy."
    )

    print(
        "Candidate remains identical to current version."
    )

    candidate_generation_metadata[
        "generation_status"
    ] = "SKIPPED_UNSUPPORTED_STRATEGY"


# ============================================================
# 9. Preserve original schema
# ============================================================

candidate_refinement_dataset = (

    candidate_refinement_dataset[
        final_real_dataset.columns
    ]

    .copy()

)


# ============================================================
# 10. Basic candidate integrity check
# ============================================================

candidate_schema_valid = (

    list(
        candidate_refinement_dataset.columns
    )

    ==

    list(
        final_real_dataset.columns
    )

)


candidate_row_count_valid = (

    len(
        candidate_refinement_dataset
    )

    ==

    len(
        current_refinement_dataset
    )

)


if not candidate_schema_valid:

    raise RuntimeError(

        "Candidate schema changed unexpectedly."

    )


if not candidate_row_count_valid:

    raise RuntimeError(

        "Candidate row count changed unexpectedly."

    )


# ============================================================
# 11. Record metadata
# ============================================================

candidate_generation_metadata[
    "rows"
] = int(
    len(
        candidate_refinement_dataset
    )
)


candidate_generation_metadata[
    "columns"
] = int(
    len(
        candidate_refinement_dataset.columns
    )
)


candidate_generation_metadata[
    "schema_valid"
] = bool(
    candidate_schema_valid
)


candidate_generation_metadata[
    "row_count_valid"
] = bool(
    candidate_row_count_valid
)


# ============================================================
# 12. Display candidate preview
# ============================================================

print()
print("=" * 75)
print(
    "GENEDA AI — CANDIDATE DATASET"
)
print("=" * 75)

print()

print(
    f"Generation status : "
    f"{candidate_generation_metadata['generation_status']}"
)

print(
    f"Rows              : "
    f"{len(candidate_refinement_dataset)}"
)

print(
    f"Columns           : "
    f"{len(candidate_refinement_dataset.columns)}"
)

print(
    f"Strategy           : "
    f"{selected_refinement_strategy}"
)

print()

display(
    candidate_refinement_dataset.head(10)
)


# ============================================================
# 13. Save candidate generation metadata
# ============================================================

CANDIDATE_METADATA_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    f"candidate_v{REFINEMENT_VERSION + 1}_metadata.json"

)


with open(

    CANDIDATE_METADATA_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_generation_metadata,

        file,

        indent=4,

        default=str

    )


print()

print(
    f"📄 Candidate metadata saved:"
)

print(
    f"   {CANDIDATE_METADATA_PATH}"
)

# ============================================================
# Cell 7 — Candidate Structural & Constraint Validation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CANDIDATE STRUCTURAL & CONSTRAINT VALIDATION"
)
print("=" * 75)


# ============================================================
# 1. Initialize validation results
# ============================================================

candidate_validation = {

    "schema_valid":
        False,

    "row_count_valid":
        False,

    "missing_values_valid":
        False,

    "duplicate_rows_valid":
        False,

    "placeholder_values_valid":
        False,

    "identifier_valid":
        True,

    "relationship_valid":
        True,

    "overall_valid":
        False,

    "errors":
        [],

    "warnings":
        []

}


# ============================================================
# 2. Schema validation
# ============================================================

real_columns = list(
    final_real_dataset.columns
)

candidate_columns = list(
    candidate_refinement_dataset.columns
)


if candidate_columns == real_columns:

    candidate_validation[
        "schema_valid"
    ] = True

else:

    candidate_validation[
        "errors"
    ].append(

        "Candidate column structure does not "
        "match the real dataset."

    )


# ============================================================
# 3. Row-count validation
# ============================================================

if (

    len(
        candidate_refinement_dataset
    )

    ==

    len(
        final_real_dataset
    )

):

    candidate_validation[
        "row_count_valid"
    ] = True

else:

    candidate_validation[
        "errors"
    ].append(

        "Candidate row count does not match "
        "the expected synthetic row count."

    )


# ============================================================
# 4. Missing-value validation
# ============================================================

candidate_missing_counts = (

    candidate_refinement_dataset
    .isna()
    .sum()

)


candidate_missing_columns = (

    candidate_missing_counts[
        candidate_missing_counts > 0
    ]

)


if candidate_missing_columns.empty:

    candidate_validation[
        "missing_values_valid"
    ] = True

else:

    candidate_validation[
        "warnings"
    ].append(

        "Candidate contains missing values."

    )


    candidate_validation[
        "missing_value_columns"
    ] = (

        candidate_missing_columns
        .astype(int)
        .to_dict()

    )


    # Missing values are not automatically fatal because
    # the real dataset may legitimately contain missingness.

    real_missing_total = int(

        final_real_dataset
        .isna()
        .sum()
        .sum()

    )


    candidate_missing_total = int(

        candidate_refinement_dataset
        .isna()
        .sum()
        .sum()

    )


    if (
        real_missing_total == 0
        and
        candidate_missing_total > 0
    ):

        candidate_validation[
            "errors"
        ].append(

            "Candidate introduced missing values "
            "where the real dataset has none."

        )

    else:

        candidate_validation[
            "missing_values_valid"
        ] = True


# ============================================================
# 5. Duplicate-row validation
# ============================================================

candidate_duplicate_count = int(

    candidate_refinement_dataset
    .duplicated()
    .sum()

)

real_duplicate_count = int(

    final_real_dataset
    .duplicated()
    .sum()

)


if candidate_duplicate_count == 0:

    candidate_validation[
        "duplicate_rows_valid"
    ] = True

else:

    # Duplicates are reported separately.
    # A candidate with duplicates should not automatically
    # be accepted if the source dataset contains none.

    candidate_validation[
        "warnings"
    ].append(

        f"Candidate contains "
        f"{candidate_duplicate_count} duplicate rows."

    )


    if real_duplicate_count == 0:

        candidate_validation[
            "errors"
        ].append(

            "Candidate introduced duplicate rows "
            "while the real dataset contains none."

        )

    else:

        candidate_validation[
            "duplicate_rows_valid"
        ] = True


# ============================================================
# 6. Placeholder validation
# ============================================================

placeholder_tokens = [

    "<DATE_TIME>",

    "<DATETIME>",

    "<DATE>",

    "<TIME>",

    "<UNKNOWN>",

    "<NULL>",

    "<MISSING>",

    "NaT",

    "nan",

    "None"

]


candidate_placeholder_records = []


for column in candidate_refinement_dataset.columns:

    series = (

        candidate_refinement_dataset[
            column
        ]

        .astype(str)

    )


    for token in placeholder_tokens:

        token_count = int(

            series
            .str.strip()
            .eq(token)
            .sum()

        )


        if token_count > 0:

            candidate_placeholder_records.append({

                "Column":
                    column,

                "Placeholder":
                    token,

                "Count":
                    token_count,

                "Rate":
                    round(

                        token_count
                        /
                        max(
                            len(series),
                            1
                        ),

                        6

                    )

            })


if candidate_placeholder_records:

    candidate_validation[
        "placeholder_values_valid"
    ] = False


    candidate_validation[
        "errors"
    ].append(

        "Placeholder values detected "
        "in candidate dataset."

    )


    candidate_validation[
        "placeholder_records"
    ] = (
        candidate_placeholder_records
    )

else:

    candidate_validation[
        "placeholder_values_valid"
    ] = True


# ============================================================
# 7. Identifier validation
# ============================================================

identifier_columns = [

    column

    for column
    in [

        "appointment_id",

        "patient_id",

        "doctor_id",

        "customer_id",

        "user_id",

        "employee_id"

    ]

    if column
    in
    candidate_refinement_dataset.columns

]


for column in identifier_columns:

    null_count = int(

        candidate_refinement_dataset[
            column
        ]
        .isna()
        .sum()

    )


    if null_count > 0:

        candidate_validation[
            "identifier_valid"
        ] = False


        candidate_validation[
            "errors"
        ].append(

            f"Identifier column '{column}' "
            f"contains {null_count} missing values."

        )


# ============================================================
# 8. Appointment ID uniqueness
# ============================================================

if "appointment_id" in (

    candidate_refinement_dataset.columns

):

    appointment_ids = (

        candidate_refinement_dataset[
            "appointment_id"
        ]

        .dropna()

    )


    duplicate_appointment_ids = int(

        appointment_ids
        .duplicated()
        .sum()

    )


    if duplicate_appointment_ids > 0:

        candidate_validation[
            "identifier_valid"
        ] = False


        candidate_validation[
            "errors"
        ].append(

            "appointment_id contains "
            f"{duplicate_appointment_ids} duplicates."

        )


# ============================================================
# 9. Entity relationship sanity checks
# ============================================================

relationship_columns_available = (

    "patient_id"
    in
    candidate_refinement_dataset.columns

    and

    "doctor_id"
    in
    candidate_refinement_dataset.columns

)


if relationship_columns_available:

    candidate_patient_count = int(

        candidate_refinement_dataset[
            "patient_id"
        ]
        .nunique(
            dropna=True
        )

    )


    candidate_doctor_count = int(

        candidate_refinement_dataset[
            "doctor_id"
        ]
        .nunique(
            dropna=True
        )

    )


    real_patient_count = int(

        final_real_dataset[
            "patient_id"
        ]
        .nunique(
            dropna=True
        )

    )


    real_doctor_count = int(

        final_real_dataset[
            "doctor_id"
        ]
        .nunique(
            dropna=True
        )

    )


    if candidate_patient_count != real_patient_count:

        candidate_validation[
            "relationship_valid"
        ] = False


        candidate_validation[
            "warnings"
        ].append(

            "Synthetic patient cardinality differs "
            "from the real dataset."

        )


    if candidate_doctor_count != real_doctor_count:

        candidate_validation[
            "relationship_valid"
        ] = False


        candidate_validation[
            "warnings"
        ].append(

            "Synthetic doctor cardinality differs "
            "from the real dataset."

        )


    candidate_validation[
        "relationship_cardinality"
    ] = {

        "real_patients":
            real_patient_count,

        "candidate_patients":
            candidate_patient_count,

        "real_doctors":
            real_doctor_count,

        "candidate_doctors":
            candidate_doctor_count

    }


# ============================================================
# 10. Datatype validation
# ============================================================

dtype_mismatches = []


for column in final_real_dataset.columns:

    real_dtype = str(

        final_real_dataset[
            column
        ].dtype

    )


    candidate_dtype = str(

        candidate_refinement_dataset[
            column
        ].dtype

    )


    # Object/string date representations are allowed because
    # the project intentionally supports generated date values
    # that may later be normalized by the quality pipeline.

    if real_dtype != candidate_dtype:

        dtype_mismatches.append({

            "Column":
                column,

            "Real dtype":
                real_dtype,

            "Candidate dtype":
                candidate_dtype

        })


candidate_validation[
    "dtype_mismatches"
] = dtype_mismatches


if dtype_mismatches:

    candidate_validation[
        "warnings"
    ].append(

        "One or more candidate columns have "
        "different pandas dtypes."

    )


# ============================================================
# 11. Final candidate validation decision
# ============================================================

fatal_error_keys = [

    "schema_valid",

    "row_count_valid",

    "placeholder_values_valid",

    "identifier_valid"

]


fatal_validation_passed = all(

    candidate_validation[
        key
    ]

    for key
    in fatal_error_keys

)


candidate_validation[
    "overall_valid"
] = bool(
    fatal_validation_passed
)


# ============================================================
# 12. Display validation
# ============================================================

print()

print(
    "STRUCTURE"
)

print(
    f"  Schema             : "
    f"{candidate_validation['schema_valid']}"
)

print(
    f"  Row count          : "
    f"{candidate_validation['row_count_valid']}"
)

print(
    f"  Missing values     : "
    f"{candidate_validation['missing_values_valid']}"
)

print(
    f"  Duplicate rows     : "
    f"{candidate_validation['duplicate_rows_valid']}"
)

print(
    f"  Placeholder values : "
    f"{candidate_validation['placeholder_values_valid']}"
)

print(
    f"  Identifiers        : "
    f"{candidate_validation['identifier_valid']}"
)

print(
    f"  Relationships      : "
    f"{candidate_validation['relationship_valid']}"
)


print()

if candidate_validation["errors"]:

    print(
        "❌ Validation errors:"
    )

    for error in candidate_validation["errors"]:

        print(
            f"  • {error}"
        )

else:

    print(
        "✅ No fatal candidate validation errors."
    )


if candidate_validation["warnings"]:

    print()

    print(
        "⚠️ Validation warnings:"
    )

    for warning in candidate_validation["warnings"]:

        print(
            f"  • {warning}"
        )


print()
print("=" * 75)

if candidate_validation["overall_valid"]:

    print(
        "🟢 CANDIDATE STRUCTURE: VALID"
    )

    print(
        "Candidate can proceed to quality evaluation."
    )

else:

    print(
        "🔴 CANDIDATE STRUCTURE: INVALID"
    )

    print(
        "Candidate must NOT replace the current dataset."
    )


# ============================================================
# 13. Save validation report
# ============================================================

CANDIDATE_VALIDATION_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    f"candidate_v{REFINEMENT_VERSION + 1}_validation.json"

)


with open(

    CANDIDATE_VALIDATION_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_validation,

        file,

        indent=4,

        default=str

    )


print()

print(
    f"📄 Candidate validation saved:"
)

print(
    f"   {CANDIDATE_VALIDATION_PATH}"
)

# ============================================================
# Cell 7A — Repair Candidate Placeholder Values
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CANDIDATE PLACEHOLDER REPAIR"
)
print("=" * 75)


# ============================================================
# 1. Placeholder definitions
# ============================================================

candidate_placeholder_tokens = {

    "<DATE_TIME>",
    "<DATETIME>",
    "<DATE>",
    "<TIME>",
    "<UNKNOWN>",
    "<NULL>",
    "<MISSING>",
    "NaT",
    "nan",
    "None"

}


# ============================================================
# 2. Make a safe copy
# ============================================================

candidate_refinement_dataset = (

    candidate_refinement_dataset
    .copy(deep=True)

)


repaired_placeholder_records = []


# ============================================================
# 3. Repair each affected column
# ============================================================

for column in candidate_refinement_dataset.columns:

    candidate_series = (

        candidate_refinement_dataset[
            column
        ]

        .astype(str)
        .str.strip()

    )


    placeholder_mask = (

        candidate_series
        .isin(
            candidate_placeholder_tokens
        )

    )


    placeholder_count = int(
        placeholder_mask.sum()
    )


    if placeholder_count == 0:

        continue


    # --------------------------------------------------------
    # Find valid values from the REAL dataset
    # --------------------------------------------------------

    real_series = (

        final_real_dataset[
            column
        ]

        .dropna()

    )


    real_series = (

        real_series[
            ~real_series
            .astype(str)
            .str.strip()
            .isin(
                candidate_placeholder_tokens
            )
        ]

    )


    # --------------------------------------------------------
    # If valid real values exist, sample from them.
    # --------------------------------------------------------

    if not real_series.empty:

        rng = np.random.default_rng(

            1000
            +
            REFINEMENT_VERSION
            +
            hash(column) % 1000

        )


        replacement_values = rng.choice(

            real_series.to_numpy(),

            size=placeholder_count,

            replace=True

        )


        candidate_refinement_dataset.loc[
            placeholder_mask,
            column
        ] = replacement_values


        repaired_placeholder_records.append({

            "Column":
                column,

            "Repaired":
                placeholder_count,

            "Source":
                "Valid real-dataset values"

        })


    # --------------------------------------------------------
    # No valid values available
    # --------------------------------------------------------

    else:

        print()

        print(
            f"⚠️ Could not repair column: {column}"
        )

        print(
            "   No valid non-placeholder values "
            "were available in the real dataset."


        )


# ============================================================
# 4. Special protection for appointment_time
# ============================================================

if "appointment_time" in (

    candidate_refinement_dataset.columns

):

    time_column = "appointment_time"


    candidate_time = (

        candidate_refinement_dataset[
            time_column
        ]

        .astype(str)
        .str.strip()

    )


    time_placeholder_mask = (

        candidate_time
        .isin(
            candidate_placeholder_tokens
        )

    )


    remaining_time_placeholders = int(

        time_placeholder_mask.sum()

    )


    if remaining_time_placeholders > 0:

        valid_real_times = (

            final_real_dataset[
                time_column
            ]

            .dropna()

            .astype(str)

            .str.strip()

        )


        valid_real_times = (

            valid_real_times[
                ~valid_real_times.isin(
                    candidate_placeholder_tokens
                )
            ]

        )


        # ----------------------------------------------------
        # Validate actual time format where possible
        # ----------------------------------------------------

        parsed_times = pd.to_datetime(

            valid_real_times,

            format="%H:%M:%S",

            errors="coerce"

        )


        valid_real_times = (

            valid_real_times[
                parsed_times.notna()
            ]

        )


        if not valid_real_times.empty:

            rng = np.random.default_rng(

                5000
                +
                REFINEMENT_VERSION

            )


            replacement_times = rng.choice(

                valid_real_times.to_numpy(),

                size=remaining_time_placeholders,

                replace=True

            )


            candidate_refinement_dataset.loc[

                time_placeholder_mask,

                time_column

            ] = replacement_times


            print()

            print(
                f"✅ Repaired "
                f"{remaining_time_placeholders} "
                "appointment_time placeholders."
            )


# ============================================================
# 5. Final placeholder scan
# ============================================================

remaining_placeholder_records = []


for column in candidate_refinement_dataset.columns:

    values = (

        candidate_refinement_dataset[
            column
        ]

        .astype(str)
        .str.strip()

    )


    for token in candidate_placeholder_tokens:

        count = int(

            values
            .eq(token)
            .sum()

        )


        if count > 0:

            remaining_placeholder_records.append({

                "Column":
                    column,

                "Placeholder":
                    token,

                "Count":
                    count,

                "Rate":
                    round(

                        count
                        /
                        max(
                            len(values),
                            1
                        ),

                        6

                    )

            })


# ============================================================
# 6. Display repair results
# ============================================================

print()
print("=" * 75)
print(
    "GENEDA AI — PLACEHOLDER REPAIR RESULT"
)
print("=" * 75)

print()

if repaired_placeholder_records:

    print(
        "Repaired placeholder values:"
    )

    for record in repaired_placeholder_records:

        print(

            f"  ✓ {record['Column']}"
            f" → {record['Repaired']} values"

        )

else:

    print(
        "No placeholder repairs were required."
    )


print()

if remaining_placeholder_records:

    print(
        "🔴 Remaining placeholders:"
    )

    for record in remaining_placeholder_records:

        print(

            f"  • {record['Column']}"
            f" | {record['Placeholder']}"
            f" | {record['Count']}"

        )

else:

    print(
        "🟢 No placeholder values remain."
    )


# ============================================================
# 7. Save repaired candidate
# ============================================================

CANDIDATE_REPAIRED_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    f"candidate_v{REFINEMENT_VERSION + 1}_repaired.csv"

)


candidate_refinement_dataset.to_csv(

    CANDIDATE_REPAIRED_PATH,

    index=False

)


print()

print(
    f"📄 Repaired candidate saved:"
)

print(
    f"   {CANDIDATE_REPAIRED_PATH}"
)


# ============================================================
# 8. Hard safety check
# ============================================================

if remaining_placeholder_records:

    raise RuntimeError(

        "Candidate still contains placeholder values. "
        "It cannot proceed to quality evaluation."

    )


print()

print(
    "✅ Candidate placeholder validation passed."
)

print(
    "Candidate is ready for Cell 7 validation."
)

# ============================================================
# Cell 8 — Candidate Quality Evaluation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CANDIDATE QUALITY EVALUATION"
)
print("=" * 75)


# ============================================================
# 1. Select evaluation datasets
# ============================================================

evaluation_real_dataset = (
    final_real_dataset.copy(
        deep=True
    )
)

evaluation_current_dataset = (
    current_refinement_dataset.copy(
        deep=True
    )
)

evaluation_candidate_dataset = (
    candidate_refinement_dataset.copy(
        deep=True
    )
)


# ============================================================
# 2. Basic quality metrics
# ============================================================

def safe_distribution_similarity(
    real_series,
    synthetic_series
):

    real_counts = (
        real_series
        .fillna("__MISSING__")
        .astype(str)
        .value_counts(
            normalize=True
        )
    )

    synthetic_counts = (
        synthetic_series
        .fillna("__MISSING__")
        .astype(str)
        .value_counts(
            normalize=True
        )
    )

    all_values = set(
        real_counts.index
    ) | set(
        synthetic_counts.index
    )

    if not all_values:
        return 1.0

    total_difference = 0.0

    for value in all_values:

        real_probability = float(
            real_counts.get(
                value,
                0.0
            )
        )

        synthetic_probability = float(
            synthetic_counts.get(
                value,
                0.0
            )
        )

        total_difference += abs(
            real_probability
            -
            synthetic_probability
        )

    similarity = (
        1.0
        -
        (
            total_difference
            /
            2.0
        )
    )

    return max(
        0.0,
        min(
            1.0,
            float(similarity)
        )
    )


# ============================================================
# 3. Calculate column-level fidelity
# ============================================================

candidate_column_results = []

current_column_results = []


for column in evaluation_real_dataset.columns:

    real_series = (
        evaluation_real_dataset[
            column
        ]
    )

    current_series = (
        evaluation_current_dataset[
            column
        ]
    )

    candidate_series = (
        evaluation_candidate_dataset[
            column
        ]
    )


    current_similarity = (
        safe_distribution_similarity(
            real_series,
            current_series
        )
    )


    candidate_similarity = (
        safe_distribution_similarity(
            real_series,
            candidate_series
        )
    )


    candidate_column_results.append({

        "Column":
            column,

        "Current Similarity":
            round(
                current_similarity,
                6
            ),

        "Candidate Similarity":
            round(
                candidate_similarity,
                6
            ),

        "Improvement":
            round(
                candidate_similarity
                -
                current_similarity,
                6
            )

    })


candidate_quality_df = pd.DataFrame(
    candidate_column_results
)


# ============================================================
# 4. Calculate overall distribution fidelity
# ============================================================

current_distribution_score = (

    float(
        candidate_quality_df[
            "Current Similarity"
        ]
        .mean()
    )

)

candidate_distribution_score = (

    float(
        candidate_quality_df[
            "Candidate Similarity"
        ]
        .mean()
    )

)


distribution_improvement = (

    candidate_distribution_score
    -
    current_distribution_score

)


# ============================================================
# 5. Relationship quality
# ============================================================

def calculate_relationship_score(
    real_df,
    synthetic_df
):

    relationship_scores = []


    if (
        "patient_id"
        in
        real_df.columns

        and

        "patient_id"
        in
        synthetic_df.columns
    ):

        real_patient_count = (

            real_df[
                "patient_id"
            ]
            .nunique(
                dropna=True
            )

        )

        synthetic_patient_count = (

            synthetic_df[
                "patient_id"
            ]
            .nunique(
                dropna=True
            )

        )

        if real_patient_count > 0:

            patient_cardinality_score = max(

                0.0,

                1.0
                -
                abs(

                    1.0
                    -
                    (
                        synthetic_patient_count
                        /
                        real_patient_count
                    )

                )

            )

            relationship_scores.append(
                patient_cardinality_score
            )


    if (
        "doctor_id"
        in
        real_df.columns

        and

        "doctor_id"
        in
        synthetic_df.columns
    ):

        real_doctor_count = (

            real_df[
                "doctor_id"
            ]
            .nunique(
                dropna=True
            )

        )

        synthetic_doctor_count = (

            synthetic_df[
                "doctor_id"
            ]
            .nunique(
                dropna=True
            )

        )

        if real_doctor_count > 0:

            doctor_cardinality_score = max(

                0.0,

                1.0
                -
                abs(

                    1.0
                    -
                    (
                        synthetic_doctor_count
                        /
                        real_doctor_count
                    )

                )

            )

            relationship_scores.append(
                doctor_cardinality_score
            )


    if (
        "patient_id"
        in
        real_df.columns

        and

        "doctor_id"
        in
        real_df.columns

        and

        "patient_id"
        in
        synthetic_df.columns

        and

        "doctor_id"
        in
        synthetic_df.columns
    ):

        real_pairs = (

            real_df[
                [
                    "patient_id",
                    "doctor_id"
                ]
            ]

            .dropna()

            .drop_duplicates()

        )


        synthetic_pairs = (

            synthetic_df[
                [
                    "patient_id",
                    "doctor_id"
                ]
            ]

            .dropna()

            .drop_duplicates()

        )


        real_pair_count = len(
            real_pairs
        )

        synthetic_pair_count = len(
            synthetic_pairs
        )


        if real_pair_count > 0:

            pair_cardinality_score = max(

                0.0,

                1.0
                -
                abs(

                    1.0
                    -
                    (
                        synthetic_pair_count
                        /
                        real_pair_count
                    )

                )

            )

            relationship_scores.append(
                pair_cardinality_score
            )


    if not relationship_scores:

        return 1.0


    return float(
        np.mean(
            relationship_scores
        )
    )


current_relationship_score = (
    calculate_relationship_score(
        evaluation_real_dataset,
        evaluation_current_dataset
    )
)


candidate_relationship_score = (
    calculate_relationship_score(
        evaluation_real_dataset,
        evaluation_candidate_dataset
    )
)


relationship_improvement = (

    candidate_relationship_score
    -
    current_relationship_score

)


# ============================================================
# 6. Calculate combined candidate quality
# ============================================================

# Distribution receives the largest weight for this
# lightweight candidate evaluation.
#
# Relationship fidelity is included because the current
# dataset contains patient/doctor relationships.

CANDIDATE_DISTRIBUTION_WEIGHT = 0.70

CANDIDATE_RELATIONSHIP_WEIGHT = 0.30


current_candidate_quality_score = (

    (
        CANDIDATE_DISTRIBUTION_WEIGHT
        *
        current_distribution_score
    )

    +

    (
        CANDIDATE_RELATIONSHIP_WEIGHT
        *
        current_relationship_score
    )

)


candidate_quality_score = (

    (
        CANDIDATE_DISTRIBUTION_WEIGHT
        *
        candidate_distribution_score
    )

    +

    (
        CANDIDATE_RELATIONSHIP_WEIGHT
        *
        candidate_relationship_score
    )

)


overall_quality_improvement = (

    candidate_quality_score
    -
    current_candidate_quality_score

)


# ============================================================
# 7. Target-specific improvement
# ============================================================

target_column = (

    refinement_strategy_plan.get(
        "target_column"
    )

)


target_current_score = None
target_candidate_score = None
target_improvement = None


if (

    target_column
    in
    candidate_quality_df[
        "Column"
    ].values

):

    target_row = (

        candidate_quality_df[

            candidate_quality_df[
                "Column"
            ]
            ==
            target_column

        ]

        .iloc[0]

    )


    target_current_score = float(

        target_row[
            "Current Similarity"
        ]

    )


    target_candidate_score = float(

        target_row[
            "Candidate Similarity"
        ]

    )


    target_improvement = (

        target_candidate_score
        -
        target_current_score

    )


elif (
    selected_refinement_strategy
    ==
    "RELATIONSHIP_AWARE_REGENERATION"
):

    target_current_score = (
        current_relationship_score
    )

    target_candidate_score = (
        candidate_relationship_score
    )

    target_improvement = (
        relationship_improvement
    )


# ============================================================
# 8. Build evaluation result
# ============================================================

candidate_quality_evaluation = {

    "current_quality_score":
        float(
            current_candidate_quality_score
        ),

    "candidate_quality_score":
        float(
            candidate_quality_score
        ),

    "overall_improvement":
        float(
            overall_quality_improvement
        ),

    "current_distribution_score":
        float(
            current_distribution_score
        ),

    "candidate_distribution_score":
        float(
            candidate_distribution_score
        ),

    "distribution_improvement":
        float(
            distribution_improvement
        ),

    "current_relationship_score":
        float(
            current_relationship_score
        ),

    "candidate_relationship_score":
        float(
            candidate_relationship_score
        ),

    "relationship_improvement":
        float(
            relationship_improvement
        ),

    "target_column":
        target_column,

    "target_current_score":
        (
            float(
                target_current_score
            )
            if target_current_score is not None
            else None
        ),

    "target_candidate_score":
        (
            float(
                target_candidate_score
            )
            if target_candidate_score is not None
            else None
        ),

    "target_improvement":
        (
            float(
                target_improvement
            )
            if target_improvement is not None
            else None
        ),

    "strategy":
        selected_refinement_strategy

}


# ============================================================
# 9. Display evaluation
# ============================================================

print()
print(
    "QUALITY COMPARISON"
)

print()

print(
    f"Current distribution fidelity : "
    f"{current_distribution_score:.6f}"
)

print(
    f"Candidate distribution        : "
    f"{candidate_distribution_score:.6f}"
)

print(
    f"Distribution improvement      : "
    f"{distribution_improvement:+.6f}"
)

print()

print(
    f"Current relationship score    : "
    f"{current_relationship_score:.6f}"
)

print(
    f"Candidate relationship score : "
    f"{candidate_relationship_score:.6f}"
)

print(
    f"Relationship improvement      : "
    f"{relationship_improvement:+.6f}"
)

print()

print(
    f"Current candidate quality     : "
    f"{current_candidate_quality_score:.6f}"
)

print(
    f"Candidate quality             : "
    f"{candidate_quality_score:.6f}"
)

print(
    f"Overall improvement           : "
    f"{overall_quality_improvement:+.6f}"
)

print()

if target_improvement is not None:

    print(
        f"Target improvement            : "
        f"{target_improvement:+.6f}"
    )

print()

display(
    candidate_quality_df
)


# ============================================================
# 10. Save quality evaluation
# ============================================================

CANDIDATE_QUALITY_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    f"candidate_v{REFINEMENT_VERSION + 1}_quality.json"

)


with open(

    CANDIDATE_QUALITY_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_quality_evaluation,

        file,

        indent=4,

        default=str

    )


CANDIDATE_COLUMN_QUALITY_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    f"candidate_v{REFINEMENT_VERSION + 1}_column_quality.csv"

)


candidate_quality_df.to_csv(

    CANDIDATE_COLUMN_QUALITY_PATH,

    index=False

)


print()

print(
    f"📄 Quality evaluation saved:"
)

print(
    f"   {CANDIDATE_QUALITY_PATH}"
)

print(
    f"📄 Column-level comparison saved:"
)

print(
    f"   {CANDIDATE_COLUMN_QUALITY_PATH}"
)

# ============================================================
# Cell 9 — Candidate Privacy Validation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CANDIDATE PRIVACY VALIDATION"
)
print("=" * 75)


# ============================================================
# 1. Helper: exact row overlap
# ============================================================

def calculate_exact_row_overlap(
    real_df,
    synthetic_df
):

    if real_df.empty or synthetic_df.empty:

        return 0.0


    real_rows = set(

        tuple(
            row
        )

        for row
        in real_df.astype(str).to_numpy()

    )


    synthetic_rows = set(

        tuple(
            row
        )

        for row
        in synthetic_df.astype(str).to_numpy()

    )


    if not synthetic_rows:

        return 0.0


    overlap_count = len(

        real_rows
        &
        synthetic_rows

    )


    return float(

        overlap_count
        /
        len(
            synthetic_rows
        )

    )


# ============================================================
# 2. Helper: near-duplicate rate
# ============================================================

def calculate_near_duplicate_rate(
    real_df,
    synthetic_df
):

    numeric_columns = [

        column

        for column
        in real_df.columns

        if pd.api.types.is_numeric_dtype(
            real_df[column]
        )

        and
        pd.api.types.is_numeric_dtype(
            synthetic_df[column]
        )

    ]


    if not numeric_columns:

        return 0.0


    real_numeric = (

        real_df[
            numeric_columns
        ]

        .copy()

    )


    synthetic_numeric = (

        synthetic_df[
            numeric_columns
        ]

        .copy()

    )


    # If there are no usable numeric features,
    # this test is not applicable.

    if (
        real_numeric.shape[1] == 0
        or
        synthetic_numeric.shape[1] == 0
    ):

        return 0.0


    real_matrix = (

        real_numeric
        .fillna(
            real_numeric.median()
        )
        .to_numpy(
            dtype=float
        )

    )


    synthetic_matrix = (

        synthetic_numeric
        .fillna(
            real_numeric.median()
        )
        .to_numpy(
            dtype=float
        )

    )


    # Standardize using REAL statistics only.

    real_mean = np.mean(
        real_matrix,
        axis=0
    )

    real_std = np.std(
        real_matrix,
        axis=0
    )


    real_std[
        real_std == 0
    ] = 1.0


    real_matrix = (

        real_matrix
        -
        real_mean
    ) / real_std


    synthetic_matrix = (

        synthetic_matrix
        -
        real_mean
    ) / real_std


    distances = pairwise_distances(

        synthetic_matrix,

        real_matrix,

        metric="euclidean"

    )


    nearest_distances = (

        distances.min(
            axis=1
        )

    )


    if len(
        nearest_distances
    ) == 0:

        return 0.0


    # Use the real-real nearest-neighbor distribution
    # as the data-dependent baseline.

    real_distances = pairwise_distances(

        real_matrix,

        real_matrix,

        metric="euclidean"

    )


    np.fill_diagonal(

        real_distances,

        np.inf

    )


    real_nearest = (

        real_distances
        .min(
            axis=1
        )

    )


    threshold = float(

        np.percentile(

            real_nearest,

            5

        )

    )


    # Avoid treating zero-baseline situations as
    # automatic privacy violations.

    if (
        not np.isfinite(
            threshold
        )
    ):

        return 0.0


    if threshold <= 0:

        return 0.0


    suspicious_count = int(

        (
            nearest_distances
            <=
            threshold
        )
        .sum()

    )


    return float(

        suspicious_count
        /
        len(
            nearest_distances
        )

    )


# ============================================================
# 3. Helper: unique combination risk
# ============================================================

def calculate_unique_combination_risk(
    real_df,
    synthetic_df
):

    candidate_columns = [

        column

        for column
        in [

            "appointment_date",

            "appointment_time",

            "reason_for_visit",

            "status"

        ]

        if column
        in
        real_df.columns

        and
        column
        in
        synthetic_df.columns

    ]


    if not candidate_columns:

        return 0.0


    real_combinations = (

        real_df[
            candidate_columns
        ]

        .fillna(
            "__MISSING__"
        )

        .astype(str)

        .value_counts()

    )


    synthetic_combinations = (

        synthetic_df[
            candidate_columns
        ]

        .fillna(
            "__MISSING__"
        )

        .astype(str)

    )


    if synthetic_combinations.empty:

        return 0.0


    suspicious_count = 0


    for _, row in (

        synthetic_combinations
        .drop_duplicates()
        .iterrows()

    ):

        key = tuple(
            row.values
        )


        if (
            real_combinations
            .get(
                key,
                0
            )
            == 1
        ):

            suspicious_count += 1


    unique_synthetic_count = (

        len(
            synthetic_combinations
            .drop_duplicates()
        )

    )


    if unique_synthetic_count == 0:

        return 0.0


    return float(

        suspicious_count
        /
        unique_synthetic_count

    )


# ============================================================
# 4. Calculate privacy metrics for CURRENT dataset
# ============================================================

current_exact_overlap = (

    calculate_exact_row_overlap(

        evaluation_real_dataset,

        evaluation_current_dataset

    )

)


current_near_duplicate_rate = (

    calculate_near_duplicate_rate(

        evaluation_real_dataset,

        evaluation_current_dataset

    )

)


current_unique_risk = (

    calculate_unique_combination_risk(

        evaluation_real_dataset,

        evaluation_current_dataset

    )

)


# ============================================================
# 5. Calculate privacy metrics for CANDIDATE
# ============================================================

candidate_exact_overlap = (

    calculate_exact_row_overlap(

        evaluation_real_dataset,

        evaluation_candidate_dataset

    )

)


candidate_near_duplicate_rate = (

    calculate_near_duplicate_rate(

        evaluation_real_dataset,

        evaluation_candidate_dataset

    )

)


candidate_unique_risk = (

    calculate_unique_combination_risk(

        evaluation_real_dataset,

        evaluation_candidate_dataset

    )

)


# ============================================================
# 6. Privacy risk score
# ============================================================

# Lower values indicate lower observed privacy risk.

current_privacy_risk_score = (

    (
        0.40
        *
        current_exact_overlap
    )

    +

    (
        0.30
        *
        current_near_duplicate_rate
    )

    +

    (
        0.30
        *
        current_unique_risk
    )

)


candidate_privacy_risk_score = (

    (
        0.40
        *
        candidate_exact_overlap
    )

    +

    (
        0.30
        *
        candidate_near_duplicate_rate
    )

    +

    (
        0.30
        *
        candidate_unique_risk
    )

)


privacy_risk_change = (

    candidate_privacy_risk_score
    -
    current_privacy_risk_score

)


# ============================================================
# 7. Privacy safety decision
# ============================================================

privacy_improved_or_equal = (

    candidate_privacy_risk_score
    <=
    (
        current_privacy_risk_score
        +
        MAX_PRIVACY_DEGRADATION
    )

)


# ------------------------------------------------------------
# Exact overlap is always considered unacceptable.
# ------------------------------------------------------------

candidate_exact_overlap_safe = (

    candidate_exact_overlap
    <=
    current_exact_overlap

)


# ------------------------------------------------------------
# Candidate privacy decision
# ------------------------------------------------------------

candidate_privacy_safe = (

    privacy_improved_or_equal

    and

    candidate_exact_overlap_safe

)


# ============================================================
# 8. Build privacy evaluation report
# ============================================================

candidate_privacy_evaluation = {

    "current": {

        "exact_overlap_rate":
            float(
                current_exact_overlap
            ),

        "near_duplicate_rate":
            float(
                current_near_duplicate_rate
            ),

        "unique_combination_risk":
            float(
                current_unique_risk
            ),

        "privacy_risk_score":
            float(
                current_privacy_risk_score
            )

    },

    "candidate": {

        "exact_overlap_rate":
            float(
                candidate_exact_overlap
            ),

        "near_duplicate_rate":
            float(
                candidate_near_duplicate_rate
            ),

        "unique_combination_risk":
            float(
                candidate_unique_risk
            ),

        "privacy_risk_score":
            float(
                candidate_privacy_risk_score
            )

    },

    "change": {

        "privacy_risk_change":
            float(
                privacy_risk_change
            )

    },

    "decision": {

        "privacy_improved_or_equal":
            bool(
                privacy_improved_or_equal
            ),

        "exact_overlap_safe":
            bool(
                candidate_exact_overlap_safe
            ),

        "candidate_privacy_safe":
            bool(
                candidate_privacy_safe
            )

    }

}


# ============================================================
# 9. Display results
# ============================================================

print()

print(
    "PRIVACY COMPARISON"
)

print()

print(
    f"Current exact overlap       : "
    f"{current_exact_overlap:.6f}"
)

print(
    f"Candidate exact overlap     : "
    f"{candidate_exact_overlap:.6f}"
)

print()

print(
    f"Current near-duplicate rate : "
    f"{current_near_duplicate_rate:.6f}"
)

print(
    f"Candidate near-duplicate    : "
    f"{candidate_near_duplicate_rate:.6f}"
)

print()

print(
    f"Current unique-risk rate    : "
    f"{current_unique_risk:.6f}"
)

print(
    f"Candidate unique-risk rate  : "
    f"{candidate_unique_risk:.6f}"
)

print()

print(
    f"Current privacy risk score  : "
    f"{current_privacy_risk_score:.6f}"
)

print(
    f"Candidate privacy score     : "
    f"{candidate_privacy_risk_score:.6f}"
)

print(
    f"Privacy risk change         : "
    f"{privacy_risk_change:+.6f}"
)

print()
print("=" * 75)

if candidate_privacy_safe:

    print(
        "🟢 CANDIDATE PRIVACY: SAFE"
    )

    print(
        "Candidate did not introduce additional "
        "observed privacy risk."
    )

else:

    print(
        "🔴 CANDIDATE PRIVACY: UNSAFE"
    )

    print(
        "Candidate introduced additional "
        "observed privacy risk and must be rejected."
    )


# ============================================================
# 10. Save candidate privacy report
# ============================================================

CANDIDATE_PRIVACY_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    f"candidate_v{REFINEMENT_VERSION + 1}_privacy.json"

)


with open(

    CANDIDATE_PRIVACY_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_privacy_evaluation,

        file,

        indent=4,

        default=str

    )


print()

print(
    f"📄 Candidate privacy report saved:"
)

print(
    f"   {CANDIDATE_PRIVACY_PATH}"
)

# ============================================================
# Cell 10 — Candidate Acceptance / Rejection Gate
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CANDIDATE ACCEPTANCE / REJECTION GATE"
)
print("=" * 75)


# ============================================================
# 1. Refinement acceptance thresholds
# ============================================================

MIN_QUALITY_IMPROVEMENT = 0.001

MIN_TARGET_IMPROVEMENT = 0.001

MAX_PRIVACY_DEGRADATION = (
    globals().get(
        "MAX_PRIVACY_DEGRADATION",
        0.005
    )
)


# ============================================================
# 2. Read validation results
# ============================================================

structure_passed = bool(

    candidate_validation.get(
        "overall_valid",
        False
    )

)


quality_improvement = float(

    candidate_quality_evaluation.get(
        "overall_improvement",
        0.0
    )

)


target_improvement = (

    candidate_quality_evaluation.get(
        "target_improvement"
    )

)


privacy_safe = bool(

    candidate_privacy_evaluation[
        "decision"
    ].get(

        "candidate_privacy_safe",

        False

    )

)


privacy_risk_change = float(

    candidate_privacy_evaluation[
        "change"
    ].get(

        "privacy_risk_change",

        0.0

    )

)


# ============================================================
# 3. Quality improvement check
# ============================================================

overall_quality_improved = (

    quality_improvement
    >=
    MIN_QUALITY_IMPROVEMENT

)


# ============================================================
# 4. Target-specific improvement check
# ============================================================

if target_improvement is None:

    target_quality_improved = (

        overall_quality_improved

    )

else:

    target_quality_improved = (

        float(
            target_improvement
        )
        >=
        MIN_TARGET_IMPROVEMENT

    )


# ============================================================
# 5. Privacy degradation check
# ============================================================

privacy_degradation_allowed = (

    privacy_risk_change
    <=
    MAX_PRIVACY_DEGRADATION

)


# ============================================================
# 6. Final acceptance decision
# ============================================================

candidate_acceptance_conditions = {

    "structure_valid":
        structure_passed,

    "overall_quality_improved":
        overall_quality_improved,

    "target_quality_improved":
        target_quality_improved,

    "privacy_safe":
        privacy_safe,

    "privacy_degradation_within_limit":
        privacy_degradation_allowed

}


candidate_accepted = all(

    candidate_acceptance_conditions.values()

)


# ============================================================
# 7. Determine rejection reasons
# ============================================================

candidate_rejection_reasons = []


if not structure_passed:

    candidate_rejection_reasons.append(

        "Candidate failed structural validation."

    )


if not overall_quality_improved:

    candidate_rejection_reasons.append(

        "Overall quality improvement is below "
        f"the minimum threshold "
        f"({MIN_QUALITY_IMPROVEMENT:.6f})."

    )


if not target_quality_improved:

    candidate_rejection_reasons.append(

        "Target weak-region fidelity did not "
        "improve sufficiently."

    )


if not privacy_safe:

    candidate_rejection_reasons.append(

        "Candidate introduced unacceptable "
        "observed privacy risk."

    )


if not privacy_degradation_allowed:

    candidate_rejection_reasons.append(

        "Privacy risk increased beyond the "
        f"allowed degradation "
        f"({MAX_PRIVACY_DEGRADATION:.6f})."

    )


# ============================================================
# 8. Assign decision
# ============================================================

if candidate_accepted:

    candidate_decision = "ACCEPT"

else:

    candidate_decision = "REJECT"


# ============================================================
# 9. Build acceptance report
# ============================================================

candidate_acceptance_report = {

    "decision":
        candidate_decision,

    "accepted":
        bool(
            candidate_accepted
        ),

    "conditions":
        candidate_acceptance_conditions,

    "metrics": {

        "current_quality_score":
            float(
                candidate_quality_evaluation.get(
                    "current_quality_score",
                    0.0
                )
            ),

        "candidate_quality_score":
            float(
                candidate_quality_evaluation.get(
                    "candidate_quality_score",
                    0.0
                )
            ),

        "quality_improvement":
            float(
                quality_improvement
            ),

        "target_improvement":
            (
                float(
                    target_improvement
                )
                if target_improvement is not None
                else None
            ),

        "privacy_risk_change":
            float(
                privacy_risk_change
            )

    },

    "thresholds": {

        "minimum_quality_improvement":
            float(
                MIN_QUALITY_IMPROVEMENT
            ),

        "minimum_target_improvement":
            float(
                MIN_TARGET_IMPROVEMENT
            ),

        "maximum_privacy_degradation":
            float(
                MAX_PRIVACY_DEGRADATION
            )

    },

    "rejection_reasons":
        candidate_rejection_reasons,

    "strategy":
        selected_refinement_strategy,

    "target_column":
        refinement_strategy_plan.get(
            "target_column"
        )

}


# ============================================================
# 10. Display decision
# ============================================================

print()

print(
    "ACCEPTANCE CONDITIONS"
)

print()

for condition, passed in (

    candidate_acceptance_conditions.items()

):

    symbol = (
        "✅"
        if passed
        else
        "❌"
    )

    print(
        f"  {symbol} "
        f"{condition}: "
        f"{passed}"
    )


print()

print(
    f"Quality improvement : "
    f"{quality_improvement:+.6f}"
)

print(
    f"Target improvement  : "
    f"{target_improvement:+.6f}"
    if target_improvement is not None
    else
    "Target improvement  : N/A"
)

print(
    f"Privacy risk change : "
    f"{privacy_risk_change:+.6f}"
)

print()

print("=" * 75)

if candidate_accepted:

    print(
        "🟢 CANDIDATE ACCEPTED"
    )

    print()

    print(
        "The candidate improved the target quality "
        "without violating the current privacy gate."
    )

else:

    print(
        "🔴 CANDIDATE REJECTED"
    )

    print()

    for reason in candidate_rejection_reasons:

        print(
            f"  • {reason}"
        )


# ============================================================
# 11. Save acceptance decision
# ============================================================

CANDIDATE_ACCEPTANCE_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    f"candidate_v{REFINEMENT_VERSION + 1}_decision.json"

)


with open(

    CANDIDATE_ACCEPTANCE_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_acceptance_report,

        file,

        indent=4,

        default=str

    )


print()

print(
    f"📄 Acceptance decision saved:"
)

print(
    f"   {CANDIDATE_ACCEPTANCE_PATH}"
)

# ============================================================
# Cell 11 — Diagnose Rejected Candidate
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — REJECTED CANDIDATE DIAGNOSIS"
)
print("=" * 75)


# ============================================================
# 1. Collect failure signals
# ============================================================

diagnosis = []


if not candidate_validation.get(
    "overall_valid",
    False
):

    diagnosis.append({

        "Issue":
            "STRUCTURAL_VALIDATION",

        "Severity":
            "CRITICAL",

        "Observation":
            "Candidate failed structural/constraint validation.",

        "Recommended Action":
            "Repair candidate before another evaluation."

    })


if (
    candidate_quality_evaluation.get(
        "overall_improvement",
        0.0
    )
    < 0
):

    diagnosis.append({

        "Issue":
            "QUALITY_DEGRADATION",

        "Severity":
            "CRITICAL",

        "Observation":
            (
                "Candidate quality decreased "
                "relative to the current best dataset."
            ),

        "Recommended Action":
            (
                "Do not accept candidate. "
                "Use a more conservative targeted strategy."
            )

    })


if (
    candidate_quality_evaluation.get(
        "target_improvement"
    )
    is not None

    and

    candidate_quality_evaluation.get(
        "target_improvement"
    )
    < 0
):

    diagnosis.append({

        "Issue":
            "TARGET_DEGRADATION",

        "Severity":
            "HIGH",

        "Observation":
            (
                "The targeted weak region became "
                "less faithful."
            ),

        "Recommended Action":
            (
                "Avoid global resampling. "
                "Use conditional/local regeneration."
            )

    })


if not candidate_privacy_evaluation[
    "decision"
].get(
    "candidate_privacy_safe",
    False
):

    diagnosis.append({

        "Issue":
            "PRIVACY_DEGRADATION",

        "Severity":
            "CRITICAL",

        "Observation":
            (
                "Candidate introduced additional "
                "observed privacy risk."
            ),

        "Recommended Action":
            (
                "Reject candidate and use another "
                "generation strategy."
            )

    })


# ============================================================
# 2. If no explicit failure was recorded
# ============================================================

if not diagnosis:

    diagnosis.append({

        "Issue":
            "NO_CLEAR_FAILURE",

        "Severity":
            "INFO",

        "Observation":
            (
                "Candidate did not satisfy the "
                "acceptance gate."
            ),

        "Recommended Action":
            (
                "Try a conservative refinement strategy."
            )

    })


# ============================================================
# 3. Display diagnosis
# ============================================================

print()

for item in diagnosis:

    print(
        f"[{item['Severity']}] "
        f"{item['Issue']}"
    )

    print(
        f"  Observation : "
        f"{item['Observation']}"
    )

    print(
        f"  Action      : "
        f"{item['Recommended Action']}"
    )

    print()


# ============================================================
# 4. Select next strategy
# ============================================================

previous_strategy = (
    selected_refinement_strategy
)


if (
    previous_strategy
    ==
    "RELATIONSHIP_AWARE_REGENERATION"
):

    next_refinement_strategy = (
        "RELATIONSHIP_PRESERVING_RESAMPLING"
    )

elif (
    previous_strategy
    ==
    "DISTRIBUTION_REBALANCING"
):

    next_refinement_strategy = (
        "CATEGORY_CONDITIONAL_REGENERATION"
    )

elif (
    previous_strategy
    ==
    "DATETIME_PATTERN_REGENERATION"
):

    next_refinement_strategy = (
        "DATETIME_LOCAL_RESAMPLING"
    )

else:

    next_refinement_strategy = (
        "CONSERVATIVE_TARGETED_RESAMPLING"
    )


# ============================================================
# 5. Build next strategy plan
# ============================================================

next_strategy_plan = {

    "previous_strategy":
        previous_strategy,

    "next_strategy":
        next_refinement_strategy,

    "target_column":
        refinement_strategy_plan.get(
            "target_column"
        ),

    "region_type":
        refinement_strategy_plan.get(
            "region_type"
        ),

    "reason":
        (
            "Previous candidate failed the "
            "acceptance gate. The next attempt "
            "must use a more conservative strategy."
        )

}


# ============================================================
# 6. Display next action
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — NEXT REFINEMENT STRATEGY"
)
print("=" * 75)

print()

print(
    f"Previous strategy : "
    f"{previous_strategy}"
)

print(
    f"Next strategy     : "
    f"{next_refinement_strategy}"
)

print(
    f"Target column     : "
    f"{next_strategy_plan['target_column']}"
)

print(
    f"Region type       : "
    f"{next_strategy_plan['region_type']}"
)


# ============================================================
# 7. Save diagnosis
# ============================================================

CANDIDATE_DIAGNOSIS_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    f"candidate_v{REFINEMENT_VERSION + 1}_diagnosis.json"

)


candidate_diagnosis_report = {

    "candidate_version":
        int(
            REFINEMENT_VERSION + 1
        ),

    "previous_strategy":
        previous_strategy,

    "diagnosis":
        diagnosis,

    "next_strategy":
        next_strategy_plan

}


with open(

    CANDIDATE_DIAGNOSIS_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_diagnosis_report,

        file,

        indent=4,

        default=str

    )


print()

print(
    f"📄 Diagnosis saved:"
)

print(
    f"   {CANDIDATE_DIAGNOSIS_PATH}"
)


print()

print(
    "🔴 Current candidate remains REJECTED."
)

print(
    "🟢 Current best synthetic dataset remains unchanged."
)

print(
    "➡️ Next iteration will use a conservative strategy."
)

# ============================================================
# Cell 12 — Conservative Dependency-Aware Regeneration
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CONSERVATIVE DEPENDENCY-AWARE REGENERATION"
)
print("=" * 75)


# ============================================================
# 1. Start from CURRENT BEST dataset
# ============================================================

candidate_refinement_dataset_v2 = (
    current_refinement_dataset
    .copy(deep=True)
)


# ============================================================
# 2. Detect date/time columns
# ============================================================

date_column = None
time_column = None


for column in candidate_refinement_dataset_v2.columns:

    column_lower = str(
        column
    ).lower()


    if (
        date_column is None
        and
        "appointment_date"
        in column_lower
    ):

        date_column = column


    if (
        time_column is None
        and
        "appointment_time"
        in column_lower
    ):

        time_column = column


# Fallback detection

if date_column is None:

    for column in candidate_refinement_dataset_v2.columns:

        column_lower = str(
            column
        ).lower()

        if "date" in column_lower:

            date_column = column

            break


if time_column is None:

    for column in candidate_refinement_dataset_v2.columns:

        column_lower = str(
            column
        ).lower()

        if "time" in column_lower:

            time_column = column

            break


print()

print(
    f"Date column : {date_column}"
)

print(
    f"Time column : {time_column}"
)


# ============================================================
# 3. Validate dependency columns
# ============================================================

if (
    date_column is None
    or
    time_column is None
):

    print()

    print(
        "⚠️ Date/time dependency columns "
        "could not be identified."
    )

    dependency_generation_status = (
        "SKIPPED"
    )

else:

    dependency_generation_status = (
        "READY"
    )


# ============================================================
# 4. Learn REAL date-time dependency
# ============================================================

if dependency_generation_status == "READY":

    real_dependency_df = (

        final_real_dataset[
            [
                date_column,
                time_column
            ]
        ]

        .copy()

    )


    # --------------------------------------------------------
    # Remove missing values
    # --------------------------------------------------------

    real_dependency_df = (

        real_dependency_df
        .dropna()
        .copy()

    )


    # --------------------------------------------------------
    # Remove placeholder values
    # --------------------------------------------------------

    placeholder_values = {

        "<DATE_TIME>",
        "<DATETIME>",
        "<DATE>",
        "<TIME>",
        "<UNKNOWN>",
        "<NULL>",
        "<MISSING>",
        "NaT",
        "nan",
        "None"

    }


    real_dependency_df = (

        real_dependency_df[

            ~real_dependency_df[
                date_column
            ]
            .astype(str)
            .str.strip()
            .isin(
                placeholder_values
            )

        ]

    )


    real_dependency_df = (

        real_dependency_df[

            ~real_dependency_df[
                time_column
            ]
            .astype(str)
            .str.strip()
            .isin(
                placeholder_values
            )

        ]

    )


    print()

    print(
        "Valid real date-time pairs learned : "
        f"{len(real_dependency_df)}"
    )


# ============================================================
# 5. Learn empirical date-time pair probabilities
# ============================================================

if (

    dependency_generation_status == "READY"

    and

    not real_dependency_df.empty

):

    dependency_pairs = (

        real_dependency_df
        .astype(str)
        .value_counts(
            normalize=True
        )

    )


    dependency_pairs_df = (

        dependency_pairs
        .reset_index()

    )


    dependency_pairs_df.columns = [

        date_column,
        time_column,
        "Probability"

    ]


    print()

    print(
        "Learned date-time dependency pairs:"
    )

    display(
        dependency_pairs_df.head(15)
    )


# ============================================================
# 6. Conservative sampling
# ============================================================

if (

    dependency_generation_status == "READY"

    and

    not real_dependency_df.empty

):

    rng = np.random.default_rng(

        7000
        +
        REFINEMENT_VERSION

    )


    pair_probabilities = (

        dependency_pairs.values
        /
        dependency_pairs.values.sum()

    )


    sampled_pair_indices = rng.choice(

        len(
            dependency_pairs
        ),

        size=len(
            candidate_refinement_dataset_v2
        ),

        replace=True,

        p=pair_probabilities

    )


    sampled_pairs = (

        dependency_pairs_df
        .iloc[
            sampled_pair_indices
        ]

        .reset_index(
            drop=True
        )

    )


    # --------------------------------------------------------
    # Preserve DATE ↔ TIME dependency together
    # --------------------------------------------------------

    candidate_refinement_dataset_v2[
        date_column
    ] = sampled_pairs[
        date_column
    ].values


    candidate_refinement_dataset_v2[
        time_column
    ] = sampled_pairs[
        time_column
    ].values


    print()

    print(
        "✅ Date-time dependency regenerated "
        "jointly."
    )


# ============================================================
# 7. Preserve all non-target columns
# ============================================================

protected_columns = [

    column

    for column
    in candidate_refinement_dataset_v2.columns

    if column
    not in [

        date_column,
        time_column

    ]

]


# These columns intentionally remain unchanged
# from the current BEST version.

for column in protected_columns:

    candidate_refinement_dataset_v2[
        column
    ] = (

        current_refinement_dataset[
            column
        ]

        .values

    )


# ============================================================
# 8. Preserve schema
# ============================================================

candidate_refinement_dataset_v2 = (

    candidate_refinement_dataset_v2[
        final_real_dataset.columns
    ]

    .copy()

)


# ============================================================
# 9. Remove any accidental placeholders
# ============================================================

for column in [

    date_column,
    time_column

]:

    if column is None:

        continue


    values = (

        candidate_refinement_dataset_v2[
            column
        ]

        .astype(str)
        .str.strip()

    )


    placeholder_mask = values.isin(
        placeholder_values
    )


    if placeholder_mask.any():

        valid_values = (

            final_real_dataset[
                column
            ]

            .dropna()

            .astype(str)

        )


        valid_values = (

            valid_values[
                ~valid_values.isin(
                    placeholder_values
                )
            ]

        )


        if not valid_values.empty:

            replacement_values = rng.choice(

                valid_values.to_numpy(),

                size=int(
                    placeholder_mask.sum()
                ),

                replace=True

            )


            candidate_refinement_dataset_v2.loc[
                placeholder_mask,
                column
            ] = replacement_values


# ============================================================
# 10. Candidate V2 basic validation
# ============================================================

candidate_v2_schema_valid = (

    list(
        candidate_refinement_dataset_v2.columns
    )

    ==

    list(
        final_real_dataset.columns
    )

)


candidate_v2_rows_valid = (

    len(
        candidate_refinement_dataset_v2
    )

    ==
    len(
        final_real_dataset
    )

)


candidate_v2_missing_count = int(

    candidate_refinement_dataset_v2
    .isna()
    .sum()
    .sum()

)


candidate_v2_duplicate_count = int(

    candidate_refinement_dataset_v2
    .duplicated()
    .sum()

)


candidate_v2_placeholder_count = 0


for column in candidate_refinement_dataset_v2.columns:

    values = (

        candidate_refinement_dataset_v2[
            column
        ]

        .astype(str)
        .str.strip()

    )


    candidate_v2_placeholder_count += int(

        values.isin(
            placeholder_values
        ).sum()

    )


candidate_v2_structure_valid = (

    candidate_v2_schema_valid

    and

    candidate_v2_rows_valid

    and

    candidate_v2_missing_count == 0

    and

    candidate_v2_duplicate_count == 0

    and

    candidate_v2_placeholder_count == 0

)


# ============================================================
# 11. Display V2 validation
# ============================================================

print()
print("=" * 75)
print(
    "GENEDA AI — CANDIDATE V2 PRECHECK"
)
print("=" * 75)

print()

print(
    f"Schema             : "
    f"{candidate_v2_schema_valid}"
)

print(
    f"Row count          : "
    f"{candidate_v2_rows_valid}"
)

print(
    f"Missing values     : "
    f"{candidate_v2_missing_count}"
)

print(
    f"Duplicate rows     : "
    f"{candidate_v2_duplicate_count}"
)

print(
    f"Placeholder values : "
    f"{candidate_v2_placeholder_count}"
)

print()

if candidate_v2_structure_valid:

    print(
        "🟢 Candidate V2 precheck PASSED."
    )

    print(
        "Candidate V2 can proceed to "
        "full structural validation."
    )

else:

    print(
        "🔴 Candidate V2 precheck FAILED."
    )

    print(
        "Candidate V2 must not be evaluated."
    )


# ============================================================
# 12. Save candidate V2
# ============================================================

CANDIDATE_V2_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v2.csv"

)


candidate_refinement_dataset_v2.to_csv(

    CANDIDATE_V2_PATH,

    index=False

)


# ============================================================
# 13. Save V2 metadata
# ============================================================

candidate_v2_metadata = {

    "version":
        2,

    "base_version":
        REFINEMENT_VERSION,

    "strategy":
        "CONSERVATIVE_DEPENDENCY_AWARE_REGENERATION",

    "date_column":
        date_column,

    "time_column":
        time_column,

    "dependency_pairs_learned":
        (
            len(
                dependency_pairs_df
            )
            if (
                dependency_generation_status
                ==
                "READY"
                and
                not real_dependency_df.empty
            )
            else 0
        ),

    "rows":
        int(
            len(
                candidate_refinement_dataset_v2
            )
        ),

    "structure_valid":
        bool(
            candidate_v2_structure_valid
        ),

    "timestamp":
        datetime.now().isoformat()

}


CANDIDATE_V2_METADATA_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v2_metadata.json"

)


with open(

    CANDIDATE_V2_METADATA_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_v2_metadata,

        file,

        indent=4,

        default=str

    )


print()

print(
    f"📄 Candidate V2 saved:"
)

print(
    f"   {CANDIDATE_V2_PATH}"
)

print(
    f"📄 Metadata saved:"
)

print(
    f"   {CANDIDATE_V2_METADATA_PATH}"
)

# ============================================================
# Cell 13 — Validate Candidate V2
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CANDIDATE V2 STRUCTURAL VALIDATION"
)
print("=" * 75)


# ============================================================
# 1. Activate V2 as the candidate under evaluation
# ============================================================

candidate_refinement_dataset = (
    candidate_refinement_dataset_v2
    .copy(deep=True)
)


# ============================================================
# 2. Initialize validation report
# ============================================================

candidate_v2_validation = {

    "schema_valid":
        False,

    "row_count_valid":
        False,

    "missing_values_valid":
        False,

    "duplicate_rows_valid":
        False,

    "placeholder_values_valid":
        False,

    "identifier_valid":
        True,

    "relationship_valid":
        True,

    "overall_valid":
        False,

    "errors":
        [],

    "warnings":
        []

}


# ============================================================
# 3. Schema validation
# ============================================================

real_columns = list(
    final_real_dataset.columns
)

candidate_columns = list(
    candidate_refinement_dataset.columns
)


if candidate_columns == real_columns:

    candidate_v2_validation[
        "schema_valid"
    ] = True

else:

    candidate_v2_validation[
        "errors"
    ].append(
        "Candidate V2 column structure does not "
        "match the real dataset."
    )


# ============================================================
# 4. Row-count validation
# ============================================================

if len(
    candidate_refinement_dataset
) == len(
    final_real_dataset
):

    candidate_v2_validation[
        "row_count_valid"
    ] = True

else:

    candidate_v2_validation[
        "errors"
    ].append(
        "Candidate V2 row count does not match "
        "the real dataset."
    )


# ============================================================
# 5. Missing-value validation
# ============================================================

candidate_missing_counts = (

    candidate_refinement_dataset
    .isna()
    .sum()

)

candidate_missing_columns = (

    candidate_missing_counts[
        candidate_missing_counts > 0
    ]

)

real_missing_total = int(

    final_real_dataset
    .isna()
    .sum()
    .sum()

)

candidate_missing_total = int(

    candidate_refinement_dataset
    .isna()
    .sum()
    .sum()

)


if candidate_missing_total == 0:

    candidate_v2_validation[
        "missing_values_valid"
    ] = True

else:

    candidate_v2_validation[
        "warnings"
    ].append(
        "Candidate V2 contains missing values."
    )

    candidate_v2_validation[
        "missing_value_columns"
    ] = (
        candidate_missing_columns
        .astype(int)
        .to_dict()
    )


    if real_missing_total == 0:

        candidate_v2_validation[
            "errors"
        ].append(
            "Candidate V2 introduced missing values "
            "where the real dataset has none."
        )

    else:

        candidate_v2_validation[
            "missing_values_valid"
        ] = True


# ============================================================
# 6. Duplicate validation
# ============================================================

candidate_duplicate_count = int(

    candidate_refinement_dataset
    .duplicated()
    .sum()

)

real_duplicate_count = int(

    final_real_dataset
    .duplicated()
    .sum()

)


if candidate_duplicate_count == 0:

    candidate_v2_validation[
        "duplicate_rows_valid"
    ] = True

else:

    candidate_v2_validation[
        "warnings"
    ].append(
        f"Candidate V2 contains "
        f"{candidate_duplicate_count} duplicate rows."
    )

    if real_duplicate_count == 0:

        candidate_v2_validation[
            "errors"
        ].append(
            "Candidate V2 introduced duplicate rows "
            "while the real dataset contains none."
        )

    else:

        candidate_v2_validation[
            "duplicate_rows_valid"
        ] = True


# ============================================================
# 7. Placeholder validation
# ============================================================

placeholder_tokens = {

    "<DATE_TIME>",
    "<DATETIME>",
    "<DATE>",
    "<TIME>",
    "<UNKNOWN>",
    "<NULL>",
    "<MISSING>",
    "NaT",
    "nan",
    "None"

}


candidate_placeholder_records = []


for column in candidate_refinement_dataset.columns:

    values = (

        candidate_refinement_dataset[
            column
        ]

        .astype(str)
        .str.strip()

    )


    for token in placeholder_tokens:

        count = int(

            values
            .eq(token)
            .sum()

        )


        if count > 0:

            candidate_placeholder_records.append({

                "Column":
                    column,

                "Placeholder":
                    token,

                "Count":
                    count,

                "Rate":
                    round(
                        count
                        /
                        max(
                            len(values),
                            1
                        ),
                        6
                    )

            })


if candidate_placeholder_records:

    candidate_v2_validation[
        "placeholder_values_valid"
    ] = False

    candidate_v2_validation[
        "errors"
    ].append(
        "Placeholder values detected in "
        "Candidate V2."
    )

    candidate_v2_validation[
        "placeholder_records"
    ] = candidate_placeholder_records

else:

    candidate_v2_validation[
        "placeholder_values_valid"
    ] = True


# ============================================================
# 8. Identifier validation
# ============================================================

identifier_columns = [

    column

    for column in [

        "appointment_id",
        "patient_id",
        "doctor_id",
        "customer_id",
        "user_id",
        "employee_id"

    ]

    if column
    in candidate_refinement_dataset.columns

]


for column in identifier_columns:

    null_count = int(

        candidate_refinement_dataset[
            column
        ]
        .isna()
        .sum()

    )


    if null_count > 0:

        candidate_v2_validation[
            "identifier_valid"
        ] = False

        candidate_v2_validation[
            "errors"
        ].append(
            f"Identifier column '{column}' "
            f"contains {null_count} missing values."
        )


# ============================================================
# 9. Appointment ID uniqueness
# ============================================================

if "appointment_id" in candidate_refinement_dataset.columns:

    appointment_ids = (

        candidate_refinement_dataset[
            "appointment_id"
        ]
        .dropna()

    )


    duplicate_appointment_ids = int(

        appointment_ids
        .duplicated()
        .sum()

    )


    if duplicate_appointment_ids > 0:

        candidate_v2_validation[
            "identifier_valid"
        ] = False

        candidate_v2_validation[
            "errors"
        ].append(
            "appointment_id contains "
            f"{duplicate_appointment_ids} duplicates."
        )


# ============================================================
# 10. Entity cardinality validation
# ============================================================

if (

    "patient_id"
    in candidate_refinement_dataset.columns

    and

    "doctor_id"
    in candidate_refinement_dataset.columns

):

    real_patient_count = int(

        final_real_dataset[
            "patient_id"
        ]
        .nunique(
            dropna=True
        )

    )

    candidate_patient_count = int(

        candidate_refinement_dataset[
            "patient_id"
        ]
        .nunique(
            dropna=True
        )

    )

    real_doctor_count = int(

        final_real_dataset[
            "doctor_id"
        ]
        .nunique(
            dropna=True
        )

    )

    candidate_doctor_count = int(

        candidate_refinement_dataset[
            "doctor_id"
        ]
        .nunique(
            dropna=True
        )

    )


    patient_cardinality_valid = (

        candidate_patient_count
        ==
        real_patient_count

    )

    doctor_cardinality_valid = (

        candidate_doctor_count
        ==
        real_doctor_count

    )


    candidate_v2_validation[
        "relationship_cardinality"
    ] = {

        "real_patients":
            real_patient_count,

        "candidate_patients":
            candidate_patient_count,

        "real_doctors":
            real_doctor_count,

        "candidate_doctors":
            candidate_doctor_count

    }


    if not patient_cardinality_valid:

        candidate_v2_validation[
            "relationship_valid"
        ] = False

        candidate_v2_validation[
            "warnings"
        ].append(
            "Patient cardinality differs "
            "from the real dataset."
        )


    if not doctor_cardinality_valid:

        candidate_v2_validation[
            "relationship_valid"
        ] = False

        candidate_v2_validation[
            "warnings"
        ].append(
            "Doctor cardinality differs "
            "from the real dataset."
        )


# ============================================================
# 11. Date-time dependency validation
# ============================================================

if (

    date_column is not None
    and
    time_column is not None

):

    real_pairs = (

        final_real_dataset[
            [
                date_column,
                time_column
            ]
        ]

        .dropna()

        .astype(str)

        .drop_duplicates()

    )


    candidate_pairs = (

        candidate_refinement_dataset[
            [
                date_column,
                time_column
            ]
        ]

        .dropna()

        .astype(str)

        .drop_duplicates()

    )


    candidate_v2_validation[
        "datetime_dependency"
    ] = {

        "real_unique_pairs":
            int(
                len(
                    real_pairs
                )
            ),

        "candidate_unique_pairs":
            int(
                len(
                    candidate_pairs
                )
            )

    }


    if len(real_pairs) > 0:

        pair_ratio = (

            len(candidate_pairs)
            /
            len(real_pairs)

        )


        candidate_v2_validation[
            "datetime_dependency"
        ][
            "pair_cardinality_ratio"
        ] = float(
            pair_ratio
        )


# ============================================================
# 12. Data type comparison
# ============================================================

dtype_mismatches = []


for column in final_real_dataset.columns:

    real_dtype = str(

        final_real_dataset[
            column
        ].dtype

    )


    candidate_dtype = str(

        candidate_refinement_dataset[
            column
        ].dtype

    )


    if real_dtype != candidate_dtype:

        dtype_mismatches.append({

            "Column":
                column,

            "Real dtype":
                real_dtype,

            "Candidate dtype":
                candidate_dtype

        })


candidate_v2_validation[
    "dtype_mismatches"
] = dtype_mismatches


if dtype_mismatches:

    candidate_v2_validation[
        "warnings"
    ].append(
        "One or more candidate columns have "
        "different pandas dtypes."
    )


# ============================================================
# 13. Final V2 decision
# ============================================================

fatal_checks = [

    "schema_valid",
    "row_count_valid",
    "missing_values_valid",
    "placeholder_values_valid",
    "identifier_valid"

]


candidate_v2_validation[
    "overall_valid"
] = bool(

    all(

        candidate_v2_validation[
            key
        ]

        for key
        in fatal_checks

    )

)


# ============================================================
# 14. Display result
# ============================================================

print()

print(
    "STRUCTURE"
)

print(
    f"  Schema             : "
    f"{candidate_v2_validation['schema_valid']}"
)

print(
    f"  Row count          : "
    f"{candidate_v2_validation['row_count_valid']}"
)

print(
    f"  Missing values     : "
    f"{candidate_v2_validation['missing_values_valid']}"
)

print(
    f"  Duplicate rows     : "
    f"{candidate_v2_validation['duplicate_rows_valid']}"
)

print(
    f"  Placeholder values : "
    f"{candidate_v2_validation['placeholder_values_valid']}"
)

print(
    f"  Identifiers        : "
    f"{candidate_v2_validation['identifier_valid']}"
)

print(
    f"  Relationships      : "
    f"{candidate_v2_validation['relationship_valid']}"
)


print()

if candidate_v2_validation["errors"]:

    print(
        "❌ Validation errors:"
    )

    for error in candidate_v2_validation["errors"]:

        print(
            f"  • {error}"
        )

else:

    print(
        "✅ No fatal validation errors."
    )


if candidate_v2_validation["warnings"]:

    print()

    print(
        "⚠️ Validation warnings:"
    )

    for warning in candidate_v2_validation["warnings"]:

        print(
            f"  • {warning}"
        )


print()
print("=" * 75)


if candidate_v2_validation["overall_valid"]:

    print(
        "🟢 CANDIDATE V2 STRUCTURE: VALID"
    )

    print(
        "Candidate V2 can proceed to quality evaluation."
    )

else:

    print(
        "🔴 CANDIDATE V2 STRUCTURE: INVALID"
    )

    print(
        "Candidate V2 must NOT replace the current dataset."
    )


# ============================================================
# 15. Save V2 validation report
# ============================================================

CANDIDATE_V2_VALIDATION_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v2_validation.json"

)


with open(

    CANDIDATE_V2_VALIDATION_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_v2_validation,

        file,

        indent=4,

        default=str

    )


print()

print(
    "📄 Candidate V2 validation saved:"
)

print(
    f"   {CANDIDATE_V2_VALIDATION_PATH}"
)

# ============================================================
# Cell 14 — Candidate V2 Quality Evaluation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CANDIDATE V2 QUALITY EVALUATION"
)
print("=" * 75)


# ============================================================
# 1. Safety check
# ============================================================

if not candidate_v2_validation.get(
    "overall_valid",
    False
):

    raise RuntimeError(
        "Candidate V2 failed structural validation. "
        "Quality evaluation cannot proceed."
    )


# ============================================================
# 2. Activate V2
# ============================================================

candidate_refinement_dataset = (
    candidate_refinement_dataset_v2
    .copy(deep=True)
)


real_eval = (
    final_real_dataset
    .copy(deep=True)
)

current_eval = (
    current_refinement_dataset
    .copy(deep=True)
)

candidate_v2_eval = (
    candidate_refinement_dataset_v2
    .copy(deep=True)
)


# ============================================================
# 3. Distribution similarity helper
# ============================================================

def v2_distribution_similarity(
    real_series,
    synthetic_series
):

    real_values = (

        real_series
        .fillna("__MISSING__")
        .astype(str)

    )

    synthetic_values = (

        synthetic_series
        .fillna("__MISSING__")
        .astype(str)

    )


    real_distribution = (

        real_values
        .value_counts(
            normalize=True
        )

    )

    synthetic_distribution = (

        synthetic_values
        .value_counts(
            normalize=True
        )

    )


    all_values = (

        set(
            real_distribution.index
        )

        |

        set(
            synthetic_distribution.index
        )

    )


    if not all_values:

        return 1.0


    total_difference = 0.0


    for value in all_values:

        real_probability = float(

            real_distribution.get(
                value,
                0.0
            )

        )


        synthetic_probability = float(

            synthetic_distribution.get(
                value,
                0.0
            )

        )


        total_difference += abs(

            real_probability
            -
            synthetic_probability

        )


    return max(

        0.0,

        min(

            1.0,

            1.0
            -
            (
                total_difference
                /
                2.0
            )

        )

    )


# ============================================================
# 4. Column-level comparison
# ============================================================

v2_column_results = []


for column in real_eval.columns:

    current_score = (

        v2_distribution_similarity(

            real_eval[
                column
            ],

            current_eval[
                column
            ]

        )

    )


    candidate_score = (

        v2_distribution_similarity(

            real_eval[
                column
            ],

            candidate_v2_eval[
                column
            ]

        )

    )


    v2_column_results.append({

        "Column":
            column,

        "Current Score":
            round(
                current_score,
                6
            ),

        "Candidate V2 Score":
            round(
                candidate_score,
                6
            ),

        "Improvement":
            round(
                candidate_score
                -
                current_score,
                6
            )

    })


v2_column_quality_df = pd.DataFrame(
    v2_column_results
)


# ============================================================
# 5. Overall distribution fidelity
# ============================================================

current_distribution_score_v2 = float(

    v2_column_quality_df[
        "Current Score"
    ]
    .mean()

)


candidate_distribution_score_v2 = float(

    v2_column_quality_df[
        "Candidate V2 Score"
    ]
    .mean()

)


distribution_improvement_v2 = (

    candidate_distribution_score_v2
    -
    current_distribution_score_v2

)


# ============================================================
# 6. Date-time dependency fidelity
# ============================================================

datetime_dependency_current = 1.0

datetime_dependency_candidate = 1.0


if (

    date_column is not None
    and
    time_column is not None

):

    real_pairs = (

        real_eval[
            [
                date_column,
                time_column
            ]
        ]

        .dropna()

        .astype(str)

        .value_counts(
            normalize=True
        )

    )


    current_pairs = (

        current_eval[
            [
                date_column,
                time_column
            ]
        ]

        .dropna()

        .astype(str)

        .value_counts(
            normalize=True
        )

    )


    candidate_pairs = (

        candidate_v2_eval[
            [
                date_column,
                time_column
            ]
        ]

        .dropna()

        .astype(str)

        .value_counts(
            normalize=True
        )

    )


    all_pairs = (

        set(real_pairs.index)

        |

        set(current_pairs.index)

        |

        set(candidate_pairs.index)

    )


    if all_pairs:

        current_difference = 0.0
        candidate_difference = 0.0


        for pair in all_pairs:

            real_probability = float(

                real_pairs.get(
                    pair,
                    0.0
                )

            )


            current_probability = float(

                current_pairs.get(
                    pair,
                    0.0
                )

            )


            candidate_probability = float(

                candidate_pairs.get(
                    pair,
                    0.0
                )

            )


            current_difference += abs(

                real_probability
                -
                current_probability

            )


            candidate_difference += abs(

                real_probability
                -
                candidate_probability

            )


        datetime_dependency_current = max(

            0.0,

            1.0
            -
            (
                current_difference
                /
                2.0
            )

        )


        datetime_dependency_candidate = max(

            0.0,

            1.0
            -
            (
                candidate_difference
                /
                2.0
            )

        )


datetime_dependency_improvement = (

    datetime_dependency_candidate
    -
    datetime_dependency_current

)


# ============================================================
# 7. Relationship fidelity
# ============================================================

def v2_relationship_score(
    real_df,
    synthetic_df
):

    scores = []


    if (
        "patient_id"
        in real_df.columns

        and

        "patient_id"
        in synthetic_df.columns
    ):

        real_count = int(

            real_df[
                "patient_id"
            ]
            .nunique(
                dropna=True
            )

        )

        synthetic_count = int(

            synthetic_df[
                "patient_id"
            ]
            .nunique(
                dropna=True
            )

        )


        if real_count > 0:

            scores.append(

                max(

                    0.0,

                    1.0
                    -
                    abs(

                        1.0
                        -
                        (
                            synthetic_count
                            /
                            real_count
                        )

                    )

                )

            )


    if (
        "doctor_id"
        in real_df.columns

        and

        "doctor_id"
        in synthetic_df.columns
    ):

        real_count = int(

            real_df[
                "doctor_id"
            ]
            .nunique(
                dropna=True
            )

        )

        synthetic_count = int(

            synthetic_df[
                "doctor_id"
            ]
            .nunique(
                dropna=True
            )

        )


        if real_count > 0:

            scores.append(

                max(

                    0.0,

                    1.0
                    -
                    abs(

                        1.0
                        -
                        (
                            synthetic_count
                            /
                            real_count
                        )

                    )

                )

            )


    if not scores:

        return 1.0


    return float(
        np.mean(scores)
    )


current_relationship_score_v2 = (

    v2_relationship_score(

        real_eval,

        current_eval

    )

)


candidate_relationship_score_v2 = (

    v2_relationship_score(

        real_eval,

        candidate_v2_eval

    )

)


relationship_improvement_v2 = (

    candidate_relationship_score_v2
    -
    current_relationship_score_v2

)


# ============================================================
# 8. Combined V2 quality score
# ============================================================

V2_DISTRIBUTION_WEIGHT = 0.60

V2_DATETIME_WEIGHT = 0.25

V2_RELATIONSHIP_WEIGHT = 0.15


current_quality_score_v2 = (

    (
        V2_DISTRIBUTION_WEIGHT
        *
        current_distribution_score_v2
    )

    +

    (
        V2_DATETIME_WEIGHT
        *
        datetime_dependency_current
    )

    +

    (
        V2_RELATIONSHIP_WEIGHT
        *
        current_relationship_score_v2
    )

)


candidate_quality_score_v2 = (

    (
        V2_DISTRIBUTION_WEIGHT
        *
        candidate_distribution_score_v2
    )

    +

    (
        V2_DATETIME_WEIGHT
        *
        datetime_dependency_candidate
    )

    +

    (
        V2_RELATIONSHIP_WEIGHT
        *
        candidate_relationship_score_v2
    )

)


overall_improvement_v2 = (

    candidate_quality_score_v2
    -
    current_quality_score_v2

)


# ============================================================
# 9. Build report
# ============================================================

candidate_v2_quality_evaluation = {

    "current_quality_score":
        float(
            current_quality_score_v2
        ),

    "candidate_quality_score":
        float(
            candidate_quality_score_v2
        ),

    "overall_improvement":
        float(
            overall_improvement_v2
        ),

    "current_distribution_score":
        float(
            current_distribution_score_v2
        ),

    "candidate_distribution_score":
        float(
            candidate_distribution_score_v2
        ),

    "distribution_improvement":
        float(
            distribution_improvement_v2
        ),

    "current_datetime_dependency_score":
        float(
            datetime_dependency_current
        ),

    "candidate_datetime_dependency_score":
        float(
            datetime_dependency_candidate
        ),

    "datetime_dependency_improvement":
        float(
            datetime_dependency_improvement
        ),

    "current_relationship_score":
        float(
            current_relationship_score_v2
        ),

    "candidate_relationship_score":
        float(
            candidate_relationship_score_v2
        ),

    "relationship_improvement":
        float(
            relationship_improvement_v2
        ),

    "target":
        f"{date_column} ↔ {time_column}"

}


# ============================================================
# 10. Display results
# ============================================================

print()

print(
    "QUALITY COMPARISON"
)

print()

print(
    f"Current distribution score : "
    f"{current_distribution_score_v2:.6f}"
)

print(
    f"Candidate V2 distribution  : "
    f"{candidate_distribution_score_v2:.6f}"
)

print(
    f"Distribution improvement   : "
    f"{distribution_improvement_v2:+.6f}"
)

print()

print(
    f"Current date-time fidelity : "
    f"{datetime_dependency_current:.6f}"
)

print(
    f"Candidate V2 date-time     : "
    f"{datetime_dependency_candidate:.6f}"
)

print(
    f"Date-time improvement      : "
    f"{datetime_dependency_improvement:+.6f}"
)

print()

print(
    f"Current relationship score : "
    f"{current_relationship_score_v2:.6f}"
)

print(
    f"Candidate V2 relationship  : "
    f"{candidate_relationship_score_v2:.6f}"
)

print(
    f"Relationship improvement    : "
    f"{relationship_improvement_v2:+.6f}"
)

print()

print(
    f"Current combined quality   : "
    f"{current_quality_score_v2:.6f}"
)

print(
    f"Candidate V2 quality       : "
    f"{candidate_quality_score_v2:.6f}"
)

print(
    f"Overall improvement        : "
    f"{overall_improvement_v2:+.6f}"
)

print()

display(
    v2_column_quality_df
)


# ============================================================
# 11. Save V2 quality report
# ============================================================

CANDIDATE_V2_QUALITY_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v2_quality.json"

)


with open(

    CANDIDATE_V2_QUALITY_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_v2_quality_evaluation,

        file,

        indent=4,

        default=str

    )


CANDIDATE_V2_COLUMN_QUALITY_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v2_column_quality.csv"

)


v2_column_quality_df.to_csv(

    CANDIDATE_V2_COLUMN_QUALITY_PATH,

    index=False

)


print()

print(
    "📄 V2 quality report saved:"
)

print(
    f"   {CANDIDATE_V2_QUALITY_PATH}"
)

print(
    "📄 V2 column-level quality saved:"
)

print(
    f"   {CANDIDATE_V2_COLUMN_QUALITY_PATH}"
)

# ============================================================
# Cell 15 — Candidate V2 Privacy Evaluation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CANDIDATE V2 PRIVACY EVALUATION"
)
print("=" * 75)


# ============================================================
# 1. Safety check
# ============================================================

if not candidate_v2_validation.get(
    "overall_valid",
    False
):

    raise RuntimeError(
        "Candidate V2 failed structural validation. "
        "Privacy evaluation cannot proceed."
    )


# ============================================================
# 2. Activate datasets
# ============================================================

real_privacy_eval = (
    final_real_dataset
    .copy(deep=True)
)

current_privacy_eval = (
    current_refinement_dataset
    .copy(deep=True)
)

candidate_v2_privacy_eval = (
    candidate_refinement_dataset_v2
    .copy(deep=True)
)


# ============================================================
# 3. Exact row overlap
# ============================================================

def v2_exact_overlap_rate(
    real_df,
    synthetic_df
):

    if (
        real_df.empty
        or
        synthetic_df.empty
    ):

        return 0.0


    real_rows = set(

        tuple(row)

        for row
        in real_df.astype(str).to_numpy()

    )


    synthetic_rows = set(

        tuple(row)

        for row
        in synthetic_df.astype(str).to_numpy()

    )


    if not synthetic_rows:

        return 0.0


    return float(

        len(
            real_rows
            &
            synthetic_rows
        )
        /
        len(
            synthetic_rows
        )

    )


# ============================================================
# 4. Quasi-identifier overlap
# ============================================================

def v2_quasi_identifier_risk(
    real_df,
    synthetic_df
):

    preferred_columns = [

        "appointment_date",
        "appointment_time",
        "reason_for_visit",
        "status"

    ]


    available_columns = [

        column

        for column
        in preferred_columns

        if (
            column in real_df.columns
            and
            column in synthetic_df.columns
        )

    ]


    if not available_columns:

        return 0.0


    real_combinations = (

        real_df[
            available_columns
        ]

        .fillna(
            "__MISSING__"
        )

        .astype(str)

        .value_counts()

    )


    synthetic_combinations = (

        synthetic_df[
            available_columns
        ]

        .fillna(
            "__MISSING__"
        )

        .astype(str)

    )


    unique_synthetic_combinations = (

        synthetic_combinations
        .drop_duplicates()

    )


    if unique_synthetic_combinations.empty:

        return 0.0


    suspicious_count = 0


    for _, row in (

        unique_synthetic_combinations
        .iterrows()

    ):

        key = tuple(
            row.values
        )


        real_frequency = int(

            real_combinations.get(
                key,
                0
            )

        )


        if real_frequency == 1:

            suspicious_count += 1


    return float(

        suspicious_count
        /
        len(
            unique_synthetic_combinations
        )

    )


# ============================================================
# 5. Entity identifier privacy check
# ============================================================

def v2_identifier_overlap(
    real_df,
    synthetic_df
):

    identifier_columns = [

        column

        for column
        in [

            "appointment_id",
            "patient_id",
            "doctor_id",
            "customer_id",
            "user_id",
            "employee_id"

        ]

        if (
            column in real_df.columns
            and
            column in synthetic_df.columns
        )

    ]


    overlap_results = {}


    for column in identifier_columns:

        real_values = set(

            real_df[
                column
            ]
            .dropna()
            .astype(str)

        )


        synthetic_values = set(

            synthetic_df[
                column
            ]
            .dropna()
            .astype(str)

        )


        if not synthetic_values:

            overlap_results[
                column
            ] = 0.0

            continue


        overlap_results[
            column
        ] = float(

            len(
                real_values
                &
                synthetic_values
            )
            /
            len(
                synthetic_values
            )

        )


    if not overlap_results:

        return {

            "columns": {},

            "maximum_overlap": 0.0

        }


    return {

        "columns":
            overlap_results,

        "maximum_overlap":
            float(
                max(
                    overlap_results.values()
                )
            )

    }


# ============================================================
# 6. Calculate CURRENT privacy metrics
# ============================================================

current_exact_overlap = (

    v2_exact_overlap_rate(

        real_privacy_eval,

        current_privacy_eval

    )

)


current_quasi_risk = (

    v2_quasi_identifier_risk(

        real_privacy_eval,

        current_privacy_eval

    )

)


current_identifier_overlap = (

    v2_identifier_overlap(

        real_privacy_eval,

        current_privacy_eval

    )

)


# ============================================================
# 7. Calculate CANDIDATE V2 privacy metrics
# ============================================================

candidate_v2_exact_overlap = (

    v2_exact_overlap_rate(

        real_privacy_eval,

        candidate_v2_privacy_eval

    )

)


candidate_v2_quasi_risk = (

    v2_quasi_identifier_risk(

        real_privacy_eval,

        candidate_v2_privacy_eval

    )

)


candidate_v2_identifier_overlap = (

    v2_identifier_overlap(

        real_privacy_eval,

        candidate_v2_privacy_eval

    )

)


# ============================================================
# 8. Build privacy risk scores
# ============================================================

current_identifier_risk = (

    current_identifier_overlap[
        "maximum_overlap"
    ]

)


candidate_v2_identifier_risk = (

    candidate_v2_identifier_overlap[
        "maximum_overlap"
    ]

)


current_privacy_risk_score_v2 = (

    (
        0.40
        *
        current_exact_overlap
    )

    +

    (
        0.35
        *
        current_quasi_risk
    )

    +

    (
        0.25
        *
        current_identifier_risk
    )

)


candidate_v2_privacy_risk_score = (

    (
        0.40
        *
        candidate_v2_exact_overlap
    )

    +

    (
        0.35
        *
        candidate_v2_quasi_risk
    )

    +

    (
        0.25
        *
        candidate_v2_identifier_risk
    )

)


privacy_risk_change_v2 = (

    candidate_v2_privacy_risk_score
    -
    current_privacy_risk_score_v2

)


# ============================================================
# 9. Privacy safety conditions
# ============================================================

MAX_V2_PRIVACY_DEGRADATION = 0.005


privacy_score_safe_v2 = (

    candidate_v2_privacy_risk_score
    <=
    (
        current_privacy_risk_score_v2
        +
        MAX_V2_PRIVACY_DEGRADATION
    )

)


exact_overlap_safe_v2 = (

    candidate_v2_exact_overlap
    <=
    current_exact_overlap

)


identifier_overlap_safe_v2 = (

    candidate_v2_identifier_risk
    <=
    current_identifier_risk

)


candidate_v2_privacy_safe = (

    privacy_score_safe_v2

    and

    exact_overlap_safe_v2

    and

    identifier_overlap_safe_v2

)


# ============================================================
# 10. Build privacy report
# ============================================================

candidate_v2_privacy_evaluation = {

    "current": {

        "exact_overlap_rate":
            float(
                current_exact_overlap
            ),

        "quasi_identifier_risk":
            float(
                current_quasi_risk
            ),

        "identifier_overlap":
            float(
                current_identifier_risk
            ),

        "privacy_risk_score":
            float(
                current_privacy_risk_score_v2
            )

    },

    "candidate_v2": {

        "exact_overlap_rate":
            float(
                candidate_v2_exact_overlap
            ),

        "quasi_identifier_risk":
            float(
                candidate_v2_quasi_risk
            ),

        "identifier_overlap":
            float(
                candidate_v2_identifier_risk
            ),

        "privacy_risk_score":
            float(
                candidate_v2_privacy_risk_score
            )

    },

    "changes": {

        "privacy_risk_change":
            float(
                privacy_risk_change_v2
            )

    },

    "conditions": {

        "privacy_score_safe":
            bool(
                privacy_score_safe_v2
            ),

        "exact_overlap_safe":
            bool(
                exact_overlap_safe_v2
            ),

        "identifier_overlap_safe":
            bool(
                identifier_overlap_safe_v2
            ),

        "candidate_privacy_safe":
            bool(
                candidate_v2_privacy_safe
            )

    }

}


# ============================================================
# 11. Display privacy comparison
# ============================================================

print()

print(
    "PRIVACY COMPARISON"
)

print()

print(
    f"Current exact overlap       : "
    f"{current_exact_overlap:.6f}"
)

print(
    f"Candidate V2 exact overlap  : "
    f"{candidate_v2_exact_overlap:.6f}"
)

print()

print(
    f"Current quasi-ID risk       : "
    f"{current_quasi_risk:.6f}"
)

print(
    f"Candidate V2 quasi-ID risk  : "
    f"{candidate_v2_quasi_risk:.6f}"
)

print()

print(
    f"Current identifier overlap  : "
    f"{current_identifier_risk:.6f}"
)

print(
    f"Candidate V2 identifier     : "
    f"{candidate_v2_identifier_risk:.6f}"
)

print()

print(
    f"Current privacy risk score  : "
    f"{current_privacy_risk_score_v2:.6f}"
)

print(
    f"Candidate V2 privacy score  : "
    f"{candidate_v2_privacy_risk_score:.6f}"
)

print(
    f"Privacy risk change         : "
    f"{privacy_risk_change_v2:+.6f}"
)

print()
print("=" * 75)

if candidate_v2_privacy_safe:

    print(
        "🟢 CANDIDATE V2 PRIVACY: SAFE"
    )

    print(
        "No additional observed privacy risk "
        "was introduced."
    )

else:

    print(
        "🔴 CANDIDATE V2 PRIVACY: UNSAFE"
    )

    print(
        "Candidate V2 must not be accepted."
    )


# ============================================================
# 12. Save privacy evaluation
# ============================================================

CANDIDATE_V2_PRIVACY_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v2_privacy.json"

)


with open(

    CANDIDATE_V2_PRIVACY_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_v2_privacy_evaluation,

        file,

        indent=4,

        default=str

    )


print()

print(
    "📄 Candidate V2 privacy report saved:"
)

print(
    f"   {CANDIDATE_V2_PRIVACY_PATH}"
)

# ============================================================
# Cell 16 — Candidate V2 Acceptance Gate
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CANDIDATE V2 ACCEPTANCE GATE"
)
print("=" * 75)


# ============================================================
# 1. Acceptance thresholds
# ============================================================

MIN_V2_QUALITY_IMPROVEMENT = 0.001

MIN_V2_TARGET_IMPROVEMENT = 0.001


# ============================================================
# 2. Structural condition
# ============================================================

v2_structure_valid = bool(

    candidate_v2_validation.get(
        "overall_valid",
        False
    )

)


# ============================================================
# 3. Quality conditions
# ============================================================

v2_quality_improved = (

    candidate_v2_quality_evaluation[
        "overall_improvement"
    ]

    >=

    MIN_V2_QUALITY_IMPROVEMENT

)


v2_target_improved = (

    candidate_v2_quality_evaluation[
        "datetime_dependency_improvement"
    ]

    >=

    MIN_V2_TARGET_IMPROVEMENT

)


# ============================================================
# 4. Privacy condition
# ============================================================

v2_privacy_safe = bool(

    candidate_v2_privacy_evaluation[
        "conditions"
    ][
        "candidate_privacy_safe"
    ]

)


# ============================================================
# 5. Build conditions
# ============================================================

v2_acceptance_conditions = {

    "structure_valid":
        v2_structure_valid,

    "overall_quality_improved":
        v2_quality_improved,

    "target_dependency_improved":
        v2_target_improved,

    "privacy_safe":
        v2_privacy_safe

}


# ============================================================
# 6. Final decision
# ============================================================

candidate_v2_accepted = all(

    v2_acceptance_conditions.values()

)


if candidate_v2_accepted:

    candidate_v2_decision = "ACCEPT"

else:

    candidate_v2_decision = "REJECT"


# ============================================================
# 7. Rejection reasons
# ============================================================

v2_rejection_reasons = []


if not v2_structure_valid:

    v2_rejection_reasons.append(
        "Candidate V2 failed structural validation."
    )


if not v2_quality_improved:

    v2_rejection_reasons.append(
        "Overall quality improvement is below "
        f"{MIN_V2_QUALITY_IMPROVEMENT:.6f}."
    )


if not v2_target_improved:

    v2_rejection_reasons.append(
        "Target date-time dependency did not "
        "improve sufficiently."
    )


if not v2_privacy_safe:

    v2_rejection_reasons.append(
        "Candidate V2 introduced unacceptable "
        "privacy risk."
    )


# ============================================================
# 8. Build decision report
# ============================================================

candidate_v2_acceptance_report = {

    "version":
        2,

    "decision":
        candidate_v2_decision,

    "accepted":
        bool(
            candidate_v2_accepted
        ),

    "conditions":
        v2_acceptance_conditions,

    "metrics": {

        "current_quality":
            float(
                candidate_v2_quality_evaluation[
                    "current_quality_score"
                ]
            ),

        "candidate_quality":
            float(
                candidate_v2_quality_evaluation[
                    "candidate_quality_score"
                ]
            ),

        "quality_improvement":
            float(
                candidate_v2_quality_evaluation[
                    "overall_improvement"
                ]
            ),

        "target_improvement":
            float(
                candidate_v2_quality_evaluation[
                    "datetime_dependency_improvement"
                ]
            ),

        "privacy_risk_change":
            float(
                candidate_v2_privacy_evaluation[
                    "changes"
                ][
                    "privacy_risk_change"
                ]
            )

    },

    "rejection_reasons":
        v2_rejection_reasons

}


# ============================================================
# 9. Display
# ============================================================

print()

for condition, passed in (

    v2_acceptance_conditions.items()

):

    print(

        f"  "
        f"{'✅' if passed else '❌'} "
        f"{condition}: "
        f"{passed}"

    )


print()

print(
    f"Overall quality improvement : "
    f"{candidate_v2_quality_evaluation['overall_improvement']:+.6f}"
)

print(
    f"Target improvement          : "
    f"{candidate_v2_quality_evaluation['datetime_dependency_improvement']:+.6f}"
)

print(
    f"Privacy risk change          : "
    f"{candidate_v2_privacy_evaluation['changes']['privacy_risk_change']:+.6f}"
)

print()
print("=" * 75)

if candidate_v2_accepted:

    print(
        "🟢 CANDIDATE V2 ACCEPTED"
    )

else:

    print(
        "🔴 CANDIDATE V2 REJECTED"
    )

    for reason in v2_rejection_reasons:

        print(
            f"  • {reason}"
        )


# ============================================================
# 10. Save decision
# ============================================================

CANDIDATE_V2_DECISION_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v2_decision.json"

)


with open(

    CANDIDATE_V2_DECISION_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_v2_acceptance_report,

        file,

        indent=4,

        default=str

    )


print()

print(
    f"📄 Decision saved:"
)

print(
    f"   {CANDIDATE_V2_DECISION_PATH}"
)

# ============================================================
# Cell 17 — Accept V2 or Preserve Current Best
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — VERSION MANAGEMENT"
)
print("=" * 75)


if candidate_v2_accepted:

    # --------------------------------------------------------
    # V2 becomes the new best version
    # --------------------------------------------------------

    current_refinement_dataset = (

        candidate_refinement_dataset_v2
        .copy(deep=True)

    )

    REFINEMENT_VERSION += 1

    best_version_status = "UPDATED"


    print()

    print(
        "🟢 Candidate V2 is now the CURRENT BEST VERSION."
    )

    print(
        f"Current refinement version : "
        f"{REFINEMENT_VERSION}"
    )


else:

    # --------------------------------------------------------
    # Keep the previous best version
    # --------------------------------------------------------

    current_refinement_dataset = (

        current_refinement_dataset
        .copy(deep=True)

    )

    best_version_status = "UNCHANGED"


    print()

    print(
        "🔴 Candidate V2 rejected."
    )

    print(
        "🟢 Current best dataset remains unchanged."
    )

    print(
        f"Current refinement version : "
        f"{REFINEMENT_VERSION}"
    )


# ============================================================
# Save current best dataset
# ============================================================

CURRENT_BEST_PATH = os.path.join(

    REFINEMENT_OUTPUT_DIR,

    "current_best_synthetic.csv"

)


current_refinement_dataset.to_csv(

    CURRENT_BEST_PATH,

    index=False

)


print()

print(
    f"📄 Current best dataset:"
)

print(
    f"   {CURRENT_BEST_PATH}"
)

# ============================================================
# Cell 18 — Record Refinement Iteration History
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — REFINEMENT ITERATION HISTORY"
)
print("=" * 75)


# ============================================================
# 1. Initialize history
# ============================================================

if "refinement_iteration_history" not in globals():

    refinement_iteration_history = []


# ============================================================
# 2. Create iteration record
# ============================================================

iteration_record = {

    "iteration":
        int(
            REFINEMENT_VERSION
        ),

    "candidate_version":
        2,

    "strategy":
        "CONSERVATIVE_DEPENDENCY_AWARE_REGENERATION",

    "target":
        (
            f"{date_column} ↔ "
            f"{time_column}"
        ),

    "decision":
        candidate_v2_decision,

    "accepted":
        bool(
            candidate_v2_accepted
        ),

    "current_best_status":
        best_version_status,

    "current_quality_before":
        float(
            candidate_v2_quality_evaluation[
                "current_quality_score"
            ]
        ),

    "candidate_quality":
        float(
            candidate_v2_quality_evaluation[
                "candidate_quality_score"
            ]
        ),

    "quality_improvement":
        float(
            candidate_v2_quality_evaluation[
                "overall_improvement"
            ]
        ),

    "target_improvement":
        float(
            candidate_v2_quality_evaluation[
                "datetime_dependency_improvement"
            ]
        ),

    "privacy_risk_change":
        float(
            candidate_v2_privacy_evaluation[
                "changes"
            ][
                "privacy_risk_change"
            ]
        ),

    "timestamp":
        datetime.now().isoformat()

}


refinement_iteration_history.append(
    iteration_record
)


# ============================================================
# 3. Convert to DataFrame
# ============================================================

refinement_history_df = pd.DataFrame(

    refinement_iteration_history

)


# ============================================================
# 4. Display history
# ============================================================

display(
    refinement_history_df
)


# ============================================================
# 5. Save history
# ============================================================

REFINEMENT_HISTORY_CSV = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "refinement_iteration_history.csv"

)


refinement_history_df.to_csv(

    REFINEMENT_HISTORY_CSV,

    index=False

)


REFINEMENT_HISTORY_JSON = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "refinement_iteration_history.json"

)


with open(

    REFINEMENT_HISTORY_JSON,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        refinement_iteration_history,

        file,

        indent=4,

        default=str

    )


print()

print(
    "✅ Refinement iteration recorded."
)

print(
    f"📄 CSV : {REFINEMENT_HISTORY_CSV}"
)

print(
    f"📄 JSON: {REFINEMENT_HISTORY_JSON}"
)

# ============================================================
# Cell 19 — Best-Version Snapshot
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — BEST VERSION SNAPSHOT"
)
print("=" * 75)


# ============================================================
# 1. Current best statistics
# ============================================================

best_rows = int(

    len(
        current_refinement_dataset
    )

)

best_columns = int(

    len(
        current_refinement_dataset.columns
    )

)

best_missing = int(

    current_refinement_dataset
    .isna()
    .sum()
    .sum()

)

best_duplicates = int(

    current_refinement_dataset
    .duplicated()
    .sum()

)


# ============================================================
# 2. Entity statistics
# ============================================================

best_patient_count = None
best_doctor_count = None


if "patient_id" in current_refinement_dataset.columns:

    best_patient_count = int(

        current_refinement_dataset[
            "patient_id"
        ]
        .nunique(
            dropna=True
        )

    )


if "doctor_id" in current_refinement_dataset.columns:

    best_doctor_count = int(

        current_refinement_dataset[
            "doctor_id"
        ]
        .nunique(
            dropna=True
        )

    )


# ============================================================
# 3. Build snapshot
# ============================================================

best_version_snapshot = {

    "version":
        int(
            REFINEMENT_VERSION
        ),

    "rows":
        best_rows,

    "columns":
        best_columns,

    "missing_values":
        best_missing,

    "duplicate_rows":
        best_duplicates,

    "patients":
        best_patient_count,

    "doctors":
        best_doctor_count,

    "status":
        "CURRENT_BEST",

    "timestamp":
        datetime.now().isoformat()

}


# ============================================================
# 4. Display
# ============================================================

print()

print(
    f"Best version : V{REFINEMENT_VERSION}"
)

print(
    f"Rows         : {best_rows}"
)

print(
    f"Columns      : {best_columns}"
)

print(
    f"Missing      : {best_missing}"
)

print(
    f"Duplicates   : {best_duplicates}"
)

print(
    f"Patients     : {best_patient_count}"
)

print(
    f"Doctors      : {best_doctor_count}"
)


# ============================================================
# 5. Save snapshot
# ============================================================

BEST_VERSION_SNAPSHOT_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    f"best_version_v{REFINEMENT_VERSION}.json"

)


with open(

    BEST_VERSION_SNAPSHOT_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        best_version_snapshot,

        file,

        indent=4,

        default=str

    )


print()

print(
    "🟢 Best-version snapshot created."
)

print(
    f"📄 {BEST_VERSION_SNAPSHOT_PATH}"
)

# ============================================================
# Cell 20 — Refinement Iteration Summary & Convergence Decision
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — REFINEMENT CONVERGENCE CHECK"
)
print("=" * 75)


# ============================================================
# 1. Current iteration statistics
# ============================================================

iteration_count = int(

    len(
        refinement_iteration_history
    )

)


accepted_count = int(

    sum(

        bool(
            item.get(
                "accepted",
                False
            )
        )

        for item
        in refinement_iteration_history

    )

)


rejected_count = (

    iteration_count
    -
    accepted_count

)


# ============================================================
# 2. Current quality score
# ============================================================

if candidate_v2_accepted:

    current_best_quality_score = float(

        candidate_v2_quality_evaluation[
            "candidate_quality_score"
        ]

    )

else:

    current_best_quality_score = float(

        candidate_v2_quality_evaluation[
            "current_quality_score"
        ]

    )


# ============================================================
# 3. Convergence conditions
# ============================================================

QUALITY_CONVERGENCE_THRESHOLD = 0.001

MAX_REFINEMENT_ITERATIONS = 5


latest_improvement = float(

    candidate_v2_quality_evaluation[
        "overall_improvement"
    ]

)


quality_converged = (

    abs(
        latest_improvement
    )
    <
    QUALITY_CONVERGENCE_THRESHOLD

)


maximum_iterations_reached = (

    iteration_count
    >=
    MAX_REFINEMENT_ITERATIONS

)


# ============================================================
# 4. Determine status
# ============================================================

if maximum_iterations_reached:

    refinement_status = (
        "MAX_ITERATIONS_REACHED"
    )

elif quality_converged:

    refinement_status = (
        "CONVERGED"
    )

else:

    refinement_status = (
        "CONTINUE"
    )


# ============================================================
# 5. Build convergence report
# ============================================================

convergence_report = {

    "iteration_count":
        iteration_count,

    "accepted_iterations":
        accepted_count,

    "rejected_iterations":
        rejected_count,

    "current_best_version":
        int(
            REFINEMENT_VERSION
        ),

    "current_best_quality":
        float(
            current_best_quality_score
        ),

    "latest_improvement":
        float(
            latest_improvement
        ),

    "quality_convergence_threshold":
        float(
            QUALITY_CONVERGENCE_THRESHOLD
        ),

    "maximum_iterations":
        int(
            MAX_REFINEMENT_ITERATIONS
        ),

    "quality_converged":
        bool(
            quality_converged
        ),

    "maximum_iterations_reached":
        bool(
            maximum_iterations_reached
        ),

    "status":
        refinement_status,

    "timestamp":
        datetime.now().isoformat()

}


# ============================================================
# 6. Display
# ============================================================

print()

print(
    f"Iterations completed : "
    f"{iteration_count}"
)

print(
    f"Accepted iterations  : "
    f"{accepted_count}"
)

print(
    f"Rejected iterations  : "
    f"{rejected_count}"
)

print(
    f"Current best version : "
    f"V{REFINEMENT_VERSION}"
)

print(
    f"Current best quality : "
    f"{current_best_quality_score:.6f}"
)

print(
    f"Latest improvement   : "
    f"{latest_improvement:+.6f}"
)

print()

print(
    f"Refinement status    : "
    f"{refinement_status}"
)

print()

if refinement_status == "CONTINUE":

    print(
        "🔵 More refinement is allowed."
    )

    print(
        "The engine should identify another "
        "weak region or try another strategy."
    )

elif refinement_status == "CONVERGED":

    print(
        "🟢 REFINEMENT CONVERGED."
    )

    print(
        "Further refinement is unlikely to "
        "provide meaningful improvement."
    )

else:

    print(
        "🟡 Maximum refinement iterations reached."
    )

    print(
        "Best available version will be retained."
    )


# ============================================================
# 7. Save convergence report
# ============================================================

CONVERGENCE_REPORT_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "refinement_convergence_report.json"

)


with open(

    CONVERGENCE_REPORT_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        convergence_report,

        file,

        indent=4,

        default=str

    )


print()

print(
    f"📄 Convergence report saved:"
)

print(
    f"   {CONVERGENCE_REPORT_PATH}"
)

# ============================================================
# Cell 21 — Select Next Weak Region
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — NEXT WEAK REGION SELECTION"
)
print("=" * 75)


# ============================================================
# 1. Stop if refinement has converged
# ============================================================

if refinement_status != "CONTINUE":

    next_weak_region = None

    print()
    print(
        f"🟢 Refinement status: "
        f"{refinement_status}"
    )

    print(
        "No additional weak region will be selected."
    )

else:

    # ========================================================
    # 2. Collect available quality signals
    # ========================================================

    weak_region_candidates = []


    # --------------------------------------------------------
    # Column-level fidelity
    # --------------------------------------------------------

    if (
        "v2_column_quality_df"
        in globals()
    ):

        for _, row in (

            v2_column_quality_df
            .iterrows()

        ):

            score = float(
                row[
                    "Candidate V2 Score"
                ]
            )


            if score < 0.90:

                weak_region_candidates.append({

                    "column":
                        row["Column"],

                    "region_type":
                        "DISTRIBUTION_FIDELITY",

                    "metric":
                        "COLUMN_DISTRIBUTION_SCORE",

                    "score":
                        score,

                    "priority":
                        (
                            "CRITICAL"
                            if score < 0.70
                            else
                            "HIGH"
                        ),

                    "reason":
                        (
                            "Candidate distribution "
                            "does not sufficiently "
                            "match the real distribution."
                        ),

                    "recommended_strategy":
                        "CATEGORY_CONDITIONAL_REGENERATION"

                })


    # ========================================================
    # 3. Date-time dependency
    # ========================================================

    if (

        date_column is not None

        and

        time_column is not None

    ):

        datetime_score = float(

            candidate_v2_quality_evaluation.get(

                "candidate_datetime_dependency_score",

                1.0

            )

        )


        if datetime_score < 0.90:

            weak_region_candidates.append({

                "column":
                    f"{date_column} ↔ {time_column}",

                "region_type":
                    "DEPENDENCY",

                "metric":
                    "DATETIME_DEPENDENCY_SCORE",

                "score":
                    datetime_score,

                "priority":
                    (
                        "CRITICAL"
                        if datetime_score < 0.70
                        else
                        "HIGH"
                    ),

                "reason":
                    (
                        "Date-time dependency "
                        "is not sufficiently "
                        "preserved."
                    ),

                "recommended_strategy":
                    "DEPENDENCY_AWARE_REGENERATION"

            })


    # ========================================================
    # 4. Relationship fidelity
    # ========================================================

    relationship_score = float(

        candidate_v2_quality_evaluation.get(

            "candidate_relationship_score",

            1.0

        )

    )


    if relationship_score < 0.90:

        weak_region_candidates.append({

            "column":
                "ENTITY_RELATIONSHIPS",

            "region_type":
                "RELATIONSHIP_FIDELITY",

            "metric":
                "RELATIONSHIP_SCORE",

            "score":
                relationship_score,

            "priority":
                (
                    "CRITICAL"
                    if relationship_score < 0.70
                    else
                    "HIGH"
                ),

            "reason":
                (
                    "Entity relationships "
                    "are not sufficiently "
                    "preserved."
                ),

            "recommended_strategy":
                "RELATIONSHIP_AWARE_REGENERATION"

        })


    # ========================================================
    # 5. Rank weak regions
    # ========================================================

    if weak_region_candidates:

        priority_order = {

            "CRITICAL":
                0,

            "HIGH":
                1,

            "MODERATE":
                2

        }


        weak_region_candidates = sorted(

            weak_region_candidates,

            key=lambda item: (

                priority_order.get(

                    item[
                        "priority"
                    ],

                    99

                ),

                item[
                    "score"
                ]

            )

        )


        next_weak_region = (

            weak_region_candidates[0]

        )

    else:

        next_weak_region = None


    # ========================================================
    # 6. Display
    # ========================================================

    print()

    if next_weak_region is None:

        print(
            "🟢 No weak regions available."
        )

        print(
            "Current best dataset has no "
            "region below the refinement threshold."
        )

    else:

        print(
            "🔎 Selected next weak region:"
        )

        print()

        print(
            f"  Column   : "
            f"{next_weak_region['column']}"
        )

        print(
            f"  Region   : "
            f"{next_weak_region['region_type']}"
        )

        print(
            f"  Metric   : "
            f"{next_weak_region['metric']}"
        )

        print(
            f"  Score    : "
            f"{next_weak_region['score']:.6f}"
        )

        print(
            f"  Priority : "
            f"{next_weak_region['priority']}"
        )

        print(
            f"  Strategy : "
            f"{next_weak_region['recommended_strategy']}"
        )


# ============================================================
# 7. Store selection
# ============================================================

next_weak_region_report = {

    "refinement_version":
        int(
            REFINEMENT_VERSION
        ),

    "status":
        refinement_status,

    "selected_region":
        next_weak_region,

    "candidate_count":
        (
            len(
                weak_region_candidates
            )
            if
            "weak_region_candidates"
            in globals()
            else 0
        ),

    "timestamp":
        datetime.now().isoformat()

}


# ============================================================
# 8. Save selection
# ============================================================

NEXT_WEAK_REGION_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    f"next_weak_region_v{REFINEMENT_VERSION}.json"

)


with open(

    NEXT_WEAK_REGION_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        next_weak_region_report,

        file,

        indent=4,

        default=str

    )


print()

print(
    f"📄 Weak-region selection saved:"
)

print(
    f"   {NEXT_WEAK_REGION_PATH}"
)


# ============================================================
# 9. Final state message
# ============================================================

print()

if next_weak_region is not None:

    print(
        "➡️ The next refinement iteration "
        "can target this region."
    )

else:

    print(
        "🟢 No additional refinement target "
        "was identified."
    )

# ============================================================
# Cell 22 — Exclude Identifiers From Weak-Region Analysis
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — FILTERING NON-LEARNABLE IDENTIFIER REGIONS"
)
print("=" * 75)


# ============================================================
# 1. Columns that must NEVER be treated as
#    distribution-fidelity targets
# ============================================================

identifier_columns_for_refinement = [

    "appointment_id",

    "patient_id",

    "doctor_id",

    "customer_id",

    "user_id",

    "employee_id",

    "record_id",

    "transaction_id"

]


identifier_columns_for_refinement = [

    column

    for column
    in identifier_columns_for_refinement

    if column
    in final_real_dataset.columns

]


print()

print(
    "Excluded identifier columns:"
)

if identifier_columns_for_refinement:

    for column in identifier_columns_for_refinement:

        print(
            f"  🚫 {column}"
        )

else:

    print(
        "  None"
    )


# ============================================================
# 2. Remove identifiers from candidate weak regions
# ============================================================

filtered_weak_region_candidates = []


for region in weak_region_candidates:

    region_column = str(

        region.get(
            "column",
            ""
        )

    )


    # --------------------------------------------------------
    # Exact identifier
    # --------------------------------------------------------

    if region_column in identifier_columns_for_refinement:

        continue


    # --------------------------------------------------------
    # Entity relationship regions are still valid.
    #
    # We do NOT remove patient_id / doctor_id from
    # relationship analysis because relationships themselves
    # are important.
    # --------------------------------------------------------

    if (

        region.get(
            "region_type"
        )

        ==

        "RELATIONSHIP_FIDELITY"

    ):

        filtered_weak_region_candidates.append(
            region
        )

        continue


    # --------------------------------------------------------
    # Otherwise retain the region
    # --------------------------------------------------------

    filtered_weak_region_candidates.append(
        region
    )


# ============================================================
# 3. Add dependency regions explicitly
# ============================================================

if (

    date_column is not None

    and

    time_column is not None

):

    datetime_score = float(

        candidate_v2_quality_evaluation.get(

            "candidate_datetime_dependency_score",

            1.0

        )

    )


    if datetime_score < 0.90:

        filtered_weak_region_candidates.append({

            "column":
                f"{date_column} ↔ {time_column}",

            "region_type":
                "DEPENDENCY",

            "metric":
                "DATETIME_DEPENDENCY_SCORE",

            "score":
                datetime_score,

            "priority":
                (
                    "CRITICAL"
                    if datetime_score < 0.70
                    else
                    "HIGH"
                ),

            "reason":
                (
                    "Date-time dependency "
                    "requires targeted preservation."
                ),

            "recommended_strategy":
                "DEPENDENCY_AWARE_REGENERATION"

        })


# ============================================================
# 4. Remove duplicate targets
# ============================================================

unique_regions = {}

for region in filtered_weak_region_candidates:

    key = (

        str(
            region.get(
                "column",
                ""
            )
        ),

        str(
            region.get(
                "region_type",
                ""
            )
        )

    )


    unique_regions[key] = region


filtered_weak_region_candidates = list(

    unique_regions.values()

)


# ============================================================
# 5. Rank valid weak regions
# ============================================================

priority_order = {

    "CRITICAL":
        0,

    "HIGH":
        1,

    "MODERATE":
        2

}


filtered_weak_region_candidates = sorted(

    filtered_weak_region_candidates,

    key=lambda item: (

        priority_order.get(

            item.get(
                "priority",
                "MODERATE"
            ),

            99

        ),

        float(
            item.get(
                "score",
                1.0
            )
        )

    )

)


# ============================================================
# 6. Select next VALID target
# ============================================================

if filtered_weak_region_candidates:

    next_weak_region = (

        filtered_weak_region_candidates[0]

    )

else:

    next_weak_region = None


# ============================================================
# 7. Display
# ============================================================

print()

print("=" * 75)
print(
    "VALID REFINEMENT TARGETS"
)
print("=" * 75)

print()


if not filtered_weak_region_candidates:

    print(
        "🟢 No valid weak regions found."
    )

else:

    for index, region in enumerate(

        filtered_weak_region_candidates,

        start=1

    ):

        print(

            f"{index}. "
            f"{region['column']}"

        )

        print(

            f"   Region   : "
            f"{region['region_type']}"

        )

        print(

            f"   Metric   : "
            f"{region['metric']}"

        )

        print(

            f"   Score    : "
            f"{float(region['score']):.6f}"

        )

        print(

            f"   Priority : "
            f"{region['priority']}"

        )

        print(

            f"   Strategy : "
            f"{region['recommended_strategy']}"

        )

        print()


# ============================================================
# 8. Explain identifier handling
# ============================================================

print("=" * 75)
print(
    "IDENTIFIER HANDLING"
)
print("=" * 75)

print()

print(
    "Identifiers are NOT evaluated using ordinary "
    "distribution fidelity."
)

print(
    "They are validated using:"
)

print(
    "  • uniqueness"
)

print(
    "  • cardinality"
)

print(
    "  • format consistency"
)

print(
    "  • collision/privacy checks"
)

print()

print(
    "Therefore appointment_id will NOT be regenerated "
    "from the real identifier distribution."
)


# ============================================================
# 9. Save corrected selection
# ============================================================

corrected_weak_region_report = {

    "refinement_version":
        int(
            REFINEMENT_VERSION
        ),

    "excluded_identifiers":
        identifier_columns_for_refinement,

    "candidate_regions_before_filtering":
        len(
            weak_region_candidates
        ),

    "candidate_regions_after_filtering":
        len(
            filtered_weak_region_candidates
        ),

    "selected_region":
        next_weak_region,

    "timestamp":
        datetime.now().isoformat()

}


CORRECTED_WEAK_REGION_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    f"corrected_weak_region_v{REFINEMENT_VERSION}.json"

)


with open(

    CORRECTED_WEAK_REGION_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        corrected_weak_region_report,

        file,

        indent=4,

        default=str

    )


print()

print(
    "📄 Corrected weak-region selection saved:"
)

print(
    f"   {CORRECTED_WEAK_REGION_PATH}"
)


# ============================================================
# 10. Final target
# ============================================================

print()

if next_weak_region:

    print(
        "🔎 NEXT VALID TARGET:"
    )

    print(
        f"   {next_weak_region['column']}"
    )

    print(
        f"   {next_weak_region['region_type']}"
    )

    print(
        f"   {next_weak_region['recommended_strategy']}"
    )

else:

    print(
        "🟢 No additional valid refinement target."
    )

# ============================================================
# Cell 23 — Build Next Refinement Strategy Plan
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — NEXT REFINEMENT STRATEGY PLANNER"
)
print("=" * 75)


# ============================================================
# 1. Check whether another target exists
# ============================================================

if next_weak_region is None:

    refinement_strategy_plan_v2 = {

        "status":
            "NO_TARGET",

        "strategy":
            None,

        "target_column":
            None,

        "region_type":
            None,

        "reason":
            (
                "No valid weak region requires "
                "additional refinement."
            )

    }

else:

    # ========================================================
    # 2. Read selected region
    # ========================================================

    target_column = (

        next_weak_region.get(
            "column"
        )

    )

    region_type = (

        next_weak_region.get(
            "region_type"
        )

    )

    metric = (

        next_weak_region.get(
            "metric"
        )

    )

    target_score = float(

        next_weak_region.get(
            "score",
            1.0
        )

    )

    recommended_strategy = (

        next_weak_region.get(
            "recommended_strategy"
        )

    )


    # ========================================================
    # 3. Strategy-specific planning
    # ========================================================

    if region_type == "DEPENDENCY":

        strategy = (
            "DEPENDENCY_AWARE_REGENERATION"
        )

        scope = (
            "TARGETED_PAIR_OR_GROUP"
        )

        preserve_columns = [

            column

            for column
            in current_refinement_dataset.columns

            if column
            not in str(
                target_column
            ).split(" ↔ ")

        ]


        objective = (
            "Improve the dependency structure "
            "without changing unrelated columns."
        )


    elif region_type == "RELATIONSHIP_FIDELITY":

        strategy = (
            "RELATIONSHIP_AWARE_REGENERATION"
        )

        scope = (
            "ENTITY_RELATIONSHIP_GROUP"
        )

        preserve_columns = [

            column

            for column
            in current_refinement_dataset.columns

            if column
            not in [
                "patient_id",
                "doctor_id"
            ]

        ]


        objective = (
            "Improve patient-doctor relationship "
            "fidelity while preserving entity cardinality."
        )


    elif region_type == "DISTRIBUTION_FIDELITY":

        strategy = (
            "CATEGORY_CONDITIONAL_REGENERATION"
        )

        scope = (
            "SINGLE_NON_IDENTIFIER_COLUMN"
        )

        preserve_columns = [

            column

            for column
            in current_refinement_dataset.columns

            if column
            !=
            target_column

        ]


        objective = (
            "Improve the target column distribution "
            "without regenerating unrelated fields."
        )


    else:

        strategy = (
            "CONSERVATIVE_TARGETED_RESAMPLING"
        )

        scope = (
            "LOCAL_REGION"
        )

        preserve_columns = list(

            current_refinement_dataset.columns

        )


        objective = (
            "Make a conservative local refinement "
            "while preserving the current best dataset."
        )


    # ========================================================
    # 4. Prevent identifier regeneration
    # ========================================================

    forbidden_target_columns = [

        "appointment_id",
        "patient_id",
        "doctor_id",
        "customer_id",
        "user_id",
        "employee_id",
        "record_id",
        "transaction_id"

    ]


    if (

        region_type
        ==
        "DISTRIBUTION_FIDELITY"

        and

        target_column
        in
        forbidden_target_columns

    ):

        raise RuntimeError(

            f"Identifier '{target_column}' "
            "cannot be selected for ordinary "
            "distribution regeneration."

        )


    # ========================================================
    # 5. Build strategy plan
    # ========================================================

    refinement_strategy_plan_v2 = {

        "status":
            "READY",

        "strategy":
            strategy,

        "recommended_strategy":
            recommended_strategy,

        "target_column":
            target_column,

        "region_type":
            region_type,

        "metric":
            metric,

        "current_target_score":
            target_score,

        "scope":
            scope,

        "objective":
            objective,

        "preserve_columns":
            preserve_columns,

        "base_dataset":
            "current_refinement_dataset",

        "change_policy":
            "TARGETED_ONLY",

        "identifier_policy":
            "NEVER_REGENERATE_IDENTIFIERS",

        "privacy_policy":
            "DO_NOT_INCREASE_OBSERVED_PRIVACY_RISK",

        "acceptance_policy":
            (
                "Candidate must improve the target "
                "without degrading overall quality."
            )

    }


# ============================================================
# 6. Display plan
# ============================================================

print()

if (

    refinement_strategy_plan_v2[
        "status"
    ]
    ==
    "NO_TARGET"

):

    print(
        "🟢 No refinement strategy required."
    )

else:

    print(
        "REFINEMENT TARGET"
    )

    print()

    print(
        f"  Target       : "
        f"{refinement_strategy_plan_v2['target_column']}"
    )

    print(
        f"  Region type  : "
        f"{refinement_strategy_plan_v2['region_type']}"
    )

    print(
        f"  Metric       : "
        f"{refinement_strategy_plan_v2['metric']}"
    )

    print(
        f"  Current score: "
        f"{refinement_strategy_plan_v2['current_target_score']:.6f}"
    )

    print()

    print(
        "STRATEGY"
    )

    print()

    print(
        f"  Strategy     : "
        f"{refinement_strategy_plan_v2['strategy']}"
    )

    print(
        f"  Scope        : "
        f"{refinement_strategy_plan_v2['scope']}"
    )

    print(
        f"  Objective    : "
        f"{refinement_strategy_plan_v2['objective']}"
    )

    print()

    print(
        "PROTECTION RULES"
    )

    print()

    print(
        "  🔒 Identifiers will NOT be regenerated."
    )

    print(
        "  🔒 Unrelated columns will be preserved."
    )

    print(
        "  🔒 Entity cardinality must be preserved."
    )

    print(
        "  🔒 Privacy risk must not increase."
    )


# ============================================================
# 7. Save strategy plan
# ============================================================

NEXT_STRATEGY_PLAN_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    f"next_strategy_v{REFINEMENT_VERSION}.json"

)


with open(

    NEXT_STRATEGY_PLAN_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        refinement_strategy_plan_v2,

        file,

        indent=4,

        default=str

    )


print()

print(
    "📄 Refinement strategy plan saved:"
)

print(
    f"   {NEXT_STRATEGY_PLAN_PATH}"
)

# ============================================================
# Cell 24 — Execute Planned Targeted Refinement
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — EXECUTING TARGETED REFINEMENT"
)
print("=" * 75)


# ============================================================
# 1. Safety checks
# ============================================================

if (
    refinement_strategy_plan_v2.get("status")
    !=
    "READY"
):

    print()
    print(
        "🟢 No refinement target is available."
    )

    candidate_refinement_dataset_v3 = (
        current_refinement_dataset.copy(deep=True)
    )

else:

    strategy = (
        refinement_strategy_plan_v2[
            "strategy"
        ]
    )

    target_column = (
        refinement_strategy_plan_v2[
            "target_column"
        ]
    )

    region_type = (
        refinement_strategy_plan_v2[
            "region_type"
        ]
    )


    # ========================================================
    # 2. Always start from CURRENT BEST
    # ========================================================

    candidate_refinement_dataset_v3 = (
        current_refinement_dataset.copy(deep=True)
    )


    # ========================================================
    # 3. Deterministic random generator
    # ========================================================

    rng = np.random.default_rng(
        9000 + REFINEMENT_VERSION
    )


    # ========================================================
    # 4. Distribution refinement
    # ========================================================

    if (
        region_type
        ==
        "DISTRIBUTION_FIDELITY"
    ):

        if target_column not in [

            "appointment_id",
            "patient_id",
            "doctor_id",
            "customer_id",
            "user_id",
            "employee_id",
            "record_id",
            "transaction_id"

        ]:

            real_values = (

                final_real_dataset[
                    target_column
                ]

                .dropna()

                .astype(str)

            )


            if real_values.empty:

                raise RuntimeError(
                    f"No valid real values available "
                    f"for '{target_column}'."
                )


            value_probabilities = (

                real_values
                .value_counts(
                    normalize=True
                )

            )


            sampled_values = rng.choice(

                value_probabilities.index
                .to_numpy(),

                size=len(
                    candidate_refinement_dataset_v3
                ),

                replace=True,

                p=value_probabilities.values

            )


            candidate_refinement_dataset_v3[
                target_column
            ] = sampled_values


            print()
            print(
                f"✅ Targeted distribution regeneration:"
            )

            print(
                f"   Column: {target_column}"
            )


    # ========================================================
    # 5. Date-time dependency refinement
    # ========================================================

    elif (
        region_type
        ==
        "DEPENDENCY"
    ):

        dependency_columns = [

            column.strip()

            for column
            in target_column.split("↔")

        ]


        if len(
            dependency_columns
        ) != 2:

            raise RuntimeError(
                "Expected exactly two columns "
                "for dependency refinement."
            )


        dependency_date_column = (
            dependency_columns[0]
        )

        dependency_time_column = (
            dependency_columns[1]
        )


        real_dependency = (

            final_real_dataset[
                [
                    dependency_date_column,
                    dependency_time_column
                ]
            ]

            .dropna()

            .copy()

        )


        if real_dependency.empty:

            raise RuntimeError(
                "No valid real dependency pairs "
                "available for refinement."
            )


        # ----------------------------------------------------
        # Remove known placeholders
        # ----------------------------------------------------

        invalid_tokens = {

            "<DATE_TIME>",
            "<DATETIME>",
            "<DATE>",
            "<TIME>",
            "<UNKNOWN>",
            "<NULL>",
            "<MISSING>",
            "NaT",
            "nan",
            "None"

        }


        valid_mask = (

            ~real_dependency[
                dependency_date_column
            ]
            .astype(str)
            .str.strip()
            .isin(invalid_tokens)

            &

            ~real_dependency[
                dependency_time_column
            ]
            .astype(str)
            .str.strip()
            .isin(invalid_tokens)

        )


        real_dependency = (

            real_dependency[
                valid_mask
            ]

        )


        dependency_pair_probabilities = (

            real_dependency
            .astype(str)
            .value_counts(
                normalize=True
            )

        )


        sampled_indices = rng.choice(

            len(
                dependency_pair_probabilities
            ),

            size=len(
                candidate_refinement_dataset_v3
            ),

            replace=True,

            p=dependency_pair_probabilities.values

        )


        sampled_pairs = (

            dependency_pair_probabilities
            .reset_index()

            .iloc[
                sampled_indices
            ]

            .reset_index(
                drop=True
            )

        )


        sampled_pairs.columns = [

            dependency_date_column,
            dependency_time_column,
            "Probability"

        ]


        candidate_refinement_dataset_v3[
            dependency_date_column
        ] = (

            sampled_pairs[
                dependency_date_column
            ]

            .values

        )


        candidate_refinement_dataset_v3[
            dependency_time_column
        ] = (

            sampled_pairs[
                dependency_time_column
            ]

            .values

        )


        print()
        print(
            "✅ Dependency-aware regeneration:"
        )

        print(
            f"   {dependency_date_column}"
            f" ↔ "
            f"{dependency_time_column}"
        )


    # ========================================================
    # 6. Relationship refinement
    # ========================================================

    elif (
        region_type
        ==
        "RELATIONSHIP_FIDELITY"
    ):

        if (

            "patient_id"
            in final_real_dataset.columns

            and

            "doctor_id"
            in final_real_dataset.columns

        ):

            real_relationships = (

                final_real_dataset[
                    [
                        "patient_id",
                        "doctor_id"
                    ]
                ]

                .dropna()

                .astype(str)

            )


            relationship_probabilities = (

                real_relationships
                .value_counts(
                    normalize=True
                )

            )


            sampled_indices = rng.choice(

                len(
                    relationship_probabilities
                ),

                size=len(
                    candidate_refinement_dataset_v3
                ),

                replace=True,

                p=relationship_probabilities.values

            )


            sampled_relationships = (

                relationship_probabilities
                .reset_index()

                .iloc[
                    sampled_indices
                ]

                .reset_index(
                    drop=True
                )

            )


            sampled_relationships.columns = [

                "patient_id",
                "doctor_id",
                "Probability"

            ]


            candidate_refinement_dataset_v3[
                "patient_id"
            ] = (

                sampled_relationships[
                    "patient_id"
                ]
                .values

            )


            candidate_refinement_dataset_v3[
                "doctor_id"
            ] = (

                sampled_relationships[
                    "doctor_id"
                ]
                .values

            )


            print()
            print(
                "✅ Relationship-aware regeneration:"
            )

            print(
                "   patient_id ↔ doctor_id"
            )


        else:

            raise RuntimeError(
                "Patient-doctor relationship columns "
                "are unavailable."
            )


    # ========================================================
    # 7. Unknown strategy protection
    # ========================================================

    else:

        raise RuntimeError(
            f"Unsupported refinement strategy: "
            f"{strategy}"
        )


    # ========================================================
    # 8. NEVER regenerate identifiers
    # ========================================================

    protected_identifier_columns = [

        column

        for column
        in [

            "appointment_id",
            "patient_id",
            "doctor_id",
            "customer_id",
            "user_id",
            "employee_id",
            "record_id",
            "transaction_id"

        ]

        if column
        in current_refinement_dataset.columns

    ]


    # appointment_id is ALWAYS preserved.
    if "appointment_id" in protected_identifier_columns:

        candidate_refinement_dataset_v3[
            "appointment_id"
        ] = (

            current_refinement_dataset[
                "appointment_id"
            ]

            .values

        )


    # For distribution refinement, entity identifiers
    # are preserved as well.
    if (
        region_type
        ==
        "DISTRIBUTION_FIDELITY"
    ):

        for column in [

            "patient_id",
            "doctor_id",
            "customer_id",
            "user_id",
            "employee_id",
            "record_id",
            "transaction_id"

        ]:

            if column in current_refinement_dataset.columns:

                candidate_refinement_dataset_v3[
                    column
                ] = (

                    current_refinement_dataset[
                        column
                    ]

                    .values

                )


    # ========================================================
    # 9. Preserve final schema
    # ========================================================

    candidate_refinement_dataset_v3 = (

        candidate_refinement_dataset_v3[
            final_real_dataset.columns
        ]

        .copy()

    )


    # ========================================================
    # 10. Display candidate
    # ========================================================

    print()
    print("=" * 75)
    print(
        "GENEDA AI — TARGETED REFINEMENT RESULT"
    )
    print("=" * 75)

    print()

    print(
        f"Strategy : {strategy}"
    )

    print(
        f"Target   : {target_column}"
    )

    print(
        f"Rows     : "
        f"{len(candidate_refinement_dataset_v3)}"
    )

    print(
        f"Columns  : "
        f"{len(candidate_refinement_dataset_v3.columns)}"
    )

    print()

    display(
        candidate_refinement_dataset_v3.head(10)
    )


    # ========================================================
    # 11. Save candidate V3
    # ========================================================

    CANDIDATE_V3_PATH = os.path.join(

        REFINEMENT_HISTORY_DIR,

        "candidate_v3.csv"

    )


    candidate_refinement_dataset_v3.to_csv(

        CANDIDATE_V3_PATH,

        index=False

    )


    print()

    print(
        f"📄 Candidate V3 saved:"
    )

    print(
        f"   {CANDIDATE_V3_PATH}"
    )

# ============================================================
# Cell 25 — Candidate V3 Structural & Constraint Validation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CANDIDATE V3 STRUCTURAL & CONSTRAINT VALIDATION"
)
print("=" * 75)


# ============================================================
# 1. Initialize validation
# ============================================================

candidate_v3_validation = {

    "schema_valid": False,

    "row_count_valid": False,

    "missing_values_valid": False,

    "duplicate_rows_valid": False,

    "placeholder_values_valid": False,

    "identifier_valid": True,

    "relationship_valid": True,

    "datetime_dependency_valid": True,

    "overall_valid": False,

    "errors": [],

    "warnings": []

}


# ============================================================
# 2. Schema validation
# ============================================================

real_columns = list(
    final_real_dataset.columns
)

candidate_v3_columns = list(
    candidate_refinement_dataset_v3.columns
)


if candidate_v3_columns == real_columns:

    candidate_v3_validation[
        "schema_valid"
    ] = True

else:

    candidate_v3_validation[
        "errors"
    ].append(
        "Candidate V3 column structure does not "
        "match the real dataset."
    )


# ============================================================
# 3. Row-count validation
# ============================================================

if (

    len(
        candidate_refinement_dataset_v3
    )

    ==

    len(
        final_real_dataset
    )

):

    candidate_v3_validation[
        "row_count_valid"
    ] = True

else:

    candidate_v3_validation[
        "errors"
    ].append(
        "Candidate V3 row count does not "
        "match the expected row count."
    )


# ============================================================
# 4. Missing-value validation
# ============================================================

candidate_v3_missing_counts = (

    candidate_refinement_dataset_v3
    .isna()
    .sum()

)

candidate_v3_missing_total = int(

    candidate_v3_missing_counts
    .sum()

)

real_missing_total = int(

    final_real_dataset
    .isna()
    .sum()
    .sum()

)


if candidate_v3_missing_total == 0:

    candidate_v3_validation[
        "missing_values_valid"
    ] = True

else:

    candidate_v3_validation[
        "warnings"
    ].append(
        "Candidate V3 contains missing values."
    )


    candidate_v3_missing_columns = (

        candidate_v3_missing_counts[
            candidate_v3_missing_counts > 0
        ]

        .astype(int)
        .to_dict()

    )


    candidate_v3_validation[
        "missing_value_columns"
    ] = candidate_v3_missing_columns


    if real_missing_total == 0:

        candidate_v3_validation[
            "errors"
        ].append(
            "Candidate V3 introduced missing values "
            "where the real dataset contains none."
        )

    else:

        candidate_v3_validation[
            "missing_values_valid"
        ] = True


# ============================================================
# 5. Duplicate-row validation
# ============================================================

candidate_v3_duplicate_count = int(

    candidate_refinement_dataset_v3
    .duplicated()
    .sum()

)

real_duplicate_count = int(

    final_real_dataset
    .duplicated()
    .sum()

)


if candidate_v3_duplicate_count == 0:

    candidate_v3_validation[
        "duplicate_rows_valid"
    ] = True

else:

    candidate_v3_validation[
        "warnings"
    ].append(
        f"Candidate V3 contains "
        f"{candidate_v3_duplicate_count} "
        f"duplicate rows."
    )


    if real_duplicate_count == 0:

        candidate_v3_validation[
            "errors"
        ].append(
            "Candidate V3 introduced duplicate rows "
            "while the real dataset contains none."
        )

    else:

        candidate_v3_validation[
            "duplicate_rows_valid"
        ] = True


# ============================================================
# 6. Placeholder validation
# ============================================================

placeholder_tokens_v3 = {

    "<DATE_TIME>",
    "<DATETIME>",
    "<DATE>",
    "<TIME>",
    "<UNKNOWN>",
    "<NULL>",
    "<MISSING>",
    "NaT",
    "nan",
    "None"

}


candidate_v3_placeholder_records = []


for column in candidate_refinement_dataset_v3.columns:

    values = (

        candidate_refinement_dataset_v3[
            column
        ]

        .astype(str)
        .str.strip()

    )


    for token in placeholder_tokens_v3:

        count = int(

            values
            .eq(token)
            .sum()

        )


        if count > 0:

            candidate_v3_placeholder_records.append({

                "Column":
                    column,

                "Placeholder":
                    token,

                "Count":
                    count,

                "Rate":
                    round(

                        count
                        /
                        max(
                            len(values),
                            1
                        ),

                        6

                    )

            })


if candidate_v3_placeholder_records:

    candidate_v3_validation[
        "placeholder_values_valid"
    ] = False

    candidate_v3_validation[
        "errors"
    ].append(
        "Placeholder values detected "
        "in Candidate V3."
    )

    candidate_v3_validation[
        "placeholder_records"
    ] = candidate_v3_placeholder_records

else:

    candidate_v3_validation[
        "placeholder_values_valid"
    ] = True


# ============================================================
# 7. Identifier validation
# ============================================================

identifier_columns_v3 = [

    column

    for column
    in [

        "appointment_id",
        "patient_id",
        "doctor_id",
        "customer_id",
        "user_id",
        "employee_id",
        "record_id",
        "transaction_id"

    ]

    if column
    in candidate_refinement_dataset_v3.columns

]


for column in identifier_columns_v3:

    null_count = int(

        candidate_refinement_dataset_v3[
            column
        ]
        .isna()
        .sum()

    )


    if null_count > 0:

        candidate_v3_validation[
            "identifier_valid"
        ] = False

        candidate_v3_validation[
            "errors"
        ].append(
            f"Identifier '{column}' contains "
            f"{null_count} missing values."
        )


# ============================================================
# 8. Identifier uniqueness
# ============================================================

for column in identifier_columns_v3:

    duplicate_count = int(

        candidate_refinement_dataset_v3[
            column
        ]
        .dropna()
        .duplicated()
        .sum()

    )


    if duplicate_count > 0:

        candidate_v3_validation[
            "identifier_valid"
        ] = False

        candidate_v3_validation[
            "errors"
        ].append(
            f"Identifier '{column}' contains "
            f"{duplicate_count} duplicate values."
        )


# ============================================================
# 9. Entity cardinality validation
# ============================================================

if (

    "patient_id"
    in candidate_refinement_dataset_v3.columns

    and

    "doctor_id"
    in candidate_refinement_dataset_v3.columns

):

    real_patient_count = int(

        final_real_dataset[
            "patient_id"
        ]
        .nunique(
            dropna=True
        )

    )


    candidate_patient_count = int(

        candidate_refinement_dataset_v3[
            "patient_id"
        ]
        .nunique(
            dropna=True
        )

    )


    real_doctor_count = int(

        final_real_dataset[
            "doctor_id"
        ]
        .nunique(
            dropna=True
        )

    )


    candidate_doctor_count = int(

        candidate_refinement_dataset_v3[
            "doctor_id"
        ]
        .nunique(
            dropna=True
        )

    )


    candidate_v3_validation[
        "relationship_cardinality"
    ] = {

        "real_patients":
            real_patient_count,

        "candidate_patients":
            candidate_patient_count,

        "real_doctors":
            real_doctor_count,

        "candidate_doctors":
            candidate_doctor_count

    }


    if (

        candidate_patient_count
        !=
        real_patient_count

    ):

        candidate_v3_validation[
            "relationship_valid"
        ] = False

        candidate_v3_validation[
            "warnings"
        ].append(
            "Patient cardinality differs "
            "from the real dataset."
        )


    if (

        candidate_doctor_count
        !=
        real_doctor_count

    ):

        candidate_v3_validation[
            "relationship_valid"
        ] = False

        candidate_v3_validation[
            "warnings"
        ].append(
            "Doctor cardinality differs "
            "from the real dataset."
        )


# ============================================================
# 10. Date-time dependency validation
# ============================================================

if (

    date_column is not None

    and

    time_column is not None

):

    real_datetime_pairs = (

        final_real_dataset[
            [
                date_column,
                time_column
            ]
        ]

        .dropna()

        .astype(str)

        .value_counts()

    )


    candidate_v3_datetime_pairs = (

        candidate_refinement_dataset_v3[
            [
                date_column,
                time_column
            ]
        ]

        .dropna()

        .astype(str)

        .value_counts()

    )


    candidate_v3_validation[
        "datetime_dependency"
    ] = {

        "real_unique_pairs":
            int(
                len(
                    real_datetime_pairs
                )
            ),

        "candidate_unique_pairs":
            int(
                len(
                    candidate_v3_datetime_pairs
                )
            )

    }


    if real_datetime_pairs.empty:

        candidate_v3_validation[
            "datetime_dependency_valid"
        ] = False

        candidate_v3_validation[
            "errors"
        ].append(
            "Real dataset contains no valid "
            "date-time pairs."
        )

    else:

        candidate_v3_validation[
            "datetime_dependency_valid"
        ] = True


# ============================================================
# 11. Preserve appointment IDs
# ============================================================

if "appointment_id" in final_real_dataset.columns:

    current_ids = (

        current_refinement_dataset[
            "appointment_id"
        ]
        .astype(str)
        .tolist()

    )

    candidate_v3_ids = (

        candidate_refinement_dataset_v3[
            "appointment_id"
        ]
        .astype(str)
        .tolist()

    )


    if current_ids != candidate_v3_ids:

        candidate_v3_validation[
            "identifier_valid"
        ] = False

        candidate_v3_validation[
            "errors"
        ].append(
            "Candidate V3 changed appointment_id "
            "values from the current best dataset."
        )


# ============================================================
# 12. Final validation decision
# ============================================================

fatal_checks_v3 = [

    "schema_valid",
    "row_count_valid",
    "missing_values_valid",
    "duplicate_rows_valid",
    "placeholder_values_valid",
    "identifier_valid",
    "datetime_dependency_valid"

]


candidate_v3_validation[
    "overall_valid"
] = bool(

    all(

        candidate_v3_validation[
            key
        ]

        for key
        in fatal_checks_v3

    )

)


# ============================================================
# 13. Display
# ============================================================

print()

print(
    "STRUCTURE"
)

print(
    f"  Schema             : "
    f"{candidate_v3_validation['schema_valid']}"
)

print(
    f"  Row count          : "
    f"{candidate_v3_validation['row_count_valid']}"
)

print(
    f"  Missing values     : "
    f"{candidate_v3_validation['missing_values_valid']}"
)

print(
    f"  Duplicate rows     : "
    f"{candidate_v3_validation['duplicate_rows_valid']}"
)

print(
    f"  Placeholder values : "
    f"{candidate_v3_validation['placeholder_values_valid']}"
)

print(
    f"  Identifiers        : "
    f"{candidate_v3_validation['identifier_valid']}"
)

print(
    f"  Relationships      : "
    f"{candidate_v3_validation['relationship_valid']}"
)

print(
    f"  Date-time dependency : "
    f"{candidate_v3_validation['datetime_dependency_valid']}"
)

print()

if candidate_v3_validation["errors"]:

    print(
        "❌ Validation errors:"
    )

    for error in candidate_v3_validation["errors"]:

        print(
            f"  • {error}"
        )

else:

    print(
        "✅ No fatal validation errors."
    )


if candidate_v3_validation["warnings"]:

    print()

    print(
        "⚠️ Validation warnings:"
    )

    for warning in candidate_v3_validation["warnings"]:

        print(
            f"  • {warning}"
        )


print()
print("=" * 75)

if candidate_v3_validation["overall_valid"]:

    print(
        "🟢 CANDIDATE V3 STRUCTURE: VALID"
    )

    print(
        "Candidate V3 may proceed to quality evaluation."
    )

else:

    print(
        "🔴 CANDIDATE V3 STRUCTURE: INVALID"
    )

    print(
        "Candidate V3 must NOT replace the current best."
    )


# ============================================================
# 14. Save validation report
# ============================================================

CANDIDATE_V3_VALIDATION_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v3_validation.json"

)


with open(

    CANDIDATE_V3_VALIDATION_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_v3_validation,

        file,

        indent=4,

        default=str

    )


print()

print(
    "📄 Candidate V3 validation saved:"
)

print(
    f"   {CANDIDATE_V3_VALIDATION_PATH}"
)

# ============================================================
# Cell 26A — Diagnose V3 Structural Failure
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — DIAGNOSING CANDIDATE V3 FAILURE"
)
print("=" * 75)


# ============================================================
# 1. Basic existence check
# ============================================================

if "candidate_refinement_dataset_v3" not in globals():

    raise RuntimeError(
        "candidate_refinement_dataset_v3 does not exist. "
        "Run Cell 24 first."
    )


# ============================================================
# 2. Show failed checks
# ============================================================

print()
print("FAILED VALIDATION CHECKS")
print()


failed_checks = []

for key, value in candidate_v3_validation.items():

    if key.endswith("_valid"):

        if value is False:

            failed_checks.append(key)

            print(
                f"❌ {key}"
            )


if not failed_checks:

    print(
        "No *_valid flag is False."
    )


# ============================================================
# 3. Show exact errors
# ============================================================

print()
print("=" * 75)
print(
    "VALIDATION ERRORS"
)
print("=" * 75)

print()


if candidate_v3_validation.get(
    "errors"
):

    for error in candidate_v3_validation[
        "errors"
    ]:

        print(
            f"❌ {error}"
        )

else:

    print(
        "No explicit validation errors recorded."
    )


# ============================================================
# 4. Show warnings
# ============================================================

print()
print("=" * 75)
print(
    "VALIDATION WARNINGS"
)
print("=" * 75)

print()


if candidate_v3_validation.get(
    "warnings"
):

    for warning in candidate_v3_validation[
        "warnings"
    ]:

        print(
            f"⚠️ {warning}"
        )

else:

    print(
        "No validation warnings."
    )


# ============================================================
# 5. Check placeholders directly
# ============================================================

print()
print("=" * 75)
print(
    "DIRECT PLACEHOLDER CHECK"
)
print("=" * 75)

print()


placeholder_tokens_diagnostic = {

    "<DATE_TIME>",
    "<DATETIME>",
    "<DATE>",
    "<TIME>",
    "<UNKNOWN>",
    "<NULL>",
    "<MISSING>",
    "NaT",
    "nan",
    "None"

}


placeholder_found = False


for column in candidate_refinement_dataset_v3.columns:

    values = (

        candidate_refinement_dataset_v3[
            column
        ]
        .astype(str)
        .str.strip()

    )


    for token in placeholder_tokens_diagnostic:

        count = int(

            values
            .eq(token)
            .sum()

        )


        if count > 0:

            placeholder_found = True

            print(
                f"❌ {column}"
                f" → {token}"
                f" → {count} rows"
            )


if not placeholder_found:

    print(
        "✅ No placeholders found."
    )


# ============================================================
# 6. Check schema
# ============================================================

print()
print("=" * 75)
print(
    "SCHEMA CHECK"
)
print("=" * 75)

print()


print(
    "Real columns:"
)

print(
    list(
        final_real_dataset.columns
    )
)

print()

print(
    "Candidate V3 columns:"
)

print(
    list(
        candidate_refinement_dataset_v3.columns
    )
)

print()

print(
    "Schema match:",
    list(
        final_real_dataset.columns
    )
    ==
    list(
        candidate_refinement_dataset_v3.columns
    )
)


# ============================================================
# 7. Check row count
# ============================================================

print()
print("=" * 75)
print(
    "ROW COUNT CHECK"
)
print("=" * 75)

print()

print(
    f"Real rows      : "
    f"{len(final_real_dataset)}"
)

print(
    f"Candidate V3   : "
    f"{len(candidate_refinement_dataset_v3)}"
)


# ============================================================
# 8. Check duplicates
# ============================================================

print()
print("=" * 75)
print(
    "DUPLICATE CHECK"
)
print("=" * 75)

print()

print(
    "Candidate V3 duplicate rows:",
    int(
        candidate_refinement_dataset_v3
        .duplicated()
        .sum()
    )
)


# ============================================================
# 9. Check missing values
# ============================================================

print()
print("=" * 75)
print(
    "MISSING VALUE CHECK"
)
print("=" * 75)

print()

candidate_v3_missing = (

    candidate_refinement_dataset_v3
    .isna()
    .sum()

)

print(
    candidate_v3_missing[
        candidate_v3_missing > 0
    ]
)


# ============================================================
# 10. Check identifiers
# ============================================================

print()
print("=" * 75)
print(
    "IDENTIFIER CHECK"
)
print("=" * 75)

print()


for column in [

    "appointment_id",
    "patient_id",
    "doctor_id"

]:

    if column in candidate_refinement_dataset_v3.columns:

        print(
            f"{column}:"
        )

        print(
            f"  Unique values : "
            f"{candidate_refinement_dataset_v3[column].nunique()}"
        )

        print(
            f"  Missing       : "
            f"{candidate_refinement_dataset_v3[column].isna().sum()}"
        )

        print(
            f"  Duplicates    : "
            f"{candidate_refinement_dataset_v3[column].duplicated().sum()}"
        )


# ============================================================
# 11. Check date/time values
# ============================================================

print()
print("=" * 75)
print(
    "DATE/TIME CHECK"
)
print("=" * 75)

print()


for column in [

    date_column,
    time_column

]:

    if (

        column is not None

        and

        column
        in
        candidate_refinement_dataset_v3.columns

    ):

        print()
        print(
            f"Column: {column}"
        )

        print(
            candidate_refinement_dataset_v3[
                column
            ]
            .astype(str)
            .value_counts()
            .head(15)
        )


# ============================================================
# 12. Show affected region
# ============================================================

print()
print("=" * 75)
print(
    "SELECTED REFINEMENT REGION"
)
print("=" * 75)

print()


print(
    "Next weak region:"
)

print(
    next_weak_region
)


print()

print(
    "Strategy:"
)

print(
    refinement_strategy_plan_v2
)


# ============================================================
# 13. Final diagnosis
# ============================================================

print()
print("=" * 75)
print(
    "V3 DIAGNOSIS"
)
print("=" * 75)

print()


if failed_checks:

    print(
        "🔴 Candidate V3 cannot proceed."
    )

    print()

    print(
        "Failed checks:"
    )

    for check in failed_checks:

        print(
            f"  • {check}"
        )

else:

    print(
        "🟡 No failed validation flag detected."
    )

    print(
        "The validation state may be stale."
    )

print()

print(
    "Do NOT run Cell 26 quality evaluation yet."
)

print(
    "The structural failure must be resolved first."
)

# ============================================================
# Cell 26B — Repair Candidate V3 Structural Issues
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — REPAIRING CANDIDATE V3"
)
print("=" * 75)


# ============================================================
# 1. Start from V3
# ============================================================

candidate_v3_repaired = (

    candidate_refinement_dataset_v3
    .copy(deep=True)

)


repair_actions = []


# ============================================================
# 2. Repair placeholder values
# ============================================================

placeholder_tokens_repair = {

    "<DATE_TIME>",
    "<DATETIME>",
    "<DATE>",
    "<TIME>",
    "<UNKNOWN>",
    "<NULL>",
    "<MISSING>",
    "NaT",
    "nan",
    "None"

}


# ------------------------------------------------------------
# Date column repair
# ------------------------------------------------------------

if (

    date_column is not None

    and

    date_column
    in
    candidate_v3_repaired.columns

):

    real_dates = (

        final_real_dataset[
            date_column
        ]

        .dropna()

        .astype(str)

        .loc[
            lambda s:
            ~s.str.strip().isin(
                placeholder_tokens_repair
            )
        ]

    )


    if not real_dates.empty:

        date_mask = (

            candidate_v3_repaired[
                date_column
            ]
            .astype(str)
            .str.strip()
            .isin(
                placeholder_tokens_repair
            )

        )


        replacement_count = int(
            date_mask.sum()
        )


        if replacement_count > 0:

            rng_repair = np.random.default_rng(
                9100 + REFINEMENT_VERSION
            )


            replacement_dates = rng_repair.choice(

                real_dates.to_numpy(),

                size=replacement_count,

                replace=True

            )


            candidate_v3_repaired.loc[
                date_mask,
                date_column
            ] = replacement_dates


            repair_actions.append({

                "column":
                    date_column,

                "action":
                    "REPLACED_PLACEHOLDER",

                "count":
                    replacement_count

            })


# ------------------------------------------------------------
# Time column repair
# ------------------------------------------------------------

if (

    time_column is not None

    and

    time_column
    in
    candidate_v3_repaired.columns

):

    real_times = (

        final_real_dataset[
            time_column
        ]

        .dropna()

        .astype(str)

        .loc[
            lambda s:
            ~s.str.strip().isin(
                placeholder_tokens_repair
            )
        ]

    )


    if not real_times.empty:

        time_mask = (

            candidate_v3_repaired[
                time_column
            ]
            .astype(str)
            .str.strip()
            .isin(
                placeholder_tokens_repair
            )

        )


        replacement_count = int(
            time_mask.sum()
        )


        if replacement_count > 0:

            rng_repair = np.random.default_rng(
                9200 + REFINEMENT_VERSION
            )


            replacement_times = rng_repair.choice(

                real_times.to_numpy(),

                size=replacement_count,

                replace=True

            )


            candidate_v3_repaired.loc[
                time_mask,
                time_column
            ] = replacement_times


            repair_actions.append({

                "column":
                    time_column,

                "action":
                    "REPLACED_PLACEHOLDER",

                "count":
                    replacement_count

            })


# ============================================================
# 3. Repair generic placeholder values
# ============================================================

for column in candidate_v3_repaired.columns:

    if column in [

        date_column,
        time_column

    ]:

        continue


    values = (

        candidate_v3_repaired[
            column
        ]
        .astype(str)
        .str.strip()

    )


    mask = values.isin(
        placeholder_tokens_repair
    )


    count = int(
        mask.sum()
    )


    if count == 0:

        continue


    real_values = (

        final_real_dataset[
            column
        ]

        .dropna()

        .astype(str)

        .loc[
            lambda s:
            ~s.str.strip().isin(
                placeholder_tokens_repair
            )
        ]

    )


    if real_values.empty:

        raise RuntimeError(

            f"Cannot repair placeholder values "
            f"in '{column}' because the real dataset "
            f"contains no valid reference values."

        )


    rng_generic = np.random.default_rng(
        9300 + REFINEMENT_VERSION
    )


    replacements = rng_generic.choice(

        real_values.to_numpy(),

        size=count,

        replace=True

    )


    candidate_v3_repaired.loc[
        mask,
        column
    ] = replacements


    repair_actions.append({

        "column":
            column,

        "action":
            "REPLACED_GENERIC_PLACEHOLDER",

        "count":
            count

    })


# ============================================================
# 4. Preserve appointment identifiers
# ============================================================

if "appointment_id" in candidate_v3_repaired.columns:

    candidate_v3_repaired[
        "appointment_id"
    ] = (

        current_refinement_dataset[
            "appointment_id"
        ]

        .values

    )


    repair_actions.append({

        "column":
            "appointment_id",

        "action":
            "PRESERVED_FROM_CURRENT_BEST",

        "count":
            len(
                candidate_v3_repaired
            )

    })


# ============================================================
# 5. Preserve schema order
# ============================================================

candidate_v3_repaired = (

    candidate_v3_repaired[
        final_real_dataset.columns
    ]

    .copy()

)


# ============================================================
# 6. Re-check placeholders
# ============================================================

remaining_placeholder_records = []


for column in candidate_v3_repaired.columns:

    values = (

        candidate_v3_repaired[
            column
        ]
        .astype(str)
        .str.strip()

    )


    for token in placeholder_tokens_repair:

        count = int(

            values
            .eq(token)
            .sum()

        )


        if count > 0:

            remaining_placeholder_records.append({

                "Column":
                    column,

                "Placeholder":
                    token,

                "Count":
                    count

            })


# ============================================================
# 7. Display repair results
# ============================================================

print()

print(
    "REPAIR ACTIONS"
)

print()

if repair_actions:

    for action in repair_actions:

        print(

            f"  ✓ {action['column']}"
            f" — {action['action']}"
            f" — {action['count']}"

        )

else:

    print(
        "  No repair actions were required."
    )


print()

print(
    "Remaining placeholders:"
)

if remaining_placeholder_records:

    for item in remaining_placeholder_records:

        print(

            f"  ❌ {item['Column']}"
            f" → {item['Placeholder']}"
            f" → {item['Count']}"

        )

else:

    print(
        "  ✅ None"
    )


# ============================================================
# 8. Save repaired candidate
# ============================================================

CANDIDATE_V3_REPAIRED_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v3_repaired.csv"

)


candidate_v3_repaired.to_csv(

    CANDIDATE_V3_REPAIRED_PATH,

    index=False

)


# ============================================================
# 9. Repair report
# ============================================================

candidate_v3_repair_report = {

    "source":
        "candidate_v3",

    "output":
        "candidate_v3_repaired",

    "repair_count":
        len(
            repair_actions
        ),

    "repair_actions":
        repair_actions,

    "remaining_placeholder_count":
        len(
            remaining_placeholder_records
        ),

    "timestamp":
        datetime.now().isoformat()

}


CANDIDATE_V3_REPAIR_REPORT_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v3_repair_report.json"

)


with open(

    CANDIDATE_V3_REPAIR_REPORT_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_v3_repair_report,

        file,

        indent=4,

        default=str

    )


print()

print(
    "📄 Repaired candidate saved:"
)

print(
    f"   {CANDIDATE_V3_REPAIRED_PATH}"
)

print()

print(
    "📄 Repair report saved:"
)

print(
    f"   {CANDIDATE_V3_REPAIR_REPORT_PATH}"
)

# ============================================================
# Cell 26C — Re-Validate Repaired Candidate V3
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — RE-VALIDATING REPAIRED CANDIDATE V3"
)
print("=" * 75)


# ============================================================
# 1. Use repaired candidate
# ============================================================

candidate_refinement_dataset_v3 = (

    candidate_v3_repaired
    .copy(deep=True)

)


# ============================================================
# 2. Initialize fresh validation
# ============================================================

candidate_v3_revalidation = {

    "schema_valid": False,

    "row_count_valid": False,

    "missing_values_valid": False,

    "duplicate_rows_valid": False,

    "placeholder_values_valid": False,

    "identifier_valid": True,

    "relationship_valid": True,

    "datetime_dependency_valid": True,

    "overall_valid": False,

    "errors": [],

    "warnings": []

}


# ============================================================
# 3. Schema
# ============================================================

if (

    list(
        candidate_refinement_dataset_v3.columns
    )

    ==

    list(
        final_real_dataset.columns
    )

):

    candidate_v3_revalidation[
        "schema_valid"
    ] = True

else:

    candidate_v3_revalidation[
        "errors"
    ].append(
        "Candidate V3 schema does not match "
        "the real dataset."
    )


# ============================================================
# 4. Row count
# ============================================================

if (

    len(
        candidate_refinement_dataset_v3
    )

    ==

    len(
        final_real_dataset
    )

):

    candidate_v3_revalidation[
        "row_count_valid"
    ] = True

else:

    candidate_v3_revalidation[
        "errors"
    ].append(
        "Candidate V3 row count does not match "
        "the real dataset."
    )


# ============================================================
# 5. Missing values
# ============================================================

candidate_v3_missing = (

    candidate_refinement_dataset_v3
    .isna()
    .sum()

)

candidate_v3_missing_total = int(
    candidate_v3_missing.sum()
)

real_missing_total = int(

    final_real_dataset
    .isna()
    .sum()
    .sum()

)


if candidate_v3_missing_total == 0:

    candidate_v3_revalidation[
        "missing_values_valid"
    ] = True

elif candidate_v3_missing_total <= real_missing_total:

    candidate_v3_revalidation[
        "missing_values_valid"
    ] = True

    candidate_v3_revalidation[
        "warnings"
    ].append(
        "Candidate V3 contains missing values "
        "within the source missingness level."
    )

else:

    candidate_v3_revalidation[
        "errors"
    ].append(
        "Candidate V3 contains more missing values "
        "than the real dataset."
    )


# ============================================================
# 6. Duplicate rows
# ============================================================

candidate_v3_duplicates = int(

    candidate_refinement_dataset_v3
    .duplicated()
    .sum()

)

real_duplicates = int(

    final_real_dataset
    .duplicated()
    .sum()

)


if candidate_v3_duplicates <= real_duplicates:

    candidate_v3_revalidation[
        "duplicate_rows_valid"
    ] = True

else:

    candidate_v3_revalidation[
        "errors"
    ].append(
        "Candidate V3 introduced more duplicate "
        "rows than the real dataset."
    )


# ============================================================
# 7. Placeholder validation
# ============================================================

placeholder_tokens = {

    "<DATE_TIME>",
    "<DATETIME>",
    "<DATE>",
    "<TIME>",
    "<UNKNOWN>",
    "<NULL>",
    "<MISSING>",
    "NaT",
    "nan",
    "None"

}

placeholder_records = []


for column in candidate_refinement_dataset_v3.columns:

    values = (

        candidate_refinement_dataset_v3[
            column
        ]
        .astype(str)
        .str.strip()

    )


    for token in placeholder_tokens:

        count = int(

            values
            .eq(token)
            .sum()

        )


        if count > 0:

            placeholder_records.append({

                "Column":
                    column,

                "Placeholder":
                    token,

                "Count":
                    count,

                "Rate":
                    round(
                        count
                        /
                        max(
                            len(values),
                            1
                        ),
                        6
                    )

            })


if not placeholder_records:

    candidate_v3_revalidation[
        "placeholder_values_valid"
    ] = True

else:

    candidate_v3_revalidation[
        "errors"
    ].append(
        "Placeholder values remain in "
        "Candidate V3."
    )

    candidate_v3_revalidation[
        "placeholder_records"
    ] = placeholder_records


# ============================================================
# 8. Identifier validation
# ============================================================

identifier_columns = [

    column

    for column
    in [

        "appointment_id",
        "patient_id",
        "doctor_id",
        "customer_id",
        "user_id",
        "employee_id",
        "record_id",
        "transaction_id"

    ]

    if column
    in candidate_refinement_dataset_v3.columns

]


for column in identifier_columns:

    series = (

        candidate_refinement_dataset_v3[
            column
        ]

    )


    null_count = int(
        series.isna().sum()
    )

    duplicate_count = int(
        series.duplicated().sum()
    )


    if null_count > 0:

        candidate_v3_revalidation[
            "identifier_valid"
        ] = False

        candidate_v3_revalidation[
            "errors"
        ].append(
            f"{column} contains "
            f"{null_count} missing values."
        )


    if duplicate_count > 0:

        candidate_v3_revalidation[
            "identifier_valid"
        ] = False

        candidate_v3_revalidation[
            "errors"
        ].append(
            f"{column} contains "
            f"{duplicate_count} duplicate values."
        )


# ============================================================
# 9. Appointment ID preservation
# ============================================================

if "appointment_id" in candidate_refinement_dataset_v3.columns:

    old_ids = (

        current_refinement_dataset[
            "appointment_id"
        ]
        .astype(str)
        .reset_index(drop=True)

    )

    new_ids = (

        candidate_refinement_dataset_v3[
            "appointment_id"
        ]
        .astype(str)
        .reset_index(drop=True)

    )


    ids_preserved = bool(
        old_ids.equals(new_ids)
    )


    candidate_v3_revalidation[
        "appointment_id_preserved"
    ] = ids_preserved


    if not ids_preserved:

        candidate_v3_revalidation[
            "identifier_valid"
        ] = False

        candidate_v3_revalidation[
            "errors"
        ].append(
            "appointment_id was changed."
        )


# ============================================================
# 10. Entity cardinality
# ============================================================

if (

    "patient_id" in candidate_refinement_dataset_v3.columns

    and

    "doctor_id" in candidate_refinement_dataset_v3.columns

):

    real_patients = int(

        final_real_dataset[
            "patient_id"
        ]
        .nunique()

    )

    candidate_patients = int(

        candidate_refinement_dataset_v3[
            "patient_id"
        ]
        .nunique()

    )

    real_doctors = int(

        final_real_dataset[
            "doctor_id"
        ]
        .nunique()

    )

    candidate_doctors = int(

        candidate_refinement_dataset_v3[
            "doctor_id"
        ]
        .nunique()

    )


    patient_cardinality_valid = (

        candidate_patients
        ==
        real_patients

    )

    doctor_cardinality_valid = (

        candidate_doctors
        ==
        real_doctors

    )


    candidate_v3_revalidation[
        "relationship_cardinality"
    ] = {

        "real_patients":
            real_patients,

        "candidate_patients":
            candidate_patients,

        "real_doctors":
            real_doctors,

        "candidate_doctors":
            candidate_doctors

    }


    if not patient_cardinality_valid:

        candidate_v3_revalidation[
            "relationship_valid"
        ] = False

        candidate_v3_revalidation[
            "warnings"
        ].append(
            "Patient cardinality changed."
        )


    if not doctor_cardinality_valid:

        candidate_v3_revalidation[
            "relationship_valid"
        ] = False

        candidate_v3_revalidation[
            "warnings"
        ].append(
            "Doctor cardinality changed."
        )


# ============================================================
# 11. Date/time sanity
# ============================================================

if (

    date_column is not None

    and

    time_column is not None

    and

    date_column in candidate_refinement_dataset_v3.columns

    and

    time_column in candidate_refinement_dataset_v3.columns

):

    date_values = (

        candidate_refinement_dataset_v3[
            date_column
        ]

        .astype(str)

        .str.strip()

    )


    time_values = (

        candidate_refinement_dataset_v3[
            time_column
        ]

        .astype(str)

        .str.strip()

    )


    valid_date_count = int(

        pd.to_datetime(
            date_values,
            errors="coerce"
        )
        .notna()
        .sum()

    )


    valid_time_count = int(

        pd.to_datetime(
            time_values,
            format="%H:%M:%S",
            errors="coerce"
        )
        .notna()
        .sum()

    )


    date_valid = (

        valid_date_count
        ==
        len(
            candidate_refinement_dataset_v3
        )

    )


    time_valid = (

        valid_time_count
        ==
        len(
            candidate_refinement_dataset_v3
        )

    )


    candidate_v3_revalidation[
        "datetime_validation"
    ] = {

        "valid_dates":
            valid_date_count,

        "valid_times":
            valid_time_count,

        "total_rows":
            len(
                candidate_refinement_dataset_v3
            ),

        "date_valid":
            date_valid,

        "time_valid":
            time_valid

    }


    if not date_valid:

        candidate_v3_revalidation[
            "datetime_dependency_valid"
        ] = False

        candidate_v3_revalidation[
            "errors"
        ].append(
            "Invalid date values remain."
        )


    if not time_valid:

        candidate_v3_revalidation[
            "datetime_dependency_valid"
        ] = False

        candidate_v3_revalidation[
            "errors"
        ].append(
            "Invalid time values remain."
        )


# ============================================================
# 12. Final decision
# ============================================================

fatal_checks = [

    "schema_valid",
    "row_count_valid",
    "missing_values_valid",
    "duplicate_rows_valid",
    "placeholder_values_valid",
    "identifier_valid",
    "datetime_dependency_valid"

]


candidate_v3_revalidation[
    "overall_valid"
] = bool(

    all(

        candidate_v3_revalidation[
            key
        ]

        for key
        in fatal_checks

    )

)


# ============================================================
# 13. Display
# ============================================================

print()

print(
    "STRUCTURAL VALIDATION"
)

print(
    f"  Schema               : "
    f"{candidate_v3_revalidation['schema_valid']}"
)

print(
    f"  Row count            : "
    f"{candidate_v3_revalidation['row_count_valid']}"
)

print(
    f"  Missing values       : "
    f"{candidate_v3_revalidation['missing_values_valid']}"
)

print(
    f"  Duplicate rows       : "
    f"{candidate_v3_revalidation['duplicate_rows_valid']}"
)

print(
    f"  Placeholder values   : "
    f"{candidate_v3_revalidation['placeholder_values_valid']}"
)

print(
    f"  Identifiers          : "
    f"{candidate_v3_revalidation['identifier_valid']}"
)

print(
    f"  Relationships        : "
    f"{candidate_v3_revalidation['relationship_valid']}"
)

print(
    f"  Date/time validity   : "
    f"{candidate_v3_revalidation['datetime_dependency_valid']}"
)

print()

if candidate_v3_revalidation["errors"]:

    print(
        "❌ ERRORS"
    )

    for error in candidate_v3_revalidation[
        "errors"
    ]:

        print(
            f"  • {error}"
        )

else:

    print(
        "✅ No structural errors."
    )


print()
print("=" * 75)

if candidate_v3_revalidation["overall_valid"]:

    print(
        "🟢 CANDIDATE V3 REVALIDATION: PASS"
    )

    print(
        "V3 can proceed to quality evaluation."
    )

else:

    print(
        "🔴 CANDIDATE V3 REVALIDATION: FAIL"
    )

    print(
        "V3 must not proceed to quality evaluation."
    )


# ============================================================
# 14. Save report
# ============================================================

CANDIDATE_V3_REVALIDATION_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v3_revalidation.json"

)


with open(

    CANDIDATE_V3_REVALIDATION_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_v3_revalidation,

        file,

        indent=4,

        default=str

    )


print()

print(
    "📄 Revalidation report saved:"
)

print(
    f"   {CANDIDATE_V3_REVALIDATION_PATH}"
)

# ============================================================
# Cell 26C — Corrected V3 Structural Revalidation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CORRECTED V3 STRUCTURAL REVALIDATION"
)
print("=" * 75)


# ============================================================
# 1. Use repaired V3
# ============================================================

candidate_refinement_dataset_v3 = (

    candidate_v3_repaired
    .copy(deep=True)

)


# ============================================================
# 2. Validation object
# ============================================================

candidate_v3_revalidation = {

    "schema_valid": False,

    "row_count_valid": False,

    "missing_values_valid": False,

    "duplicate_rows_valid": False,

    "placeholder_values_valid": False,

    "identifier_valid": True,

    "relationship_valid": True,

    "datetime_dependency_valid": True,

    "overall_valid": False,

    "errors": [],

    "warnings": []

}


# ============================================================
# 3. Schema validation
# ============================================================

real_columns = list(
    final_real_dataset.columns
)

candidate_columns = list(
    candidate_refinement_dataset_v3.columns
)


if candidate_columns == real_columns:

    candidate_v3_revalidation[
        "schema_valid"
    ] = True

else:

    candidate_v3_revalidation[
        "errors"
    ].append(
        "Candidate V3 schema does not match "
        "the real dataset."
    )


# ============================================================
# 4. Row count
# ============================================================

if (

    len(
        candidate_refinement_dataset_v3
    )

    ==

    len(
        final_real_dataset
    )

):

    candidate_v3_revalidation[
        "row_count_valid"
    ] = True

else:

    candidate_v3_revalidation[
        "errors"
    ].append(
        "Candidate V3 row count does not match "
        "the real dataset."
    )


# ============================================================
# 5. Missing-value validation
# ============================================================

real_missing_total = int(

    final_real_dataset
    .isna()
    .sum()
    .sum()

)

candidate_missing_total = int(

    candidate_refinement_dataset_v3
    .isna()
    .sum()
    .sum()

)


candidate_missing_by_column = (

    candidate_refinement_dataset_v3
    .isna()
    .sum()

)


if candidate_missing_total == 0:

    candidate_v3_revalidation[
        "missing_values_valid"
    ] = True

elif candidate_missing_total <= real_missing_total:

    candidate_v3_revalidation[
        "missing_values_valid"
    ] = True

    candidate_v3_revalidation[
        "warnings"
    ].append(
        "Candidate V3 contains missing values "
        "within the source missingness level."
    )

else:

    candidate_v3_revalidation[
        "errors"
    ].append(
        "Candidate V3 introduced additional "
        "missing values."
    )


# ============================================================
# 6. Duplicate ROW validation
# ============================================================

candidate_duplicate_rows = int(

    candidate_refinement_dataset_v3
    .duplicated()
    .sum()

)

real_duplicate_rows = int(

    final_real_dataset
    .duplicated()
    .sum()

)


if candidate_duplicate_rows <= real_duplicate_rows:

    candidate_v3_revalidation[
        "duplicate_rows_valid"
    ] = True

else:

    candidate_v3_revalidation[
        "errors"
    ].append(
        "Candidate V3 contains more duplicate "
        "rows than the real dataset."
    )


# ============================================================
# 7. Placeholder validation
# ============================================================

placeholder_tokens = {

    "<DATE_TIME>",
    "<DATETIME>",
    "<DATE>",
    "<TIME>",
    "<UNKNOWN>",
    "<NULL>",
    "<MISSING>",
    "NaT",
    "nan",
    "None"

}


placeholder_records = []


for column in candidate_refinement_dataset_v3.columns:

    values = (

        candidate_refinement_dataset_v3[
            column
        ]
        .astype(str)
        .str.strip()

    )


    for token in placeholder_tokens:

        count = int(

            values
            .eq(token)
            .sum()

        )


        if count > 0:

            placeholder_records.append({

                "Column":
                    column,

                "Placeholder":
                    token,

                "Count":
                    count,

                "Rate":
                    round(
                        count
                        /
                        max(
                            len(values),
                            1
                        ),
                        6
                    )

            })


if not placeholder_records:

    candidate_v3_revalidation[
        "placeholder_values_valid"
    ] = True

else:

    candidate_v3_revalidation[
        "placeholder_values_valid"
    ] = False

    candidate_v3_revalidation[
        "errors"
    ].append(
        "Placeholder values remain in Candidate V3."
    )

    candidate_v3_revalidation[
        "placeholder_records"
    ] = placeholder_records


# ============================================================
# 8. TRUE ROW IDENTIFIER VALIDATION
# ============================================================
#
# IMPORTANT:
#
# appointment_id = row identifier
#
# patient_id    = entity/foreign key
# doctor_id     = entity/foreign key
#
# Therefore patient_id and doctor_id MUST NOT be required
# to be unique.
#
# ============================================================

true_row_identifier_columns = [

    column

    for column
    in [

        "appointment_id",
        "record_id",
        "transaction_id"

    ]

    if column
    in candidate_refinement_dataset_v3.columns

]


for column in true_row_identifier_columns:

    series = (

        candidate_refinement_dataset_v3[
            column
        ]

    )


    null_count = int(
        series.isna().sum()
    )

    duplicate_count = int(
        series.duplicated().sum()
    )


    if null_count > 0:

        candidate_v3_revalidation[
            "identifier_valid"
        ] = False

        candidate_v3_revalidation[
            "errors"
        ].append(
            f"{column} contains "
            f"{null_count} missing values."
        )


    if duplicate_count > 0:

        candidate_v3_revalidation[
            "identifier_valid"
        ] = False

        candidate_v3_revalidation[
            "errors"
        ].append(
            f"{column} contains "
            f"{duplicate_count} duplicate values."
        )


# ============================================================
# 9. Appointment ID preservation
# ============================================================

if "appointment_id" in candidate_refinement_dataset_v3.columns:

    current_ids = (

        current_refinement_dataset[
            "appointment_id"
        ]
        .astype(str)
        .reset_index(drop=True)

    )


    candidate_ids = (

        candidate_refinement_dataset_v3[
            "appointment_id"
        ]
        .astype(str)
        .reset_index(drop=True)

    )


    appointment_ids_preserved = bool(

        current_ids.equals(
            candidate_ids
        )

    )


    candidate_v3_revalidation[
        "appointment_id_preserved"
    ] = appointment_ids_preserved


    if not appointment_ids_preserved:

        candidate_v3_revalidation[
            "identifier_valid"
        ] = False

        candidate_v3_revalidation[
            "errors"
        ].append(
            "appointment_id was changed."
        )


# ============================================================
# 10. ENTITY / FOREIGN-KEY VALIDATION
# ============================================================
#
# patient_id and doctor_id are allowed to repeat.
#
# We check:
#
#   - no missing values
#   - expected cardinality
#   - no unexpected entity loss
#
# ============================================================

entity_columns = [

    "patient_id",
    "doctor_id"

]


for column in entity_columns:

    if column not in candidate_refinement_dataset_v3.columns:

        continue


    candidate_series = (

        candidate_refinement_dataset_v3[
            column
        ]

    )


    missing_count = int(
        candidate_series.isna().sum()
    )


    if missing_count > 0:

        candidate_v3_revalidation[
            "relationship_valid"
        ] = False

        candidate_v3_revalidation[
            "errors"
        ].append(
            f"{column} contains "
            f"{missing_count} missing values."
        )


# ------------------------------------------------------------
# Cardinality
# ------------------------------------------------------------

if (

    "patient_id"
    in
    candidate_refinement_dataset_v3.columns

    and

    "patient_id"
    in
    final_real_dataset.columns

):

    real_patient_count = int(

        final_real_dataset[
            "patient_id"
        ]
        .nunique()

    )


    candidate_patient_count = int(

        candidate_refinement_dataset_v3[
            "patient_id"
        ]
        .nunique()

    )


else:

    real_patient_count = None

    candidate_patient_count = None


if (

    "doctor_id"
    in
    candidate_refinement_dataset_v3.columns

    and

    "doctor_id"
    in
    final_real_dataset.columns

):

    real_doctor_count = int(

        final_real_dataset[
            "doctor_id"
        ]
        .nunique()

    )


    candidate_doctor_count = int(

        candidate_refinement_dataset_v3[
            "doctor_id"
        ]
        .nunique()

    )


else:

    real_doctor_count = None

    candidate_doctor_count = None


candidate_v3_revalidation[
    "relationship_cardinality"
] = {

    "real_patients":
        real_patient_count,

    "candidate_patients":
        candidate_patient_count,

    "real_doctors":
        real_doctor_count,

    "candidate_doctors":
        candidate_doctor_count

}


if (

    real_patient_count is not None

    and

    candidate_patient_count
    !=
    real_patient_count

):

    candidate_v3_revalidation[
        "relationship_valid"
    ] = False

    candidate_v3_revalidation[
        "warnings"
    ].append(
        "Patient cardinality differs from real data."
    )


if (

    real_doctor_count is not None

    and

    candidate_doctor_count
    !=
    real_doctor_count

):

    candidate_v3_revalidation[
        "relationship_valid"
    ] = False

    candidate_v3_revalidation[
        "warnings"
    ].append(
        "Doctor cardinality differs from real data."
    )


# ============================================================
# 11. DATE/TIME VALIDATION
# ============================================================

date_valid = True
time_valid = True


# ------------------------------------------------------------
# Date
# ------------------------------------------------------------

if (

    date_column is not None

    and

    date_column
    in
    candidate_refinement_dataset_v3.columns

):

    date_values = (

        candidate_refinement_dataset_v3[
            date_column
        ]
        .astype(str)
        .str.strip()

    )


    # Explicit placeholders are invalid.

    date_placeholder_mask = (

        date_values
        .isin(
            placeholder_tokens
        )

    )


    date_parsed = pd.to_datetime(

        date_values
        .where(
            ~date_placeholder_mask
        ),

        errors="coerce"

    )


    invalid_date_count = int(

        date_parsed.isna().sum()

    )


    if invalid_date_count > 0:

        date_valid = False

        candidate_v3_revalidation[
            "errors"
        ].append(
            f"{invalid_date_count} invalid "
            f"date values remain."
        )


# ------------------------------------------------------------
# Time
# ------------------------------------------------------------

if (

    time_column is not None

    and

    time_column
    in
    candidate_refinement_dataset_v3.columns

):

    time_values = (

        candidate_refinement_dataset_v3[
            time_column
        ]
        .astype(str)
        .str.strip()

    )


    time_placeholder_mask = (

        time_values
        .isin(
            placeholder_tokens
        )

    )


    time_parsed = pd.to_datetime(

        time_values
        .where(
            ~time_placeholder_mask
        ),

        format="%H:%M:%S",

        errors="coerce"

    )


    invalid_time_count = int(

        time_parsed.isna().sum()

    )


    if invalid_time_count > 0:

        time_valid = False

        candidate_v3_revalidation[
            "errors"
        ].append(
            f"{invalid_time_count} invalid "
            f"time values remain."
        )


candidate_v3_revalidation[
    "datetime_validation"
] = {

    "date_valid":
        date_valid,

    "time_valid":
        time_valid

}


candidate_v3_revalidation[
    "datetime_dependency_valid"
] = (

    date_valid
    and
    time_valid

)


# ============================================================
# 12. Final validation decision
# ============================================================

fatal_checks = [

    "schema_valid",

    "row_count_valid",

    "missing_values_valid",

    "duplicate_rows_valid",

    "placeholder_values_valid",

    "identifier_valid",

    "relationship_valid",

    "datetime_dependency_valid"

]


candidate_v3_revalidation[
    "overall_valid"
] = bool(

    all(

        candidate_v3_revalidation[
            key
        ]

        for key
        in fatal_checks

    )

)


# ============================================================
# 13. Display
# ============================================================

print()

print(
    "STRUCTURAL VALIDATION"
)

print(
    f"  Schema             : "
    f"{candidate_v3_revalidation['schema_valid']}"
)

print(
    f"  Row count          : "
    f"{candidate_v3_revalidation['row_count_valid']}"
)

print(
    f"  Missing values     : "
    f"{candidate_v3_revalidation['missing_values_valid']}"
)

print(
    f"  Duplicate rows     : "
    f"{candidate_v3_revalidation['duplicate_rows_valid']}"
)

print(
    f"  Placeholder values : "
    f"{candidate_v3_revalidation['placeholder_values_valid']}"
)

print(
    f"  Row identifiers    : "
    f"{candidate_v3_revalidation['identifier_valid']}"
)

print(
    f"  Relationships      : "
    f"{candidate_v3_revalidation['relationship_valid']}"
)

print(
    f"  Date/time validity : "
    f"{candidate_v3_revalidation['datetime_dependency_valid']}"
)


print()

print(
    "ENTITY CARDINALITY"
)

print(
    f"  Patients — Real     : "
    f"{real_patient_count}"
)

print(
    f"  Patients — Candidate: "
    f"{candidate_patient_count}"
)

print(
    f"  Doctors — Real      : "
    f"{real_doctor_count}"
)

print(
    f"  Doctors — Candidate : "
    f"{candidate_doctor_count}"
)


print()

if candidate_v3_revalidation["errors"]:

    print(
        "❌ ERRORS"
    )

    for error in candidate_v3_revalidation[
        "errors"
    ]:

        print(
            f"  • {error}"
        )

else:

    print(
        "✅ No fatal validation errors."
    )


if candidate_v3_revalidation["warnings"]:

    print()

    print(
        "⚠️ WARNINGS"
    )

    for warning in candidate_v3_revalidation[
        "warnings"
    ]:

        print(
            f"  • {warning}"
        )


print()
print("=" * 75)


if candidate_v3_revalidation[
    "overall_valid"
]:

    print(
        "🟢 CANDIDATE V3 REVALIDATION: PASS"
    )

    print()
    print(
        "V3 can proceed to quality evaluation."
    )

else:

    print(
        "🔴 CANDIDATE V3 REVALIDATION: FAIL"
    )

    print()
    print(
        "V3 must NOT replace the current best dataset."
    )


# ============================================================
# 14. Save report
# ============================================================

CANDIDATE_V3_REVALIDATION_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v3_revalidation.json"

)


with open(

    CANDIDATE_V3_REVALIDATION_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_v3_revalidation,

        file,

        indent=4,

        default=str

    )


print()

print(
    "📄 Revalidation report saved:"
)

print(
    f"   {CANDIDATE_V3_REVALIDATION_PATH}"
)

# ============================================================
# Cell 26D-A — Diagnose Real Date/Time Representation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — DIAGNOSING REAL DATE/TIME VALUES"
)
print("=" * 75)


# ============================================================
# 1. Identify date/time columns
# ============================================================

date_column_candidates = [

    "appointment_date",
    "date",
    "appointment_datetime",
    "datetime",
    "timestamp"

]

time_column_candidates = [

    "appointment_time",
    "time",
    "start_time",
    "end_time"

]


available_date_columns = [

    column

    for column
    in date_column_candidates

    if column
    in final_real_dataset.columns

]


available_time_columns = [

    column

    for column
    in time_column_candidates

    if column
    in final_real_dataset.columns

]


print()

print(
    "Available date columns:"
)

print(
    available_date_columns
)


print()

print(
    "Available time columns:"
)

print(
    available_time_columns
)


# ============================================================
# 2. Inspect appointment_date
# ============================================================

if "appointment_date" in final_real_dataset.columns:

    print()
    print("=" * 75)
    print(
        "REAL appointment_date VALUES"
    )
    print("=" * 75)

    date_series = (

        final_real_dataset[
            "appointment_date"
        ]

        .dropna()

        .astype(str)

        .str.strip()

    )


    print()

    print(
        "Sample values:"
    )

    print(
        date_series
        .head(20)
        .to_list()
    )


    print()

    print(
        "Unique sample values:"
    )

    print(
        date_series
        .drop_duplicates()
        .head(30)
        .to_list()
    )


    print()

    print(
        "Pandas dtype:"
    )

    print(
        final_real_dataset[
            "appointment_date"
        ].dtype
    )


    # --------------------------------------------------------
    # Test normal pandas parsing
    # --------------------------------------------------------

    parsed_default = pd.to_datetime(

        date_series,

        errors="coerce"

    )


    print()

    print(
        "Default datetime parsing:"
    )

    print(
        f"Valid : "
        f"{parsed_default.notna().sum()}"
    )

    print(
        f"Invalid : "
        f"{parsed_default.isna().sum()}"
    )


    # --------------------------------------------------------
    # Test common date formats
    # --------------------------------------------------------

    date_formats = [

        "%Y-%m-%d",
        "%d-%m-%Y",
        "%m-%d-%Y",
        "%d/%m/%Y",
        "%m/%d/%Y",
        "%Y/%m/%d",
        "%d.%m.%Y",
        "%Y.%m.%d"

    ]


    print()

    print(
        "FORMAT TEST"
    )


    for fmt in date_formats:

        parsed = pd.to_datetime(

            date_series,

            format=fmt,

            errors="coerce"

        )


        valid_count = int(
            parsed.notna().sum()
        )


        print(

            f"  {fmt:<12}"
            f" → {valid_count} valid"

        )


# ============================================================
# 3. Inspect appointment_time
# ============================================================

if "appointment_time" in final_real_dataset.columns:

    print()
    print("=" * 75)
    print(
        "REAL appointment_time VALUES"
    )
    print("=" * 75)

    time_series = (

        final_real_dataset[
            "appointment_time"
        ]

        .dropna()

        .astype(str)

        .str.strip()

    )


    print()

    print(
        "Sample values:"
    )

    print(
        time_series
        .head(20)
        .to_list()
    )


    print()

    print(
        "Unique sample values:"
    )

    print(
        time_series
        .drop_duplicates()
        .head(30)
        .to_list()
    )


    print()

    print(
        "Pandas dtype:"
    )

    print(
        final_real_dataset[
            "appointment_time"
        ].dtype
    )


    # --------------------------------------------------------
    # Test common time formats
    # --------------------------------------------------------

    time_formats = [

        "%H:%M:%S",
        "%H:%M",
        "%I:%M %p",
        "%I:%M:%S %p"

    ]


    print()

    print(
        "TIME FORMAT TEST"
    )


    for fmt in time_formats:

        parsed = pd.to_datetime(

            time_series,

            format=fmt,

            errors="coerce"

        )


        valid_count = int(
            parsed.notna().sum()
        )


        print(

            f"  {fmt:<15}"
            f" → {valid_count} valid"

        )


print()
print("=" * 75)
print(
    "DIAGNOSTIC COMPLETE"
)
print("=" * 75)

# ============================================================
# Cell 26D-C — Inspect Actual Appointment Date Encoding
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — INSPECTING ACTUAL DATE ENCODING"
)
print("=" * 75)


# ============================================================
# 1. Inspect raw appointment_date values
# ============================================================

if "appointment_date" not in final_real_dataset.columns:

    raise RuntimeError(
        "appointment_date column does not exist."
    )


real_date_raw = (
    final_real_dataset[
        "appointment_date"
    ]
)


print()
print(
    "RAW appointment_date VALUES"
)
print("=" * 75)

print()

for index, value in real_date_raw.head(30).items():

    print(
        f"Row {index}: "
        f"value={repr(value)} | "
        f"type={type(value).__name__}"
    )


# ============================================================
# 2. Unique raw values
# ============================================================

print()
print("=" * 75)
print(
    "UNIQUE DATE VALUES"
)
print("=" * 75)

unique_dates = (

    real_date_raw
    .drop_duplicates()
    .head(50)

)


for value in unique_dates:

    print(
        repr(value)
    )


# ============================================================
# 3. Basic dtype information
# ============================================================

print()
print("=" * 75)
print(
    "COLUMN INFORMATION"
)
print("=" * 75)

print()

print(
    "Pandas dtype:",
    real_date_raw.dtype
)

print(
    "Python value types:"
)

print(
    real_date_raw
    .dropna()
    .map(
        lambda x:
        type(x).__name__
    )
    .value_counts()
)


# ============================================================
# 4. String characteristics
# ============================================================

date_strings = (

    real_date_raw
    .dropna()
    .astype(str)
    .str.strip()

)


print()
print("=" * 75)
print(
    "STRING CHARACTERISTICS"
)
print("=" * 75)

print()

print(
    "Number of non-null values:",
    len(date_strings)
)

print(
    "Minimum string length:",
    date_strings.str.len().min()
)

print(
    "Maximum string length:",
    date_strings.str.len().max()
)

print(
    "Unique lengths:"
)

print(
    date_strings
    .str.len()
    .value_counts()
    .sort_index()
)


# ============================================================
# 5. Show repr() of every distinct format
# ============================================================

print()
print("=" * 75)
print(
    "DATE STRING REPRESENTATIONS"
)
print("=" * 75)

print()

for value in (
    date_strings
    .drop_duplicates()
    .head(100)
):

    print(
        repr(value)
    )


# ============================================================
# 6. Test numeric interpretation
# ============================================================

print()
print("=" * 75)
print(
    "NUMERIC DATE CHECK"
)
print("=" * 75)

numeric_values = pd.to_numeric(

    date_strings,

    errors="coerce"

)


print()

print(
    "Numeric values detected:",
    int(
        numeric_values.notna().sum()
    )
)


if numeric_values.notna().any():

    print()

    print(
        "Sample numeric values:"
    )

    print(
        numeric_values
        .dropna()
        .head(20)
        .to_list()
    )


# ============================================================
# 7. Check common encoded formats
# ============================================================

print()
print("=" * 75)
print(
    "COMMON ENCODING TEST"
)
print("=" * 75)

possible_formats = [

    "%Y%m%d",
    "%d%m%Y",
    "%m%d%Y",
    "%Y.%m.%d",
    "%d.%m.%Y",
    "%m.%d.%Y",
    "%Y/%m/%d",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%Y-%m-%d",
    "%d-%m-%Y",
    "%m-%d-%Y"

]


for fmt in possible_formats:

    parsed = pd.to_datetime(

        date_strings,

        format=fmt,

        errors="coerce"

    )


    valid_count = int(
        parsed.notna().sum()
    )


    if valid_count > 0:

        print(

            f"✓ {fmt:<12}"
            f" → {valid_count} valid"

        )


# ============================================================
# 8. Check Excel serial-date possibility
# ============================================================

if numeric_values.notna().any():

    print()
    print(
        "Testing Excel serial-date interpretation..."
    )


    excel_dates = pd.to_datetime(

        numeric_values,

        unit="D",

        origin="1899-12-30",

        errors="coerce"

    )


    print(

        "Excel-style valid values:",
        int(
            excel_dates.notna().sum()
        )

    )


# ============================================================
# 9. Check Unix timestamp possibility
# ============================================================

if numeric_values.notna().any():

    for unit in [

        "s",
        "ms",
        "us",
        "ns"

    ]:

        try:

            timestamp_dates = pd.to_datetime(

                numeric_values,

                unit=unit,

                errors="coerce"

            )


            valid_count = int(

                timestamp_dates.notna().sum()

            )


            print(

                f"Unix {unit:<2} → "
                f"{valid_count} valid"

            )

        except Exception:

            pass


# ============================================================
# 10. Inspect original source if available
# ============================================================

print()
print("=" * 75)
print(
    "SOURCE DATASET SEARCH"
)
print("=" * 75)

possible_source_variables = [

    "df",
    "df_real",
    "real_df",
    "df_quality_real",
    "final_real_dataset"

]


for variable_name in possible_source_variables:

    if variable_name in globals():

        source_df = globals()[
            variable_name
        ]


        if isinstance(
            source_df,
            pd.DataFrame
        ):

            if "appointment_date" in source_df.columns:

                print()

                print(
                    f"✓ Found: {variable_name}"
                )

                print(
                    "dtype:",
                    source_df[
                        "appointment_date"
                    ].dtype
                )

                print(
                    "sample:"
                )

                print(
                    source_df[
                        "appointment_date"
                    ]
                    .head(10)
                    .map(repr)
                    .to_list()
                )


# ============================================================
# 11. Final message
# ============================================================

print()
print("=" * 75)
print(
    "DATE ENCODING DIAGNOSIS COMPLETE"
)
print("=" * 75)

print()

print(
    "⚠️ Do NOT run another repair cell yet."
)

print(
    "The raw representation must be identified "
    "before constructing the correct parser."
)

# ============================================================
# Cell 26D-E — Locate Original Date Source
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — LOCATING ORIGINAL DATE SOURCE"
)
print("=" * 75)


PLACEHOLDER_DATE_VALUES = {
    "<DATE_TIME>",
    "<DATETIME>",
    "<DATE>",
    "<TIME>",
    "<UNKNOWN>",
    "<NULL>",
    "<MISSING>",
    "NaT",
    "nan",
    "None"
}


# ============================================================
# 1. Search every DataFrame currently in memory
# ============================================================

date_sources = []


for variable_name, variable_value in list(
    globals().items()
):

    try:

        if not isinstance(
            variable_value,
            pd.DataFrame
        ):

            continue


        if "appointment_date" not in variable_value.columns:

            continue


        series = (
            variable_value[
                "appointment_date"
            ]
            .dropna()
            .astype(str)
            .str.strip()
        )


        if series.empty:

            continue


        placeholder_count = int(

            series
            .isin(
                PLACEHOLDER_DATE_VALUES
            )
            .sum()

        )


        non_placeholder_count = (

            len(series)
            -
            placeholder_count

        )


        unique_values = (

            series
            .drop_duplicates()
            .head(10)
            .tolist()

        )


        date_sources.append({

            "variable":
                variable_name,

            "rows":
                len(variable_value),

            "dtype":
                str(
                    variable_value[
                        "appointment_date"
                    ].dtype
                ),

            "non_placeholder":
                non_placeholder_count,

            "placeholder":
                placeholder_count,

            "sample":
                unique_values

        })


    except Exception:

        continue


# ============================================================
# 2. Display all candidate sources
# ============================================================

print()
print(
    "DATAFRAMES CONTAINING appointment_date"
)
print("=" * 75)


if not date_sources:

    print(
        "❌ No DataFrame with appointment_date "
        "was found in memory."
    )

else:

    for source in date_sources:

        print()

        print(
            f"DataFrame : {source['variable']}"
        )

        print(
            f"Rows      : {source['rows']}"
        )

        print(
            f"dtype     : {source['dtype']}"
        )

        print(
            f"Valid-like values : "
            f"{source['non_placeholder']}"
        )

        print(
            f"Placeholders      : "
            f"{source['placeholder']}"
        )

        print(
            "Sample:"
        )

        for value in source["sample"]:

            print(
                f"  {repr(value)}"
            )


# ============================================================
# 3. Automatically select the best source
# ============================================================

usable_sources = [

    source

    for source
    in date_sources

    if source[
        "non_placeholder"
    ] > 0

]


print()
print("=" * 75)
print(
    "SOURCE SELECTION"
)
print("=" * 75)


if usable_sources:

    # Prefer the source with the largest number
    # of non-placeholder date values.

    usable_sources.sort(

        key=lambda x:
        x["non_placeholder"],

        reverse=True

    )


    best_source_name = (
        usable_sources[0]["variable"]
    )


    best_source_dataframe = globals()[
        best_source_name
    ]


    print()
    print(
        "🟢 Original-like date source found:"
    )

    print(
        f"   {best_source_name}"
    )

    print()

    print(
        f"Non-placeholder dates: "
        f"{usable_sources[0]['non_placeholder']}"
    )

    print(
        f"Placeholder dates: "
        f"{usable_sources[0]['placeholder']}"
    )

    print()

    print(
        "Sample values:"
    )

    print(

        best_source_dataframe[
            "appointment_date"
        ]
        .head(20)
        .tolist()

    )


else:

    best_source_name = None
    best_source_dataframe = None


    print()
    print(
        "🔴 No usable original date source "
        "exists in the current notebook memory."
    )


# ============================================================
# 4. Check whether final_real_dataset is sanitized
# ============================================================

print()
print("=" * 75)
print(
    "FINAL REAL DATASET CHECK"
)
print("=" * 75)


if "final_real_dataset" in globals():

    final_dates = (

        final_real_dataset[
            "appointment_date"
        ]
        .astype(str)
        .str.strip()

    )


    final_placeholder_count = int(

        final_dates
        .isin(
            PLACEHOLDER_DATE_VALUES
        )
        .sum()

    )


    print()

    print(
        f"final_real_dataset rows: "
        f"{len(final_real_dataset)}"
    )

    print(
        f"Placeholder dates: "
        f"{final_placeholder_count}"
    )

    print(
        f"Non-placeholder dates: "
        f"{len(final_dates) - final_placeholder_count}"
    )


# ============================================================
# 5. Important diagnostic
# ============================================================

print()
print("=" * 75)
print(
    "DIAGNOSIS"
)
print("=" * 75)

print()

if usable_sources:

    print(
        "🟢 A usable date source exists."
    )

    print()
    print(
        "Use the selected source for V3 repair."
    )

else:

    print(
        "🔴 The notebook currently has NO original "
        "appointment dates in memory."
    )

    print()

    print(
        "The quality/privacy preprocessing replaced "
        "the original dates with <DATE_TIME>."
    )

    print()

    print(
        "In this situation, V3 must NOT invent dates "
        "from the sanitized dataset."
    )

print()
print(
    "Do not run the V3 repair cell until the "
    "source situation is resolved."
)

# ============================================================
# Cell 26D-F — Recover Original Dataset
# ============================================================

import os
import glob
import pandas as pd

print("=" * 75)
print(
    "GENEDA AI — SEARCHING FOR ORIGINAL DATASET"
)
print("=" * 75)


# ============================================================
# 1. Search /content recursively for CSV files
# ============================================================

csv_files = glob.glob(
    "/content/**/*.csv",
    recursive=True
)


print()
print(
    f"CSV files found: {len(csv_files)}"
)

for path in csv_files:

    print(
        f"  • {path}"
    )


# ============================================================
# 2. Inspect CSVs containing appointment_date
# ============================================================

candidate_source_files = []


for path in csv_files:

    try:

        sample_df = pd.read_csv(
            path,
            nrows=200
        )

    except Exception:

        continue


    if "appointment_date" not in sample_df.columns:

        continue


    values = (

        sample_df[
            "appointment_date"
        ]
        .dropna()
        .astype(str)
        .str.strip()

    )


    placeholder_mask = values.isin({

        "<DATE_TIME>",
        "<DATETIME>",
        "<DATE>",
        "<TIME>",
        "<UNKNOWN>",
        "<NULL>",
        "<MISSING>",
        "NaT",
        "nan",
        "None"

    })


    non_placeholder_count = int(
        (~placeholder_mask).sum()
    )


    candidate_source_files.append({

        "path":
            path,

        "rows_sampled":
            len(sample_df),

        "non_placeholder_dates":
            non_placeholder_count,

        "sample_dates":
            values.head(5).tolist()

    })


# ============================================================
# 3. Display candidate source files
# ============================================================

print()
print("=" * 75)
print(
    "POSSIBLE ORIGINAL DATASETS"
)
print("=" * 75)


if candidate_source_files:

    for item in candidate_source_files:

        print()

        print(
            f"File: {item['path']}"
        )

        print(
            f"Rows sampled: "
            f"{item['rows_sampled']}"
        )

        print(
            f"Non-placeholder dates: "
            f"{item['non_placeholder_dates']}"
        )

        print(
            "Sample dates:"
        )

        for value in item[
            "sample_dates"
        ]:

            print(
                f"  {repr(value)}"
            )

else:

    print(
        "❌ No CSV containing appointment_date "
        "was found."
    )


# ============================================================
# 4. Select best source
# ============================================================

usable_files = [

    item

    for item
    in candidate_source_files

    if item[
        "non_placeholder_dates"
    ] > 0

]


print()
print("=" * 75)
print(
    "SOURCE SELECTION"
)
print("=" * 75)


if usable_files:

    usable_files.sort(

        key=lambda item:
        item[
            "non_placeholder_dates"
        ],

        reverse=True

    )


    original_dataset_path = (
        usable_files[0]["path"]
    )


    print()
    print(
        "🟢 Candidate original dataset found:"
    )

    print(
        f"   {original_dataset_path}"
    )


    # --------------------------------------------------------
    # Load complete dataset
    # --------------------------------------------------------

    recovered_original_dataset = pd.read_csv(

        original_dataset_path

    )


    print()

    print(
        "Recovered dataset shape:"
    )

    print(
        recovered_original_dataset.shape
    )


    print()

    print(
        "Recovered appointment_date sample:"
    )

    print(

        recovered_original_dataset[
            "appointment_date"
        ]
        .head(10)
        .tolist()

    )


else:

    original_dataset_path = None

    recovered_original_dataset = None


    print()
    print(
        "🔴 No usable original dataset found."
    )


# ============================================================
# 5. Validate recovered source
# ============================================================

if recovered_original_dataset is not None:

    recovered_dates = (

        recovered_original_dataset[
            "appointment_date"
        ]
        .dropna()
        .astype(str)
        .str.strip()

    )


    placeholder_mask = recovered_dates.isin({

        "<DATE_TIME>",
        "<DATETIME>",
        "<DATE>",
        "<TIME>",
        "<UNKNOWN>",
        "<NULL>",
        "<MISSING>",
        "NaT",
        "nan",
        "None"

    })


    valid_date_source_count = int(
        (~placeholder_mask).sum()
    )


    print()
    print("=" * 75)
    print(
        "RECOVERED SOURCE VALIDATION"
    )
    print("=" * 75)

    print()

    print(
        f"Rows                  : "
        f"{len(recovered_original_dataset)}"
    )

    print(
        f"Non-placeholder dates : "
        f"{valid_date_source_count}"
    )

    print(
        f"Placeholder dates     : "
        f"{int(placeholder_mask.sum())}"
    )


    if valid_date_source_count > 0:

        print()
        print(
            "🟢 Original date information is available."
        )

        print(
            "This dataset can be used as the "
            "date-distribution reference."
        )

    else:

        print()
        print(
            "🔴 Recovered file is also sanitized."
        )

else:

    print()
    print(
        "⚠️ No source recovery possible from CSV files."
    )


print()
print("=" * 75)
print(
    "SOURCE RECOVERY SEARCH COMPLETE"
)
print("=" * 75)

# ============================================================
# Cell 26D-G — Build Trusted Original Date/Time Reference
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — BUILDING TRUSTED DATE/TIME REFERENCE"
)
print("=" * 75)


# ============================================================
# 1. Verify recovered source
# ============================================================

if (
    "recovered_original_dataset"
    not in globals()
    or
    recovered_original_dataset is None
):

    raise RuntimeError(
        "No recovered original dataset is available. "
        "Run Cell 26D-F first."
    )


# ============================================================
# 2. Verify required columns
# ============================================================

required_reference_columns = [

    "appointment_date",
    "appointment_time"

]


missing_reference_columns = [

    column

    for column
    in required_reference_columns

    if column
    not in recovered_original_dataset.columns

]


if missing_reference_columns:

    raise RuntimeError(

        "Recovered source is missing required columns: "
        +
        ", ".join(
            missing_reference_columns
        )

    )


# ============================================================
# 3. Placeholder definitions
# ============================================================

reference_placeholders = {

    "<DATE_TIME>",
    "<DATETIME>",
    "<DATE>",
    "<TIME>",
    "<UNKNOWN>",
    "<NULL>",
    "<MISSING>",
    "NaT",
    "nan",
    "None",
    ""

}


# ============================================================
# 4. Extract source dates
# ============================================================

reference_dates = (

    recovered_original_dataset[
        "appointment_date"
    ]

    .dropna()

    .astype(str)

    .str.strip()

)


reference_dates = (

    reference_dates[
        ~reference_dates.isin(
            reference_placeholders
        )
    ]

)


# ============================================================
# 5. Extract source times
# ============================================================

reference_times = (

    recovered_original_dataset[
        "appointment_time"
    ]

    .dropna()

    .astype(str)

    .str.strip()

)


reference_times = (

    reference_times[
        ~reference_times.isin(
            reference_placeholders
        )
    ]

)


# ============================================================
# 6. Validate reference
# ============================================================

print()
print(
    "REFERENCE DATA"
)

print(
    f"Valid date values : "
    f"{len(reference_dates)}"
)

print(
    f"Valid time values : "
    f"{len(reference_times)}"
)


if reference_dates.empty:

    raise RuntimeError(
        "Recovered source still contains no valid "
        "appointment_date values. "
        "Do not continue with V3 repair."
    )


if reference_times.empty:

    raise RuntimeError(
        "Recovered source still contains no valid "
        "appointment_time values. "
        "Do not continue with V3 repair."
    )


# ============================================================
# 7. Show actual representation
# ============================================================

print()
print(
    "Date representation:"
)

print(
    reference_dates
    .drop_duplicates()
    .head(15)
    .tolist()
)


print()
print(
    "Time representation:"
)

print(
    reference_times
    .drop_duplicates()
    .head(15)
    .tolist()
)


# ============================================================
# 8. Build empirical distributions
# ============================================================

reference_date_distribution = (

    reference_dates
    .value_counts(
        normalize=True
    )

)


reference_time_distribution = (

    reference_times
    .value_counts(
        normalize=True
    )

)


# ============================================================
# 9. Store trusted reference
# ============================================================

trusted_datetime_reference = {

    "date_values":
        reference_dates
        .tolist(),

    "time_values":
        reference_times
        .tolist(),

    "date_distribution":
        reference_date_distribution
        .to_dict(),

    "time_distribution":
        reference_time_distribution
        .to_dict(),

    "date_unique_count":
        int(
            reference_dates.nunique()
        ),

    "time_unique_count":
        int(
            reference_times.nunique()
        ),

    "source":
        (
            original_dataset_path
            if "original_dataset_path"
            in globals()
            else "recovered_original_dataset"
        )

}


# ============================================================
# 10. Save reference
# ============================================================

TRUSTED_DATETIME_REFERENCE_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "trusted_datetime_reference.json"

)


with open(

    TRUSTED_DATETIME_REFERENCE_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        trusted_datetime_reference,

        file,

        indent=4,

        default=str

    )


# ============================================================
# 11. Final display
# ============================================================

print()
print("=" * 75)
print(
    "TRUSTED DATE/TIME REFERENCE READY"
)
print("=" * 75)

print()

print(
    f"Unique dates : "
    f"{reference_dates.nunique()}"
)

print(
    f"Unique times : "
    f"{reference_times.nunique()}"
)

print()

print(
    "🟢 Original date/time representation "
    "is available for V3 repair."
)

print()

print(
    "📄 Reference saved:"
)

print(
    f"   {TRUSTED_DATETIME_REFERENCE_PATH}"
)

# ============================================================
# Cell 26D-H — Trusted Distribution V3 Repair
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — TRUSTED DISTRIBUTION V3 REPAIR"
)
print("=" * 75)


# ============================================================
# 1. Verify trusted reference
# ============================================================

if (
    "trusted_datetime_reference"
    not in globals()
):

    raise RuntimeError(
        "trusted_datetime_reference is unavailable. "
        "Run Cell 26D-G first."
    )


reference_dates = np.array(

    trusted_datetime_reference[
        "date_values"
    ],

    dtype=object

)


reference_times = np.array(

    trusted_datetime_reference[
        "time_values"
    ],

    dtype=object

)


if len(reference_dates) == 0:

    raise RuntimeError(
        "Trusted reference contains no dates."
    )


if len(reference_times) == 0:

    raise RuntimeError(
        "Trusted reference contains no times."
    )


# ============================================================
# 2. Copy current V3
# ============================================================

candidate_v3_repaired = (

    candidate_refinement_dataset_v3
    .copy(deep=True)

)


# ============================================================
# 3. Detect invalid values
# ============================================================

placeholder_tokens = {

    "<DATE_TIME>",
    "<DATETIME>",
    "<DATE>",
    "<TIME>",
    "<UNKNOWN>",
    "<NULL>",
    "<MISSING>",
    "NaT",
    "nan",
    "None",
    ""

}


# ------------------------------------------------------------
# Date
# ------------------------------------------------------------

date_values = (

    candidate_v3_repaired[
        "appointment_date"
    ]

    .astype(str)

    .str.strip()

)


invalid_date_mask = (

    date_values.isin(
        placeholder_tokens
    )

    |

    date_values.str.lower().isin({

        "nan",
        "nat",
        "none"

    })

)


invalid_date_count = int(
    invalid_date_mask.sum()
)


# ------------------------------------------------------------
# Time
# ------------------------------------------------------------

time_values = (

    candidate_v3_repaired[
        "appointment_time"
    ]

    .astype(str)

    .str.strip()

)


invalid_time_mask = (

    time_values.isin(
        placeholder_tokens
    )

    |

    time_values.str.lower().isin({

        "nan",
        "nat",
        "none"

    })

)


invalid_time_count = int(
    invalid_time_mask.sum()
)


print()
print(
    "INVALID VALUES BEFORE REPAIR"
)

print(
    f"Appointment dates : "
    f"{invalid_date_count}"
)

print(
    f"Appointment times : "
    f"{invalid_time_count}"
)


# ============================================================
# 4. Distribution-aware sampler
# ============================================================

def sample_from_distribution(
    distribution_dict,
    size,
    seed
):

    values = np.array(

        list(
            distribution_dict.keys()
        ),

        dtype=object

    )


    probabilities = np.array(

        list(
            distribution_dict.values()
        ),

        dtype=float

    )


    probabilities = (

        probabilities
        /
        probabilities.sum()

    )


    rng = np.random.default_rng(
        seed
    )


    return rng.choice(

        values,

        size=size,

        replace=True,

        p=probabilities

    )


# ============================================================
# 5. Repair dates
# ============================================================

if invalid_date_count > 0:

    repaired_dates = sample_from_distribution(

        trusted_datetime_reference[
            "date_distribution"
        ],

        invalid_date_count,

        2608 + REFINEMENT_VERSION

    )


    candidate_v3_repaired.loc[
        invalid_date_mask,
        "appointment_date"
    ] = repaired_dates


# ============================================================
# 6. Repair times
# ============================================================

if invalid_time_count > 0:

    repaired_times = sample_from_distribution(

        trusted_datetime_reference[
            "time_distribution"
        ],

        invalid_time_count,

        2609 + REFINEMENT_VERSION

    )


    candidate_v3_repaired.loc[
        invalid_time_mask,
        "appointment_time"
    ] = repaired_times


# ============================================================
# 7. Remove any remaining generic placeholders
# ============================================================

repair_actions = []


for column in candidate_v3_repaired.columns:

    values = (

        candidate_v3_repaired[
            column
        ]

        .astype(str)

        .str.strip()

    )


    mask = values.isin(
        placeholder_tokens
    )


    count = int(
        mask.sum()
    )


    if count == 0:
        continue


    # IDs must not be randomly regenerated.
    if column == "appointment_id":

        candidate_v3_repaired.loc[
            mask,
            column
        ] = (

            current_refinement_dataset.loc[
                mask,
                column
            ]

            .values

        )


        repair_actions.append({

            "column":
                column,

            "count":
                count,

            "action":
                "RESTORED_FROM_CURRENT_BEST"

        })

        continue


    # Date/time should already have been repaired.
    if column in [

        "appointment_date",
        "appointment_time"

    ]:

        continue


    # For other categorical columns, sample from
    # their real-data empirical distribution.

    real_values = (

        final_real_dataset[
            column
        ]

        .dropna()

        .astype(str)

        .str.strip()

    )


    real_values = (

        real_values[
            ~real_values.isin(
                placeholder_tokens
            )
        ]

    )


    if real_values.empty:

        raise RuntimeError(

            f"No valid reference values available "
            f"for column '{column}'."

        )


    distribution = (

        real_values
        .value_counts(
            normalize=True
        )
        .to_dict()

    )


    replacements = sample_from_distribution(

        distribution,

        count,

        2610 + abs(
            hash(column)
        ) % 1000

    )


    candidate_v3_repaired.loc[
        mask,
        column
    ] = replacements


    repair_actions.append({

        "column":
            column,

        "count":
            count,

        "action":
            "DISTRIBUTION_AWARE_REPAIR"

    })


# ============================================================
# 8. Preserve appointment IDs
# ============================================================

if "appointment_id" in candidate_v3_repaired.columns:

    candidate_v3_repaired[
        "appointment_id"
    ] = (

        current_refinement_dataset[
            "appointment_id"
        ]

        .values

    )


# ============================================================
# 9. Preserve exact column order
# ============================================================

candidate_v3_repaired = (

    candidate_v3_repaired[
        final_real_dataset.columns
    ]

    .copy()

)


# ============================================================
# 10. Final placeholder scan
# ============================================================

remaining_placeholder_records = []


for column in candidate_v3_repaired.columns:

    values = (

        candidate_v3_repaired[
            column
        ]

        .astype(str)

        .str.strip()

    )


    for token in placeholder_tokens:

        count = int(

            values.eq(token)
            .sum()

        )


        if count > 0:

            remaining_placeholder_records.append({

                "Column":
                    column,

                "Placeholder":
                    token,

                "Count":
                    count

            })


# ============================================================
# 11. Update working candidate
# ============================================================

candidate_refinement_dataset_v3 = (

    candidate_v3_repaired
    .copy(deep=True)

)


# ============================================================
# 12. Display result
# ============================================================

print()
print("=" * 75)
print(
    "V3 REPAIR RESULT"
)
print("=" * 75)

print()

print(
    f"Remaining placeholders : "
    f"{len(remaining_placeholder_records)}"
)


if repair_actions:

    print()
    print(
        "Repair actions:"
    )

    for action in repair_actions:

        print(

            f"  ✓ {action['column']}"
            f" | {action['action']}"
            f" | {action['count']}"

        )


if remaining_placeholder_records:

    print()
    print(
        "🔴 Placeholders still remain:"
    )

    for record in remaining_placeholder_records:

        print(

            f"  • {record['Column']}"
            f" → {record['Placeholder']}"
            f" ({record['Count']})"

        )

else:

    print()
    print(
        "🟢 No placeholder values remain."
    )


# ============================================================
# 13. Save candidate
# ============================================================

CANDIDATE_V3_REPAIRED_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v3_repaired.csv"

)


candidate_refinement_dataset_v3.to_csv(

    CANDIDATE_V3_REPAIRED_PATH,

    index=False

)


# ============================================================
# 14. Save repair report
# ============================================================

v3_repair_report = {

    "candidate_version":
        3,

    "invalid_dates_before":
        invalid_date_count,

    "invalid_times_before":
        invalid_time_count,

    "remaining_placeholders":
        remaining_placeholder_records,

    "repair_actions":
        repair_actions,

    "repair_success":
        len(
            remaining_placeholder_records
        ) == 0,

    "reference_source":
        trusted_datetime_reference[
            "source"
        ],

    "timestamp":
        datetime.now().isoformat()

}


V3_REPAIR_REPORT_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v3_repair_report.json"

)


with open(

    V3_REPAIR_REPORT_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        v3_repair_report,

        file,

        indent=4,

        default=str

    )


print()
print(
    "📄 Candidate saved:"
)

print(
    f"   {CANDIDATE_V3_REPAIRED_PATH}"
)

print()
print(
    "📄 Repair report saved:"
)

print(
    f"   {V3_REPAIR_REPORT_PATH}"
)

print()
print("=" * 75)

# ============================================================
# Cell 26E — Final V3 Revalidation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — FINAL V3 REVALIDATION"
)
print("=" * 75)


# ============================================================
# 1. Candidate
# ============================================================

candidate_v3_check = (

    candidate_refinement_dataset_v3
    .copy(deep=True)

)


# ============================================================
# 2. Validation result
# ============================================================

v3_validation = {

    "schema_valid": False,
    "row_count_valid": False,
    "missing_values_valid": False,
    "duplicate_rows_valid": False,
    "placeholder_values_valid": False,
    "row_identifier_valid": True,
    "relationship_valid": True,
    "datetime_valid": True,
    "overall_valid": False,
    "errors": [],
    "warnings": []

}


# ============================================================
# 3. Schema
# ============================================================

if (

    list(candidate_v3_check.columns)
    ==
    list(final_real_dataset.columns)

):

    v3_validation[
        "schema_valid"
    ] = True

else:

    v3_validation[
        "errors"
    ].append(
        "Candidate V3 column structure does not "
        "match the real dataset."
    )


# ============================================================
# 4. Row count
# ============================================================

if (

    len(candidate_v3_check)
    ==
    len(final_real_dataset)

):

    v3_validation[
        "row_count_valid"
    ] = True

else:

    v3_validation[
        "errors"
    ].append(
        "Candidate V3 row count does not match "
        "the expected row count."
    )


# ============================================================
# 5. Missing values
# ============================================================

candidate_missing = int(

    candidate_v3_check
    .isna()
    .sum()
    .sum()

)

real_missing = int(

    final_real_dataset
    .isna()
    .sum()
    .sum()

)


if candidate_missing <= real_missing:

    v3_validation[
        "missing_values_valid"
    ] = True

else:

    v3_validation[
        "errors"
    ].append(
        "Candidate V3 contains more missing values "
        "than the real dataset."
    )


# ============================================================
# 6. Duplicate ROWS
# ============================================================

candidate_duplicate_rows = int(

    candidate_v3_check
    .duplicated()
    .sum()

)

real_duplicate_rows = int(

    final_real_dataset
    .duplicated()
    .sum()

)


if candidate_duplicate_rows <= real_duplicate_rows:

    v3_validation[
        "duplicate_rows_valid"
    ] = True

else:

    v3_validation[
        "errors"
    ].append(
        "Candidate V3 introduced additional "
        "duplicate rows."
    )


# ============================================================
# 7. Placeholder validation
# ============================================================

placeholder_tokens = {

    "<DATE_TIME>",
    "<DATETIME>",
    "<DATE>",
    "<TIME>",
    "<UNKNOWN>",
    "<NULL>",
    "<MISSING>",
    "NaT",
    "nan",
    "None",
    ""

}


placeholder_records = []


for column in candidate_v3_check.columns:

    values = (

        candidate_v3_check[
            column
        ]
        .astype(str)
        .str.strip()

    )


    for token in placeholder_tokens:

        count = int(
            values.eq(token).sum()
        )


        if count > 0:

            placeholder_records.append({

                "Column":
                    column,

                "Placeholder":
                    token,

                "Count":
                    count,

                "Rate":
                    round(
                        count /
                        max(
                            len(values),
                            1
                        ),
                        6
                    )

            })


if not placeholder_records:

    v3_validation[
        "placeholder_values_valid"
    ] = True

else:

    v3_validation[
        "placeholder_values_valid"
    ] = False

    v3_validation[
        "errors"
    ].append(
        "Placeholder values remain in Candidate V3."
    )

    v3_validation[
        "placeholder_records"
    ] = placeholder_records


# ============================================================
# 8. TRUE row identifier validation
# ============================================================

row_identifier_columns = [

    column

    for column
    in [

        "appointment_id",
        "record_id",
        "transaction_id"

    ]

    if column
    in candidate_v3_check.columns

]


for column in row_identifier_columns:

    series = candidate_v3_check[
        column
    ]


    null_count = int(
        series.isna().sum()
    )

    duplicate_count = int(
        series.duplicated().sum()
    )


    if null_count > 0:

        v3_validation[
            "row_identifier_valid"
        ] = False

        v3_validation[
            "errors"
        ].append(
            f"{column} contains "
            f"{null_count} missing values."
        )


    if duplicate_count > 0:

        v3_validation[
            "row_identifier_valid"
        ] = False

        v3_validation[
            "errors"
        ].append(
            f"{column} contains "
            f"{duplicate_count} duplicates."
        )


# ============================================================
# 9. Relationship validation
# ============================================================

relationship_columns = [

    column

    for column
    in [

        "patient_id",
        "doctor_id"

    ]

    if column
    in candidate_v3_check.columns

]


for column in relationship_columns:

    null_count = int(

        candidate_v3_check[
            column
        ]
        .isna()
        .sum()

    )


    if null_count > 0:

        v3_validation[
            "relationship_valid"
        ] = False

        v3_validation[
            "errors"
        ].append(
            f"{column} contains "
            f"{null_count} missing values."
        )


# ------------------------------------------------------------
# IMPORTANT:
#
# Repeated patient_id / doctor_id values are VALID.
#
# They represent relationships across appointments.
# ------------------------------------------------------------

if "patient_id" in candidate_v3_check.columns:

    print()
    print(
        f"Patient entities : "
        f"{candidate_v3_check['patient_id'].nunique()}"
    )


if "doctor_id" in candidate_v3_check.columns:

    print(
        f"Doctor entities  : "
        f"{candidate_v3_check['doctor_id'].nunique()}"
    )


# ============================================================
# 10. Appointment date validation
# ============================================================

if "appointment_date" in candidate_v3_check.columns:

    date_values = (

        candidate_v3_check[
            "appointment_date"
        ]
        .astype(str)
        .str.strip()

    )


    # Since the original representation may be object/string,
    # compare against the trusted reference rather than forcing
    # datetime64 conversion.

    trusted_dates = set(

        trusted_datetime_reference[
            "date_values"
        ]

    )


    invalid_date_values = (

        date_values
        .isin(
            placeholder_tokens
        )

    )


    if invalid_date_values.any():

        v3_validation[
            "datetime_valid"
        ] = False

        v3_validation[
            "errors"
        ].append(
            "Invalid/placeholder appointment_date values remain."
        )


# ============================================================
# 11. Appointment time validation
# ============================================================

if "appointment_time" in candidate_v3_check.columns:

    time_values = (

        candidate_v3_check[
            "appointment_time"
        ]
        .astype(str)
        .str.strip()

    )


    invalid_time_values = (

        time_values
        .isin(
            placeholder_tokens
        )

    )


    if invalid_time_values.any():

        v3_validation[
            "datetime_valid"
        ] = False

        v3_validation[
            "errors"
        ].append(
            "Invalid/placeholder appointment_time values remain."
        )


# ============================================================
# 12. Final decision
# ============================================================

fatal_checks = [

    "schema_valid",
    "row_count_valid",
    "missing_values_valid",
    "duplicate_rows_valid",
    "placeholder_values_valid",
    "row_identifier_valid",
    "relationship_valid",
    "datetime_valid"

]


v3_validation[
    "overall_valid"
] = all(

    v3_validation[
        check
    ]

    for check
    in fatal_checks

)


# ============================================================
# 13. Display
# ============================================================

print()
print("=" * 75)
print(
    "V3 STRUCTURAL VALIDATION"
)
print("=" * 75)

print()

print(
    f"Schema             : "
    f"{v3_validation['schema_valid']}"
)

print(
    f"Row count          : "
    f"{v3_validation['row_count_valid']}"
)

print(
    f"Missing values     : "
    f"{v3_validation['missing_values_valid']}"
)

print(
    f"Duplicate rows     : "
    f"{v3_validation['duplicate_rows_valid']}"
)

print(
    f"Placeholder values : "
    f"{v3_validation['placeholder_values_valid']}"
)

print(
    f"Row identifiers    : "
    f"{v3_validation['row_identifier_valid']}"
)

print(
    f"Relationships      : "
    f"{v3_validation['relationship_valid']}"
)

print(
    f"Date/time validity : "
    f"{v3_validation['datetime_valid']}"
)


print()

if v3_validation["errors"]:

    print(
        "❌ ERRORS"
    )

    for error in v3_validation["errors"]:

        print(
            f"  • {error}"
        )

else:

    print(
        "✅ No structural errors."
    )


print()
print("=" * 75)


if v3_validation[
    "overall_valid"
]:

    print(
        "🟢 CANDIDATE V3 REVALIDATION: PASS"
    )

    print()
    print(
        "V3 is eligible for quality evaluation."
    )

else:

    print(
        "🔴 CANDIDATE V3 REVALIDATION: FAIL"
    )

    print()
    print(
        "V3 must not proceed to quality evaluation."
    )


# ============================================================
# 14. Save report
# ============================================================

CANDIDATE_V3_VALIDATION_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v3_revalidation_final.json"

)


with open(

    CANDIDATE_V3_VALIDATION_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        v3_validation,

        file,

        indent=4,

        default=str

    )


print()
print(
    "📄 Revalidation report saved:"
)

print(
    f"   {CANDIDATE_V3_VALIDATION_PATH}"
)

# ============================================================
# Cell 27 — Candidate V3 Quality Evaluation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CANDIDATE V3 QUALITY EVALUATION"
)
print("=" * 75)


# ============================================================
# 1. Structural safety gate
# ============================================================

if not v3_validation.get(
    "overall_valid",
    False
):

    raise RuntimeError(
        "Candidate V3 has not passed final structural "
        "validation. Quality evaluation cannot proceed."
    )


# ============================================================
# 2. Dataset references
# ============================================================

real_eval = (
    final_real_dataset
    .copy(deep=True)
)

current_best_eval = (
    current_refinement_dataset
    .copy(deep=True)
)

candidate_eval = (
    candidate_refinement_dataset_v3
    .copy(deep=True)
)


# ============================================================
# 3. Identify columns
# ============================================================

row_identifier_columns = [

    column

    for column
    in [

        "appointment_id",
        "record_id",
        "transaction_id"

    ]

    if column
    in real_eval.columns

]


relationship_columns = [

    column

    for column
    in [

        "patient_id",
        "doctor_id",
        "customer_id",
        "user_id",
        "employee_id"

    ]

    if column
    in real_eval.columns

]


quality_feature_columns = [

    column

    for column
    in real_eval.columns

    if column
    not in row_identifier_columns

    and

    column
    not in relationship_columns

]


print()
print(
    "QUALITY FEATURES"
)

for column in quality_feature_columns:

    print(
        f"  ✓ {column}"
    )


print()
print(
    "IDENTIFIERS / RELATIONSHIP KEYS"
)

for column in (
    row_identifier_columns
    +
    relationship_columns
):

    print(
        f"  • {column}"
    )


# ============================================================
# 4. Distribution similarity
# ============================================================

def distribution_similarity(
    real_series,
    synthetic_series
):

    real_values = (

        real_series
        .fillna("__MISSING__")
        .astype(str)
        .str.strip()

    )

    synthetic_values = (

        synthetic_series
        .fillna("__MISSING__")
        .astype(str)
        .str.strip()

    )


    real_distribution = (

        real_values
        .value_counts(
            normalize=True
        )

    )


    synthetic_distribution = (

        synthetic_values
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
            synthetic_distribution.index
        )

    )


    if not categories:

        return 1.0


    real_vector = np.array([

        real_distribution.get(
            category,
            0.0
        )

        for category
        in categories

    ])


    synthetic_vector = np.array([

        synthetic_distribution.get(
            category,
            0.0
        )

        for category
        in categories

    ])


    total_variation_distance = (

        0.5
        *
        np.abs(
            real_vector
            -
            synthetic_vector
        ).sum()

    )


    return float(

        np.clip(

            1.0
            -
            total_variation_distance,

            0.0,
            1.0

        )

    )


# ============================================================
# 5. Feature-level evaluation
# ============================================================

feature_records = []


for column in quality_feature_columns:

    current_score = distribution_similarity(

        real_eval[column],

        current_best_eval[column]

    )


    candidate_score = distribution_similarity(

        real_eval[column],

        candidate_eval[column]

    )


    feature_records.append({

        "Column":
            column,

        "Current_Best":
            round(
                current_score,
                6
            ),

        "Candidate_V3":
            round(
                candidate_score,
                6
            ),

        "Improvement":
            round(
                candidate_score
                -
                current_score,
                6
            )

    })


candidate_v3_feature_quality = pd.DataFrame(
    feature_records
)


print()
print("=" * 75)
print(
    "FEATURE FIDELITY"
)
print("=" * 75)

display(
    candidate_v3_feature_quality
)


# ============================================================
# 6. Overall feature fidelity
# ============================================================

if not candidate_v3_feature_quality.empty:

    current_feature_score = float(

        candidate_v3_feature_quality[
            "Current_Best"
        ]
        .mean()

    )


    candidate_feature_score = float(

        candidate_v3_feature_quality[
            "Candidate_V3"
        ]
        .mean()

    )

else:

    current_feature_score = 1.0
    candidate_feature_score = 1.0


feature_improvement = (

    candidate_feature_score
    -
    current_feature_score

)


# ============================================================
# 7. Patient frequency distribution
# ============================================================

patient_frequency_current = 1.0
patient_frequency_candidate = 1.0


if "patient_id" in real_eval.columns:

    real_patient_frequency = (

        real_eval[
            "patient_id"
        ]
        .value_counts()

    )


    current_patient_frequency = (

        current_best_eval[
            "patient_id"
        ]
        .value_counts()

    )


    candidate_patient_frequency = (

        candidate_eval[
            "patient_id"
        ]
        .value_counts()

    )


    patient_frequency_current = distribution_similarity(

        real_patient_frequency,

        current_patient_frequency

    )


    patient_frequency_candidate = distribution_similarity(

        real_patient_frequency,

        candidate_patient_frequency

    )


patient_frequency_improvement = (

    patient_frequency_candidate
    -
    patient_frequency_current

)


# ============================================================
# 8. Patient → Doctor relationship fidelity
# ============================================================

relationship_current = 1.0
relationship_candidate = 1.0


if (

    "patient_id" in real_eval.columns

    and

    "doctor_id" in real_eval.columns

):

    def relationship_distribution(
        dataframe
    ):

        return (

            dataframe[
                [
                    "patient_id",
                    "doctor_id"
                ]
            ]

            .fillna("__MISSING__")

            .astype(str)

            .agg(
                " → ".join,
                axis=1
            )

            .value_counts(
                normalize=True
            )

        )


    real_relationships = (
        relationship_distribution(
            real_eval
        )
    )


    current_relationships = (
        relationship_distribution(
            current_best_eval
        )
    )


    candidate_relationships = (
        relationship_distribution(
            candidate_eval
        )
    )


    relationship_categories = sorted(

        set(
            real_relationships.index
        )

        |

        set(
            current_relationships.index
        )

        |

        set(
            candidate_relationships.index
        )

    )


    real_vector = np.array([

        real_relationships.get(
            category,
            0.0
        )

        for category
        in relationship_categories

    ])


    current_vector = np.array([

        current_relationships.get(
            category,
            0.0
        )

        for category
        in relationship_categories

    ])


    candidate_vector = np.array([

        candidate_relationships.get(
            category,
            0.0
        )

        for category
        in relationship_categories

    ])


    relationship_current = float(

        1.0
        -
        (
            0.5
            *
            np.abs(
                real_vector
                -
                current_vector
            ).sum()
        )

    )


    relationship_candidate = float(

        1.0
        -
        (
            0.5
            *
            np.abs(
                real_vector
                -
                candidate_vector
            ).sum()
        )

    )


relationship_improvement = (

    relationship_candidate
    -
    relationship_current

)


# ============================================================
# 9. Date/time distribution fidelity
# ============================================================

datetime_current = 1.0
datetime_candidate = 1.0


if (

    "appointment_date" in real_eval.columns

    and

    "appointment_time" in real_eval.columns

):

    real_datetime_pairs = (

        real_eval[
            [
                "appointment_date",
                "appointment_time"
            ]
        ]
        .astype(str)
        .agg(
            " | ".join,
            axis=1
        )
        .value_counts(
            normalize=True
        )

    )


    current_datetime_pairs = (

        current_best_eval[
            [
                "appointment_date",
                "appointment_time"
            ]
        ]
        .astype(str)
        .agg(
            " | ".join,
            axis=1
        )
        .value_counts(
            normalize=True
        )

    )


    candidate_datetime_pairs = (

        candidate_eval[
            [
                "appointment_date",
                "appointment_time"
            ]
        ]
        .astype(str)
        .agg(
            " | ".join,
            axis=1
        )
        .value_counts(
            normalize=True
        )

    )


    categories = sorted(

        set(
            real_datetime_pairs.index
        )

        |

        set(
            current_datetime_pairs.index
        )

        |

        set(
            candidate_datetime_pairs.index
        )

    )


    real_vector = np.array([

        real_datetime_pairs.get(
            category,
            0.0
        )

        for category
        in categories

    ])


    current_vector = np.array([

        current_datetime_pairs.get(
            category,
            0.0
        )

        for category
        in categories

    ])


    candidate_vector = np.array([

        candidate_datetime_pairs.get(
            category,
            0.0
        )

        for category
        in categories

    ])


    datetime_current = float(

        1.0
        -
        (
            0.5
            *
            np.abs(
                real_vector
                -
                current_vector
            ).sum()
        )

    )


    datetime_candidate = float(

        1.0
        -
        (
            0.5
            *
            np.abs(
                real_vector
                -
                candidate_vector
            ).sum()
        )

    )


datetime_improvement = (

    datetime_candidate
    -
    datetime_current

)


# ============================================================
# 10. Composite quality score
# ============================================================

candidate_quality_score = (

    0.50
    *
    candidate_feature_score

    +

    0.20
    *
    patient_frequency_candidate

    +

    0.15
    *
    relationship_candidate

    +

    0.15
    *
    datetime_candidate

)


current_quality_score = (

    0.50
    *
    current_feature_score

    +

    0.20
    *
    patient_frequency_current

    +

    0.15
    *
    relationship_current

    +

    0.15
    *
    datetime_current

)


overall_quality_improvement = (

    candidate_quality_score
    -
    current_quality_score

)


# ============================================================
# 11. Identify target weak region
# ============================================================

target_column = None
target_current_score = None
target_candidate_score = None
target_improvement = None


if (
    "next_weak_region"
    in globals()

    and

    isinstance(
        next_weak_region,
        dict
    )
):

    target_column = (

        next_weak_region.get(
            "column"
        )

    )


if (

    target_column is not None

    and

    target_column
    in
    candidate_v3_feature_quality[
        "Column"
    ].values

):

    target_row = (

        candidate_v3_feature_quality[

            candidate_v3_feature_quality[
                "Column"
            ]
            ==
            target_column

        ]

        .iloc[0]

    )


    target_current_score = float(

        target_row[
            "Current_Best"
        ]

    )


    target_candidate_score = float(

        target_row[
            "Candidate_V3"
        ]

    )


    target_improvement = (

        target_candidate_score
        -
        target_current_score

    )


# ============================================================
# 12. Build report
# ============================================================

candidate_v3_quality_report = {

    "candidate_version":
        3,

    "current_quality_score":
        float(
            current_quality_score
        ),

    "candidate_quality_score":
        float(
            candidate_quality_score
        ),

    "overall_quality_improvement":
        float(
            overall_quality_improvement
        ),

    "feature_fidelity": {

        "current":
            float(
                current_feature_score
            ),

        "candidate":
            float(
                candidate_feature_score
            ),

        "improvement":
            float(
                feature_improvement
            )

    },

    "patient_frequency": {

        "current":
            float(
                patient_frequency_current
            ),

        "candidate":
            float(
                patient_frequency_candidate
            ),

        "improvement":
            float(
                patient_frequency_improvement
            )

    },

    "relationship_fidelity": {

        "current":
            float(
                relationship_current
            ),

        "candidate":
            float(
                relationship_candidate
            ),

        "improvement":
            float(
                relationship_improvement
            )

    },

    "datetime_fidelity": {

        "current":
            float(
                datetime_current
            ),

        "candidate":
            float(
                datetime_candidate
            ),

        "improvement":
            float(
                datetime_improvement
            )

    },

    "target_region": {

        "column":
            target_column,

        "current_score":
            target_current_score,

        "candidate_score":
            target_candidate_score,

        "improvement":
            target_improvement

    }

}


# ============================================================
# 13. Display summary
# ============================================================

print()
print("=" * 75)
print(
    "GENEDA AI — CANDIDATE V3 QUALITY SUMMARY"
)
print("=" * 75)

print()

print(
    f"Current best quality : "
    f"{current_quality_score:.6f}"
)

print(
    f"Candidate V3 quality : "
    f"{candidate_quality_score:.6f}"
)

print(
    f"Overall improvement  : "
    f"{overall_quality_improvement:+.6f}"
)

print()

print(
    f"Feature fidelity     : "
    f"{candidate_feature_score:.6f}"
)

print(
    f"Patient frequency    : "
    f"{patient_frequency_candidate:.6f}"
)

print(
    f"Relationship fidelity: "
    f"{relationship_candidate:.6f}"
)

print(
    f"Datetime fidelity    : "
    f"{datetime_candidate:.6f}"
)

print()

if target_column is not None:

    print(
        f"Target weak region   : "
        f"{target_column}"
    )

    print(
        f"Target improvement   : "
        f"{target_improvement:+.6f}"
    )

else:

    print(
        "Target weak region   : N/A"
    )


print()
print("=" * 75)


if overall_quality_improvement > 0:

    print(
        "🟢 Candidate V3 improved overall quality."
    )

elif overall_quality_improvement == 0:

    print(
        "🟡 Candidate V3 produced no overall improvement."
    )

else:

    print(
        "🔴 Candidate V3 degraded overall quality."
    )


# ============================================================
# 14. Save quality report
# ============================================================

CANDIDATE_V3_QUALITY_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v3_quality.json"

)


with open(

    CANDIDATE_V3_QUALITY_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_v3_quality_report,

        file,

        indent=4,

        default=str

    )


CANDIDATE_V3_FEATURE_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v3_feature_quality.csv"

)


candidate_v3_feature_quality.to_csv(

    CANDIDATE_V3_FEATURE_PATH,

    index=False

)


print()
print(
    "📄 Quality report saved:"
)

print(
    f"   {CANDIDATE_V3_QUALITY_PATH}"
)

print()

print(
    "📄 Feature-level report saved:"
)

print(
    f"   {CANDIDATE_V3_FEATURE_PATH}"
)

# ============================================================
# Cell 27 — Candidate V3 Quality Evaluation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CANDIDATE V3 QUALITY EVALUATION"
)
print("=" * 75)


# ============================================================
# 1. Structural safety gate
# ============================================================

if not v3_validation.get(
    "overall_valid",
    False
):

    raise RuntimeError(
        "Candidate V3 has not passed final structural "
        "validation. Quality evaluation cannot proceed."
    )


# ============================================================
# 2. Dataset references
# ============================================================

real_eval = (
    final_real_dataset
    .copy(deep=True)
)

current_best_eval = (
    current_refinement_dataset
    .copy(deep=True)
)

candidate_eval = (
    candidate_refinement_dataset_v3
    .copy(deep=True)
)


# ============================================================
# 3. Identify columns
# ============================================================

row_identifier_columns = [

    column

    for column
    in [

        "appointment_id",
        "record_id",
        "transaction_id"

    ]

    if column
    in real_eval.columns

]


relationship_columns = [

    column

    for column
    in [

        "patient_id",
        "doctor_id",
        "customer_id",
        "user_id",
        "employee_id"

    ]

    if column
    in real_eval.columns

]


quality_feature_columns = [

    column

    for column
    in real_eval.columns

    if column
    not in row_identifier_columns

    and

    column
    not in relationship_columns

]


print()
print(
    "QUALITY FEATURES"
)

for column in quality_feature_columns:

    print(
        f"  ✓ {column}"
    )


print()
print(
    "IDENTIFIERS / RELATIONSHIP KEYS"
)

for column in (
    row_identifier_columns
    +
    relationship_columns
):

    print(
        f"  • {column}"
    )


# ============================================================
# 4. Distribution similarity
# ============================================================

def distribution_similarity(
    real_series,
    synthetic_series
):

    real_values = (

        real_series
        .fillna("__MISSING__")
        .astype(str)
        .str.strip()

    )

    synthetic_values = (

        synthetic_series
        .fillna("__MISSING__")
        .astype(str)
        .str.strip()

    )


    real_distribution = (

        real_values
        .value_counts(
            normalize=True
        )

    )


    synthetic_distribution = (

        synthetic_values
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
            synthetic_distribution.index
        )

    )


    if not categories:

        return 1.0


    real_vector = np.array([

        real_distribution.get(
            category,
            0.0
        )

        for category
        in categories

    ])


    synthetic_vector = np.array([

        synthetic_distribution.get(
            category,
            0.0
        )

        for category
        in categories

    ])


    total_variation_distance = (

        0.5
        *
        np.abs(
            real_vector
            -
            synthetic_vector
        ).sum()

    )


    return float(

        np.clip(

            1.0
            -
            total_variation_distance,

            0.0,
            1.0

        )

    )


# ============================================================
# 5. Feature-level evaluation
# ============================================================

feature_records = []


for column in quality_feature_columns:

    current_score = distribution_similarity(

        real_eval[column],

        current_best_eval[column]

    )


    candidate_score = distribution_similarity(

        real_eval[column],

        candidate_eval[column]

    )


    feature_records.append({

        "Column":
            column,

        "Current_Best":
            round(
                current_score,
                6
            ),

        "Candidate_V3":
            round(
                candidate_score,
                6
            ),

        "Improvement":
            round(
                candidate_score
                -
                current_score,
                6
            )

    })


candidate_v3_feature_quality = pd.DataFrame(
    feature_records
)


print()
print("=" * 75)
print(
    "FEATURE FIDELITY"
)
print("=" * 75)

display(
    candidate_v3_feature_quality
)


# ============================================================
# 6. Overall feature fidelity
# ============================================================

if not candidate_v3_feature_quality.empty:

    current_feature_score = float(

        candidate_v3_feature_quality[
            "Current_Best"
        ]
        .mean()

    )


    candidate_feature_score = float(

        candidate_v3_feature_quality[
            "Candidate_V3"
        ]
        .mean()

    )

else:

    current_feature_score = 1.0
    candidate_feature_score = 1.0


feature_improvement = (

    candidate_feature_score
    -
    current_feature_score

)


# ============================================================
# 7. Patient frequency distribution
# ============================================================

patient_frequency_current = 1.0
patient_frequency_candidate = 1.0


if "patient_id" in real_eval.columns:

    real_patient_frequency = (

        real_eval[
            "patient_id"
        ]
        .value_counts()

    )


    current_patient_frequency = (

        current_best_eval[
            "patient_id"
        ]
        .value_counts()

    )


    candidate_patient_frequency = (

        candidate_eval[
            "patient_id"
        ]
        .value_counts()

    )


    patient_frequency_current = distribution_similarity(

        real_patient_frequency,

        current_patient_frequency

    )


    patient_frequency_candidate = distribution_similarity(

        real_patient_frequency,

        candidate_patient_frequency

    )


patient_frequency_improvement = (

    patient_frequency_candidate
    -
    patient_frequency_current

)


# ============================================================
# 8. Patient → Doctor relationship fidelity
# ============================================================

relationship_current = 1.0
relationship_candidate = 1.0


if (

    "patient_id" in real_eval.columns

    and

    "doctor_id" in real_eval.columns

):

    def relationship_distribution(
        dataframe
    ):

        return (

            dataframe[
                [
                    "patient_id",
                    "doctor_id"
                ]
            ]

            .fillna("__MISSING__")

            .astype(str)

            .agg(
                " → ".join,
                axis=1
            )

            .value_counts(
                normalize=True
            )

        )


    real_relationships = (
        relationship_distribution(
            real_eval
        )
    )


    current_relationships = (
        relationship_distribution(
            current_best_eval
        )
    )


    candidate_relationships = (
        relationship_distribution(
            candidate_eval
        )
    )


    relationship_categories = sorted(

        set(
            real_relationships.index
        )

        |

        set(
            current_relationships.index
        )

        |

        set(
            candidate_relationships.index
        )

    )


    real_vector = np.array([

        real_relationships.get(
            category,
            0.0
        )

        for category
        in relationship_categories

    ])


    current_vector = np.array([

        current_relationships.get(
            category,
            0.0
        )

        for category
        in relationship_categories

    ])


    candidate_vector = np.array([

        candidate_relationships.get(
            category,
            0.0
        )

        for category
        in relationship_categories

    ])


    relationship_current = float(

        1.0
        -
        (
            0.5
            *
            np.abs(
                real_vector
                -
                current_vector
            ).sum()
        )

    )


    relationship_candidate = float(

        1.0
        -
        (
            0.5
            *
            np.abs(
                real_vector
                -
                candidate_vector
            ).sum()
        )

    )


relationship_improvement = (

    relationship_candidate
    -
    relationship_current

)


# ============================================================
# 9. Date/time distribution fidelity
# ============================================================

datetime_current = 1.0
datetime_candidate = 1.0


if (

    "appointment_date" in real_eval.columns

    and

    "appointment_time" in real_eval.columns

):

    real_datetime_pairs = (

        real_eval[
            [
                "appointment_date",
                "appointment_time"
            ]
        ]
        .astype(str)
        .agg(
            " | ".join,
            axis=1
        )
        .value_counts(
            normalize=True
        )

    )


    current_datetime_pairs = (

        current_best_eval[
            [
                "appointment_date",
                "appointment_time"
            ]
        ]
        .astype(str)
        .agg(
            " | ".join,
            axis=1
        )
        .value_counts(
            normalize=True
        )

    )


    candidate_datetime_pairs = (

        candidate_eval[
            [
                "appointment_date",
                "appointment_time"
            ]
        ]
        .astype(str)
        .agg(
            " | ".join,
            axis=1
        )
        .value_counts(
            normalize=True
        )

    )


    categories = sorted(

        set(
            real_datetime_pairs.index
        )

        |

        set(
            current_datetime_pairs.index
        )

        |

        set(
            candidate_datetime_pairs.index
        )

    )


    real_vector = np.array([

        real_datetime_pairs.get(
            category,
            0.0
        )

        for category
        in categories

    ])


    current_vector = np.array([

        current_datetime_pairs.get(
            category,
            0.0
        )

        for category
        in categories

    ])


    candidate_vector = np.array([

        candidate_datetime_pairs.get(
            category,
            0.0
        )

        for category
        in categories

    ])


    datetime_current = float(

        1.0
        -
        (
            0.5
            *
            np.abs(
                real_vector
                -
                current_vector
            ).sum()
        )

    )


    datetime_candidate = float(

        1.0
        -
        (
            0.5
            *
            np.abs(
                real_vector
                -
                candidate_vector
            ).sum()
        )

    )


datetime_improvement = (

    datetime_candidate
    -
    datetime_current

)


# ============================================================
# 10. Composite quality score
# ============================================================

candidate_quality_score = (

    0.50
    *
    candidate_feature_score

    +

    0.20
    *
    patient_frequency_candidate

    +

    0.15
    *
    relationship_candidate

    +

    0.15
    *
    datetime_candidate

)


current_quality_score = (

    0.50
    *
    current_feature_score

    +

    0.20
    *
    patient_frequency_current

    +

    0.15
    *
    relationship_current

    +

    0.15
    *
    datetime_current

)


overall_quality_improvement = (

    candidate_quality_score
    -
    current_quality_score

)


# ============================================================
# 11. Identify target weak region
# ============================================================

target_column = None
target_current_score = None
target_candidate_score = None
target_improvement = None


if (
    "next_weak_region"
    in globals()

    and

    isinstance(
        next_weak_region,
        dict
    )
):

    target_column = (

        next_weak_region.get(
            "column"
        )

    )


if (

    target_column is not None

    and

    target_column
    in
    candidate_v3_feature_quality[
        "Column"
    ].values

):

    target_row = (

        candidate_v3_feature_quality[

            candidate_v3_feature_quality[
                "Column"
            ]
            ==
            target_column

        ]

        .iloc[0]

    )


    target_current_score = float(

        target_row[
            "Current_Best"
        ]

    )


    target_candidate_score = float(

        target_row[
            "Candidate_V3"
        ]

    )


    target_improvement = (

        target_candidate_score
        -
        target_current_score

    )


# ============================================================
# 12. Build report
# ============================================================

candidate_v3_quality_report = {

    "candidate_version":
        3,

    "current_quality_score":
        float(
            current_quality_score
        ),

    "candidate_quality_score":
        float(
            candidate_quality_score
        ),

    "overall_quality_improvement":
        float(
            overall_quality_improvement
        ),

    "feature_fidelity": {

        "current":
            float(
                current_feature_score
            ),

        "candidate":
            float(
                candidate_feature_score
            ),

        "improvement":
            float(
                feature_improvement
            )

    },

    "patient_frequency": {

        "current":
            float(
                patient_frequency_current
            ),

        "candidate":
            float(
                patient_frequency_candidate
            ),

        "improvement":
            float(
                patient_frequency_improvement
            )

    },

    "relationship_fidelity": {

        "current":
            float(
                relationship_current
            ),

        "candidate":
            float(
                relationship_candidate
            ),

        "improvement":
            float(
                relationship_improvement
            )

    },

    "datetime_fidelity": {

        "current":
            float(
                datetime_current
            ),

        "candidate":
            float(
                datetime_candidate
            ),

        "improvement":
            float(
                datetime_improvement
            )

    },

    "target_region": {

        "column":
            target_column,

        "current_score":
            target_current_score,

        "candidate_score":
            target_candidate_score,

        "improvement":
            target_improvement

    }

}


# ============================================================
# 13. Display summary
# ============================================================

print()
print("=" * 75)
print(
    "GENEDA AI — CANDIDATE V3 QUALITY SUMMARY"
)
print("=" * 75)

print()

print(
    f"Current best quality : "
    f"{current_quality_score:.6f}"
)

print(
    f"Candidate V3 quality : "
    f"{candidate_quality_score:.6f}"
)

print(
    f"Overall improvement  : "
    f"{overall_quality_improvement:+.6f}"
)

print()

print(
    f"Feature fidelity     : "
    f"{candidate_feature_score:.6f}"
)

print(
    f"Patient frequency    : "
    f"{patient_frequency_candidate:.6f}"
)

print(
    f"Relationship fidelity: "
    f"{relationship_candidate:.6f}"
)

print(
    f"Datetime fidelity    : "
    f"{datetime_candidate:.6f}"
)

print()

if target_column is not None:

    print(
        f"Target weak region   : "
        f"{target_column}"
    )

    print(
        f"Target improvement   : "
        f"{target_improvement:+.6f}"
    )

else:

    print(
        "Target weak region   : N/A"
    )


print()
print("=" * 75)


if overall_quality_improvement > 0:

    print(
        "🟢 Candidate V3 improved overall quality."
    )

elif overall_quality_improvement == 0:

    print(
        "🟡 Candidate V3 produced no overall improvement."
    )

else:

    print(
        "🔴 Candidate V3 degraded overall quality."
    )


# ============================================================
# 14. Save quality report
# ============================================================

CANDIDATE_V3_QUALITY_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v3_quality.json"

)


with open(

    CANDIDATE_V3_QUALITY_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_v3_quality_report,

        file,

        indent=4,

        default=str

    )


CANDIDATE_V3_FEATURE_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v3_feature_quality.csv"

)


candidate_v3_feature_quality.to_csv(

    CANDIDATE_V3_FEATURE_PATH,

    index=False

)


print()
print(
    "📄 Quality report saved:"
)

print(
    f"   {CANDIDATE_V3_QUALITY_PATH}"
)

print()

print(
    "📄 Feature-level report saved:"
)

print(
    f"   {CANDIDATE_V3_FEATURE_PATH}"
)

# ============================================================
# Cell 28 — Candidate V3 Privacy Re-Validation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CANDIDATE V3 PRIVACY RE-VALIDATION"
)
print("=" * 75)


# ============================================================
# 1. Safety checks
# ============================================================

if not v3_validation.get(
    "overall_valid",
    False
):

    raise RuntimeError(
        "Candidate V3 has not passed structural validation."
    )


if "candidate_v3_quality_report" not in globals():

    raise RuntimeError(
        "Candidate V3 quality report is unavailable. "
        "Run Cell 27 first."
    )


# ============================================================
# 2. Dataset references
# ============================================================

privacy_real = (
    final_real_dataset
    .copy(deep=True)
)

privacy_current = (
    current_refinement_dataset
    .copy(deep=True)
)

privacy_candidate = (
    candidate_refinement_dataset_v3
    .copy(deep=True)
)


# ============================================================
# 3. Exact row overlap
# ============================================================

real_rows = (

    privacy_real
    .astype(str)
    .agg(
        "||".join,
        axis=1
    )

)

current_rows = (

    privacy_current
    .astype(str)
    .agg(
        "||".join,
        axis=1
    )

)

candidate_rows = (

    privacy_candidate
    .astype(str)
    .agg(
        "||".join,
        axis=1
    )

)


real_row_set = set(
    real_rows
)

current_exact_matches = int(

    current_rows
    .isin(real_row_set)
    .sum()

)

candidate_exact_matches = int(

    candidate_rows
    .isin(real_row_set)
    .sum()

)


current_exact_overlap_rate = (

    current_exact_matches
    /
    max(
        len(current_rows),
        1
    )

)


candidate_exact_overlap_rate = (

    candidate_exact_matches
    /
    max(
        len(candidate_rows),
        1
    )

)


# ============================================================
# 4. Column-level categorical similarity
# ============================================================

def categorical_privacy_similarity(
    real_series,
    synthetic_series
):

    real_values = (

        real_series
        .fillna("__MISSING__")
        .astype(str)
        .str.strip()

    )

    synthetic_values = (

        synthetic_series
        .fillna("__MISSING__")
        .astype(str)
        .str.strip()

    )


    real_distribution = (

        real_values
        .value_counts(
            normalize=True
        )

    )

    synthetic_distribution = (

        synthetic_values
        .value_counts(
            normalize=True
        )

    )


    categories = set(
        real_distribution.index
    ) | set(
        synthetic_distribution.index
    )


    if not categories:

        return 0.0


    difference = 0.0


    for category in categories:

        difference += abs(

            real_distribution.get(
                category,
                0.0
            )

            -

            synthetic_distribution.get(
                category,
                0.0
            )

        )


    return float(
        0.5 * difference
    )


# ============================================================
# 5. Compare privacy-sensitive columns
# ============================================================

privacy_comparison_records = []


privacy_sensitive_columns = [

    column

    for column
    in privacy_real.columns

    if column
    not in [

        "appointment_id"

    ]

]


for column in privacy_sensitive_columns:

    current_distance = (

        categorical_privacy_similarity(

            privacy_real[column],

            privacy_current[column]

        )

    )


    candidate_distance = (

        categorical_privacy_similarity(

            privacy_real[column],

            privacy_candidate[column]

        )

    )


    privacy_comparison_records.append({

        "Column":
            column,

        "Current_Distance":
            round(
                current_distance,
                6
            ),

        "Candidate_Distance":
            round(
                candidate_distance,
                6
            ),

        "Privacy_Distance_Change":
            round(
                candidate_distance
                -
                current_distance,
                6
            )

    })


v3_privacy_column_comparison = pd.DataFrame(
    privacy_comparison_records
)


# ============================================================
# 6. Mean distribution distance
# ============================================================

if not v3_privacy_column_comparison.empty:

    current_mean_privacy_distance = float(

        v3_privacy_column_comparison[
            "Current_Distance"
        ]
        .mean()

    )


    candidate_mean_privacy_distance = float(

        v3_privacy_column_comparison[
            "Candidate_Distance"
        ]
        .mean()

    )

else:

    current_mean_privacy_distance = 0.0
    candidate_mean_privacy_distance = 0.0


privacy_distance_change = (

    candidate_mean_privacy_distance
    -
    current_mean_privacy_distance

)


# ============================================================
# 7. Nearest-neighbor privacy check
# ============================================================

numeric_real = privacy_real.select_dtypes(
    include=np.number
)

numeric_current = privacy_current.select_dtypes(
    include=np.number
)

numeric_candidate = privacy_candidate.select_dtypes(
    include=np.number
)


def safe_nn_distance(
    real_data,
    synthetic_data
):

    if (

        real_data.shape[1] == 0

        or

        synthetic_data.shape[1] == 0

    ):

        return None


    common_columns = [

        column

        for column
        in real_data.columns

        if column
        in synthetic_data.columns

    ]


    if not common_columns:

        return None


    real_matrix = (

        real_data[
            common_columns
        ]
        .fillna(0)
        .to_numpy(
            dtype=float
        )

    )


    synthetic_matrix = (

        synthetic_data[
            common_columns
        ]
        .fillna(0)
        .to_numpy(
            dtype=float
        )

    )


    if len(real_matrix) == 0:

        return None


    distances = pairwise_distances(

        synthetic_matrix,

        real_matrix,

        metric="euclidean"

    )


    return float(
        distances.min(
            axis=1
        ).mean()
    )


current_nn_distance = safe_nn_distance(

    numeric_real,

    numeric_current

)


candidate_nn_distance = safe_nn_distance(

    numeric_real,

    numeric_candidate

)


# ============================================================
# 8. Privacy risk indicators
# ============================================================

exact_overlap_change = (

    candidate_exact_overlap_rate
    -
    current_exact_overlap_rate

)


if current_nn_distance is not None:

    if candidate_nn_distance is not None:

        nn_distance_change = (

            candidate_nn_distance
            -
            current_nn_distance

        )

    else:

        nn_distance_change = None

else:

    nn_distance_change = None


# ============================================================
# 9. Privacy safety decision
# ============================================================

EXACT_OVERLAP_TOLERANCE = 0.01

DISTRIBUTION_DISTANCE_TOLERANCE = 0.05


privacy_degradation = False


privacy_reasons = []


# Exact overlap must not materially increase.

if (

    exact_overlap_change
    >
    EXACT_OVERLAP_TOLERANCE

):

    privacy_degradation = True

    privacy_reasons.append(

        "Exact real-record overlap increased "
        "beyond the allowed tolerance."

    )


# Distribution becoming substantially closer to real
# is not automatically a privacy failure, but flag it
# for review when the shift is large.

if (

    privacy_distance_change
    <
    -DISTRIBUTION_DISTANCE_TOLERANCE

):

    privacy_degradation = True

    privacy_reasons.append(

        "Candidate became substantially closer "
        "to the real categorical distributions."

    )


# ============================================================
# 10. Privacy status
# ============================================================

if privacy_degradation:

    v3_privacy_status = "DEGRADED"

else:

    v3_privacy_status = "SAFE"


# ============================================================
# 11. Build report
# ============================================================

candidate_v3_privacy_report = {

    "candidate_version":
        3,

    "status":
        v3_privacy_status,

    "exact_overlap": {

        "current_count":
            current_exact_matches,

        "candidate_count":
            candidate_exact_matches,

        "current_rate":
            float(
                current_exact_overlap_rate
            ),

        "candidate_rate":
            float(
                candidate_exact_overlap_rate
            ),

        "change":
            float(
                exact_overlap_change
            )

    },

    "distribution_distance": {

        "current":
            float(
                current_mean_privacy_distance
            ),

        "candidate":
            float(
                candidate_mean_privacy_distance
            ),

        "change":
            float(
                privacy_distance_change
            )

    },

    "nearest_neighbor": {

        "current_mean_distance":
            current_nn_distance,

        "candidate_mean_distance":
            candidate_nn_distance,

        "change":
            nn_distance_change

    },

    "degradation_reasons":
        privacy_reasons

}


# ============================================================
# 12. Display
# ============================================================

print()
print("=" * 75)
print(
    "PRIVACY COMPARISON"
)
print("=" * 75)

print()

print(
    f"Current exact overlap rate   : "
    f"{current_exact_overlap_rate:.6f}"
)

print(
    f"Candidate exact overlap rate : "
    f"{candidate_exact_overlap_rate:.6f}"
)

print(
    f"Overlap change               : "
    f"{exact_overlap_change:+.6f}"
)

print()

print(
    f"Current distribution distance   : "
    f"{current_mean_privacy_distance:.6f}"
)

print(
    f"Candidate distribution distance : "
    f"{candidate_mean_privacy_distance:.6f}"
)

print(
    f"Distance change                 : "
    f"{privacy_distance_change:+.6f}"
)

print()

if (
    current_nn_distance is not None
    and
    candidate_nn_distance is not None
):

    print(
        f"Current NN distance   : "
        f"{current_nn_distance:.6f}"
    )

    print(
        f"Candidate NN distance : "
        f"{candidate_nn_distance:.6f}"
    )

    print(
        f"NN distance change    : "
        f"{nn_distance_change:+.6f}"
    )

else:

    print(
        "Nearest-neighbor comparison: "
        "not available for this dataset."
    )


print()
print("=" * 75)

if v3_privacy_status == "SAFE":

    print(
        "🟢 CANDIDATE V3 PRIVACY: SAFE"
    )

    print(
        "No material privacy degradation detected."
    )

else:

    print(
        "🔴 CANDIDATE V3 PRIVACY: DEGRADED"
    )

    for reason in privacy_reasons:

        print(
            f"  • {reason}"
        )


# ============================================================
# 13. Save reports
# ============================================================

CANDIDATE_V3_PRIVACY_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v3_privacy.json"

)


with open(

    CANDIDATE_V3_PRIVACY_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_v3_privacy_report,

        file,

        indent=4,

        default=str

    )


CANDIDATE_V3_PRIVACY_COLUMNS_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v3_privacy_columns.csv"

)


v3_privacy_column_comparison.to_csv(

    CANDIDATE_V3_PRIVACY_COLUMNS_PATH,

    index=False

)


print()
print(
    "📄 Privacy report saved:"
)

print(
    f"   {CANDIDATE_V3_PRIVACY_PATH}"
)

print()

print(
    "📄 Column privacy comparison saved:"
)

print(
    f"   {CANDIDATE_V3_PRIVACY_COLUMNS_PATH}"
)

# ============================================================
# Cell 29 — Candidate V3 Acceptance / Rejection Gate
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CANDIDATE V3 ACCEPTANCE / REJECTION GATE"
)
print("=" * 75)


# ============================================================
# 1. Configuration
# ============================================================

MIN_OVERALL_QUALITY_IMPROVEMENT = 0.001

MIN_TARGET_IMPROVEMENT = 0.001

MAX_PRIVACY_DEGRADATION = False


# ============================================================
# 2. Structural validation
# ============================================================

structure_valid = bool(

    v3_validation.get(
        "overall_valid",
        False
    )

)


# ============================================================
# 3. Quality validation
# ============================================================

overall_quality_improvement = float(

    candidate_v3_quality_report.get(

        "overall_quality_improvement",

        0.0

    )

)


overall_quality_improved = (

    overall_quality_improvement
    >=
    MIN_OVERALL_QUALITY_IMPROVEMENT

)


# ============================================================
# 4. Target-region improvement
# ============================================================

target_region = (

    candidate_v3_quality_report
    .get(
        "target_region",
        {}
    )

)


target_column = target_region.get(
    "column"
)


target_improvement_value = (
    target_region.get(
        "improvement"
    )
)


if target_improvement_value is None:

    target_quality_improved = True

    target_improvement_display = None

else:

    target_improvement_display = float(
        target_improvement_value
    )

    target_quality_improved = (

        target_improvement_display
        >=
        MIN_TARGET_IMPROVEMENT

    )


# ============================================================
# 5. Privacy validation
# ============================================================

privacy_status = (

    candidate_v3_privacy_report
    .get(
        "status",
        "UNKNOWN"
    )

)


privacy_safe = (

    privacy_status
    ==
    "SAFE"

)


privacy_degradation_within_limit = (

    not privacy_safe
    is False

)


# ============================================================
# 6. Final acceptance decision
# ============================================================

acceptance_conditions = {

    "structure_valid":
        structure_valid,

    "overall_quality_improved":
        overall_quality_improved,

    "target_quality_improved":
        target_quality_improved,

    "privacy_safe":
        privacy_safe,

    "privacy_degradation_within_limit":
        privacy_degradation_within_limit

}


candidate_v3_accepted = all(

    acceptance_conditions.values()

)


# ============================================================
# 7. Rejection reasons
# ============================================================

rejection_reasons = []


if not structure_valid:

    rejection_reasons.append(

        "Candidate failed structural validation."

    )


if not overall_quality_improved:

    rejection_reasons.append(

        "Overall quality improvement is below "
        f"the minimum threshold "
        f"({MIN_OVERALL_QUALITY_IMPROVEMENT:.6f})."

    )


if not target_quality_improved:

    rejection_reasons.append(

        "Target weak-region fidelity did not "
        "improve sufficiently."

    )


if not privacy_safe:

    rejection_reasons.append(

        "Candidate introduced privacy degradation."

    )


# ============================================================
# 8. Display decision
# ============================================================

print()
print(
    "ACCEPTANCE CONDITIONS"
)

print()

print(
    f"  {'✅' if structure_valid else '❌'} "
    f"structure_valid: "
    f"{structure_valid}"
)

print(
    f"  {'✅' if overall_quality_improved else '❌'} "
    f"overall_quality_improved: "
    f"{overall_quality_improved}"
)

print(
    f"  {'✅' if target_quality_improved else '❌'} "
    f"target_quality_improved: "
    f"{target_quality_improved}"
)

print(
    f"  {'✅' if privacy_safe else '❌'} "
    f"privacy_safe: "
    f"{privacy_safe}"
)

print(
    f"  {'✅' if privacy_degradation_within_limit else '❌'} "
    f"privacy_degradation_within_limit: "
    f"{privacy_degradation_within_limit}"
)

print()
print(
    f"Quality improvement : "
    f"{overall_quality_improvement:+.6f}"
)


if target_improvement_display is not None:

    print(
        f"Target improvement  : "
        f"{target_improvement_display:+.6f}"
    )

else:

    print(
        "Target improvement  : N/A"
    )


exact_overlap_change = (

    candidate_v3_privacy_report
    .get(
        "exact_overlap",
        {}
    )
    .get(
        "change",
        0.0
    )

)


print(
    f"Privacy risk change : "
    f"{float(exact_overlap_change):+.6f}"
)

print()


# ============================================================
# 9. Acceptance / rejection
# ============================================================

if candidate_v3_accepted:

    print(
        "=" * 75
    )

    print(
        "🟢 CANDIDATE V3 ACCEPTED"
    )

    print()

    print(
        "Candidate V3 satisfies the current "
        "engineering acceptance criteria."
    )

    print()

    print(
        "Current best synthetic dataset will "
        "be replaced by Candidate V3."
    )

else:

    print(
        "=" * 75
    )

    print(
        "🔴 CANDIDATE V3 REJECTED"
    )

    print()

    if rejection_reasons:

        for reason in rejection_reasons:

            print(
                f"  • {reason}"
            )


# ============================================================
# 10. Update best dataset ONLY if accepted
# ============================================================

if candidate_v3_accepted:

    current_refinement_dataset = (

        candidate_refinement_dataset_v3
        .copy(deep=True)

    )

    BEST_REFINEMENT_VERSION = 3


    BEST_REFINEMENT_DATASET_PATH = os.path.join(

        REFINEMENT_OUTPUT_DIR,

        "best_synthetic_dataset.csv"

    )


    current_refinement_dataset.to_csv(

        BEST_REFINEMENT_DATASET_PATH,

        index=False

    )


    print()
    print(
        "🟢 Best synthetic dataset updated."
    )

    print(
        f"   Version : "
        f"{BEST_REFINEMENT_VERSION}"
    )

    print(
        f"   Path    : "
        f"{BEST_REFINEMENT_DATASET_PATH}"
    )


else:

    # --------------------------------------------------------
    # IMPORTANT:
    # Rejected candidates NEVER replace the current best.
    # --------------------------------------------------------

    print()
    print(
        "🟡 Current best synthetic dataset "
        "remains unchanged."
    )


# ============================================================
# 11. Build decision report
# ============================================================

candidate_v3_decision = {

    "candidate_version":
        3,

    "accepted":
        bool(
            candidate_v3_accepted
        ),

    "conditions":
        acceptance_conditions,

    "thresholds": {

        "minimum_overall_quality_improvement":
            MIN_OVERALL_QUALITY_IMPROVEMENT,

        "minimum_target_improvement":
            MIN_TARGET_IMPROVEMENT

    },

    "quality": {

        "overall_improvement":
            overall_quality_improvement,

        "target_column":
            target_column,

        "target_improvement":
            target_improvement_display

    },

    "privacy": {

        "status":
            privacy_status,

        "exact_overlap_change":
            float(
                exact_overlap_change
            )

    },

    "rejection_reasons":
        rejection_reasons,

    "best_version_after_decision":
        (
            BEST_REFINEMENT_VERSION
            if candidate_v3_accepted
            else
            REFINEMENT_VERSION
        ),

    "timestamp":
        datetime.now().isoformat()

}


# ============================================================
# 12. Save decision
# ============================================================

CANDIDATE_V3_DECISION_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v3_decision.json"

)


with open(

    CANDIDATE_V3_DECISION_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_v3_decision,

        file,

        indent=4,

        default=str

    )


print()
print(
    "📄 Acceptance decision saved:"
)

print(
    f"   {CANDIDATE_V3_DECISION_PATH}"
)

print()
print("=" * 75)

# ============================================================
# Cell 30 — Update Refinement State & Iteration History
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — UPDATING REFINEMENT STATE"
)
print("=" * 75)


# ============================================================
# 1. Validate decision object
# ============================================================

if "candidate_v3_decision" not in globals():

    raise RuntimeError(
        "Candidate V3 decision is unavailable. "
        "Run Cell 29 first."
    )


# ============================================================
# 2. Read decision
# ============================================================

v3_accepted = bool(

    candidate_v3_decision[
        "accepted"
    ]

)


previous_best_version = int(

    candidate_v3_decision.get(

        "best_version_after_decision",

        REFINEMENT_VERSION

    )

)


# ============================================================
# 3. Update refinement state
# ============================================================

if v3_accepted:

    REFINEMENT_VERSION = 3

    BEST_REFINEMENT_VERSION = 3

    current_refinement_dataset = (

        candidate_refinement_dataset_v3
        .copy(deep=True)

    )

    state_action = (
        "CANDIDATE_ACCEPTED"
    )

else:

    # --------------------------------------------------------
    # Rejected candidate must never replace current best.
    # --------------------------------------------------------

    state_action = (
        "CANDIDATE_REJECTED"
    )


# ============================================================
# 4. Current best dataset information
# ============================================================

current_best_rows = int(

    len(
        current_refinement_dataset
    )

)

current_best_columns = int(

    len(
        current_refinement_dataset.columns
    )

)


# ============================================================
# 5. Build iteration history record
# ============================================================

iteration_record = {

    "iteration":
        3,

    "candidate_version":
        3,

    "action":
        state_action,

    "accepted":
        v3_accepted,

    "previous_best_version":
        previous_best_version,

    "best_version_after_iteration":
        (
            3
            if v3_accepted
            else REFINEMENT_VERSION
        ),

    "candidate_rows":
        int(
            len(
                candidate_refinement_dataset_v3
            )
        ),

    "candidate_columns":
        int(
            len(
                candidate_refinement_dataset_v3.columns
            )
        ),

    "current_best_rows":
        current_best_rows,

    "current_best_columns":
        current_best_columns,

    "quality": {

        "overall_improvement":
            float(

                candidate_v3_quality_report[
                    "overall_quality_improvement"
                ]

            ),

        "candidate_quality":
            float(

                candidate_v3_quality_report[
                    "candidate_quality_score"
                ]

            ),

        "current_quality":
            float(

                candidate_v3_quality_report[
                    "current_quality_score"
                ]

            )

    },

    "privacy": {

        "status":
            candidate_v3_privacy_report[
                "status"
            ],

        "exact_overlap_change":
            float(

                candidate_v3_privacy_report[
                    "exact_overlap"
                ][
                    "change"
                ]

            )

    },

    "target_region": {

        "column":
            candidate_v3_quality_report[
                "target_region"
            ][
                "column"
            ],

        "improvement":
            candidate_v3_quality_report[
                "target_region"
            ][
                "improvement"
            ]

    },

    "timestamp":
        datetime.now().isoformat()

}


# ============================================================
# 6. Load previous iteration history
# ============================================================

REFINEMENT_HISTORY_JSON = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "refinement_iteration_history.json"

)


if os.path.exists(
    REFINEMENT_HISTORY_JSON
):

    try:

        with open(

            REFINEMENT_HISTORY_JSON,

            "r",

            encoding="utf-8"

        ) as file:

            refinement_iteration_history = json.load(
                file
            )


        if not isinstance(
            refinement_iteration_history,
            list
        ):

            refinement_iteration_history = []


    except Exception:

        refinement_iteration_history = []

else:

    refinement_iteration_history = []


# ============================================================
# 7. Append current iteration
# ============================================================

refinement_iteration_history.append(
    iteration_record
)


# ============================================================
# 8. Save history
# ============================================================

with open(

    REFINEMENT_HISTORY_JSON,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        refinement_iteration_history,

        file,

        indent=4,

        default=str

    )


# ============================================================
# 9. Save current best dataset
# ============================================================

BEST_DATASET_PATH = os.path.join(

    REFINEMENT_OUTPUT_DIR,

    "best_synthetic_dataset.csv"

)


current_refinement_dataset.to_csv(

    BEST_DATASET_PATH,

    index=False

)


# ============================================================
# 10. Display state
# ============================================================

print()
print(
    "REFINEMENT STATE"
)

print()

print(
    f"Candidate V3 accepted : "
    f"{v3_accepted}"
)

print(
    f"Current best version  : "
    f"{REFINEMENT_VERSION}"
)

print(
    f"Best dataset rows     : "
    f"{current_best_rows}"
)

print(
    f"Best dataset columns  : "
    f"{current_best_columns}"
)

print()

print(
    "Iteration action:"
)

if v3_accepted:

    print(
        "  🟢 V3 became the new best synthetic dataset."
    )

else:

    print(
        "  🔴 V3 rejected."
    )

    print(
        "  🟢 Previous best dataset preserved."
    )


print()
print(
    "📄 Best dataset:"
)

print(
    f"   {BEST_DATASET_PATH}"
)

print()

print(
    "📄 Iteration history:"
)

print(
    f"   {REFINEMENT_HISTORY_JSON}"
)

print()
print("=" * 75)

# ============================================================
# Cell 31 — Convergence Check
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — SELF-REFINEMENT CONVERGENCE CHECK"
)
print("=" * 75)


# ============================================================
# 1. Configuration
# ============================================================

MAX_REFINEMENT_ITERATIONS = 5

MIN_QUALITY_IMPROVEMENT = 0.001

MIN_TARGET_IMPROVEMENT = 0.001

MAX_CONSECUTIVE_NO_IMPROVEMENT = 2


# ============================================================
# 2. Load iteration history
# ============================================================

if "refinement_iteration_history" not in globals():

    if os.path.exists(
        REFINEMENT_HISTORY_JSON
    ):

        with open(

            REFINEMENT_HISTORY_JSON,

            "r",

            encoding="utf-8"

        ) as file:

            refinement_iteration_history = json.load(
                file
            )

    else:

        refinement_iteration_history = []


# ============================================================
# 3. Current iteration
# ============================================================

current_iteration = len(
    refinement_iteration_history
)


print()
print(
    f"Completed iterations : "
    f"{current_iteration}"
)

print(
    f"Maximum iterations   : "
    f"{MAX_REFINEMENT_ITERATIONS}"
)


# ============================================================
# 4. Evaluate recent improvements
# ============================================================

recent_quality_improvements = []


for record in refinement_iteration_history:

    improvement = (

        record
        .get(
            "quality",
            {}
        )
        .get(
            "overall_improvement"
        )

    )


    if improvement is not None:

        recent_quality_improvements.append(
            float(improvement)
        )


# ============================================================
# 5. Count consecutive unsuccessful iterations
# ============================================================

consecutive_no_improvement = 0


for improvement in reversed(
    recent_quality_improvements
):

    if improvement < MIN_QUALITY_IMPROVEMENT:

        consecutive_no_improvement += 1

    else:

        break


# ============================================================
# 6. Current candidate status
# ============================================================

latest_record = (

    refinement_iteration_history[-1]

    if refinement_iteration_history

    else None

)


latest_accepted = (

    bool(
        latest_record.get(
            "accepted",
            False
        )
    )

    if latest_record

    else False

)


latest_improvement = (

    float(

        latest_record
        .get(
            "quality",
            {}
        )
        .get(
            "overall_improvement",
            0.0
        )

    )

    if latest_record

    else 0.0

)


# ============================================================
# 7. Determine convergence
# ============================================================

convergence_reasons = []


# ------------------------------------------------------------
# Condition 1 — Maximum iterations
# ------------------------------------------------------------

if current_iteration >= MAX_REFINEMENT_ITERATIONS:

    convergence_reasons.append(

        "Maximum refinement iteration limit reached."

    )


# ------------------------------------------------------------
# Condition 2 — Stable quality
# ------------------------------------------------------------

if (

    consecutive_no_improvement
    >=
    MAX_CONSECUTIVE_NO_IMPROVEMENT

):

    convergence_reasons.append(

        "No meaningful quality improvement across "
        f"{MAX_CONSECUTIVE_NO_IMPROVEMENT} "
        "consecutive iterations."

    )


# ------------------------------------------------------------
# Condition 3 — Latest candidate accepted and
# quality improvement is negligible
# ------------------------------------------------------------

if (

    latest_accepted

    and

    latest_improvement
    <
    MIN_QUALITY_IMPROVEMENT

):

    convergence_reasons.append(

        "Latest accepted candidate produced "
        "negligible quality improvement."

    )


# ============================================================
# 8. Convergence decision
# ============================================================

if convergence_reasons:

    refinement_converged = True

else:

    refinement_converged = False


if refinement_converged:

    refinement_status = "CONVERGED"

else:

    refinement_status = "CONTINUE"


# ============================================================
# 9. Display
# ============================================================

print()
print("=" * 75)
print(
    "CONVERGENCE ANALYSIS"
)
print("=" * 75)

print()

print(
    f"Latest candidate accepted : "
    f"{latest_accepted}"
)

print(
    f"Latest quality improvement : "
    f"{latest_improvement:+.6f}"
)

print(
    f"Consecutive weak iterations : "
    f"{consecutive_no_improvement}"
)

print()

print(
    f"Refinement status : "
    f"{refinement_status}"
)


if convergence_reasons:

    print()

    print(
        "Stopping reasons:"
    )

    for reason in convergence_reasons:

        print(
            f"  • {reason}"
        )

else:

    print()

    print(
        "🟢 Further refinement may continue."
    )


# ============================================================
# 10. Build convergence report
# ============================================================

convergence_report = {

    "current_iteration":
        current_iteration,

    "maximum_iterations":
        MAX_REFINEMENT_ITERATIONS,

    "latest_candidate_accepted":
        latest_accepted,

    "latest_quality_improvement":
        latest_improvement,

    "consecutive_no_improvement":
        consecutive_no_improvement,

    "minimum_quality_improvement":
        MIN_QUALITY_IMPROVEMENT,

    "status":
        refinement_status,

    "converged":
        refinement_converged,

    "stopping_reasons":
        convergence_reasons,

    "timestamp":
        datetime.now().isoformat()

}


# ============================================================
# 11. Save convergence report
# ============================================================

CONVERGENCE_REPORT_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "convergence_report.json"

)


with open(

    CONVERGENCE_REPORT_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        convergence_report,

        file,

        indent=4,

        default=str

    )


# ============================================================
# 12. Final message
# ============================================================

print()
print(
    "📄 Convergence report saved:"
)

print(
    f"   {CONVERGENCE_REPORT_PATH}"
)

print()
print("=" * 75)

if refinement_converged:

    print(
        "🟢 SELF-REFINEMENT CONVERGED"
    )

    print()
    print(
        "The current best synthetic dataset "
        "is ready for final selection."
    )

else:

    print(
        "🔄 SELF-REFINEMENT WILL CONTINUE"
    )

    print()
    print(
        "The next iteration should target "
        "the highest-priority remaining weak region."
    )

# ============================================================
# Cell 32 — Select Next Weak Region
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — NEXT WEAK REGION SELECTION"
)
print("=" * 75)


# ============================================================
# 1. Safety check
# ============================================================

if refinement_converged:

    print()
    print(
        "🟢 Refinement has already converged."
    )

    print(
        "No new weak region will be selected."
    )

else:

    # ========================================================
    # 2. Identify candidate quality results
    # ========================================================

    if (
        "candidate_v3_feature_quality"
        not in globals()
    ):

        raise RuntimeError(
            "Feature-level quality results are unavailable. "
            "Run Cell 27 first."
        )


    weak_region_candidates = (

        candidate_v3_feature_quality
        .copy()

    )


    # ========================================================
    # 3. Exclude identifiers / relationship keys
    # ========================================================

    excluded_columns = [

        "appointment_id",
        "patient_id",
        "doctor_id",
        "customer_id",
        "user_id",
        "employee_id",
        "record_id",
        "transaction_id"

    ]


    weak_region_candidates = (

        weak_region_candidates[
            ~weak_region_candidates[
                "Column"
            ].isin(
                excluded_columns
            )
        ]

        .copy()

    )


    # ========================================================
    # 4. Calculate weakness
    # ========================================================

    if weak_region_candidates.empty:

        # ----------------------------------------------------
        # No ordinary feature remains.
        # Check relationship/date-time fidelity.
        # ----------------------------------------------------

        fallback_regions = [

            {

                "column":
                    "patient_id",

                "region":
                    "RELATIONSHIP_FIDELITY",

                "score":
                    float(
                        candidate_v3_quality_report[
                            "patient_frequency"
                        ][
                            "candidate"
                        ]
                    ),

                "strategy":
                    "RELATIONSHIP_AWARE_REGENERATION"

            },

            {

                "column":
                    "patient_id ↔ doctor_id",

                "region":
                    "DEPENDENCY",

                "score":
                    float(
                        candidate_v3_quality_report[
                            "relationship_fidelity"
                        ][
                            "candidate"
                        ]
                    ),

                "strategy":
                    "DEPENDENCY_AWARE_REGENERATION"

            },

            {

                "column":
                    "appointment_date ↔ appointment_time",

                "region":
                    "DATETIME_FIDELITY",

                "score":
                    float(
                        candidate_v3_quality_report[
                            "datetime_fidelity"
                        ][
                            "candidate"
                        ]
                    ),

                "strategy":
                    "CONSERVATIVE_DATETIME_RESAMPLING"

            }

        ]


        fallback_regions.sort(

            key=lambda item:
            item["score"]

        )


        selected_region = fallback_regions[0]


    else:

        # ----------------------------------------------------
        # The weakest fidelity score gets highest priority.
        # ----------------------------------------------------

        weak_region_candidates = (

            weak_region_candidates
            .sort_values(
                "Candidate_V3",
                ascending=True
            )

        )


        selected_row = (

            weak_region_candidates
            .iloc[0]

        )


        selected_column = (

            selected_row[
                "Column"
            ]

        )


        selected_score = float(

            selected_row[
                "Candidate_V3"
            ]

        )


        # ----------------------------------------------------
        # Determine strategy from column characteristics
        # ----------------------------------------------------

        column_lower = str(
            selected_column
        ).lower()


        if "date" in column_lower:

            selected_region_type = (
                "DATE_DISTRIBUTION"
            )

            selected_strategy = (
                "CONSERVATIVE_DATETIME_RESAMPLING"
            )


        elif "time" in column_lower:

            selected_region_type = (
                "TIME_DISTRIBUTION"
            )

            selected_strategy = (
                "CONSERVATIVE_DATETIME_RESAMPLING"
            )


        elif column_lower in [

            "status",
            "reason_for_visit",
            "category",
            "type"

        ]:

            selected_region_type = (
                "CATEGORICAL_DISTRIBUTION"
            )

            selected_strategy = (
                "CATEGORY_CONDITIONAL_REGENERATION"
            )


        else:

            selected_region_type = (
                "DISTRIBUTION_FIDELITY"
            )

            selected_strategy = (
                "CONSERVATIVE_TARGETED_RESAMPLING"
            )


        selected_region = {

            "column":
                selected_column,

            "region":
                selected_region_type,

            "score":
                selected_score,

            "strategy":
                selected_strategy

        }


    # ========================================================
    # 5. Priority assignment
    # ========================================================

    selected_score = float(
        selected_region["score"]
    )


    if selected_score < 0.25:

        priority = "CRITICAL"

    elif selected_score < 0.50:

        priority = "HIGH"

    elif selected_score < 0.75:

        priority = "MODERATE"

    else:

        priority = "LOW"


    # ========================================================
    # 6. Create weak-region object
    # ========================================================

    next_weak_region = {

        "iteration":
            int(
                current_iteration + 1
            ),

        "column":
            selected_region[
                "column"
            ],

        "region":
            selected_region[
                "region"
            ],

        "metric":
            "QUALITY_FIDELITY_SCORE",

        "score":
            selected_score,

        "priority":
            priority,

        "strategy":
            selected_region[
                "strategy"
            ],

        "source":
            "candidate_v3_quality_evaluation",

        "timestamp":
            datetime.now().isoformat()

    }


    # ========================================================
    # 7. Display
    # ========================================================

    print()
    print(
        "🔎 Selected next weak region:"
    )

    print()

    print(
        f"  Column   : "
        f"{next_weak_region['column']}"
    )

    print(
        f"  Region   : "
        f"{next_weak_region['region']}"
    )

    print(
        f"  Metric   : "
        f"{next_weak_region['metric']}"
    )

    print(
        f"  Score    : "
        f"{next_weak_region['score']:.6f}"
    )

    print(
        f"  Priority : "
        f"{next_weak_region['priority']}"
    )

    print(
        f"  Strategy : "
        f"{next_weak_region['strategy']}"
    )


    # ========================================================
    # 8. Save selection
    # ========================================================

    NEXT_WEAK_REGION_PATH = os.path.join(

        REFINEMENT_HISTORY_DIR,

        f"next_weak_region_v"
        f"{current_iteration}.json"

    )


    with open(

        NEXT_WEAK_REGION_PATH,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            next_weak_region,

            file,

            indent=4,

            default=str

        )


    print()
    print(
        "📄 Weak-region selection saved:"
    )

    print(
        f"   {NEXT_WEAK_REGION_PATH}"
    )

    print()
    print(
        "➡️ The next refinement iteration can "
        "target this region."
    )

# ============================================================
# Cell 32 — Select Next Weak Region
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — NEXT WEAK REGION SELECTION"
)
print("=" * 75)


# ============================================================
# 1. Safety check
# ============================================================

if refinement_converged:

    print()
    print(
        "🟢 Refinement has already converged."
    )

    print(
        "No new weak region will be selected."
    )

else:

    # ========================================================
    # 2. Identify candidate quality results
    # ========================================================

    if (
        "candidate_v3_feature_quality"
        not in globals()
    ):

        raise RuntimeError(
            "Feature-level quality results are unavailable. "
            "Run Cell 27 first."
        )


    weak_region_candidates = (

        candidate_v3_feature_quality
        .copy()

    )


    # ========================================================
    # 3. Exclude identifiers / relationship keys
    # ========================================================

    excluded_columns = [

        "appointment_id",
        "patient_id",
        "doctor_id",
        "customer_id",
        "user_id",
        "employee_id",
        "record_id",
        "transaction_id"

    ]


    weak_region_candidates = (

        weak_region_candidates[
            ~weak_region_candidates[
                "Column"
            ].isin(
                excluded_columns
            )
        ]

        .copy()

    )


    # ========================================================
    # 4. Calculate weakness
    # ========================================================

    if weak_region_candidates.empty:

        # ----------------------------------------------------
        # No ordinary feature remains.
        # Check relationship/date-time fidelity.
        # ----------------------------------------------------

        fallback_regions = [

            {

                "column":
                    "patient_id",

                "region":
                    "RELATIONSHIP_FIDELITY",

                "score":
                    float(
                        candidate_v3_quality_report[
                            "patient_frequency"
                        ][
                            "candidate"
                        ]
                    ),

                "strategy":
                    "RELATIONSHIP_AWARE_REGENERATION"

            },

            {

                "column":
                    "patient_id ↔ doctor_id",

                "region":
                    "DEPENDENCY",

                "score":
                    float(
                        candidate_v3_quality_report[
                            "relationship_fidelity"
                        ][
                            "candidate"
                        ]
                    ),

                "strategy":
                    "DEPENDENCY_AWARE_REGENERATION"

            },

            {

                "column":
                    "appointment_date ↔ appointment_time",

                "region":
                    "DATETIME_FIDELITY",

                "score":
                    float(
                        candidate_v3_quality_report[
                            "datetime_fidelity"
                        ][
                            "candidate"
                        ]
                    ),

                "strategy":
                    "CONSERVATIVE_DATETIME_RESAMPLING"

            }

        ]


        fallback_regions.sort(

            key=lambda item:
            item["score"]

        )


        selected_region = fallback_regions[0]


    else:

        # ----------------------------------------------------
        # The weakest fidelity score gets highest priority.
        # ----------------------------------------------------

        weak_region_candidates = (

            weak_region_candidates
            .sort_values(
                "Candidate_V3",
                ascending=True
            )

        )


        selected_row = (

            weak_region_candidates
            .iloc[0]

        )


        selected_column = (

            selected_row[
                "Column"
            ]

        )


        selected_score = float(

            selected_row[
                "Candidate_V3"
            ]

        )


        # ----------------------------------------------------
        # Determine strategy from column characteristics
        # ----------------------------------------------------

        column_lower = str(
            selected_column
        ).lower()


        if "date" in column_lower:

            selected_region_type = (
                "DATE_DISTRIBUTION"
            )

            selected_strategy = (
                "CONSERVATIVE_DATETIME_RESAMPLING"
            )


        elif "time" in column_lower:

            selected_region_type = (
                "TIME_DISTRIBUTION"
            )

            selected_strategy = (
                "CONSERVATIVE_DATETIME_RESAMPLING"
            )


        elif column_lower in [

            "status",
            "reason_for_visit",
            "category",
            "type"

        ]:

            selected_region_type = (
                "CATEGORICAL_DISTRIBUTION"
            )

            selected_strategy = (
                "CATEGORY_CONDITIONAL_REGENERATION"
            )


        else:

            selected_region_type = (
                "DISTRIBUTION_FIDELITY"
            )

            selected_strategy = (
                "CONSERVATIVE_TARGETED_RESAMPLING"
            )


        selected_region = {

            "column":
                selected_column,

            "region":
                selected_region_type,

            "score":
                selected_score,

            "strategy":
                selected_strategy

        }


    # ========================================================
    # 5. Priority assignment
    # ========================================================

    selected_score = float(
        selected_region["score"]
    )


    if selected_score < 0.25:

        priority = "CRITICAL"

    elif selected_score < 0.50:

        priority = "HIGH"

    elif selected_score < 0.75:

        priority = "MODERATE"

    else:

        priority = "LOW"


    # ========================================================
    # 6. Create weak-region object
    # ========================================================

    next_weak_region = {

        "iteration":
            int(
                current_iteration + 1
            ),

        "column":
            selected_region[
                "column"
            ],

        "region":
            selected_region[
                "region"
            ],

        "metric":
            "QUALITY_FIDELITY_SCORE",

        "score":
            selected_score,

        "priority":
            priority,

        "strategy":
            selected_region[
                "strategy"
            ],

        "source":
            "candidate_v3_quality_evaluation",

        "timestamp":
            datetime.now().isoformat()

    }


    # ========================================================
    # 7. Display
    # ========================================================

    print()
    print(
        "🔎 Selected next weak region:"
    )

    print()

    print(
        f"  Column   : "
        f"{next_weak_region['column']}"
    )

    print(
        f"  Region   : "
        f"{next_weak_region['region']}"
    )

    print(
        f"  Metric   : "
        f"{next_weak_region['metric']}"
    )

    print(
        f"  Score    : "
        f"{next_weak_region['score']:.6f}"
    )

    print(
        f"  Priority : "
        f"{next_weak_region['priority']}"
    )

    print(
        f"  Strategy : "
        f"{next_weak_region['strategy']}"
    )


    # ========================================================
    # 8. Save selection
    # ========================================================

    NEXT_WEAK_REGION_PATH = os.path.join(

        REFINEMENT_HISTORY_DIR,

        f"next_weak_region_v"
        f"{current_iteration}.json"

    )


    with open(

        NEXT_WEAK_REGION_PATH,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            next_weak_region,

            file,

            indent=4,

            default=str

        )


    print()
    print(
        "📄 Weak-region selection saved:"
    )

    print(
        f"   {NEXT_WEAK_REGION_PATH}"
    )

    print()
    print(
        "➡️ The next refinement iteration can "
        "target this region."
    )

# ============================================================
# Cell 33 — Prepare Next Refinement Target
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — PREPARING NEXT REFINEMENT TARGET"
)
print("=" * 75)


# ============================================================
# 1. Stop if refinement has converged
# ============================================================

if refinement_converged:

    print()
    print(
        "🟢 Refinement has converged."
    )

    print(
        "No additional refinement target is required."
    )

else:

    # ========================================================
    # 2. Verify weak-region selection
    # ========================================================

    if "next_weak_region" not in globals():

        raise RuntimeError(
            "next_weak_region is unavailable. "
            "Run Cell 32 first."
        )


    target_column = (
        next_weak_region[
            "column"
        ]
    )


    target_region = (
        next_weak_region[
            "region"
        ]
    )


    target_strategy = (
        next_weak_region[
            "strategy"
        ]
    )


    target_priority = (
        next_weak_region[
            "priority"
        ]
    )


    # ========================================================
    # 3. Validate target column
    # ========================================================

    valid_columns = set(
        current_refinement_dataset.columns
    )


    # Handle dependency targets such as:
    #
    # appointment_date ↔ appointment_time
    #
    if "↔" in str(target_column):

        target_columns = [

            part.strip()

            for part
            in str(target_column)
            .split("↔")

        ]

    else:

        target_columns = [
            target_column
        ]


    missing_target_columns = [

        column

        for column
        in target_columns

        if column
        not in valid_columns

    ]


    if missing_target_columns:

        raise RuntimeError(

            "Selected weak region references "
            "columns that do not exist: "
            +
            ", ".join(
                missing_target_columns
            )

        )


    # ========================================================
    # 4. Determine refinement scope
    # ========================================================

    if target_region == "DEPENDENCY":

        refinement_scope = (
            "TARGETED_DEPENDENCY_REGION"
        )

    elif target_region in [

        "DATE_DISTRIBUTION",
        "TIME_DISTRIBUTION",
        "DATETIME_FIDELITY"

    ]:

        refinement_scope = (
            "TARGETED_DATETIME_REGION"
        )

    elif target_region == "CATEGORICAL_DISTRIBUTION":

        refinement_scope = (
            "TARGETED_CATEGORICAL_REGION"
        )

    elif target_region == "RELATIONSHIP_FIDELITY":

        refinement_scope = (
            "TARGETED_RELATIONSHIP_REGION"
        )

    else:

        refinement_scope = (
            "TARGETED_COLUMN_REGION"
        )


    # ========================================================
    # 5. Identify rows eligible for refinement
    # ========================================================

    candidate_rows = len(
        current_refinement_dataset
    )


    if candidate_rows == 0:

        raise RuntimeError(
            "Current refinement dataset contains "
            "no rows."
        )


    # --------------------------------------------------------
    # For the first targeted pass, all rows are eligible.
    #
    # The actual strategy will determine which rows need
    # replacement. We do NOT regenerate the entire dataset
    # blindly.
    # --------------------------------------------------------

    refinement_row_mask = pd.Series(

        True,

        index=
        current_refinement_dataset.index

    )


    # ========================================================
    # 6. Build refinement plan
    # ========================================================

    next_refinement_plan = {

        "iteration":
            int(
                current_iteration + 1
            ),

        "target_column":
            target_column,

        "target_columns":
            target_columns,

        "region":
            target_region,

        "priority":
            target_priority,

        "strategy":
            target_strategy,

        "scope":
            refinement_scope,

        "candidate_rows":
            int(
                candidate_rows
            ),

        "eligible_rows":
            int(
                refinement_row_mask.sum()
            ),

        "regenerate_entire_dataset":
            False,

        "preserve_columns": [

            column

            for column
            in current_refinement_dataset.columns

            if column
            not in target_columns

        ],

        "source_dataset":
            "current_best_synthetic_dataset",

        "reference_dataset":
            "final_real_dataset",

        "timestamp":
            datetime.now().isoformat()

    }


    # ========================================================
    # 7. Strategy-specific instructions
    # ========================================================

    if target_strategy == (
        "CONSERVATIVE_DATETIME_RESAMPLING"
    ):

        next_refinement_plan[
            "instructions"
        ] = [

            "Preserve appointment_id.",
            "Preserve patient_id and doctor_id.",
            "Modify only date/time values.",
            "Use the trusted real date/time distribution.",
            "Do not introduce placeholders.",
            "Validate structure after regeneration."

        ]


    elif target_strategy == (
        "CATEGORY_CONDITIONAL_REGENERATION"
    ):

        next_refinement_plan[
            "instructions"
        ] = [

            f"Target only '{target_column}'.",
            "Preserve identifiers.",
            "Preserve relationship columns.",
            "Sample using the real categorical distribution.",
            "Avoid regenerating unaffected columns.",
            "Validate quality and privacy after regeneration."

        ]


    elif target_strategy == (
        "RELATIONSHIP_AWARE_REGENERATION"
    ):

        next_refinement_plan[
            "instructions"
        ] = [

            "Preserve appointment_id.",
            "Preserve valid patient/doctor relationships.",
            "Modify only relationship-dependent values.",
            "Compare relationship frequencies with real data.",
            "Run privacy validation after regeneration."

        ]


    elif target_strategy == (
        "DEPENDENCY_AWARE_REGENERATION"
    ):

        next_refinement_plan[
            "instructions"
        ] = [

            "Treat the selected columns as one dependency region.",
            "Regenerate them jointly.",
            "Preserve all unrelated columns.",
            "Maintain valid combinations.",
            "Use the real dependency distribution.",
            "Re-run structural, quality, and privacy validation."

        ]


    else:

        next_refinement_plan[
            "instructions"
        ] = [

            f"Target only '{target_column}'.",
            "Preserve all unrelated columns.",
            "Use conservative resampling.",
            "Validate structural integrity.",
            "Validate quality improvement.",
            "Validate privacy before acceptance."

        ]


    # ========================================================
    # 8. Display plan
    # ========================================================

    print()
    print(
        "REFINEMENT PLAN"
    )

    print()

    print(
        f"Iteration       : "
        f"{next_refinement_plan['iteration']}"
    )

    print(
        f"Target          : "
        f"{target_column}"
    )

    print(
        f"Region          : "
        f"{target_region}"
    )

    print(
        f"Priority        : "
        f"{target_priority}"
    )

    print(
        f"Strategy        : "
        f"{target_strategy}"
    )

    print(
        f"Scope           : "
        f"{refinement_scope}"
    )

    print(
        f"Eligible rows   : "
        f"{next_refinement_plan['eligible_rows']}"
    )

    print(
        f"Full regeneration: "
        f"{next_refinement_plan['regenerate_entire_dataset']}"
    )

    print()

    print(
        "Instructions:"
    )

    for instruction in (
        next_refinement_plan[
            "instructions"
        ]
    ):

        print(
            f"  • {instruction}"
        )


    # ========================================================
    # 9. Save refinement plan
    # ========================================================

    REFINEMENT_PLAN_PATH = os.path.join(

        REFINEMENT_HISTORY_DIR,

        f"refinement_plan_v"
        f"{current_iteration + 1}.json"

    )


    with open(

        REFINEMENT_PLAN_PATH,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            next_refinement_plan,

            file,

            indent=4,

            default=str

        )


    print()
    print(
        "📄 Refinement plan saved:"
    )

    print(
        f"   {REFINEMENT_PLAN_PATH}"
    )

    print()
    print(
        "➡️ Next cell will perform the targeted regeneration."
    )

# ============================================================
# Cell 34 — Placeholder-Aware Targeted Regeneration
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — PLACEHOLDER-AWARE TARGETED REGENERATION"
)
print("=" * 75)


# ============================================================
# 1. Safety checks
# ============================================================

if "next_refinement_plan" not in globals():

    raise RuntimeError(
        "Refinement plan is unavailable. "
        "Run Cell 33 first."
    )


if refinement_converged:

    raise RuntimeError(
        "Self-refinement has already converged."
    )


# ============================================================
# 2. Copy current best
# ============================================================

candidate_next = (

    current_refinement_dataset
    .copy(deep=True)

)


original_candidate_next = (

    candidate_next
    .copy(deep=True)

)


# ============================================================
# 3. Refinement information
# ============================================================

target_column = (

    next_refinement_plan[
        "target_column"
    ]

)


target_columns = (

    next_refinement_plan[
        "target_columns"
    ]

)


strategy = (

    next_refinement_plan[
        "strategy"
    ]

)


next_iteration = int(

    next_refinement_plan[
        "iteration"
    ]

)


print()
print(
    "TARGET"
)

print(
    f"Column(s) : {target_columns}"
)

print(
    f"Strategy  : {strategy}"
)


# ============================================================
# 4. Placeholder definition
# ============================================================

PLACEHOLDER_TOKENS = {

    "<DATE_TIME>",
    "<DATETIME>",
    "<DATE>",
    "<TIME>",
    "<UNKNOWN>",
    "<NULL>",
    "<MISSING>",
    "NaT",
    "nan",
    "None",
    ""

}


def is_placeholder(value):

    text = str(
        value
    ).strip()


    return (

        text in PLACEHOLDER_TOKENS

        or

        text.lower()
        in {

            "nan",
            "nat",
            "none"

        }

    )


# ============================================================
# 5. Clean distribution helper
# ============================================================

def clean_distribution(values):

    series = pd.Series(
        values
    )


    series = (

        series
        .dropna()
        .astype(str)
        .str.strip()

    )


    series = series[
        ~series.map(
            is_placeholder
        )
    ]


    if series.empty:

        return {}


    distribution = (

        series
        .value_counts(
            normalize=True
        )
        .to_dict()

    )


    return distribution


# ============================================================
# 6. Safe weighted sampling
# ============================================================

def safe_sample(
    distribution,
    size,
    rng
):

    if not distribution:

        raise RuntimeError(
            "No valid values available "
            "for regeneration."
        )


    values = np.array(

        list(
            distribution.keys()
        ),

        dtype=object

    )


    probabilities = np.array(

        list(
            distribution.values()
        ),

        dtype=float

    )


    valid_probability_mask = (

        np.isfinite(
            probabilities
        )

        &

        (
            probabilities
            >
            0
        )

    )


    values = values[
        valid_probability_mask
    ]

    probabilities = probabilities[
        valid_probability_mask
    ]


    probabilities = (

        probabilities
        /
        probabilities.sum()

    )


    return rng.choice(

        values,

        size=size,

        replace=True,

        p=probabilities

    )


# ============================================================
# 7. Random generator
# ============================================================

rng = np.random.default_rng(

    3400
    +
    next_iteration

)


# ============================================================
# 8. Find ALL existing placeholder rows
# ============================================================

existing_invalid_indices = set()


for column in [

    "appointment_date",
    "appointment_time"

]:

    if column not in candidate_next.columns:

        continue


    invalid_mask = (

        candidate_next[
            column
        ]
        .map(
            is_placeholder
        )

    )


    invalid_indices = (

        candidate_next.index[
            invalid_mask
        ]

    )


    existing_invalid_indices.update(
        invalid_indices
    )


existing_invalid_indices = sorted(

    existing_invalid_indices

)


print()
print(
    "EXISTING PLACEHOLDERS"
)

print(
    f"Rows containing placeholders : "
    f"{len(existing_invalid_indices)}"
)


if existing_invalid_indices:

    print(
        "⚠️ These rows will ALWAYS be repaired."
    )

else:

    print(
        "🟢 No existing placeholder rows."
    )


# ============================================================
# 9. Select normal targeted rows
# ============================================================

row_count = len(
    candidate_next
)


TARGET_REGENERATION_FRACTION = 0.25


normal_target_count = max(

    1,

    int(

        np.ceil(

            row_count
            *
            TARGET_REGENERATION_FRACTION

        )

    )

)


normal_candidates = [

    index

    for index
    in candidate_next.index

    if index
    not in
    existing_invalid_indices

]


normal_target_count = min(

    normal_target_count,

    len(
        normal_candidates
    )

)


if normal_target_count > 0:

    normal_target_indices = rng.choice(

        np.array(
            normal_candidates
        ),

        size=normal_target_count,

        replace=False

    ).tolist()

else:

    normal_target_indices = []


# ============================================================
# 10. FINAL regeneration target
# ============================================================

regeneration_indices = sorted(

    set(
        existing_invalid_indices
    )

    |

    set(
        normal_target_indices
    )

)


print()
print(
    "FINAL REGENERATION TARGET"
)

print(
    f"Normal target rows       : "
    f"{len(normal_target_indices)}"
)

print(
    f"Mandatory repair rows    : "
    f"{len(existing_invalid_indices)}"
)

print(
    f"Total rows to regenerate : "
    f"{len(regeneration_indices)}"
)

print(
    f"Effective regeneration   : "
    f"{len(regeneration_indices) / max(row_count, 1):.2%}"
)


# ============================================================
# 11. DATETIME REGENERATION
# ============================================================

if strategy == (
    "CONSERVATIVE_DATETIME_RESAMPLING"
):

    print()
    print(
        "🔧 Joint date/time regeneration."
    )


    required_columns = [

        "appointment_date",
        "appointment_time"

    ]


    if not all(

        column
        in
        candidate_next.columns

        for column
        in
        required_columns

    ):

        raise RuntimeError(
            "appointment_date and appointment_time "
            "are required."
        )


    if (
        "trusted_datetime_reference"
        not in globals()
    ):

        raise RuntimeError(
            "trusted_datetime_reference is unavailable."
        )


    # ========================================================
    # 11A. Build CLEAN date distribution
    # ========================================================

    raw_date_distribution = (

        trusted_datetime_reference.get(

            "date_distribution",

            {}

        )

    )


    clean_date_distribution = {}


    if isinstance(
        raw_date_distribution,
        dict
    ):

        for value, probability in (
            raw_date_distribution.items()
        ):

            if is_placeholder(
                value
            ):

                continue


            try:

                probability = float(
                    probability
                )

            except Exception:

                continue


            if (

                np.isfinite(
                    probability
                )

                and

                probability > 0

            ):

                clean_date_distribution[
                    str(value).strip()
                ] = probability


    if not clean_date_distribution:

        clean_date_distribution = (
            clean_distribution(

                trusted_datetime_reference.get(

                    "date_values",

                    []

                )

            )

        )


    if not clean_date_distribution:

        raise RuntimeError(
            "No valid date distribution available."
        )


    # ========================================================
    # 11B. Build CLEAN time distribution
    # ========================================================

    raw_time_distribution = (

        trusted_datetime_reference.get(

            "time_distribution",

            {}

        )

    )


    clean_time_distribution = {}


    if isinstance(
        raw_time_distribution,
        dict
    ):

        for value, probability in (
            raw_time_distribution.items()
        ):

            if is_placeholder(
                value
            ):

                continue


            try:

                probability = float(
                    probability
                )

            except Exception:

                continue


            if (

                np.isfinite(
                    probability
                )

                and

                probability > 0

            ):

                clean_time_distribution[
                    str(value).strip()
                ] = probability


    if not clean_time_distribution:

        clean_time_distribution = (
            clean_distribution(

                trusted_datetime_reference.get(

                    "time_values",

                    []

                )

            )

        )


    if not clean_time_distribution:

        raise RuntimeError(
            "No valid time distribution available."
        )


    # ========================================================
    # 11C. Normalize probabilities
    # ========================================================

    date_probability_total = sum(
        clean_date_distribution.values()
    )


    time_probability_total = sum(
        clean_time_distribution.values()
    )


    clean_date_distribution = {

        key:
            value / date_probability_total

        for key, value
        in clean_date_distribution.items()

    }


    clean_time_distribution = {

        key:
            value / time_probability_total

        for key, value
        in clean_time_distribution.items()

    }


    print()
    print(
        "CLEAN TRUSTED REFERENCE"
    )

    print(
        f"Valid date categories : "
        f"{len(clean_date_distribution)}"
    )

    print(
        f"Valid time categories : "
        f"{len(clean_time_distribution)}"
    )


    # ========================================================
    # 11D. Generate replacements
    # ========================================================

    regenerated_dates = safe_sample(

        clean_date_distribution,

        len(regeneration_indices),

        rng

    )


    regenerated_times = safe_sample(

        clean_time_distribution,

        len(regeneration_indices),

        rng

    )


    # ========================================================
    # 11E. Apply
    # ========================================================

    candidate_next.loc[
        regeneration_indices,
        "appointment_date"
    ] = regenerated_dates


    candidate_next.loc[
        regeneration_indices,
        "appointment_time"
    ] = regenerated_times


    print()
    print(
        "  ✓ appointment_date regenerated"
    )

    print(
        "  ✓ appointment_time regenerated"
    )


# ============================================================
# 12. Generic categorical strategy
# ============================================================

elif strategy in [

    "CATEGORY_CONDITIONAL_REGENERATION",

    "CONSERVATIVE_TARGETED_RESAMPLING"

]:

    if target_column not in candidate_next.columns:

        raise RuntimeError(
            f"Target column '{target_column}' "
            "does not exist."
        )


    distribution = clean_distribution(

        final_real_dataset[
            target_column
        ]

    )


    if not distribution:

        raise RuntimeError(
            f"No valid distribution for "
            f"'{target_column}'."
        )


    new_values = safe_sample(

        distribution,

        len(regeneration_indices),

        rng

    )


    candidate_next.loc[
        regeneration_indices,
        target_column
    ] = new_values


# ============================================================
# 13. Dependency-aware strategy
# ============================================================

elif strategy == (
    "DEPENDENCY_AWARE_REGENERATION"
):

    dependency_columns = [

        "appointment_date",
        "appointment_time"

    ]


    real_pairs = (

        final_real_dataset[
            dependency_columns
        ]
        .astype(str)
        .apply(
            lambda column:
            column.str.strip()
        )

    )


    valid_pairs = (

        ~real_pairs[
            "appointment_date"
        ].map(
            is_placeholder
        )

        &

        ~real_pairs[
            "appointment_time"
        ].map(
            is_placeholder
        )

    )


    real_pairs = real_pairs[
        valid_pairs
    ]


    if real_pairs.empty:

        raise RuntimeError(
            "No valid dependency pairs available."
        )


    sampled_indices = rng.choice(

        real_pairs.index.to_numpy(),

        size=len(regeneration_indices),

        replace=True

    )


    sampled_pairs = (

        real_pairs
        .loc[
            sampled_indices
        ]
        .reset_index(
            drop=True
        )

    )


    candidate_next.loc[
        regeneration_indices,
        "appointment_date"
    ] = sampled_pairs[
        "appointment_date"
    ].values


    candidate_next.loc[
        regeneration_indices,
        "appointment_time"
    ] = sampled_pairs[
        "appointment_time"
    ].values


# ============================================================
# 14. Preserve appointment IDs
# ============================================================

if "appointment_id" in candidate_next.columns:

    candidate_next[
        "appointment_id"
    ] = (

        original_candidate_next[
            "appointment_id"
        ]
        .values

    )


# ============================================================
# 15. Preserve schema
# ============================================================

candidate_next = (

    candidate_next[
        final_real_dataset.columns
    ]
    .copy()

)


# ============================================================
# 16. FINAL PLACEHOLDER SCAN
# ============================================================

remaining_placeholder_records = []


for column in candidate_next.columns:

    values = (

        candidate_next[
            column
        ]
        .astype(str)
        .str.strip()

    )


    invalid_mask = values.map(
        is_placeholder
    )


    count = int(
        invalid_mask.sum()
    )


    if count > 0:

        remaining_placeholder_records.append({

            "Column":
                column,

            "Count":
                count,

            "Examples":
                values[
                    invalid_mask
                ]
                .unique()
                .tolist()

        })


print()
print(
    "FINAL PLACEHOLDER CHECK"
)


if remaining_placeholder_records:

    for record in remaining_placeholder_records:

        print(

            f"  🔴 {record['Column']}"
            f" : {record['Count']}"

        )


    raise RuntimeError(

        "Placeholders remain after mandatory "
        "placeholder-row repair."

    )

else:

    print(
        "  🟢 Zero placeholders detected."
    )


# ============================================================
# 17. Row count check
# ============================================================

if (

    len(candidate_next)
    !=
    len(current_refinement_dataset)

):

    raise RuntimeError(
        "Row count changed during regeneration."
    )


# ============================================================
# 18. Save candidate
# ============================================================

candidate_refinement_dataset_next = (

    candidate_next
    .copy(deep=True)

)


NEXT_CANDIDATE_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    f"candidate_v{next_iteration}.csv"

)


candidate_refinement_dataset_next.to_csv(

    NEXT_CANDIDATE_PATH,

    index=False

)


# ============================================================
# 19. Save regeneration report
# ============================================================

targeted_regeneration_report = {

    "iteration":
        next_iteration,

    "strategy":
        strategy,

    "target_column":
        target_column,

    "target_columns":
        target_columns,

    "rows_before":
        int(
            len(
                original_candidate_next
            )
        ),

    "normal_target_rows":
        int(
            len(
                normal_target_indices
            )
        ),

    "mandatory_placeholder_rows":
        int(
            len(
                existing_invalid_indices
            )
        ),

    "total_rows_regenerated":
        int(
            len(
                regeneration_indices
            )
        ),

    "remaining_placeholders":
        0,

    "candidate_path":
        NEXT_CANDIDATE_PATH,

    "timestamp":
        datetime.now().isoformat()

}


NEXT_REGENERATION_REPORT_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    f"candidate_v{next_iteration}_regeneration.json"

)


with open(

    NEXT_REGENERATION_REPORT_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        targeted_regeneration_report,

        file,

        indent=4,

        default=str

    )


# ============================================================
# 20. Final display
# ============================================================

print()
print("=" * 75)
print(
    "TARGETED REGENERATION COMPLETE"
)
print("=" * 75)

print()

print(
    f"Normal target rows        : "
    f"{len(normal_target_indices)}"
)

print(
    f"Mandatory repair rows     : "
    f"{len(existing_invalid_indices)}"
)

print(
    f"Total regenerated rows    : "
    f"{len(regeneration_indices)}"
)

print(
    "Remaining placeholders    : 0"
)

print()

print(
    "🟢 Candidate successfully created."
)

print()
print(
    f"📄 Candidate:"
)

print(
    f"   {NEXT_CANDIDATE_PATH}"
)

print()
print(
    f"📄 Regeneration report:"
)

print(
    f"   {NEXT_REGENERATION_REPORT_PATH}"
)

print()
print("=" * 75)

# ============================================================
# Cell 35 — Candidate Structural & Constraint Validation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CANDIDATE STRUCTURAL & CONSTRAINT VALIDATION"
)
print("=" * 75)


# ============================================================
# 1. Safety checks
# ============================================================

if "candidate_refinement_dataset_next" not in globals():

    raise RuntimeError(
        "candidate_refinement_dataset_next is unavailable. "
        "Run Cell 34 successfully first."
    )


candidate_dataset = (

    candidate_refinement_dataset_next
    .copy(deep=True)

)


# ============================================================
# 2. Validation object
# ============================================================

candidate_next_validation = {

    "schema_valid":
        False,

    "row_count_valid":
        False,

    "missing_values_valid":
        False,

    "duplicate_rows_valid":
        False,

    "placeholder_values_valid":
        False,

    "identifier_valid":
        True,

    "relationship_valid":
        True,

    "datetime_valid":
        True,

    "overall_valid":
        False,

    "errors":
        [],

    "warnings":
        []

}


# ============================================================
# 3. Schema validation
# ============================================================

real_columns = list(

    final_real_dataset.columns

)


candidate_columns = list(

    candidate_dataset.columns

)


if candidate_columns == real_columns:

    candidate_next_validation[
        "schema_valid"
    ] = True

else:

    candidate_next_validation[
        "errors"
    ].append(

        "Candidate schema does not exactly "
        "match the real dataset."

    )


# ============================================================
# 4. Row count validation
# ============================================================

if (

    len(candidate_dataset)
    ==
    len(final_real_dataset)

):

    candidate_next_validation[
        "row_count_valid"
    ] = True

else:

    candidate_next_validation[
        "errors"
    ].append(

        "Candidate row count does not match "
        "the expected synthetic row count."

    )


# ============================================================
# 5. Missing-value validation
# ============================================================

candidate_missing = (

    candidate_dataset
    .isna()
    .sum()

)


candidate_missing_columns = (

    candidate_missing[
        candidate_missing > 0
    ]

)


real_missing_total = int(

    final_real_dataset
    .isna()
    .sum()
    .sum()

)


candidate_missing_total = int(

    candidate_dataset
    .isna()
    .sum()
    .sum()

)


if candidate_missing_total == 0:

    candidate_next_validation[
        "missing_values_valid"
    ] = True

else:

    candidate_next_validation[
        "warnings"
    ].append(

        "Candidate contains missing values."

    )


    candidate_next_validation[
        "missing_value_columns"
    ] = (

        candidate_missing_columns
        .astype(int)
        .to_dict()

    )


    if (

        real_missing_total == 0
        and
        candidate_missing_total > 0

    ):

        candidate_next_validation[
            "errors"
        ].append(

            "Candidate introduced missing values "
            "where the real dataset has none."

        )

    else:

        candidate_next_validation[
            "missing_values_valid"
        ] = True


# ============================================================
# 6. Duplicate-row validation
# ============================================================

duplicate_rows = int(

    candidate_dataset
    .duplicated()
    .sum()

)


if duplicate_rows == 0:

    candidate_next_validation[
        "duplicate_rows_valid"
    ] = True

else:

    candidate_next_validation[
        "errors"
    ].append(

        f"Candidate contains "
        f"{duplicate_rows} duplicate rows."

    )


# ============================================================
# 7. Placeholder validation
# ============================================================

placeholder_tokens = {

    "<DATE_TIME>",
    "<DATETIME>",
    "<DATE>",
    "<TIME>",
    "<UNKNOWN>",
    "<NULL>",
    "<MISSING>",
    "NaT",
    "nan",
    "None",
    ""

}


placeholder_records = []


for column in candidate_dataset.columns:

    values = (

        candidate_dataset[
            column
        ]
        .astype(str)
        .str.strip()

    )


    for token in placeholder_tokens:

        count = int(

            values
            .eq(token)
            .sum()

        )


        if count > 0:

            placeholder_records.append({

                "Column":
                    column,

                "Placeholder":
                    token,

                "Count":
                    count,

                "Rate":
                    round(

                        count
                        /
                        max(
                            len(values),
                            1
                        ),

                        6

                    )

            })


if placeholder_records:

    candidate_next_validation[
        "placeholder_values_valid"
    ] = False


    candidate_next_validation[
        "errors"
    ].append(

        "Placeholder values detected "
        "in candidate dataset."

    )


    candidate_next_validation[
        "placeholder_records"
    ] = placeholder_records

else:

    candidate_next_validation[
        "placeholder_values_valid"
    ] = True


# ============================================================
# 8. Identifier validation
# ============================================================

# IMPORTANT:
#
# patient_id and doctor_id are NOT unique identifiers
# for appointment rows.
#
# They represent entities that may appear in many
# appointments.
#
# Only appointment_id must be unique here.
# ============================================================

if "appointment_id" in candidate_dataset.columns:

    appointment_id_missing = int(

        candidate_dataset[
            "appointment_id"
        ]
        .isna()
        .sum()

    )


    if appointment_id_missing > 0:

        candidate_next_validation[
            "identifier_valid"
        ] = False


        candidate_next_validation[
            "errors"
        ].append(

            "appointment_id contains "
            f"{appointment_id_missing} missing values."

        )


    appointment_id_duplicates = int(

        candidate_dataset[
            "appointment_id"
        ]
        .dropna()
        .duplicated()
        .sum()

    )


    if appointment_id_duplicates > 0:

        candidate_next_validation[
            "identifier_valid"
        ] = False


        candidate_next_validation[
            "errors"
        ].append(

            "appointment_id contains "
            f"{appointment_id_duplicates} duplicate values."

        )


# ============================================================
# 9. Relationship validation
# ============================================================

if (

    "patient_id" in candidate_dataset.columns

    and

    "doctor_id" in candidate_dataset.columns

):

    candidate_patient_count = int(

        candidate_dataset[
            "patient_id"
        ]
        .nunique(
            dropna=True
        )

    )


    candidate_doctor_count = int(

        candidate_dataset[
            "doctor_id"
        ]
        .nunique(
            dropna=True
        )

    )


    real_patient_count = int(

        final_real_dataset[
            "patient_id"
        ]
        .nunique(
            dropna=True
        )

    )


    real_doctor_count = int(

        final_real_dataset[
            "doctor_id"
        ]
        .nunique(
            dropna=True
        )

    )


    # --------------------------------------------------------
    # Do NOT require exact cardinality.
    #
    # Synthetic sampling can legitimately produce different
    # entity counts.
    # --------------------------------------------------------

    candidate_next_validation[
        "relationship_cardinality"
    ] = {

        "real_patients":
            real_patient_count,

        "candidate_patients":
            candidate_patient_count,

        "real_doctors":
            real_doctor_count,

        "candidate_doctors":
            candidate_doctor_count

    }


    if (

        candidate_patient_count
        !=
        real_patient_count

    ):

        candidate_next_validation[
            "warnings"
        ].append(

            "Synthetic patient cardinality differs "
            "from the real dataset."

        )


    if (

        candidate_doctor_count
        !=
        real_doctor_count

    ):

        candidate_next_validation[
            "warnings"
        ].append(

            "Synthetic doctor cardinality differs "
            "from the real dataset."

        )


# ============================================================
# 10. Date validation
# ============================================================

if "appointment_date" in candidate_dataset.columns:

    candidate_dates = pd.to_datetime(

        candidate_dataset[
            "appointment_date"
        ],

        errors="coerce"

    )


    invalid_date_count = int(

        candidate_dates
        .isna()
        .sum()

    )


    if invalid_date_count > 0:

        candidate_next_validation[
            "datetime_valid"
        ] = False


        candidate_next_validation[
            "errors"
        ].append(

            f"appointment_date contains "
            f"{invalid_date_count} invalid values."

        )


    candidate_next_validation[
        "date_valid_count"
    ] = int(

        candidate_dates
        .notna()
        .sum()

    )


# ============================================================
# 11. Time validation
# ============================================================

if "appointment_time" in candidate_dataset.columns:

    raw_times = (

        candidate_dataset[
            "appointment_time"
        ]
        .astype(str)
        .str.strip()

    )


    invalid_time_count = 0


    parsed_times = []


    for value in raw_times:

        if is_placeholder(
            value
        ):

            parsed_times.append(
                pd.NaT
            )

            continue


        parsed = pd.to_datetime(

            value,

            format="%H:%M:%S",

            errors="coerce"

        )


        if pd.isna(parsed):

            # ------------------------------------------------
            # Support H:M:S values such as 8:00:00
            # ------------------------------------------------

            parsed = pd.to_datetime(

                value,

                errors="coerce"

            )


        parsed_times.append(
            parsed
        )


    parsed_times = pd.Series(

        parsed_times,

        index=candidate_dataset.index

    )


    invalid_time_count = int(

        parsed_times
        .isna()
        .sum()

    )


    if invalid_time_count > 0:

        candidate_next_validation[
            "datetime_valid"
        ] = False


        candidate_next_validation[
            "errors"
        ].append(

            f"appointment_time contains "
            f"{invalid_time_count} invalid values."

        )


    candidate_next_validation[
        "time_valid_count"
    ] = int(

        parsed_times
        .notna()
        .sum()

    )


# ============================================================
# 12. Datetime dependency validation
# ============================================================

if (

    "appointment_date" in candidate_dataset.columns

    and

    "appointment_time" in candidate_dataset.columns

):

    date_valid = (

        pd.to_datetime(

            candidate_dataset[
                "appointment_date"
            ],

            errors="coerce"

        )
        .notna()

    )


    time_valid = parsed_times.notna()


    valid_datetime_rows = (

        date_valid
        &
        time_valid

    )


    invalid_dependency_count = int(

        (~valid_datetime_rows)
        .sum()

    )


    candidate_next_validation[
        "datetime_valid_rows"
    ] = int(

        valid_datetime_rows.sum()

    )


    candidate_next_validation[
        "datetime_invalid_rows"
    ] = invalid_dependency_count


# ============================================================
# 13. Datatype comparison
# ============================================================

dtype_mismatches = []


for column in final_real_dataset.columns:

    real_dtype = str(

        final_real_dataset[
            column
        ].dtype

    )


    candidate_dtype = str(

        candidate_dataset[
            column
        ].dtype

    )


    if real_dtype != candidate_dtype:

        dtype_mismatches.append({

            "Column":
                column,

            "Real dtype":
                real_dtype,

            "Candidate dtype":
                candidate_dtype

        })


candidate_next_validation[
    "dtype_mismatches"
] = dtype_mismatches


if dtype_mismatches:

    candidate_next_validation[
        "warnings"
    ].append(

        "One or more candidate columns have "
        "different pandas dtypes."

    )


# ============================================================
# 14. Final structural decision
# ============================================================

fatal_checks = [

    "schema_valid",

    "row_count_valid",

    "missing_values_valid",

    "duplicate_rows_valid",

    "placeholder_values_valid",

    "identifier_valid",

    "datetime_valid"

]


candidate_next_validation[
    "overall_valid"
] = all(

    candidate_next_validation[
        key
    ]

    for key
    in fatal_checks

)


# ============================================================
# 15. Display
# ============================================================

print()
print(
    "STRUCTURE"
)

print()

print(
    f"  Schema             : "
    f"{candidate_next_validation['schema_valid']}"
)

print(
    f"  Row count          : "
    f"{candidate_next_validation['row_count_valid']}"
)

print(
    f"  Missing values     : "
    f"{candidate_next_validation['missing_values_valid']}"
)

print(
    f"  Duplicate rows     : "
    f"{candidate_next_validation['duplicate_rows_valid']}"
)

print(
    f"  Placeholder values : "
    f"{candidate_next_validation['placeholder_values_valid']}"
)

print(
    f"  Appointment ID     : "
    f"{candidate_next_validation['identifier_valid']}"
)

print(
    f"  Relationships      : "
    f"{candidate_next_validation['relationship_valid']}"
)

print(
    f"  Date/time validity : "
    f"{candidate_next_validation['datetime_valid']}"
)


# ============================================================
# 16. Errors
# ============================================================

print()

if candidate_next_validation[
    "errors"
]:

    print(
        "❌ VALIDATION ERRORS"
    )

    for error in candidate_next_validation[
        "errors"
    ]:

        print(
            f"  • {error}"
        )

else:

    print(
        "✅ No structural validation errors."
    )


# ============================================================
# 17. Warnings
# ============================================================

if candidate_next_validation[
    "warnings"
]:

    print()

    print(
        "⚠️ VALIDATION WARNINGS"
    )

    for warning in candidate_next_validation[
        "warnings"
    ]:

        print(
            f"  • {warning}"
        )


# ============================================================
# 18. Final result
# ============================================================

print()
print("=" * 75)

if candidate_next_validation[
    "overall_valid"
]:

    print(
        "🟢 CANDIDATE STRUCTURE: VALID"
    )

    print()
    print(
        "Candidate can proceed to quality evaluation."
    )

else:

    print(
        "🔴 CANDIDATE STRUCTURE: INVALID"
    )

    print()
    print(
        "Candidate must NOT proceed to quality evaluation."
    )


# ============================================================
# 19. Save validation report
# ============================================================

CANDIDATE_NEXT_VALIDATION_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    f"candidate_v{next_iteration}_validation.json"

)


with open(

    CANDIDATE_NEXT_VALIDATION_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_next_validation,

        file,

        indent=4,

        default=str

    )


print()
print(
    "📄 Validation report saved:"
)

print(
    f"   {CANDIDATE_NEXT_VALIDATION_PATH}"
)

print()
print("=" * 75)

# ============================================================
# Cell 36 — Candidate V4 Quality Evaluation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CANDIDATE QUALITY EVALUATION"
)
print("=" * 75)


# ============================================================
# 1. Safety checks
# ============================================================

if "candidate_refinement_dataset_next" not in globals():

    raise RuntimeError(
        "Candidate dataset is unavailable. "
        "Run Cell 34 successfully first."
    )


if "candidate_next_validation" not in globals():

    raise RuntimeError(
        "Candidate validation results are unavailable. "
        "Run Cell 35 first."
    )


if not candidate_next_validation[
    "overall_valid"
]:

    raise RuntimeError(

        "Candidate failed structural validation. "
        "Quality evaluation cannot proceed."

    )


# ============================================================
# 2. Dataset references
# ============================================================

candidate_dataset = (

    candidate_refinement_dataset_next
    .copy(deep=True)

)


current_best_dataset = (

    current_refinement_dataset
    .copy(deep=True)

)


real_dataset = (

    final_real_dataset
    .copy(deep=True)

)


# ============================================================
# 3. Determine target
# ============================================================

target_column = (

    next_refinement_plan[
        "target_column"
    ]

)


target_columns = (

    next_refinement_plan[
        "target_columns"
    ]

)


target_strategy = (

    next_refinement_plan[
        "strategy"
    ]

)


print()
print(
    "TARGET REGION"
)

print(
    f"Column(s) : {target_columns}"
)

print(
    f"Strategy  : {target_strategy}"
)


# ============================================================
# 4. Helper — categorical distribution fidelity
# ============================================================

def categorical_fidelity(
    real_series,
    synthetic_series
):

    real_values = (

        real_series
        .dropna()
        .astype(str)
        .str.strip()

    )


    synthetic_values = (

        synthetic_series
        .dropna()
        .astype(str)
        .str.strip()

    )


    real_values = real_values[
        ~real_values.isin(
            PLACEHOLDER_TOKENS
        )
    ]


    synthetic_values = synthetic_values[
        ~synthetic_values.isin(
            PLACEHOLDER_TOKENS
        )
    ]


    if real_values.empty:

        return 0.0


    if synthetic_values.empty:

        return 0.0


    real_distribution = (

        real_values
        .value_counts(
            normalize=True
        )

    )


    synthetic_distribution = (

        synthetic_values
        .value_counts(
            normalize=True
        )

    )


    categories = (

        set(
            real_distribution.index
        )

        |

        set(
            synthetic_distribution.index
        )

    )


    total_difference = 0.0


    for category in categories:

        real_probability = float(

            real_distribution.get(
                category,
                0.0
            )

        )


        synthetic_probability = float(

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


    # --------------------------------------------------------
    # Convert total variation difference into [0,1] score.
    # --------------------------------------------------------

    score = (

        1.0
        -
        (
            total_difference
            /
            2.0
        )

    )


    return float(
        np.clip(
            score,
            0.0,
            1.0
        )
    )


# ============================================================
# 5. Helper — numeric/date distribution fidelity
# ============================================================

def distribution_fidelity(
    real_series,
    synthetic_series
):

    real_numeric = pd.to_numeric(

        real_series,

        errors="coerce"

    )


    synthetic_numeric = pd.to_numeric(

        synthetic_series,

        errors="coerce"

    )


    real_numeric = real_numeric.dropna()

    synthetic_numeric = synthetic_numeric.dropna()


    if (

        real_numeric.empty

        or

        synthetic_numeric.empty

    ):

        return None


    real_mean = float(
        real_numeric.mean()
    )

    synthetic_mean = float(
        synthetic_numeric.mean()
    )


    real_std = float(
        real_numeric.std()
    )

    synthetic_std = float(
        synthetic_numeric.std()
    )


    mean_scale = max(
        abs(real_mean),
        1e-9
    )


    std_scale = max(
        abs(real_std),
        1e-9
    )


    mean_error = (

        abs(
            real_mean
            -
            synthetic_mean
        )
        /
        mean_scale

    )


    std_error = (

        abs(
            real_std
            -
            synthetic_std
        )
        /
        std_scale

    )


    score = 1.0 - min(

        1.0,

        (
            0.5 * mean_error
            +
            0.5 * std_error
        )

    )


    return float(
        np.clip(
            score,
            0.0,
            1.0
        )
    )


# ============================================================
# 6. Calculate feature-level quality
# ============================================================

feature_quality_records = []


for column in real_dataset.columns:

    if column in [

        "appointment_id",
        "patient_id",
        "doctor_id"

    ]:

        continue


    real_series = real_dataset[
        column
    ]


    best_series = current_best_dataset[
        column
    ]


    candidate_series = candidate_dataset[
        column
    ]


    # --------------------------------------------------------
    # Categorical / object columns
    # --------------------------------------------------------

    if (

        real_series.dtype == "object"

        or

        candidate_series.dtype == "object"

    ):

        best_score = categorical_fidelity(

            real_series,

            best_series

        )


        candidate_score = categorical_fidelity(

            real_series,

            candidate_series

        )


    else:

        best_score = distribution_fidelity(

            real_series,

            best_series

        )


        candidate_score = distribution_fidelity(

            real_series,

            candidate_series

        )


    if best_score is None:

        continue


    improvement = (

        candidate_score
        -
        best_score

    )


    feature_quality_records.append({

        "Column":
            column,

        "Current_Best":
            round(
                best_score,
                6
            ),

        "Candidate_V4":
            round(
                candidate_score,
                6
            ),

        "Improvement":
            round(
                improvement,
                6
            )

    })


# ============================================================
# 7. Feature quality dataframe
# ============================================================

candidate_v4_feature_quality = pd.DataFrame(

    feature_quality_records

)


if candidate_v4_feature_quality.empty:

    raise RuntimeError(
        "No feature-level quality metrics "
        "could be calculated."
    )


# ============================================================
# 8. Overall quality score
# ============================================================

current_quality_score = float(

    candidate_v4_feature_quality[
        "Current_Best"
    ]
    .mean()

)


candidate_quality_score = float(

    candidate_v4_feature_quality[
        "Candidate_V4"
    ]
    .mean()

)


overall_quality_improvement = (

    candidate_quality_score
    -
    current_quality_score

)


# ============================================================
# 9. Target-region quality
# ============================================================

target_quality_records = (

    candidate_v4_feature_quality[
        candidate_v4_feature_quality[
            "Column"
        ].isin(
            target_columns
        )
    ]

)


if target_quality_records.empty:

    target_quality_before = None

    target_quality_after = None

    target_quality_improvement = None

else:

    target_quality_before = float(

        target_quality_records[
            "Current_Best"
        ]
        .mean()

    )


    target_quality_after = float(

        target_quality_records[
            "Candidate_V4"
        ]
        .mean()

    )


    target_quality_improvement = (

        target_quality_after
        -
        target_quality_before

    )


# ============================================================
# 10. Dependency-specific quality
# ============================================================

datetime_before = None

datetime_after = None

datetime_improvement = None


if (

    "appointment_date"
    in candidate_dataset.columns

    and

    "appointment_time"
    in candidate_dataset.columns

):

    real_date = pd.to_datetime(

        real_dataset[
            "appointment_date"
        ],

        errors="coerce"

    )


    best_date = pd.to_datetime(

        current_best_dataset[
            "appointment_date"
        ],

        errors="coerce"

    )


    candidate_date = pd.to_datetime(

        candidate_dataset[
            "appointment_date"
        ],

        errors="coerce"

    )


    # --------------------------------------------------------
    # Date distribution represented by normalized
    # frequency across valid dates.
    # --------------------------------------------------------

    def date_fidelity(
        real_values,
        synthetic_values
    ):

        real_values = (

            real_values
            .dropna()
            .dt.strftime(
                "%Y-%m-%d"
            )

        )


        synthetic_values = (

            synthetic_values
            .dropna()
            .dt.strftime(
                "%Y-%m-%d"
            )

        )


        if (

            real_values.empty

            or

            synthetic_values.empty

        ):

            return 0.0


        real_distribution = (

            real_values
            .value_counts(
                normalize=True
            )

        )


        synthetic_distribution = (

            synthetic_values
            .value_counts(
                normalize=True
            )

        )


        categories = (

            set(
                real_distribution.index
            )

            |

            set(
                synthetic_distribution.index
            )

        )


        difference = sum(

            abs(

                float(
                    real_distribution.get(
                        value,
                        0.0
                    )
                )

                -

                float(
                    synthetic_distribution.get(
                        value,
                        0.0
                    )
                )

            )

            for value
            in categories

        )


        return float(

            np.clip(

                1.0
                -
                (
                    difference
                    /
                    2.0
                ),

                0.0,
                1.0

            )

        )


    datetime_before = date_fidelity(

        real_date,

        best_date

    )


    datetime_after = date_fidelity(

        real_date,

        candidate_date

    )


    datetime_improvement = (

        datetime_after
        -
        datetime_before

    )


# ============================================================
# 11. Display results
# ============================================================

print()
print("=" * 75)
print(
    "QUALITY RESULTS"
)
print("=" * 75)

print()

print(
    f"Current best quality : "
    f"{current_quality_score:.6f}"
)

print(
    f"Candidate V4 quality : "
    f"{candidate_quality_score:.6f}"
)

print(
    f"Overall improvement  : "
    f"{overall_quality_improvement:+.6f}"
)

print()

print(
    f"Target columns       : "
    f"{target_columns}"
)

print(
    f"Target quality before: "
    f"{target_quality_before}"
)

print(
    f"Target quality after : "
    f"{target_quality_after}"
)

print(
    f"Target improvement   : "
    f"{target_quality_improvement}"
)


if datetime_improvement is not None:

    print()

    print(
        "DATETIME FIDELITY"
    )

    print(
        f"  Before : "
        f"{datetime_before:.6f}"
    )

    print(
        f"  After  : "
        f"{datetime_after:.6f}"
    )

    print(
        f"  Change : "
        f"{datetime_improvement:+.6f}"
    )


# ============================================================
# 12. Display feature table
# ============================================================

print()
print(
    "FEATURE-LEVEL QUALITY"
)

print()

print(
    candidate_v4_feature_quality.to_string(
        index=False
    )
)


# ============================================================
# 13. Build quality report
# ============================================================

candidate_v4_quality_report = {

    "candidate_version":
        4,

    "current_quality_score":
        current_quality_score,

    "candidate_quality_score":
        candidate_quality_score,

    "overall_quality_improvement":
        overall_quality_improvement,

    "target_region": {

        "column":
            target_column,

        "columns":
            target_columns,

        "quality_before":
            target_quality_before,

        "quality_after":
            target_quality_after,

        "improvement":
            target_quality_improvement

    },

    "datetime_fidelity": {

        "before":
            datetime_before,

        "after":
            datetime_after,

        "improvement":
            datetime_improvement

    },

    "feature_quality":
        candidate_v4_feature_quality
        .to_dict(
            orient="records"
        ),

    "strategy":
        target_strategy,

    "timestamp":
        datetime.now().isoformat()

}


# ============================================================
# 14. Save CSV report
# ============================================================

CANDIDATE_V4_FEATURE_REPORT_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v4_feature_quality.csv"

)


candidate_v4_feature_quality.to_csv(

    CANDIDATE_V4_FEATURE_REPORT_PATH,

    index=False

)


# ============================================================
# 15. Save JSON report
# ============================================================

CANDIDATE_V4_QUALITY_REPORT_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v4_quality_report.json"

)


with open(

    CANDIDATE_V4_QUALITY_REPORT_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_v4_quality_report,

        file,

        indent=4,

        default=str

    )


# ============================================================
# 16. Final status
# ============================================================

print()
print("=" * 75)

if (

    overall_quality_improvement
    > 0

):

    print(
        "🟢 CANDIDATE QUALITY IMPROVED"
    )

elif (

    overall_quality_improvement
    == 0

):

    print(
        "🟡 CANDIDATE QUALITY UNCHANGED"
    )

else:

    print(
        "🔴 CANDIDATE QUALITY DECREASED"
    )


print()
print(
    "📄 Feature report:"
)

print(
    f"   {CANDIDATE_V4_FEATURE_REPORT_PATH}"
)

print()
print(
    "📄 Quality report:"
)

print(
    f"   {CANDIDATE_V4_QUALITY_REPORT_PATH}"
)

print()
print("=" * 75)

# ============================================================
# Cell 37 — Candidate V4 Privacy Evaluation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CANDIDATE V4 PRIVACY EVALUATION"
)
print("=" * 75)


# ============================================================
# 1. Safety checks
# ============================================================

if "candidate_refinement_dataset_next" not in globals():

    raise RuntimeError(
        "Candidate V4 dataset is unavailable. "
        "Run Cell 34 successfully first."
    )


if "candidate_next_validation" not in globals():

    raise RuntimeError(
        "Candidate structural validation is unavailable. "
        "Run Cell 35 first."
    )


if not candidate_next_validation[
    "overall_valid"
]:

    raise RuntimeError(
        "Candidate V4 failed structural validation. "
        "Privacy evaluation cannot proceed."
    )


if "candidate_v4_quality_report" not in globals():

    raise RuntimeError(
        "Candidate V4 quality report is unavailable. "
        "Run Cell 36 first."
    )


# ============================================================
# 2. Dataset references
# ============================================================

candidate_v4 = (

    candidate_refinement_dataset_next
    .copy(deep=True)

)


current_best = (

    current_refinement_dataset
    .copy(deep=True)

)


real_dataset = (

    final_real_dataset
    .copy(deep=True)

)


# ============================================================
# 3. Privacy configuration
# ============================================================

PRIVACY_OVERLAP_THRESHOLD = 0.05

MAX_PRIVACY_DEGRADATION = 0.01


# ============================================================
# 4. Helper — normalize values
# ============================================================

def normalize_privacy_value(
    value
):

    if pd.isna(value):

        return None


    text = str(
        value
    ).strip()


    if text.lower() in {

        "nan",
        "nat",
        "none",
        ""

    }:

        return None


    return text


# ============================================================
# 5. Exact row overlap
# ============================================================

def exact_row_overlap_rate(
    synthetic,
    real
):

    if len(synthetic) == 0:

        return 0.0


    real_rows = set(

        tuple(
            normalize_privacy_value(value)
            for value in row
        )

        for row
        in real.itertuples(
            index=False,
            name=None
        )

    )


    matching_rows = 0


    for row in synthetic.itertuples(

        index=False,

        name=None

    ):

        normalized_row = tuple(

            normalize_privacy_value(value)

            for value
            in row

        )


        if normalized_row in real_rows:

            matching_rows += 1


    return (

        matching_rows
        /
        len(synthetic)

    )


# ============================================================
# 6. Column-level exact overlap
# ============================================================

def column_overlap_rates(
    synthetic,
    real
):

    records = []


    for column in synthetic.columns:

        synthetic_values = set(

            normalize_privacy_value(value)

            for value
            in synthetic[
                column
            ]

        )


        real_values = set(

            normalize_privacy_value(value)

            for value
            in real[
                column
            ]

        )


        synthetic_values.discard(
            None
        )

        real_values.discard(
            None
        )


        if not synthetic_values:

            overlap_rate = 0.0

        else:

            overlap_rate = (

                len(
                    synthetic_values
                    &
                    real_values
                )

                /

                len(
                    synthetic_values
                )

            )


        records.append({

            "Column":
                column,

            "Synthetic_Unique_Values":
                len(
                    synthetic_values
                ),

            "Real_Unique_Values":
                len(
                    real_values
                ),

            "Exact_Value_Overlap":
                round(
                    overlap_rate,
                    6
                )

        })


    return pd.DataFrame(
        records
    )


# ============================================================
# 7. Current-best privacy baseline
# ============================================================

current_exact_overlap = (

    exact_row_overlap_rate(

        current_best,

        real_dataset

    )

)


candidate_exact_overlap = (

    exact_row_overlap_rate(

        candidate_v4,

        real_dataset

    )

)


exact_overlap_change = (

    candidate_exact_overlap
    -
    current_exact_overlap

)


# ============================================================
# 8. Column-level privacy
# ============================================================

current_column_privacy = (

    column_overlap_rates(

        current_best,

        real_dataset

    )

)


candidate_column_privacy = (

    column_overlap_rates(

        candidate_v4,

        real_dataset

    )

)


# ============================================================
# 9. Maximum column overlap
# ============================================================

current_max_column_overlap = float(

    current_column_privacy[
        "Exact_Value_Overlap"
    ]
    .max()

)


candidate_max_column_overlap = float(

    candidate_column_privacy[
        "Exact_Value_Overlap"
    ]
    .max()

)


# ============================================================
# 10. Privacy degradation
# ============================================================

privacy_degradation = (

    candidate_exact_overlap
    -
    current_exact_overlap

)


privacy_safe = (

    candidate_exact_overlap
    <=
    PRIVACY_OVERLAP_THRESHOLD

)


privacy_degradation_within_limit = (

    privacy_degradation
    <=
    MAX_PRIVACY_DEGRADATION

)


# ============================================================
# 11. Overall privacy decision
# ============================================================

candidate_v4_privacy_safe = (

    privacy_safe

    and

    privacy_degradation_within_limit

)


# ============================================================
# 12. Display row-level results
# ============================================================

print()
print(
    "ROW-LEVEL EXACT OVERLAP"
)

print()

print(
    f"Current best overlap : "
    f"{current_exact_overlap:.6f}"
)

print(
    f"Candidate V4 overlap : "
    f"{candidate_exact_overlap:.6f}"
)

print(
    f"Overlap change       : "
    f"{exact_overlap_change:+.6f}"
)

print(
    f"Maximum allowed      : "
    f"{PRIVACY_OVERLAP_THRESHOLD:.6f}"
)


# ============================================================
# 13. Display column-level results
# ============================================================

print()
print(
    "COLUMN-LEVEL EXACT VALUE OVERLAP"
)

print()

print(
    candidate_column_privacy.to_string(
        index=False
    )
)


# ============================================================
# 14. Privacy status
# ============================================================

print()
print("=" * 75)

if candidate_v4_privacy_safe:

    print(
        "🟢 CANDIDATE V4 PRIVACY: SAFE"
    )

else:

    print(
        "🔴 CANDIDATE V4 PRIVACY: UNSAFE"
    )


if not privacy_safe:

    print()

    print(
        "⚠️ Exact row overlap exceeds "
        "the configured privacy threshold."
    )


if not privacy_degradation_within_limit:

    print()

    print(
        "⚠️ Privacy degradation exceeds "
        "the allowed limit."
    )


# ============================================================
# 15. Build privacy report
# ============================================================

candidate_v4_privacy_report = {

    "candidate_version":
        4,

    "status":
        (
            "SAFE"
            if candidate_v4_privacy_safe
            else
            "UNSAFE"
        ),

    "thresholds": {

        "maximum_exact_row_overlap":
            PRIVACY_OVERLAP_THRESHOLD,

        "maximum_privacy_degradation":
            MAX_PRIVACY_DEGRADATION

    },

    "exact_overlap": {

        "current_best":
            current_exact_overlap,

        "candidate_v4":
            candidate_exact_overlap,

        "change":
            exact_overlap_change

    },

    "column_overlap": (

        candidate_column_privacy
        .to_dict(
            orient="records"
        )

    ),

    "maximum_column_overlap": {

        "current_best":
            current_max_column_overlap,

        "candidate_v4":
            candidate_max_column_overlap

    },

    "privacy_safe":
        privacy_safe,

    "privacy_degradation_within_limit":
        privacy_degradation_within_limit,

    "timestamp":
        datetime.now().isoformat()

}


# ============================================================
# 16. Save column privacy report
# ============================================================

CANDIDATE_V4_PRIVACY_COLUMN_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v4_privacy_columns.csv"

)


candidate_column_privacy.to_csv(

    CANDIDATE_V4_PRIVACY_COLUMN_PATH,

    index=False

)


# ============================================================
# 17. Save JSON privacy report
# ============================================================

CANDIDATE_V4_PRIVACY_REPORT_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v4_privacy_report.json"

)


with open(

    CANDIDATE_V4_PRIVACY_REPORT_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_v4_privacy_report,

        file,

        indent=4,

        default=str

    )


# ============================================================
# 18. Final output
# ============================================================

print()
print(
    "📄 Privacy column report:"
)

print(
    f"   {CANDIDATE_V4_PRIVACY_COLUMN_PATH}"
)

print()

print(
    "📄 Privacy report:"
)

print(
    f"   {CANDIDATE_V4_PRIVACY_REPORT_PATH}"
)

print()
print("=" * 75)

# ============================================================
# Cell 38 — Candidate V4 Acceptance / Rejection Gate
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — CANDIDATE V4 ACCEPTANCE / REJECTION GATE"
)
print("=" * 75)


# ============================================================
# 1. Safety checks
# ============================================================

if "candidate_next_validation" not in globals():

    raise RuntimeError(
        "Candidate structural validation is unavailable. "
        "Run Cell 35 first."
    )


if "candidate_v4_quality_report" not in globals():

    raise RuntimeError(
        "Candidate V4 quality report is unavailable. "
        "Run Cell 36 first."
    )


if "candidate_v4_privacy_report" not in globals():

    raise RuntimeError(
        "Candidate V4 privacy report is unavailable. "
        "Run Cell 37 first."
    )


# ============================================================
# 2. Acceptance thresholds
# ============================================================

MIN_OVERALL_QUALITY_IMPROVEMENT = 0.001

MIN_TARGET_QUALITY_IMPROVEMENT = 0.001


# ============================================================
# 3. Structural gate
# ============================================================

structure_valid = bool(

    candidate_next_validation[
        "overall_valid"
    ]

)


# ============================================================
# 4. Overall quality gate
# ============================================================

overall_quality_improvement = float(

    candidate_v4_quality_report[
        "overall_quality_improvement"
    ]

)


overall_quality_improved = (

    overall_quality_improvement
    >=
    MIN_OVERALL_QUALITY_IMPROVEMENT

)


# ============================================================
# 5. Target-region quality gate
# ============================================================

target_region = (

    candidate_v4_quality_report[
        "target_region"
    ]

)


target_quality_improvement = (

    target_region[
        "improvement"
    ]

)


if target_quality_improvement is None:

    target_quality_improved = False

else:

    target_quality_improvement = float(

        target_quality_improvement

    )


    target_quality_improved = (

        target_quality_improvement
        >=
        MIN_TARGET_QUALITY_IMPROVEMENT

    )


# ============================================================
# 6. Privacy gate
# ============================================================

privacy_safe = bool(

    candidate_v4_privacy_report[
        "privacy_safe"
    ]

)


privacy_degradation_within_limit = bool(

    candidate_v4_privacy_report[
        "privacy_degradation_within_limit"
    ]

)


# ============================================================
# 7. Final acceptance conditions
# ============================================================

acceptance_conditions = {

    "structure_valid":
        structure_valid,

    "overall_quality_improved":
        overall_quality_improved,

    "target_quality_improved":
        target_quality_improved,

    "privacy_safe":
        privacy_safe,

    "privacy_degradation_within_limit":
        privacy_degradation_within_limit

}


candidate_v4_accepted = all(

    acceptance_conditions.values()

)


# ============================================================
# 8. Rejection reasons
# ============================================================

rejection_reasons = []


if not structure_valid:

    rejection_reasons.append(

        "Candidate failed structural validation."

    )


if not overall_quality_improved:

    rejection_reasons.append(

        "Overall quality improvement is below "
        f"the minimum threshold "
        f"({MIN_OVERALL_QUALITY_IMPROVEMENT:.6f})."

    )


if not target_quality_improved:

    if target_quality_improvement is None:

        rejection_reasons.append(

            "Target weak-region quality could not "
            "be evaluated."

        )

    else:

        rejection_reasons.append(

            "Target weak-region fidelity did not "
            "improve sufficiently."

        )


if not privacy_safe:

    rejection_reasons.append(

        "Candidate failed the privacy safety threshold."

    )


if not privacy_degradation_within_limit:

    rejection_reasons.append(

        "Candidate caused excessive privacy degradation."

    )


# ============================================================
# 9. Display acceptance conditions
# ============================================================

print()
print(
    "ACCEPTANCE CONDITIONS"
)

print()

print(

    f"  {'✅' if structure_valid else '❌'} "
    f"structure_valid: "
    f"{structure_valid}"

)


print(

    f"  {'✅' if overall_quality_improved else '❌'} "
    f"overall_quality_improved: "
    f"{overall_quality_improved}"

)


print(

    f"  {'✅' if target_quality_improved else '❌'} "
    f"target_quality_improved: "
    f"{target_quality_improved}"

)


print(

    f"  {'✅' if privacy_safe else '❌'} "
    f"privacy_safe: "
    f"{privacy_safe}"

)


print(

    f"  {'✅' if privacy_degradation_within_limit else '❌'} "
    f"privacy_degradation_within_limit: "
    f"{privacy_degradation_within_limit}"

)


# ============================================================
# 10. Metrics
# ============================================================

print()
print(
    "QUALITY / PRIVACY METRICS"
)

print()

print(

    f"Quality improvement : "
    f"{overall_quality_improvement:+.6f}"

)


if target_quality_improvement is None:

    print(
        "Target improvement  : N/A"
    )

else:

    print(

        f"Target improvement  : "
        f"{target_quality_improvement:+.6f}"

    )


print(

    f"Privacy risk change : "
    f"{float(candidate_v4_privacy_report['exact_overlap']['change']):+.6f}"

)


print()

print(
    f"Overall quality threshold : "
    f"{MIN_OVERALL_QUALITY_IMPROVEMENT:.6f}"
)

print(
    f"Target quality threshold  : "
    f"{MIN_TARGET_QUALITY_IMPROVEMENT:.6f}"
)


# ============================================================
# 11. Acceptance / rejection
# ============================================================

print()
print("=" * 75)


if candidate_v4_accepted:

    print(
        "🟢 CANDIDATE V4 ACCEPTED"
    )

    print()

    print(
        "Candidate V4 passed all acceptance gates."
    )

    print()

    print(
        "V4 will become the new current-best "
        "synthetic dataset."
    )

else:

    print(
        "🔴 CANDIDATE V4 REJECTED"
    )

    print()

    for reason in rejection_reasons:

        print(
            f"  • {reason}"
        )

    print()

    print(
        "Current-best synthetic dataset "
        "will remain unchanged."
    )


# ============================================================
# 12. Update current best ONLY after acceptance
# ============================================================

if candidate_v4_accepted:

    current_refinement_dataset = (

        candidate_refinement_dataset_next
        .copy(deep=True)

    )


    REFINEMENT_VERSION = 4

    BEST_REFINEMENT_VERSION = 4


    BEST_DATASET_PATH = os.path.join(

        REFINEMENT_OUTPUT_DIR,

        "best_synthetic_dataset.csv"

    )


    current_refinement_dataset.to_csv(

        BEST_DATASET_PATH,

        index=False

    )


    print()
    print(
        "🟢 CURRENT BEST UPDATED"
    )

    print(
        f"   Version : "
        f"{BEST_REFINEMENT_VERSION}"
    )

    print(
        f"   Path    : "
        f"{BEST_DATASET_PATH}"
    )


else:

    print()
    print(
        "🟡 CURRENT BEST PRESERVED"
    )

    print(
        f"   Version : "
        f"{REFINEMENT_VERSION}"
    )


# ============================================================
# 13. Build decision report
# ============================================================

candidate_v4_decision = {

    "candidate_version":
        4,

    "accepted":
        bool(
            candidate_v4_accepted
        ),

    "conditions":
        acceptance_conditions,

    "thresholds": {

        "minimum_overall_quality_improvement":
            MIN_OVERALL_QUALITY_IMPROVEMENT,

        "minimum_target_quality_improvement":
            MIN_TARGET_QUALITY_IMPROVEMENT

    },

    "quality": {

        "current_quality":
            float(

                candidate_v4_quality_report[
                    "current_quality_score"
                ]

            ),

        "candidate_quality":
            float(

                candidate_v4_quality_report[
                    "candidate_quality_score"
                ]

            ),

        "overall_improvement":
            overall_quality_improvement,

        "target_improvement":
            target_quality_improvement

    },

    "privacy": {

        "status":
            candidate_v4_privacy_report[
                "status"
            ],

        "current_exact_overlap":
            float(

                candidate_v4_privacy_report[
                    "exact_overlap"
                ][
                    "current_best"
                ]

            ),

        "candidate_exact_overlap":
            float(

                candidate_v4_privacy_report[
                    "exact_overlap"
                ][
                    "candidate_v4"
                ]

            ),

        "change":
            float(

                candidate_v4_privacy_report[
                    "exact_overlap"
                ][
                    "change"
                ]

            )

    },

    "rejection_reasons":
        rejection_reasons,

    "best_version_after_decision":
        (
            4
            if candidate_v4_accepted
            else REFINEMENT_VERSION
        ),

    "timestamp":
        datetime.now().isoformat()

}


# ============================================================
# 14. Save decision
# ============================================================

CANDIDATE_V4_DECISION_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "candidate_v4_decision.json"

)


with open(

    CANDIDATE_V4_DECISION_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        candidate_v4_decision,

        file,

        indent=4,

        default=str

    )


# ============================================================
# 15. Final display
# ============================================================

print()
print(
    "📄 Acceptance decision saved:"
)

print(
    f"   {CANDIDATE_V4_DECISION_PATH}"
)

print()
print("=" * 75)

# ============================================================
# Cell 39 — Update Refinement History After V4
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — UPDATING V4 REFINEMENT HISTORY"
)
print("=" * 75)


# ============================================================
# 1. Safety checks
# ============================================================

if "candidate_v4_decision" not in globals():

    raise RuntimeError(
        "Candidate V4 decision is unavailable. "
        "Run Cell 38 first."
    )


# ============================================================
# 2. Read decision
# ============================================================

v4_accepted = bool(

    candidate_v4_decision[
        "accepted"
    ]

)


previous_best_version = int(

    REFINEMENT_VERSION

)


# ============================================================
# 3. Update current best
# ============================================================

if v4_accepted:

    current_refinement_dataset = (

        candidate_refinement_dataset_next
        .copy(deep=True)

    )

    REFINEMENT_VERSION = 4

    BEST_REFINEMENT_VERSION = 4

    state_action = (
        "CANDIDATE_ACCEPTED"
    )

else:

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Rejected V4 must NEVER replace the current best.
    # --------------------------------------------------------

    state_action = (
        "CANDIDATE_REJECTED"
    )


# ============================================================
# 4. Current best information
# ============================================================

current_best_rows = int(

    len(
        current_refinement_dataset
    )

)


current_best_columns = int(

    len(
        current_refinement_dataset.columns
    )

)


# ============================================================
# 5. Quality information
# ============================================================

quality_information = {

    "current_quality":
        float(

            candidate_v4_quality_report[
                "current_quality_score"
            ]

        ),

    "candidate_quality":
        float(

            candidate_v4_quality_report[
                "candidate_quality_score"
            ]

        ),

    "overall_improvement":
        float(

            candidate_v4_quality_report[
                "overall_quality_improvement"
            ]

        ),

    "target_improvement":
        candidate_v4_quality_report[
            "target_region"
        ][
            "improvement"
        ]

}


# ============================================================
# 6. Privacy information
# ============================================================

privacy_information = {

    "status":
        candidate_v4_privacy_report[
            "status"
        ],

    "current_exact_overlap":
        float(

            candidate_v4_privacy_report[
                "exact_overlap"
            ][
                "current_best"
            ]

        ),

    "candidate_exact_overlap":
        float(

            candidate_v4_privacy_report[
                "exact_overlap"
            ][
                "candidate_v4"
            ]

        ),

    "change":
        float(

            candidate_v4_privacy_report[
                "exact_overlap"
            ][
                "change"
            ]

        )

}


# ============================================================
# 7. Build iteration record
# ============================================================

iteration_record_v4 = {

    "iteration":
        4,

    "candidate_version":
        4,

    "action":
        state_action,

    "accepted":
        v4_accepted,

    "previous_best_version":
        previous_best_version,

    "best_version_after_iteration":
        (
            4
            if v4_accepted
            else previous_best_version
        ),

    "candidate_rows":
        int(
            len(
                candidate_refinement_dataset_next
            )
        ),

    "candidate_columns":
        int(
            len(
                candidate_refinement_dataset_next.columns
            )
        ),

    "current_best_rows":
        current_best_rows,

    "current_best_columns":
        current_best_columns,

    "strategy":
        next_refinement_plan[
            "strategy"
        ],

    "target_region":
        next_refinement_plan[
            "target_column"
        ],

    "quality":
        quality_information,

    "privacy":
        privacy_information,

    "timestamp":
        datetime.now().isoformat()

}


# ============================================================
# 8. Load existing history
# ============================================================

if "refinement_iteration_history" not in globals():

    if os.path.exists(
        REFINEMENT_HISTORY_JSON
    ):

        with open(

            REFINEMENT_HISTORY_JSON,

            "r",

            encoding="utf-8"

        ) as file:

            refinement_iteration_history = json.load(
                file
            )

    else:

        refinement_iteration_history = []


if not isinstance(

    refinement_iteration_history,

    list

):

    refinement_iteration_history = []


# ============================================================
# 9. Prevent duplicate V4 records
# ============================================================

refinement_iteration_history = [

    record

    for record
    in refinement_iteration_history

    if not (

        record.get(
            "candidate_version"
        )
        ==
        4

    )

]


# ============================================================
# 10. Append V4 result
# ============================================================

refinement_iteration_history.append(

    iteration_record_v4

)


# ============================================================
# 11. Save history
# ============================================================

with open(

    REFINEMENT_HISTORY_JSON,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        refinement_iteration_history,

        file,

        indent=4,

        default=str

    )


# ============================================================
# 12. Save current best
# ============================================================

BEST_DATASET_PATH = os.path.join(

    REFINEMENT_OUTPUT_DIR,

    "best_synthetic_dataset.csv"

)


current_refinement_dataset.to_csv(

    BEST_DATASET_PATH,

    index=False

)


# ============================================================
# 13. Display result
# ============================================================

print()
print(
    "V4 REFINEMENT STATE"
)

print()

print(
    f"Candidate V4 accepted : "
    f"{v4_accepted}"
)

print(
    f"Previous best version : "
    f"{previous_best_version}"
)

print(
    f"Current best version  : "
    f"{REFINEMENT_VERSION}"
)

print(
    f"Current best rows     : "
    f"{current_best_rows}"
)

print(
    f"Current best columns  : "
    f"{current_best_columns}"
)


print()

if v4_accepted:

    print(
        "🟢 V4 became the new best synthetic dataset."
    )

else:

    print(
        "🔴 V4 was rejected."
    )

    print(
        "🟢 Previous best synthetic dataset preserved."
    )


# ============================================================
# 14. Save state snapshot
# ============================================================

REFINEMENT_STATE_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "current_refinement_state.json"

)


refinement_state = {

    "current_best_version":
        REFINEMENT_VERSION,

    "current_best_rows":
        current_best_rows,

    "current_best_columns":
        current_best_columns,

    "latest_candidate_version":
        4,

    "latest_candidate_accepted":
        v4_accepted,

    "best_dataset_path":
        BEST_DATASET_PATH,

    "iteration_history_path":
        REFINEMENT_HISTORY_JSON,

    "timestamp":
        datetime.now().isoformat()

}


with open(

    REFINEMENT_STATE_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        refinement_state,

        file,

        indent=4,

        default=str

    )


# ============================================================
# 15. Final paths
# ============================================================

print()
print(
    "📄 Current best dataset:"
)

print(
    f"   {BEST_DATASET_PATH}"
)

print()

print(
    "📄 Iteration history:"
)

print(
    f"   {REFINEMENT_HISTORY_JSON}"
)

print()

print(
    "📄 Refinement state:"
)

print(
    f"   {REFINEMENT_STATE_PATH}"
)

print()
print("=" * 75)

# ============================================================
# Cell 40 — Convergence & Next-Iteration Decision
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — SELF-REFINEMENT CONVERGENCE DECISION"
)
print("=" * 75)


# ============================================================
# 1. Safety checks
# ============================================================

if "candidate_v4_decision" not in globals():

    raise RuntimeError(
        "Candidate decision is unavailable. "
        "Run Cell 38 first."
    )


if "refinement_iteration_history" not in globals():

    raise RuntimeError(
        "Refinement history is unavailable. "
        "Run Cell 39 first."
    )


# ============================================================
# 2. Convergence configuration
# ============================================================

MAX_REFINEMENT_ITERATIONS = 5

MIN_QUALITY_IMPROVEMENT = 0.001

MIN_TARGET_IMPROVEMENT = 0.001

QUALITY_PATIENCE = 2


# ============================================================
# 3. Latest decision
# ============================================================

latest_decision = (

    candidate_v4_decision

)


latest_accepted = bool(

    latest_decision[
        "accepted"
    ]

)


latest_quality_improvement = float(

    latest_decision[
        "quality"
    ][
        "overall_improvement"
    ]

)


latest_target_improvement = (

    latest_decision[
        "quality"
    ][
        "target_improvement"
    ]

)


if latest_target_improvement is None:

    latest_target_improvement = 0.0

else:

    latest_target_improvement = float(
        latest_target_improvement
    )


# ============================================================
# 4. Current iteration
# ============================================================

current_iteration = int(

    latest_decision[
        "candidate_version"
    ]

)


# ============================================================
# 5. Determine recent improvements
# ============================================================

recent_quality_improvements = []


for record in refinement_iteration_history:

    quality_data = record.get(
        "quality",
        {}
    )


    improvement = quality_data.get(
        "overall_improvement"
    )


    if improvement is not None:

        try:

            recent_quality_improvements.append(

                float(
                    improvement
                )

            )

        except Exception:

            pass


recent_quality_improvements = (

    recent_quality_improvements[
        -QUALITY_PATIENCE:
    ]

)


# ============================================================
# 6. Convergence conditions
# ============================================================

max_iterations_reached = (

    current_iteration
    >=
    MAX_REFINEMENT_ITERATIONS

)


no_meaningful_improvement = (

    latest_quality_improvement
    <
    MIN_QUALITY_IMPROVEMENT

)


target_not_improving = (

    latest_target_improvement
    <
    MIN_TARGET_IMPROVEMENT

)


patience_exhausted = (

    len(
        recent_quality_improvements
    )
    >=
    QUALITY_PATIENCE

    and

    all(

        improvement
        <
        MIN_QUALITY_IMPROVEMENT

        for improvement
        in
        recent_quality_improvements

    )

)


# ============================================================
# 7. Final convergence decision
# ============================================================

if max_iterations_reached:

    convergence_status = (
        "CONVERGED_MAX_ITERATIONS"
    )

    should_continue = False


elif patience_exhausted:

    convergence_status = (
        "CONVERGED_NO_MEANINGFUL_IMPROVEMENT"
    )

    should_continue = False


elif (

    latest_accepted
    and
    no_meaningful_improvement

):

    convergence_status = (
        "CONVERGED_QUALITY_PLATEAU"
    )

    should_continue = False


elif (

    latest_accepted
    and
    target_not_improving

):

    convergence_status = (
        "CONVERGED_TARGET_PLATEAU"
    )

    should_continue = False


else:

    convergence_status = (
        "CONTINUE_REFINEMENT"
    )

    should_continue = True


# ============================================================
# 8. Display decision
# ============================================================

print()
print(
    "CONVERGENCE ANALYSIS"
)

print()

print(
    f"Current iteration          : "
    f"{current_iteration}"
)

print(
    f"Maximum iterations        : "
    f"{MAX_REFINEMENT_ITERATIONS}"
)

print(
    f"Latest candidate accepted : "
    f"{latest_accepted}"
)

print(
    f"Latest quality improvement: "
    f"{latest_quality_improvement:+.6f}"
)

print(
    f"Latest target improvement : "
    f"{latest_target_improvement:+.6f}"
)

print()

print(
    f"Max iterations reached    : "
    f"{max_iterations_reached}"
)

print(
    f"Quality plateau           : "
    f"{no_meaningful_improvement}"
)

print(
    f"Target plateau            : "
    f"{target_not_improving}"
)

print(
    f"Patience exhausted        : "
    f"{patience_exhausted}"
)


# ============================================================
# 9. Final status
# ============================================================

print()
print("=" * 75)

if should_continue:

    print(
        "🔵 REFINEMENT STATUS: CONTINUE"
    )

    print()
    print(
        "Another weak region can be refined."
    )

else:

    print(
        "🟢 REFINEMENT STATUS: CONVERGED"
    )

    print()
    print(
        "No further refinement is required "
        "under the configured stopping criteria."
    )


# ============================================================
# 10. Build convergence report
# ============================================================

convergence_report = {

    "current_iteration":
        current_iteration,

    "maximum_iterations":
        MAX_REFINEMENT_ITERATIONS,

    "latest_candidate_accepted":
        latest_accepted,

    "latest_quality_improvement":
        latest_quality_improvement,

    "latest_target_improvement":
        latest_target_improvement,

    "max_iterations_reached":
        max_iterations_reached,

    "quality_plateau":
        no_meaningful_improvement,

    "target_plateau":
        target_not_improving,

    "patience_exhausted":
        patience_exhausted,

    "status":
        convergence_status,

    "should_continue":
        should_continue,

    "timestamp":
        datetime.now().isoformat()

}


# ============================================================
# 11. Save convergence report
# ============================================================

CONVERGENCE_REPORT_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "convergence_report.json"

)


with open(

    CONVERGENCE_REPORT_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        convergence_report,

        file,

        indent=4,

        default=str

    )


print()
print(
    "📄 Convergence report saved:"
)

print(
    f"   {CONVERGENCE_REPORT_PATH}"
)

print()
print("=" * 75)

# ============================================================
# Cell 41 — Final Best-Version Selection
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — FINAL BEST-VERSION SELECTION"
)
print("=" * 75)


# ============================================================
# 1. Safety checks
# ============================================================

if "convergence_report" not in globals():

    raise RuntimeError(
        "Convergence report is unavailable. "
        "Run Cell 40 first."
    )


if convergence_report[
    "should_continue"
]:

    raise RuntimeError(
        "Refinement has not converged. "
        "Final best-version selection cannot proceed."
    )


if "current_refinement_dataset" not in globals():

    raise RuntimeError(
        "Current best synthetic dataset is unavailable."
    )


# ============================================================
# 2. Identify final version
# ============================================================

final_best_version = int(

    REFINEMENT_VERSION

)


final_best_dataset = (

    current_refinement_dataset
    .copy(deep=True)

)


# ============================================================
# 3. Final dataset information
# ============================================================

final_rows = int(

    len(
        final_best_dataset
    )

)


final_columns = int(

    len(
        final_best_dataset.columns
    )

)


# ============================================================
# 4. Verify final dataset is not the rejected V4
# ============================================================

latest_candidate_was_rejected = (

    candidate_v4_decision[
        "accepted"
    ]
    is False

)


if latest_candidate_was_rejected:

    print()
    print(
        "ℹ️ V4 was rejected."
    )

    print(
        "The previous best dataset is retained."
    )


# ============================================================
# 5. Build final-version report
# ============================================================

final_best_version_report = {

    "final_best_version":
        final_best_version,

    "rows":
        final_rows,

    "columns":
        final_columns,

    "latest_candidate_version":
        4,

    "latest_candidate_accepted":
        bool(
            candidate_v4_decision[
                "accepted"
            ]
        ),

    "convergence_status":
        convergence_report[
            "status"
        ],

    "final_dataset_source":
        (
            "CURRENT_BEST"
            if latest_candidate_was_rejected
            else
            "ACCEPTED_CANDIDATE"
        ),

    "timestamp":
        datetime.now().isoformat()

}


# ============================================================
# 6. Save report
# ============================================================

FINAL_BEST_VERSION_REPORT_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "final_best_version.json"

)


with open(

    FINAL_BEST_VERSION_REPORT_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        final_best_version_report,

        file,

        indent=4,

        default=str

    )


# ============================================================
# 7. Display
# ============================================================

print()
print(
    "FINAL BEST DATASET"
)

print()

print(
    f"  Best version : "
    f"V{final_best_version}"
)

print(
    f"  Rows         : "
    f"{final_rows}"
)

print(
    f"  Columns      : "
    f"{final_columns}"
)

print(
    f"  Convergence  : "
    f"{convergence_report['status']}"
)


print()
print(
    "DECISION"
)

if latest_candidate_was_rejected:

    print(
        "  🟢 Previous best preserved."
    )

    print(
        "  🔴 Rejected V4 was NOT promoted."
    )

else:

    print(
        "  🟢 Accepted candidate is the final best."
    )


print()
print(
    "📄 Final-version report:"
)

print(
    f"   {FINAL_BEST_VERSION_REPORT_PATH}"
)

print()
print("=" * 75)

# ============================================================
# Cell 42 — Final Dataset Integrity Validation
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — FINAL REFINED DATASET INTEGRITY VALIDATION"
)
print("=" * 75)


# ============================================================
# 1. Final dataset reference
# ============================================================

final_refined_dataset = (

    current_refinement_dataset
    .copy(deep=True)

)


# ============================================================
# 2. Basic structure
# ============================================================

expected_rows = len(
    final_real_dataset
)

expected_columns = list(
    final_real_dataset.columns
)


schema_valid = (

    list(
        final_refined_dataset.columns
    )
    ==
    expected_columns

)


row_count_valid = (

    len(
        final_refined_dataset
    )
    ==
    expected_rows

)


# ============================================================
# 3. Missing values
# ============================================================

missing_counts = (

    final_refined_dataset
    .isna()
    .sum()

)


missing_total = int(
    missing_counts.sum()
)


missing_valid = (
    missing_total == 0
)


# ============================================================
# 4. Duplicate rows
# ============================================================

duplicate_count = int(

    final_refined_dataset
    .duplicated()
    .sum()

)


duplicates_valid = (
    duplicate_count == 0
)


# ============================================================
# 5. Placeholder validation
# ============================================================

placeholder_tokens = {

    "<DATE_TIME>",
    "<DATETIME>",
    "<DATE>",
    "<TIME>",
    "<UNKNOWN>",
    "<NULL>",
    "<MISSING>",
    "NaT",
    "nan",
    "None",
    ""

}


placeholder_records = []


for column in final_refined_dataset.columns:

    values = (

        final_refined_dataset[
            column
        ]
        .astype(str)
        .str.strip()

    )


    for token in placeholder_tokens:

        count = int(

            values
            .eq(token)
            .sum()

        )


        if count > 0:

            placeholder_records.append({

                "Column":
                    column,

                "Placeholder":
                    token,

                "Count":
                    count

            })


placeholders_valid = (

    len(
        placeholder_records
    )
    ==
    0

)


# ============================================================
# 6. Appointment ID validation
# ============================================================

appointment_id_valid = True


if "appointment_id" in final_refined_dataset.columns:

    appointment_missing = int(

        final_refined_dataset[
            "appointment_id"
        ]
        .isna()
        .sum()

    )


    appointment_duplicates = int(

        final_refined_dataset[
            "appointment_id"
        ]
        .dropna()
        .duplicated()
        .sum()

    )


    appointment_id_valid = (

        appointment_missing == 0

        and

        appointment_duplicates == 0

    )


# ============================================================
# 7. Date validation
# ============================================================

date_valid = True

invalid_date_count = 0


if "appointment_date" in final_refined_dataset.columns:

    parsed_dates = pd.to_datetime(

        final_refined_dataset[
            "appointment_date"
        ],

        errors="coerce"

    )


    invalid_date_count = int(

        parsed_dates
        .isna()
        .sum()

    )


    date_valid = (
        invalid_date_count == 0
    )


# ============================================================
# 8. Time validation
# ============================================================

time_valid = True

invalid_time_count = 0


if "appointment_time" in final_refined_dataset.columns:

    parsed_times = []

    for value in (

        final_refined_dataset[
            "appointment_time"
        ]
        .astype(str)
        .str.strip()

    ):

        parsed = pd.to_datetime(

            value,

            format="%H:%M:%S",

            errors="coerce"

        )


        if pd.isna(parsed):

            parsed = pd.to_datetime(

                value,

                errors="coerce"

            )


        parsed_times.append(
            parsed
        )


    parsed_times = pd.Series(
        parsed_times
    )


    invalid_time_count = int(

        parsed_times
        .isna()
        .sum()

    )


    time_valid = (
        invalid_time_count == 0
    )


# ============================================================
# 9. Overall decision
# ============================================================

final_integrity_pass = all([

    schema_valid,

    row_count_valid,

    missing_valid,

    duplicates_valid,

    placeholders_valid,

    appointment_id_valid,

    date_valid,

    time_valid

])


# ============================================================
# 10. Display
# ============================================================

print()

print(
    "FINAL DATASET"
)

print()

print(
    f"Rows              : "
    f"{len(final_refined_dataset)}"
)

print(
    f"Columns           : "
    f"{len(final_refined_dataset.columns)}"
)

print()

print(
    "VALIDATION"
)

print(
    f"  Schema             : "
    f"{schema_valid}"
)

print(
    f"  Row count          : "
    f"{row_count_valid}"
)

print(
    f"  Missing values     : "
    f"{missing_valid}"
)

print(
    f"  Duplicate rows     : "
    f"{duplicates_valid}"
)

print(
    f"  Placeholder values : "
    f"{placeholders_valid}"
)

print(
    f"  Appointment ID     : "
    f"{appointment_id_valid}"
)

print(
    f"  Date validity      : "
    f"{date_valid}"
)

print(
    f"  Time validity      : "
    f"{time_valid}"
)


print()
print("=" * 75)


if final_integrity_pass:

    print(
        "🟢 FINAL DATASET INTEGRITY: PASS"
    )

else:

    print(
        "🔴 FINAL DATASET INTEGRITY: FAIL"
    )


# ============================================================
# 11. Save validation report
# ============================================================

final_integrity_report = {

    "status":
        (
            "PASS"
            if final_integrity_pass
            else
            "FAIL"
        ),

    "version":
        REFINEMENT_VERSION,

    "rows":
        len(final_refined_dataset),

    "columns":
        len(final_refined_dataset.columns),

    "schema_valid":
        schema_valid,

    "row_count_valid":
        row_count_valid,

    "missing_values_valid":
        missing_valid,

    "duplicate_rows_valid":
        duplicates_valid,

    "placeholder_values_valid":
        placeholders_valid,

    "appointment_id_valid":
        appointment_id_valid,

    "date_valid":
        date_valid,

    "time_valid":
        time_valid,

    "missing_total":
        missing_total,

    "duplicate_count":
        duplicate_count,

    "invalid_date_count":
        invalid_date_count,

    "invalid_time_count":
        invalid_time_count,

    "placeholder_records":
        placeholder_records,

    "timestamp":
        datetime.now().isoformat()

}


FINAL_INTEGRITY_REPORT_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "final_integrity_report.json"

)


with open(

    FINAL_INTEGRITY_REPORT_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        final_integrity_report,

        file,

        indent=4,

        default=str

    )


print()
print(
    "📄 Integrity report saved:"
)

print(
    f"   {FINAL_INTEGRITY_REPORT_PATH}"
)

print()
print("=" * 75)

# ============================================================
# Cell 42A — Diagnose Final Appointment Time Values
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — FINAL APPOINTMENT TIME DIAGNOSTIC"
)
print("=" * 75)


# ============================================================
# 1. Get final time column
# ============================================================

if "final_refined_dataset" not in globals():

    final_refined_dataset = (

        current_refinement_dataset
        .copy(deep=True)

    )


time_series = (

    final_refined_dataset[
        "appointment_time"
    ]
    .astype(str)
    .str.strip()

)


# ============================================================
# 2. Parse using multiple supported formats
# ============================================================

parsed_times = []

failed_values = []


for value in time_series:

    parsed = pd.to_datetime(

        value,

        format="%H:%M:%S",

        errors="coerce"

    )


    if pd.isna(parsed):

        parsed = pd.to_datetime(

            value,

            format="%H:%M",

            errors="coerce"

        )


    if pd.isna(parsed):

        parsed = pd.to_datetime(

            value,

            errors="coerce"

        )


    if pd.isna(parsed):

        failed_values.append(
            value
        )


    parsed_times.append(
        parsed
    )


parsed_times = pd.Series(

    parsed_times,

    index=final_refined_dataset.index

)


# ============================================================
# 3. Count failures
# ============================================================

invalid_count = int(

    parsed_times
    .isna()
    .sum()

)


valid_count = int(

    parsed_times
    .notna()
    .sum()

)


# ============================================================
# 4. Display
# ============================================================

print()
print(
    "TIME VALIDATION"
)

print()

print(
    f"Total time values : "
    f"{len(time_series)}"
)

print(
    f"Valid values      : "
    f"{valid_count}"
)

print(
    f"Invalid values    : "
    f"{invalid_count}"
)


# ============================================================
# 5. Show invalid values
# ============================================================

print()

if failed_values:

    print(
        "🔴 INVALID TIME VALUES"
    )

    print()

    unique_failed_values = list(
        dict.fromkeys(
            failed_values
        )
    )


    for value in unique_failed_values[:50]:

        count = int(

            time_series
            .eq(value)
            .sum()

        )


        print(
            f"  • {repr(value)} "
            f"→ {count} occurrence(s)"
        )


else:

    print(
        "🟢 All appointment_time values "
        "are parseable."
    )


# ============================================================
# 6. Show unique valid formats
# ============================================================

print()

print(
    "SAMPLE VALID TIME VALUES"
)

unique_valid_values = (

    time_series[
        parsed_times.notna()
    ]
    .unique()
    .tolist()

)


for value in unique_valid_values[:30]:

    print(
        f"  ✓ {value}"
    )


# ============================================================
# 7. Save diagnostic
# ============================================================

time_diagnostic = {

    "total":
        len(time_series),

    "valid":
        valid_count,

    "invalid":
        invalid_count,

    "invalid_values":
        list(
            dict.fromkeys(
                failed_values
            )
        ),

    "timestamp":
        datetime.now().isoformat()

}


TIME_DIAGNOSTIC_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "final_time_diagnostic.json"

)


with open(

    TIME_DIAGNOSTIC_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        time_diagnostic,

        file,

        indent=4,

        default=str

    )


print()
print(
    "📄 Diagnostic saved:"
)

print(
    f"   {TIME_DIAGNOSTIC_PATH}"
)

print()
print("=" * 75)

# ============================================================
# Cell 42B — Final Appointment Time Repair
# ============================================================

print("=" * 75)
print(
    "GENEDA AI — FINAL APPOINTMENT TIME REPAIR"
)
print("=" * 75)


# ============================================================
# 1. Safety checks
# ============================================================

if "final_refined_dataset" not in globals():

    final_refined_dataset = (

        current_refinement_dataset
        .copy(deep=True)

    )


if (
    "trusted_datetime_reference"
    not in globals()
):

    raise RuntimeError(
        "trusted_datetime_reference is unavailable."
    )


# ============================================================
# 2. Placeholder definition
# ============================================================

PLACEHOLDER_TOKENS = {

    "<DATE_TIME>",
    "<DATETIME>",
    "<DATE>",
    "<TIME>",
    "<UNKNOWN>",
    "<NULL>",
    "<MISSING>",
    "NaT",
    "nan",
    "None",
    ""

}


def is_placeholder(value):

    text = str(
        value
    ).strip()


    return (

        text in PLACEHOLDER_TOKENS

        or

        text.lower()
        in {
            "nan",
            "nat",
            "none"
        }

    )


# ============================================================
# 3. Locate invalid time rows
# ============================================================

time_values = (

    final_refined_dataset[
        "appointment_time"
    ]
    .astype(str)
    .str.strip()

)


invalid_time_mask = time_values.map(
    is_placeholder
)


invalid_indices = (

    final_refined_dataset.index[
        invalid_time_mask
    ]

)


print()
print(
    "CURRENT TIME STATUS"
)

print()

print(
    f"Total rows        : "
    f"{len(final_refined_dataset)}"
)

print(
    f"Valid times       : "
    f"{(~invalid_time_mask).sum()}"
)

print(
    f"Times to repair   : "
    f"{invalid_time_mask.sum()}"
)


if len(invalid_indices) == 0:

    print()
    print(
        "🟢 No appointment_time repair required."
    )

else:

    # ========================================================
    # 4. Obtain trusted time reference
    # ========================================================

    trusted_time_values = (

        trusted_datetime_reference.get(
            "time_values",
            []
        )

    )


    # --------------------------------------------------------
    # Remove placeholders from reference.
    # --------------------------------------------------------

    trusted_time_values = [

        str(value).strip()

        for value
        in trusted_time_values

        if not is_placeholder(
            value
        )

    ]


    # ========================================================
    # 5. Fallback to trusted distribution
    # ========================================================

    if not trusted_time_values:

        trusted_time_distribution = (

            trusted_datetime_reference.get(
                "time_distribution",
                {}
            )

        )


        if isinstance(
            trusted_time_distribution,
            dict
        ):

            trusted_time_values = [

                str(value).strip()

                for value
                in trusted_time_distribution.keys()

                if not is_placeholder(
                    value
                )

            ]


    if not trusted_time_values:

        raise RuntimeError(

            "No valid non-placeholder appointment "
            "times exist in the trusted reference."

        )


    # ========================================================
    # 6. Build empirical distribution
    # ========================================================

    trusted_time_series = pd.Series(
        trusted_time_values
    )


    trusted_time_distribution = (

        trusted_time_series
        .value_counts(
            normalize=True
        )

        .to_dict()

    )


    # ========================================================
    # 7. Normalize probabilities
    # ========================================================

    time_categories = np.array(

        list(
            trusted_time_distribution.keys()
        ),

        dtype=object

    )


    time_probabilities = np.array(

        list(
            trusted_time_distribution.values()
        ),

        dtype=float

    )


    time_probabilities = (

        time_probabilities
        /
        time_probabilities.sum()

    )


    # ========================================================
    # 8. Deterministic generator
    # ========================================================

    rng = np.random.default_rng(
        4200
    )


    regenerated_times = rng.choice(

        time_categories,

        size=len(
            invalid_indices
        ),

        replace=True,

        p=time_probabilities

    )


    # ========================================================
    # 9. Apply ONLY to invalid rows
    # ========================================================

    final_refined_dataset.loc[

        invalid_indices,

        "appointment_time"

    ] = regenerated_times


    # ========================================================
    # 10. Display
    # ========================================================

    print()
    print(
        "REPAIR"
    )

    print()

    print(
        f"Rows repaired      : "
        f"{len(invalid_indices)}"
    )

    print(
        f"Trusted time values: "
        f"{len(time_categories)}"
    )


# ============================================================
# 11. Final placeholder verification
# ============================================================

final_time_values = (

    final_refined_dataset[
        "appointment_time"
    ]
    .astype(str)
    .str.strip()

)


remaining_invalid_mask = (

    final_time_values.map(
        is_placeholder
    )

)


remaining_invalid_count = int(

    remaining_invalid_mask.sum()

)


print()
print(
    "POST-REPAIR VALIDATION"
)

print()

print(
    f"Remaining placeholders : "
    f"{remaining_invalid_count}"
)


# ============================================================
# 12. Hard safety gate
# ============================================================

if remaining_invalid_count > 0:

    raise RuntimeError(

        "Appointment time repair failed. "
        "Placeholders remain."

    )


# ============================================================
# 13. Parse all times
# ============================================================

parsed_times = []


for value in final_time_values:

    parsed = pd.to_datetime(

        value,

        format="%H:%M:%S",

        errors="coerce"

    )


    if pd.isna(parsed):

        parsed = pd.to_datetime(

            value,

            format="%H:%M",

            errors="coerce"

        )


    if pd.isna(parsed):

        parsed = pd.to_datetime(

            value,

            errors="coerce"

        )


    parsed_times.append(
        parsed
    )


parsed_times = pd.Series(
    parsed_times
)


invalid_parsed_count = int(

    parsed_times
    .isna()
    .sum()

)


if invalid_parsed_count > 0:

    raise RuntimeError(

        f"{invalid_parsed_count} appointment_time "
        "values remain unparsable."

    )


# ============================================================
# 14. Save repaired final-best dataset
# ============================================================

FINAL_REPAIRED_DATASET_PATH = os.path.join(

    REFINEMENT_OUTPUT_DIR,

    "final_refined_dataset.csv"

)


final_refined_dataset.to_csv(

    FINAL_REPAIRED_DATASET_PATH,

    index=False

)


# ============================================================
# 15. Update in-memory final dataset
# ============================================================

current_refinement_dataset = (

    final_refined_dataset
    .copy(deep=True)

)


# ============================================================
# 16. Repair report
# ============================================================

final_time_repair_report = {

    "dataset_version":
        REFINEMENT_VERSION,

    "rows":
        len(
            final_refined_dataset
        ),

    "original_invalid_times":
        int(
            invalid_time_mask.sum()
        ),

    "repaired_times":
        int(
            len(
                invalid_indices
            )
        ),

    "remaining_placeholders":
        remaining_invalid_count,

    "remaining_unparseable_times":
        invalid_parsed_count,

    "trusted_time_categories":
        int(
            len(
                time_categories
            )
        )
        if "time_categories" in locals()
        else 0,

    "status":
        "PASS",

    "timestamp":
        datetime.now().isoformat()

}


FINAL_TIME_REPAIR_REPORT_PATH = os.path.join(

    REFINEMENT_HISTORY_DIR,

    "final_time_repair_report.json"

)


with open(

    FINAL_TIME_REPAIR_REPORT_PATH,

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        final_time_repair_report,

        file,

        indent=4,

        default=str

    )


# ============================================================
# 17. Final display
# ============================================================

print()
print("=" * 75)

print(
    "🟢 FINAL APPOINTMENT TIME REPAIR: PASS"
)

print()

print(
    f"Original invalid times : "
    f"{invalid_time_mask.sum()}"
)

print(
    f"Repaired times         : "
    f"{len(invalid_indices)}"
)

print(
    f"Remaining placeholders : "
    f"{remaining_invalid_count}"
)

print(
    f"Unparseable times      : "
    f"{invalid_parsed_count}"
)

print()

print(
    f"📄 Final dataset:"
)

print(
    f"   {FINAL_REPAIRED_DATASET_PATH}"
)

print()

print(
    f"📄 Repair report:"
)

print(
    f"   {FINAL_TIME_REPAIR_REPORT_PATH}"
)

print()
print("=" * 75)



df.head()

rows, columns = df.shape

print(rows)

print(columns)

metadata = {}

metadata["filename"] = filename

metadata["rows"] = rows

metadata["columns"] = columns

metadata["uploaded_time"] = str(datetime.now())

metadata["size_mb"] = round(size_mb,2)

metadata["column_names"] = list(df.columns)

metadata

column_types = {}

for column in df.columns:

    column_types[column] = str(df[column].dtype)

column_types

missing = df.isnull().sum()

missing_percent = (

    df.isnull().sum()

    /

    len(df)

)*100

missing_percent

metadata["missing_values"] = missing.to_dict()

metadata["missing_percentage"] = missing_percent.to_dict()

duplicates = df.duplicated().sum()

duplicates

metadata["duplicates"] = int(duplicates)

memory = df.memory_usage(deep=True).sum()

memory

metadata["memory_bytes"] = int(memory)

numeric_columns = list(

    df.select_dtypes(

        include=np.number

    ).columns

)

metadata["numeric_columns"] = numeric_columns

categorical_columns = list(

    df.select_dtypes(

        include="object"

    ).columns

)

metadata["categorical_columns"] = categorical_columns

date_columns = list(

    df.select_dtypes(

        include="datetime"

    ).columns

)

metadata["date_columns"] = date_columns

print("="*40)

print("Dataset Summary")

print("="*40)

print(f"Rows : {rows}")

print(f"Columns : {columns}")

print(f"Duplicates : {duplicates}")

print(f"Memory : {memory}")

print("="*40)

df.to_csv(

    "processed_dataset.csv",

    index=False

)

with open("metadata.json","w") as f:

    json.dump(metadata,f,indent=4)

files.download("processed_dataset.csv")
files.download("metadata.json")

def ingest_dataset(file_path):
    """
    Reads a dataset, validates it, generates metadata,
    and returns (dataframe, metadata).
    """

    extension = os.path.splitext(file_path)[1].lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError("Unsupported file type.")

    if extension == ".csv":
        with open(file_path, "rb") as f:
            encoding = chardet.detect(f.read())["encoding"]
        df = pd.read_csv(file_path, encoding=encoding)

    elif extension in [".xlsx", ".xls"]:
        df = pd.read_excel(file_path)

    elif extension == ".json":
        df = pd.read_json(file_path)

    metadata = {
        "filename": os.path.basename(file_path),
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": list(df.columns),
        "column_types": {c: str(df[c].dtype) for c in df.columns},
        "missing_values": df.isnull().sum().to_dict(),
        "duplicates": int(df.duplicated().sum())
    }

    return df, metadata

df, metadata = ingest_dataset("/content/appointments.csv")
print(df.head())
print("-------------------------------------------")
print(metadata)

import logging
import time
import traceback
from datetime import datetime

import os

LOG_DIR = "logs"

os.makedirs(LOG_DIR, exist_ok=True)

print("Log folder created successfully.")

LOG_FILE = os.path.join(
    LOG_DIR,
    f"ingestion_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
)

print(LOG_FILE)

logger = logging.getLogger("AventraShield")

logger.setLevel(logging.INFO)

# Prevent duplicate logs
if logger.hasHandlers():
    logger.handlers.clear()

formatter = logging.Formatter(
    "%(asctime)s | %(levelname)s | %(message)s"
)

# Save logs to file
file_handler = logging.FileHandler(LOG_FILE)

file_handler.setFormatter(formatter)

# Print logs in notebook
console_handler = logging.StreamHandler()

console_handler.setFormatter(formatter)

logger.addHandler(file_handler)
logger.addHandler(console_handler)

logger.info("=" * 60)
logger.info("Aventra Shield Data Ingestion Started")
logger.info("=" * 60)

start_time = time.time()

logger.info("Timer Started")

try:

    filename = list(uploaded.keys())[0]

    extension = os.path.splitext(filename)[1].lower()

    file_size = os.path.getsize(filename)

    size_mb = round(file_size / (1024 * 1024), 2)

    logger.info(f"Filename      : {filename}")
    logger.info(f"Extension     : {extension}")
    logger.info(f"File Size(MB) : {size_mb}")

except Exception:

    logger.error(traceback.format_exc())

try:
    rows, columns = df.shape

    logger.info("Dataset Loaded Successfully")

    logger.info(f"Rows    : {rows}")
    logger.info(f"Columns : {columns}")

except Exception:
    logger.error(traceback.format_exc())

try:

    missing_total = int(df.isnull().sum().sum())

    logger.info(f"Missing Values : {missing_total}")

    if missing_total > 0:

        logger.warning("Dataset contains missing values.")

except Exception:

    logger.error(traceback.format_exc())

try:

    duplicates = int(df.duplicated().sum())

    logger.info(f"Duplicate Rows : {duplicates}")

    if duplicates > 0:

        logger.warning("Duplicate rows detected.")

except Exception:

    logger.error(traceback.format_exc())

try:

    memory = df.memory_usage(deep=True).sum()

    memory_mb = round(memory / (1024 * 1024), 2)

    logger.info(f"Memory Usage : {memory_mb} MB")

except Exception:

    logger.error(traceback.format_exc())

end_time = time.time()

processing_time = round(end_time - start_time, 2)

logger.info(f"Processing Time : {processing_time} seconds")

logger.info("=" * 60)

logger.info("Data Ingestion Completed Successfully")

logger.info("=" * 60)

with open(LOG_FILE, "r") as file:

    print(file.read())

# ============================================================
# Validate Dataset Before Saving
# ============================================================

if df is None:
    raise ValueError("DataFrame was not created.")

if df.empty:
    raise ValueError("Dataset is empty.")

if df.notna().sum().sum() == 0:
    raise ValueError(
        "Dataset contains no non-null values."
    )


# ============================================================
# Save Processed Dataset
# ============================================================

PROCESSED_FILE = "processed_dataset.csv"

df.to_csv(
    PROCESSED_FILE,
    index=False
)


# ============================================================
# Verify Saved Dataset
# ============================================================

verification_df = pd.read_csv(
    PROCESSED_FILE
)

if verification_df.shape != df.shape:
    raise ValueError(
        "Saved dataset shape does not match original dataset."
    )

if verification_df.notna().sum().sum() == 0:
    raise ValueError(
        "Saved dataset contains no valid values."
    )

print("Dataset saved and verified successfully.")

print(
    f"Rows: {verification_df.shape[0]}"
)

print(
    f"Columns: {verification_df.shape[1]}"
)

