!pip install pandas numpy scipy matplotlib seaborn ydata-profiling phik missingno openpyxl xlrd

# ===========================
# Core Libraries
# ===========================

import os
import json
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

# ===========================
# Statistics
# ===========================

from scipy import stats

# ===========================
# Visualization
# ===========================

import matplotlib.pyplot as plt
import seaborn as sns
import missingno as msno

# ===========================
# Dataset Profiling
# ===========================

from ydata_profiling import ProfileReport

# ===========================
# Correlation
# ===========================

import phik

# ===========================
# Ignore Warnings
# ===========================

warnings.filterwarnings("ignore")

pd.set_option("display.max_columns", None)

pd.set_option("display.max_rows", 100)

pd.set_option("display.max_colwidth", None)

pd.set_option("display.width", None)

pd.options.display.float_format = "{:.2f}".format

plt.rcParams["figure.figsize"] = (10,6)

plt.rcParams["figure.dpi"] = 120

sns.set_style("whitegrid")

CONFIG = {

    "missing_threshold":30,

    "high_cardinality":50,

    "correlation_threshold":0.8,

    "outlier_zscore":3,

    "report_folder":"reports",

    "profile_folder":"profile",

    "plots_folder":"plots"

}

for folder in [

    CONFIG["report_folder"],

    CONFIG["profile_folder"],

    CONFIG["plots_folder"]

]:

    os.makedirs(folder, exist_ok=True)

print("Folders Created Successfully")

df1 = pd.read_csv("/content/appointments.csv")
print(df1.head())

df2 = pd.read_csv("/content/processed_dataset.csv")
print(df2.head())

DATASET_PATH = "processed_dataset.csv"

df = pd.read_csv(DATASET_PATH)

print(df.head())

print("="*60)

print("DATASET LOADED SUCCESSFULLY")

print("="*60)

print(f"Rows : {df.shape[0]}")

print(f"Columns : {df.shape[1]}")

print("="*60)

dataset_report = {

    "metadata":{},

    "summary":{},

    "missing":{},

    "duplicates":{},

    "columns":{},

    "statistics":{},

    "correlation":{},

    "outliers":{},

    "quality":{}

}

dataset_report["metadata"] = {

    "generated_at":str(datetime.now()),

    "rows":int(df.shape[0]),

    "columns":int(df.shape[1]),

    "memory_mb":round(

        df.memory_usage(deep=True).sum()/1024**2,

        2

    ),

    "column_names":list(df.columns)

}

print(

json.dumps(

dataset_report["metadata"],

indent=4

)

)

# ============================================================
# Dataset Summary Engine
# ============================================================

def generate_dataset_summary(df):

    summary = {}

    # -------------------------------
    # Basic Information
    # -------------------------------

    summary["rows"] = int(df.shape[0])
    summary["columns"] = int(df.shape[1])

    summary["memory_mb"] = round(
        df.memory_usage(deep=True).sum() / (1024 ** 2),
        2
    )

    summary["column_names"] = list(df.columns)

    summary["column_types"] = {
        col: str(dtype)
        for col, dtype in df.dtypes.items()
    }

    # -------------------------------
    # Automatic Feature Detection
    # -------------------------------

    summary["numeric_columns"] = list(
        df.select_dtypes(include=["number"]).columns
    )

    summary["categorical_columns"] = list(
        df.select_dtypes(include=["object"]).columns
    )

    summary["boolean_columns"] = list(
        df.select_dtypes(include=["bool"]).columns
    )

    summary["datetime_columns"] = list(
        df.select_dtypes(include=["datetime64"]).columns
    )

    return summary

def detect_empty_columns(df):

    empty_columns = []

    for column in df.columns:

        if df[column].isnull().all():

            empty_columns.append(column)

    return empty_columns

def detect_constant_columns(df):

    constant_columns = []

    for column in df.columns:

        if df[column].nunique(dropna=False) == 1:

            constant_columns.append(column)

    return constant_columns

def detect_cardinality(df, threshold=50):

    high = []

    low = []

    for column in df.columns:

        unique = df[column].nunique(dropna=True)

        if unique >= threshold:

            high.append(column)

        else:

            low.append(column)

    return high, low

def unique_statistics(df):

    unique_stats = {}

    for column in df.columns:

        unique_stats[column] = {

            "unique_values": int(df[column].nunique()),

            "total_values": int(len(df)),

            "unique_percentage": round(

                (df[column].nunique()/len(df))*100,

                2

            )

        }

    return unique_stats

def missing_statistics(df):

    missing = {}

    for column in df.columns:

        missing[column] = {

            "missing_count": int(df[column].isnull().sum()),

            "missing_percentage": round(

                df[column].isnull().mean()*100,

                2

            )

        }

    return missing

summary = generate_dataset_summary(df)

summary["empty_columns"] = detect_empty_columns(df)

summary["constant_columns"] = detect_constant_columns(df)

high_cardinality, low_cardinality = detect_cardinality(df)

summary["high_cardinality"] = high_cardinality

summary["low_cardinality"] = low_cardinality

summary["unique_statistics"] = unique_statistics(df)

summary["missing_statistics"] = missing_statistics(df)

dataset_report["summary"] = summary

import pprint

pp = pprint.PrettyPrinter(indent=4)

pp.pprint(dataset_report["summary"])

summary_df = pd.DataFrame({

    "Column": df.columns,

    "DataType": df.dtypes.astype(str),

    "Missing": df.isnull().sum(),

    "Missing%": round(df.isnull().mean()*100,2),

    "Unique": df.nunique(),

})

summary_df

summary_df.to_csv(

    "reports/dataset_summary.csv",

    index=False

)

print("Dataset Summary Saved Successfully")

import re
import pandas as pd
import numpy as np

def is_date_column(series, threshold=0.8):
    """
    Detect whether a column contains dates.
    """

    try:

        converted = pd.to_datetime(series, errors="coerce")

        success_rate = converted.notna().mean()

        return success_rate >= threshold

    except:

        return False

def is_identifier(series):

    unique_ratio = series.nunique(dropna=True) / len(series)

    return unique_ratio > 0.95

def is_boolean(series):

    unique = set(series.dropna().astype(str).str.lower())

    boolean_values = {

        "true",
        "false",
        "yes",
        "no",
        "0",
        "1"

    }

    return unique.issubset(boolean_values)

def classify_numeric(series):

    unique = series.nunique()

    if unique <= 20:

        return "Discrete Numeric"

    return "Continuous Numeric"

def is_text_column(series):

    avg_length = (

        series

        .dropna()

        .astype(str)

        .str.len()

        .mean()

    )

    if pd.isna(avg_length):

        return False

    return avg_length > 30

def is_category(series):

    unique = series.nunique()

    ratio = unique / len(series)

    return ratio < 0.2

def classify_features(df):

    feature_types = {}

    for column in df.columns:

        s = df[column]

        # ---------------------------------

        if is_date_column(s):

            feature_types[column] = "Date"

        elif is_boolean(s):

            feature_types[column] = "Boolean"

        elif pd.api.types.is_numeric_dtype(s):

            feature_types[column] = classify_numeric(s)

        elif is_identifier(s):

            feature_types[column] = "Identifier"

        elif is_text_column(s):

            feature_types[column] = "Text"

        elif is_category(s):

            feature_types[column] = "Categorical"

        else:

            feature_types[column] = "Unknown"

    return feature_types

feature_types = classify_features(df)

feature_types

dataset_report["feature_classification"] = feature_types

feature_df = pd.DataFrame({

    "Column": feature_types.keys(),

    "Feature Type": feature_types.values()

})

feature_df

feature_df.to_csv(

    "reports/feature_classification.csv",

    index=False

)

print("Feature Classification Saved")

# ============================================================
# Missing Value Analysis Engine
# ============================================================

def analyze_missing_values(df):

    results = []

    total_rows = len(df)

    for column in df.columns:

        missing_count = int(df[column].isnull().sum())

        missing_percentage = round(
            (missing_count / total_rows) * 100,
            2
        )

        results.append({

            "Column": column,

            "Missing Count": missing_count,

            "Missing Percentage": missing_percentage

        })

    return pd.DataFrame(results)

def classify_missing_severity(df_missing):

    def severity(p):

        if p == 0:
            return "None"

        elif p < 5:
            return "Very Low"

        elif p < 20:
            return "Low"

        elif p < 40:
            return "Moderate"

        elif p < 60:
            return "High"

        else:
            return "Critical"

    df_missing["Severity"] = df_missing[
        "Missing Percentage"
    ].apply(severity)

    return df_missing

def recommend_missing_action(severity):

    if severity == "None":
        return "No action required"

    elif severity == "Very Low":
        return "Fill using mean/median/mode"

    elif severity == "Low":
        return "Imputation recommended"

    elif severity == "Moderate":
        return "Advanced imputation"

    elif severity == "High":
        return "Review before training"

    else:
        return "Consider removing column"

def add_recommendations(df_missing):

    df_missing["Recommendation"] = df_missing[
        "Severity"
    ].apply(recommend_missing_action)

    return df_missing

missing_df = analyze_missing_values(df)

missing_df = classify_missing_severity(missing_df)

missing_df = add_recommendations(missing_df)

missing_df

summary = {

    "total_columns": int(df.shape[1]),

    "columns_with_missing": int(
        (missing_df["Missing Count"] > 0).sum()
    ),

    "total_missing_values": int(
        df.isnull().sum().sum()
    ),

    "overall_missing_percentage": round(

        (
            df.isnull().sum().sum()
            /
            (df.shape[0] * df.shape[1])
        ) * 100,

        2

    )

}

summary

plt.figure(figsize=(12,5))

missing_df_sorted = missing_df.sort_values(
    "Missing Percentage",
    ascending=False
)

plt.bar(

    missing_df_sorted["Column"],

    missing_df_sorted["Missing Percentage"]

)

plt.xticks(rotation=90)

plt.ylabel("Missing Percentage")

plt.title("Missing Values by Column")

plt.tight_layout()

plt.show()

plt.figure(figsize=(10,6))

msno.heatmap(df)

plt.show()

dataset_report["missing"] = {

    "summary": summary,

    "details": missing_df.to_dict(
        orient="records"
    )

}

print(json.dumps(

    dataset_report["missing"]["summary"],

    indent=4

))

# ============================================================
# Duplicate Analysis Engine
# ============================================================

def analyze_duplicates(df):
    """
    Analyze duplicate rows in the dataset.

    Returns:
        summary (dict)
        duplicate_rows (DataFrame)
    """

    duplicate_mask = df.duplicated(keep=False)
    duplicate_rows = df[duplicate_mask].copy()

    total_rows = len(df)
    duplicate_count = int(df.duplicated().sum())

    summary = {
        "total_rows": total_rows,
        "duplicate_rows": duplicate_count,
        "duplicate_percentage": round(
            duplicate_count / total_rows * 100,
            2
        ),
        "unique_rows": total_rows - duplicate_count
    }

    return summary, duplicate_rows

duplicate_summary, duplicate_rows = analyze_duplicates(df)

duplicate_summary

if duplicate_rows.empty:
    print("No duplicate rows found.")
else:
    display(duplicate_rows.head(20))

duplicate_groups = (
    duplicate_rows
    .groupby(list(df.columns))
    .size()
    .reset_index(name="Occurrences")
    .sort_values("Occurrences", ascending=False)
)

duplicate_groups.head()

duplicate_stats = pd.DataFrame({
    "Metric": [
        "Total Rows",
        "Unique Rows",
        "Duplicate Rows",
        "Duplicate Percentage"
    ],
    "Value": [
        duplicate_summary["total_rows"],
        duplicate_summary["unique_rows"],
        duplicate_summary["duplicate_rows"],
        duplicate_summary["duplicate_percentage"]
    ]
})

duplicate_stats

plt.figure(figsize=(5,5))

labels = ["Unique", "Duplicate"]

values = [
    duplicate_summary["unique_rows"],
    duplicate_summary["duplicate_rows"]
]

plt.pie(
    values,
    labels=labels,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Duplicate Row Distribution")

plt.show()

duplicate_rows.to_csv(
    "reports/duplicate_rows.csv",
    index=False
)

duplicate_groups.to_csv(
    "reports/duplicate_groups.csv",
    index=False
)

duplicate_stats.to_csv(
    "reports/duplicate_summary.csv",
    index=False
)

print("Duplicate reports saved successfully.")

dataset_report["duplicates"] = {
    "summary": duplicate_summary,
    "groups": duplicate_groups.to_dict(orient="records")
}
print(json.dumps(
    dataset_report["duplicates"]["summary"],
    indent=4
))

def duplicate_recommendation(duplicate_percentage):

    if duplicate_percentage == 0:
        return "No duplicate records detected."

    elif duplicate_percentage < 1:
        return "Duplicate level is acceptable."

    elif duplicate_percentage < 5:
        return "Review duplicate records before model training."

    else:
        return "High duplicate rate detected. Deduplication is strongly recommended."


recommendation = duplicate_recommendation(
    duplicate_summary["duplicate_percentage"]
)

print("Recommendation:")
print(recommendation)

# ============================================================
# Unique Value Analysis Engine
# ============================================================

def analyze_unique_values(df):

    records = []

    total_rows = len(df)

    for column in df.columns:

        unique_count = int(df[column].nunique(dropna=True))

        unique_percent = round(
            (unique_count / total_rows) * 100,
            2
        )

        records.append({

            "Column": column,

            "Unique Values": unique_count,

            "Unique Percentage": unique_percent

        })

    return pd.DataFrame(records)

def classify_cardinality(unique_count):

    if unique_count <= 5:
        return "Very Low"

    elif unique_count <= 20:
        return "Low"

    elif unique_count <= 100:
        return "Medium"

    elif unique_count <= 1000:
        return "High"

    else:
        return "Very High"

def detect_identifier(unique_percentage):

    return unique_percentage >= 95

unique_df = analyze_unique_values(df)

unique_df["Cardinality"] = unique_df[
    "Unique Values"
].apply(classify_cardinality)

unique_df["Possible Identifier"] = unique_df[
    "Unique Percentage"
].apply(detect_identifier)

unique_df

def top_frequencies(df, top_n=10):

    frequency = {}

    for column in df.columns:

        frequency[column] = (
            df[column]
            .value_counts(dropna=False)
            .head(top_n)
            .to_dict()
        )

    return frequency

frequency_report = top_frequencies(df)

frequency_report[df.columns[0]]

plt.figure(figsize=(12,6))

plot_df = unique_df.sort_values(
    "Unique Values",
    ascending=False
)

plt.bar(
    plot_df["Column"],
    plot_df["Unique Values"]
)

plt.xticks(rotation=90)

plt.ylabel("Unique Values")

plt.title("Unique Values per Column")

plt.tight_layout()

plt.show()

high_cardinality_columns = unique_df[
    unique_df["Cardinality"].isin(
        ["High", "Very High"]
    )
]

high_cardinality_columns

identifier_columns = unique_df[
    unique_df["Possible Identifier"]
]

identifier_columns

unique_df.to_csv(
    "reports/unique_value_analysis.csv",
    index=False
)

identifier_columns.to_csv(
    "reports/possible_identifier_columns.csv",
    index=False
)

print("Unique value reports saved.")

dataset_report["unique_analysis"] = {

    "summary": unique_df.to_dict(
        orient="records"
    ),

    "identifier_columns": identifier_columns[
        "Column"
    ].tolist(),

    "high_cardinality_columns": high_cardinality_columns[
        "Column"
    ].tolist(),

    "frequency_distribution": frequency_report

}

print("Possible Identifier Columns:")

print(dataset_report["unique_analysis"]["identifier_columns"])

print("\nHigh Cardinality Columns:")

print(dataset_report["unique_analysis"]["high_cardinality_columns"])

# ============================================================
# Numerical Statistics Engine
# ============================================================

def analyze_numerical_columns(df):
    """
    Generate detailed statistical information
    for all numerical columns.
    """

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns

    records = []

    for column in numerical_columns:

        series = df[column].dropna()

        if len(series) == 0:
            continue

        q1 = series.quantile(0.25)
        q2 = series.quantile(0.50)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        mean_value = series.mean()

        std_value = series.std()

        # Coefficient of variation
        if mean_value != 0:
            cv = std_value / abs(mean_value)
        else:
            cv = np.nan

        records.append({

            "Column": column,

            "Count": int(series.count()),

            "Missing": int(df[column].isnull().sum()),

            "Mean": round(mean_value, 4),

            "Median": round(series.median(), 4),

            "Mode": round(series.mode().iloc[0], 4)
                if not series.mode().empty else np.nan,

            "Minimum": round(series.min(), 4),

            "Maximum": round(series.max(), 4),

            "Range": round(series.max() - series.min(), 4),

            "Std Dev": round(std_value, 4),

            "Variance": round(series.var(), 4),

            "Q1": round(q1, 4),

            "Q2": round(q2, 4),

            "Q3": round(q3, 4),

            "IQR": round(iqr, 4),

            "Skewness": round(series.skew(), 4),

            "Kurtosis": round(series.kurtosis(), 4),

            "Coefficient of Variation": round(cv, 4)
                if not pd.isna(cv) else np.nan

        })

    return pd.DataFrame(records)

print("Shape:")
print(df.shape)

print("\nData Types:")
print(df.dtypes)

print("\nFirst 10 rows:")
display(df.head(10))

print("\nMissing Values:")
print(df.isnull().sum())

print("\nNon-null Values:")
print(df.notnull().sum())

numerical_stats_df = analyze_numerical_columns(df)

numerical_stats_df

import pandas as pd

SOURCE_FILE = "/content/appointments.csv"

df = pd.read_csv(SOURCE_FILE)

print("Shape:", df.shape)
print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

display(df.head())

if df.empty:
    raise ValueError("Dataset is empty.")

if df.notna().sum().sum() == 0:
    raise ValueError("Dataset contains no valid values.")

print("Dataset validation passed.")

PROCESSED_FILE = "/content/processed_dataset.csv"

df.to_csv(
    PROCESSED_FILE,
    index=False
)

print(f"Processed dataset saved to: {PROCESSED_FILE}")

df_check = pd.read_csv(PROCESSED_FILE)

print("Shape:")
print(df_check.shape)

print("\nData Types:")
print(df_check.dtypes)

print("\nMissing Values:")
print(df_check.isnull().sum())

display(df_check.head())

DATASET_PATH = "/content/processed_dataset.csv"

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully.")
print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")

display(df.head())

# ============================================================
# Categorical Statistics Engine
# ============================================================

def analyze_categorical_columns(df):
    """
    Generate detailed statistics for categorical columns.
    """

    categorical_columns = []

    for column in df.columns:

        # Object/category columns
        if (
            df[column].dtype == "object"
            or pd.api.types.is_categorical_dtype(df[column])
        ):
            categorical_columns.append(column)

    records = []

    for column in categorical_columns:

        series = df[column].dropna()

        total_count = len(series)

        if total_count == 0:
            continue

        value_counts = series.value_counts()

        number_of_categories = len(value_counts)

        most_frequent_category = value_counts.index[0]

        most_frequent_count = int(
            value_counts.iloc[0]
        )

        most_frequent_percentage = round(
            (most_frequent_count / total_count) * 100,
            2
        )

        least_frequent_category = value_counts.index[-1]

        least_frequent_count = int(
            value_counts.iloc[-1]
        )

        least_frequent_percentage = round(
            (least_frequent_count / total_count) * 100,
            2
        )

        records.append({

            "Column": column,

            "Total Values": int(total_count),

            "Missing Values": int(
                df[column].isnull().sum()
            ),

            "Number of Categories": int(
                number_of_categories
            ),

            "Most Frequent Category":
                str(most_frequent_category),

            "Most Frequent Count":
                most_frequent_count,

            "Most Frequent %":
                most_frequent_percentage,

            "Least Frequent Category":
                str(least_frequent_category),

            "Least Frequent Count":
                least_frequent_count,

            "Least Frequent %":
                least_frequent_percentage

        })

    return pd.DataFrame(records)

categorical_stats_df = analyze_categorical_columns(df)

display(categorical_stats_df)

def get_category_frequencies(df):

    frequency_report = {}

    categorical_columns = [
        column
        for column in df.columns
        if (
            df[column].dtype == "object"
            or pd.api.types.is_categorical_dtype(
                df[column]
            )
        )
    ]

    for column in categorical_columns:

        counts = (
            df[column]
            .value_counts(dropna=False)
        )

        percentages = (
            df[column]
            .value_counts(
                normalize=True,
                dropna=False
            ) * 100
        )

        category_data = []

        for category in counts.index:

            category_name = (
                "MISSING"
                if pd.isna(category)
                else str(category)
            )

            category_data.append({

                "Category": category_name,

                "Count": int(
                    counts.loc[category]
                ),

                "Percentage": round(
                    percentages.loc[category],
                    2
                )

            })

        frequency_report[column] = category_data

    return frequency_report

categorical_frequency_report = (
    get_category_frequencies(df)
)

categorical_frequency_report["status"]

def detect_rare_categories(
    df,
    threshold_percentage=1.0
):

    rare_categories = {}

    categorical_columns = [
        column
        for column in df.columns
        if df[column].dtype == "object"
    ]

    for column in categorical_columns:

        percentages = (
            df[column]
            .value_counts(
                normalize=True,
                dropna=True
            ) * 100
        )

        rare = percentages[
            percentages < threshold_percentage
        ]

        rare_categories[column] = {

            str(category): round(
                float(percentage),
                2
            )

            for category, percentage
            in rare.items()

        }

    return rare_categories

rare_categories = detect_rare_categories(
    df,
    threshold_percentage=1.0
)

rare_categories

def detect_dominant_categories(
    df,
    threshold_percentage=70.0
):

    dominant_categories = {}

    categorical_columns = [
        column
        for column in df.columns
        if df[column].dtype == "object"
    ]

    for column in categorical_columns:

        percentages = (
            df[column]
            .value_counts(
                normalize=True,
                dropna=True
            ) * 100
        )

        dominant = percentages[
            percentages >= threshold_percentage
        ]

        dominant_categories[column] = {

            str(category): round(
                float(percentage),
                2
            )

            for category, percentage
            in dominant.items()

        }

    return dominant_categories

dominant_categories = detect_dominant_categories(
    df,
    threshold_percentage=70.0
)

dominant_categories

def calculate_categorical_entropy(series):

    probabilities = (
        series
        .dropna()
        .value_counts(
            normalize=True
        )
    )

    entropy = -np.sum(
        probabilities *
        np.log2(probabilities)
    )

    return round(float(entropy), 4)

def calculate_normalized_entropy(series):

    clean_series = series.dropna()

    number_of_categories = (
        clean_series.nunique()
    )

    if number_of_categories <= 1:
        return 0.0

    entropy = calculate_categorical_entropy(
        clean_series
    )

    maximum_entropy = np.log2(
        number_of_categories
    )

    normalized_entropy = (
        entropy / maximum_entropy
    )

    return round(
        float(normalized_entropy),
        4
    )

categorical_stats_df[
    "Entropy"
] = categorical_stats_df[
    "Column"
].apply(
    lambda column:
    calculate_categorical_entropy(
        df[column]
    )
)

categorical_stats_df[
    "Normalized Entropy"
] = categorical_stats_df[
    "Column"
].apply(
    lambda column:
    calculate_normalized_entropy(
        df[column]
    )
)

display(categorical_stats_df)

def interpret_entropy(value):

    if value < 0.25:
        return "Highly Concentrated"

    elif value < 0.50:
        return "Moderately Concentrated"

    elif value < 0.75:
        return "Moderately Balanced"

    else:
        return "Highly Balanced"

categorical_stats_df[
    "Distribution"
] = categorical_stats_df[
    "Normalized Entropy"
].apply(
    interpret_entropy
)

def plot_categorical_distribution(
    df,
    column
):

    counts = (
        df[column]
        .value_counts(dropna=False)
    )

    plt.figure(figsize=(9, 5))

    plt.bar(
        counts.index.astype(str),
        counts.values
    )

    plt.xlabel(column)

    plt.ylabel("Count")

    plt.title(
        f"Category Distribution: {column}"
    )

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.show()

plot_categorical_distribution(
    df,
    "status"
)

plot_categorical_distribution(
    df,
    "reason_for_visit"
)

categorical_stats_df.to_csv(
    "reports/categorical_statistics.csv",
    index=False
)

print(
    "Categorical statistics saved successfully."
)

dataset_report["statistics"]["categorical"] = {

    "summary":
        categorical_stats_df.to_dict(
            orient="records"
        ),

    "frequency":
        categorical_frequency_report,

    "rare_categories":
        rare_categories,

    "dominant_categories":
        dominant_categories
}

print(
    json.dumps(
        dataset_report[
            "statistics"
        ]["categorical"],
        indent=4,
        default=str
    )
)

# ============================================================
# Date & Time Analysis Engine
# ============================================================

def analyze_datetime_columns(df):
    """
    Automatically detects date and time columns and
    generates temporal statistics.

    The original dataframe is not modified.
    """

    results = {
        "date_columns": {},
        "time_columns": {}
    }

    for column in df.columns:

        series = df[column]

        # ----------------------------------------------------
        # DATE DETECTION
        # ----------------------------------------------------

        parsed_dates = pd.to_datetime(
            series,
            errors="coerce"
        )

        date_success_rate = parsed_dates.notna().mean()

        if date_success_rate >= 0.80:

            valid_dates = parsed_dates.dropna()

            if not valid_dates.empty:

                results["date_columns"][column] = {

                    "valid_values": int(
                        valid_dates.count()
                    ),

                    "invalid_values": int(
                        parsed_dates.isna().sum()
                    ),

                    "valid_percentage": round(
                        date_success_rate * 100,
                        2
                    ),

                    "minimum_date": str(
                        valid_dates.min().date()
                    ),

                    "maximum_date": str(
                        valid_dates.max().date()
                    ),

                    "unique_dates": int(
                        valid_dates.dt.date.nunique()
                    )
                }

                continue

        # ----------------------------------------------------
        # TIME DETECTION
        # ----------------------------------------------------

        parsed_times = pd.to_datetime(
            series.astype(str),
            format="%H:%M:%S",
            errors="coerce"
        )

        time_success_rate = parsed_times.notna().mean()

        if time_success_rate >= 0.80:

            valid_times = parsed_times.dropna()

            if not valid_times.empty:

                results["time_columns"][column] = {

                    "valid_values": int(
                        valid_times.count()
                    ),

                    "invalid_values": int(
                        parsed_times.isna().sum()
                    ),

                    "valid_percentage": round(
                        time_success_rate * 100,
                        2
                    ),

                    "earliest_time": str(
                        valid_times.dt.time.min()
                    ),

                    "latest_time": str(
                        valid_times.dt.time.max()
                    )
                }

    return results

datetime_report = analyze_datetime_columns(df)

print("Date Columns:")
print(
    json.dumps(
        datetime_report["date_columns"],
        indent=4
    )
)

print("\nTime Columns:")
print(
    json.dumps(
        datetime_report["time_columns"],
        indent=4
    )
)

appointment_dates = pd.to_datetime(
    df["appointment_date"],
    errors="coerce"
)

print(
    "Valid dates:",
    appointment_dates.notna().sum()
)

print(
    "Invalid dates:",
    appointment_dates.isna().sum()
)

date_features = pd.DataFrame(index=df.index)

date_features["date"] = appointment_dates

date_features["year"] = (
    appointment_dates.dt.year
)

date_features["month"] = (
    appointment_dates.dt.month
)

date_features["month_name"] = (
    appointment_dates.dt.month_name()
)

date_features["day"] = (
    appointment_dates.dt.day
)

date_features["weekday"] = (
    appointment_dates.dt.day_name()
)

date_features["day_of_week"] = (
    appointment_dates.dt.dayofweek
)

date_features["week_of_year"] = (
    appointment_dates.dt.isocalendar().week
)

date_features["quarter"] = (
    appointment_dates.dt.quarter
)

date_features["is_weekend"] = (
    appointment_dates.dt.dayofweek >= 5
)

display(date_features.head())

valid_dates = appointment_dates.dropna()

date_statistics = {

    "total_records": int(len(df)),

    "valid_dates": int(
        valid_dates.count()
    ),

    "invalid_dates": int(
        appointment_dates.isna().sum()
    ),

    "unique_dates": int(
        valid_dates.dt.date.nunique()
    ),

    "earliest_date": str(
        valid_dates.min().date()
    )
    if not valid_dates.empty else None,

    "latest_date": str(
        valid_dates.max().date()
    )
    if not valid_dates.empty else None,

    "weekend_appointments": int(
        (valid_dates.dt.dayofweek >= 5).sum()
    ),

    "weekday_appointments": int(
        (valid_dates.dt.dayofweek < 5).sum()
    )
}

date_statistics

monthly_appointments = (
    appointment_dates
    .dropna()
    .dt.to_period("M")
    .value_counts()
    .sort_index()
)

monthly_appointments

weekday_distribution = (
    appointment_dates
    .dropna()
    .dt.day_name()
    .value_counts()
)

weekday_distribution

weekday_order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

weekday_counts = (
    appointment_dates
    .dropna()
    .dt.day_name()
    .value_counts()
    .reindex(
        weekday_order,
        fill_value=0
    )
)

plt.figure(figsize=(10, 5))

plt.bar(
    weekday_counts.index,
    weekday_counts.values
)

plt.xlabel("Day")

plt.ylabel("Number of Appointments")

plt.title(
    "Appointments by Day of Week"
)

plt.xticks(rotation=30)

plt.tight_layout()

plt.show()

appointment_times = pd.to_datetime(
    df["appointment_time"].astype(str),
    format="%H:%M:%S",
    errors="coerce"
)

print(
    "Valid times:",
    appointment_times.notna().sum()
)

print(
    "Invalid times:",
    appointment_times.isna().sum()
)

time_features = pd.DataFrame(index=df.index)

time_features["time"] = (
    appointment_times.dt.time
)

time_features["hour"] = (
    appointment_times.dt.hour
)

time_features["minute"] = (
    appointment_times.dt.minute
)

time_features["second"] = (
    appointment_times.dt.second
)

def classify_time_of_day(hour):

    if pd.isna(hour):
        return "Unknown"

    if hour < 6:
        return "Early Morning"

    elif hour < 12:
        return "Morning"

    elif hour < 17:
        return "Afternoon"

    elif hour < 21:
        return "Evening"

    else:
        return "Night"

time_features["time_of_day"] = (
    time_features["hour"]
    .apply(classify_time_of_day)
)

display(time_features.head())

hour_distribution = (
    appointment_times
    .dropna()
    .dt.hour
    .value_counts()
    .sort_index()
)

hour_distribution

time_of_day_distribution = (
    time_features[
        "time_of_day"
    ]
    .value_counts()
)

time_of_day_distribution

plt.figure(figsize=(10, 5))

plt.bar(
    hour_distribution.index,
    hour_distribution.values
)

plt.xlabel("Hour")

plt.ylabel("Number of Appointments")

plt.title(
    "Appointments by Hour"
)

plt.xticks(
    range(
        int(hour_distribution.index.min()),
        int(hour_distribution.index.max()) + 1
    )
)

plt.tight_layout()

plt.show()

combined_datetime = pd.to_datetime(
    df["appointment_date"].astype(str)
    + " "
    + df["appointment_time"].astype(str),
    errors="coerce"
)

print(
    combined_datetime.head()
)

valid_timestamps = (
    combined_datetime.dropna()
)

timestamp_statistics = {

    "valid_timestamps": int(
        valid_timestamps.count()
    ),

    "invalid_timestamps": int(
        combined_datetime.isna().sum()
    ),

    "earliest_appointment": str(
        valid_timestamps.min()
    )
    if not valid_timestamps.empty else None,

    "latest_appointment": str(
        valid_timestamps.max()
    )
    if not valid_timestamps.empty else None
}

timestamp_statistics

datetime_report["date_statistics"] = (
    date_statistics
)

datetime_report["monthly_distribution"] = {
    str(k): int(v)
    for k, v in monthly_appointments.items()
}

datetime_report["weekday_distribution"] = {
    str(k): int(v)
    for k, v in weekday_distribution.items()
}

datetime_report["time_statistics"] = {

    "valid_times": int(
        appointment_times.notna().sum()
    ),

    "invalid_times": int(
        appointment_times.isna().sum()
    ),

    "hour_distribution": {
        str(k): int(v)
        for k, v in hour_distribution.items()
    },

    "time_of_day_distribution": {
        str(k): int(v)
        for k, v in time_of_day_distribution.items()
    }
}

datetime_report["timestamp_statistics"] = (
    timestamp_statistics
)

dataset_report["datetime"] = datetime_report

with open(
    "reports/datetime_analysis.json",
    "w"
) as file:

    json.dump(
        datetime_report,
        file,
        indent=4,
        default=str
    )

print(
    "Date/time analysis saved successfully."
)

date_features.to_csv(
    "reports/date_features.csv",
    index=False
)

time_features.to_csv(
    "reports/time_features.csv",
    index=False
)

print(
    "Date and time feature reports saved."
)

!pip install scipy scikit-learn

from scipy.stats import chi2_contingency
from sklearn.feature_selection import f_classif

# ============================================================
# Numerical Correlation Analysis
# ============================================================

def analyze_numerical_correlations(df):
    """
    Calculate Pearson and Spearman correlations
    between numerical columns.
    """

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    print("Numerical columns detected:")
    print(numerical_columns)

    if len(numerical_columns) < 2:

        print(
            "Fewer than 2 numerical columns detected."
        )

        return {
            "pearson": pd.DataFrame(),
            "spearman": pd.DataFrame()
        }

    numerical_df = df[numerical_columns]

    pearson = numerical_df.corr(
        method="pearson"
    )

    spearman = numerical_df.corr(
        method="spearman"
    )

    return {
        "pearson": pearson,
        "spearman": spearman
    }

numerical_correlations = (
    analyze_numerical_correlations(df)
)

pearson_correlation = (
    numerical_correlations["pearson"]
)

display(pearson_correlation)

def plot_correlation_heatmap(
    correlation_matrix,
    title
):

    if correlation_matrix.empty:

        print(
            "No correlation matrix available."
        )

        return

    plt.figure(
        figsize=(10, 7)
    )

    sns.heatmap(
        correlation_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0
    )

    plt.title(title)

    plt.tight_layout()

    plt.show()

plot_correlation_heatmap(
    numerical_correlations["pearson"],
    "Pearson Correlation"
)

def detect_strong_correlations(
    correlation_matrix,
    threshold=0.70
):

    if correlation_matrix.empty:
        return pd.DataFrame()

    records = []

    columns = correlation_matrix.columns

    for i in range(len(columns)):

        for j in range(i + 1, len(columns)):

            column_a = columns[i]

            column_b = columns[j]

            correlation = correlation_matrix.loc[
                column_a,
                column_b
            ]

            if abs(correlation) >= threshold:

                records.append({

                    "Column 1": column_a,

                    "Column 2": column_b,

                    "Correlation": round(
                        float(correlation),
                        4
                    ),

                    "Strength": (
                        "Strong Positive"
                        if correlation > 0
                        else "Strong Negative"
                    )

                })

    return pd.DataFrame(records)

strong_numerical_relationships = (
    detect_strong_correlations(
        numerical_correlations["pearson"]
    )
)

display(
    strong_numerical_relationships
)

def cramers_v(x, y):

    contingency_table = pd.crosstab(
        x,
        y
    )

    if contingency_table.empty:
        return np.nan

    chi2, p_value, dof, expected = (
        chi2_contingency(
            contingency_table
        )
    )

    n = contingency_table.sum().sum()

    if n == 0:
        return np.nan

    phi2 = chi2 / n

    rows, columns = (
        contingency_table.shape
    )

    phi2_corrected = max(
        0,
        phi2 -
        ((columns - 1) *
         (rows - 1)) /
        (n - 1)
    )

    rows_corrected = (
        rows -
        ((rows - 1) ** 2) /
        (n - 1)
    )

    columns_corrected = (
        columns -
        ((columns - 1) ** 2) /
        (n - 1)
    )

    denominator = min(
        columns_corrected - 1,
        rows_corrected - 1
    )

    if denominator <= 0:
        return 0.0

    return np.sqrt(
        phi2_corrected /
        denominator
    )

def analyze_categorical_relationships(df):

    categorical_columns = [
        column
        for column in df.columns
        if (
            df[column].dtype == "object"
            or
            pd.api.types.is_categorical_dtype(
                df[column]
            )
        )
    ]

    records = []

    for i in range(
        len(categorical_columns)
    ):

        for j in range(
            i + 1,
            len(categorical_columns)
        ):

            column_a = (
                categorical_columns[i]
            )

            column_b = (
                categorical_columns[j]
            )

            valid_data = df[
                [column_a, column_b]
            ].dropna()

            if valid_data.empty:
                continue

            association = cramers_v(
                valid_data[column_a],
                valid_data[column_b]
            )

            if pd.isna(association):
                continue

            records.append({

                "Column 1": column_a,

                "Column 2": column_b,

                "Cramers V": round(
                    float(association),
                    4
                )

            })

    return pd.DataFrame(records)

categorical_relationships = (
    analyze_categorical_relationships(df)
)

display(
    categorical_relationships
)

def interpret_cramers_v(value):

    if pd.isna(value):
        return "Unknown"

    if value < 0.10:
        return "Very Weak"

    elif value < 0.20:
        return "Weak"

    elif value < 0.40:
        return "Moderate"

    elif value < 0.60:
        return "Strong"

    else:
        return "Very Strong"

if not categorical_relationships.empty:

    categorical_relationships[
        "Relationship Strength"
    ] = (
        categorical_relationships[
            "Cramers V"
        ]
        .apply(interpret_cramers_v)
    )

display(
    categorical_relationships
)

def create_categorical_relationship_matrix(
    df
):

    categorical_columns = [
        column
        for column in df.columns
        if df[column].dtype == "object"
    ]

    if len(categorical_columns) < 2:

        return pd.DataFrame()

    matrix = pd.DataFrame(
        np.eye(
            len(categorical_columns)
        ),
        index=categorical_columns,
        columns=categorical_columns
    )

    for i in range(
        len(categorical_columns)
    ):

        for j in range(
            i + 1,
            len(categorical_columns)
        ):

            column_a = (
                categorical_columns[i]
            )

            column_b = (
                categorical_columns[j]
            )

            value = cramers_v(
                df[column_a],
                df[column_b]
            )

            matrix.loc[
                column_a,
                column_b
            ] = value

            matrix.loc[
                column_b,
                column_a
            ] = value

    return matrix

categorical_matrix = (
    create_categorical_relationship_matrix(df)
)

display(
    categorical_matrix
)

if not categorical_matrix.empty:

    plt.figure(
        figsize=(9, 7)
    )

    sns.heatmap(
        categorical_matrix,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    plt.title(
        "Categorical Relationship Matrix - Cramér's V"
    )

    plt.tight_layout()

    plt.show()

relationship_df = df.copy()

relationship_df["parsed_date"] = pd.to_datetime(
    relationship_df["appointment_date"],
    errors="coerce"
)

relationship_df["weekday"] = (
    relationship_df["parsed_date"]
    .dt.day_name()
)

relationship_df["parsed_time"] = pd.to_datetime(
    relationship_df["appointment_time"].astype(str),
    format="%H:%M:%S",
    errors="coerce"
)

relationship_df["hour"] = (
    relationship_df["parsed_time"].dt.hour
)

weekday_status_table = pd.crosstab(
    relationship_df["weekday"],
    relationship_df["status"],
    normalize="index"
) * 100

display(
    weekday_status_table.round(2)
)

hour_status_table = pd.crosstab(
    relationship_df["hour"],
    relationship_df["status"],
    normalize="index"
) * 100

display(
    hour_status_table.round(2)
)

if not strong_numerical_relationships.empty:

    strong_numerical_relationships.to_csv(
        "reports/strong_numerical_relationships.csv",
        index=False
    )

categorical_relationships.to_csv(
    "reports/categorical_relationships.csv",
    index=False
)

categorical_matrix.to_csv(
    "reports/categorical_relationship_matrix.csv"
)

weekday_status_table.to_csv(
    "reports/weekday_status_relationship.csv"
)

hour_status_table.to_csv(
    "reports/hour_status_relationship.csv"
)

print(
    "Relationship reports saved successfully."
)

dataset_report["correlation"] = {

    "numerical": {

        "pearson":
            numerical_correlations[
                "pearson"
            ].to_dict(),

        "spearman":
            numerical_correlations[
                "spearman"
            ].to_dict()

    },

    "strong_numerical_relationships":
        strong_numerical_relationships.to_dict(
            orient="records"
        ),

    "categorical_relationships":
        categorical_relationships.to_dict(
            orient="records"
        ),

    "categorical_matrix":
        categorical_matrix.to_dict(),

    "weekday_status":
        weekday_status_table.to_dict(),

    "hour_status":
        hour_status_table.to_dict()
}

print(
    json.dumps(
        dataset_report["correlation"],
        indent=4,
        default=str
    )[:5000]
)

# ============================================================
# IQR Outlier Detection
# ============================================================

def detect_iqr_outliers(df):
    """
    Detect numerical outliers using the IQR method.

    Returns:
        DataFrame containing outlier statistics
        for each numerical column.
    """

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    if len(numerical_columns) == 0:

        print("No numerical columns detected.")
        print("IQR outlier analysis skipped.")

        return pd.DataFrame()

    records = []

    for column in numerical_columns:

        series = pd.to_numeric(
            df[column],
            errors="coerce"
        ).dropna()

        if series.empty:
            continue

        q1 = series.quantile(0.25)

        q3 = series.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr

        upper_bound = q3 + 1.5 * iqr

        outlier_mask = (
            (series < lower_bound) |
            (series > upper_bound)
        )

        outlier_count = int(
            outlier_mask.sum()
        )

        total_count = len(series)

        outlier_percentage = round(
            (outlier_count / total_count) * 100,
            2
        )

        records.append({

            "Column": column,

            "Q1": round(float(q1), 4),

            "Q3": round(float(q3), 4),

            "IQR": round(float(iqr), 4),

            "Lower Bound": round(
                float(lower_bound),
                4
            ),

            "Upper Bound": round(
                float(upper_bound),
                4
            ),

            "Outlier Count": outlier_count,

            "Outlier Percentage":
                outlier_percentage

        })

    return pd.DataFrame(records)

iqr_outlier_df = detect_iqr_outliers(df)

display(iqr_outlier_df)

# ============================================================
# Z-Score Outlier Detection
# ============================================================

def detect_zscore_outliers(
    df,
    threshold=3
):
    """
    Detect numerical outliers using Z-score.

    Default threshold = 3.
    """

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    if len(numerical_columns) == 0:

        print("No numerical columns detected.")
        print("Z-score outlier analysis skipped.")

        return pd.DataFrame()

    records = []

    for column in numerical_columns:

        series = pd.to_numeric(
            df[column],
            errors="coerce"
        ).dropna()

        if series.empty:
            continue

        # If all values are identical,
        # standard deviation is zero.
        if series.std() == 0:

            records.append({

                "Column": column,

                "Threshold": threshold,

                "Outlier Count": 0,

                "Outlier Percentage": 0.0

            })

            continue

        z_scores = np.abs(
            stats.zscore(series)
        )

        outlier_mask = (
            z_scores > threshold
        )

        outlier_count = int(
            outlier_mask.sum()
        )

        outlier_percentage = round(
            (
                outlier_count /
                len(series)
            ) * 100,
            2
        )

        records.append({

            "Column": column,

            "Threshold": threshold,

            "Outlier Count":
                outlier_count,

            "Outlier Percentage":
                outlier_percentage

        })

    return pd.DataFrame(records)

zscore_outlier_df = detect_zscore_outliers(
    df,
    threshold=3
)

display(zscore_outlier_df)

def get_iqr_outlier_values(df):

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    if len(numerical_columns) == 0:

        return {}

    outlier_values = {}

    for column in numerical_columns:

        series = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        valid_series = series.dropna()

        if valid_series.empty:
            continue

        q1 = valid_series.quantile(0.25)

        q3 = valid_series.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr

        upper_bound = q3 + 1.5 * iqr

        mask = (
            (series < lower_bound) |
            (series > upper_bound)
        )

        values = series[mask].dropna()

        outlier_values[column] = (
            values.tolist()
        )

    return outlier_values

iqr_outlier_values = (
    get_iqr_outlier_values(df)
)

iqr_outlier_values

def create_outlier_summary(
    iqr_df,
    zscore_df
):

    summary = {

        "iqr_columns_analyzed": int(
            len(iqr_df)
        ),

        "zscore_columns_analyzed": int(
            len(zscore_df)
        ),

        "iqr_total_outliers": 0,

        "zscore_total_outliers": 0

    }

    if not iqr_df.empty:

        summary[
            "iqr_total_outliers"
        ] = int(
            iqr_df[
                "Outlier Count"
            ].sum()
        )

    if not zscore_df.empty:

        summary[
            "zscore_total_outliers"
        ] = int(
            zscore_df[
                "Outlier Count"
            ].sum()
        )

    return summary

outlier_summary = create_outlier_summary(
    iqr_outlier_df,
    zscore_outlier_df
)

print(
    json.dumps(
        outlier_summary,
        indent=4
    )
)

def plot_outlier_boxplots(df):

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    if len(numerical_columns) == 0:

        print(
            "No numerical columns available "
            "for boxplot analysis."
        )

        return

    for column in numerical_columns:

        series = pd.to_numeric(
            df[column],
            errors="coerce"
        ).dropna()

        if series.empty:
            continue

        plt.figure(
            figsize=(10, 4)
        )

        plt.boxplot(
            series,
            vert=False
        )

        plt.xlabel(column)

        plt.title(
            f"Outlier Analysis - {column}"
        )

        plt.tight_layout()

        plt.show()

plot_outlier_boxplots(df)

iqr_outlier_df.to_csv(
    "reports/iqr_outlier_analysis.csv",
    index=False
)

zscore_outlier_df.to_csv(
    "reports/zscore_outlier_analysis.csv",
    index=False
)

with open(
    "reports/outlier_summary.json",
    "w"
) as file:

    json.dump(
        outlier_summary,
        file,
        indent=4
    )

print(
    "Outlier reports saved successfully."
)

dataset_report["outliers"] = {

    "summary":
        outlier_summary,

    "iqr":
        iqr_outlier_df.to_dict(
            orient="records"
        ),

    "zscore":
        zscore_outlier_df.to_dict(
            orient="records"
        ),

    "iqr_values":
        iqr_outlier_values

}

print(
    json.dumps(
        dataset_report["outliers"],
        indent=4,
        default=str
    )
)

# ============================================================
# Distribution Analysis Engine
# ============================================================

def analyze_numerical_distributions(df):
    """
    Analyze distributions of numerical columns.
    """

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    if len(numerical_columns) == 0:

        print("No numerical columns detected.")
        print("Numerical distribution analysis skipped.")

        return pd.DataFrame()

    records = []

    for column in numerical_columns:

        series = pd.to_numeric(
            df[column],
            errors="coerce"
        ).dropna()

        if series.empty:
            continue

        mean_value = series.mean()
        median_value = series.median()

        std_value = series.std()

        skewness = series.skew()

        kurtosis = series.kurtosis()

        # Mean-median difference
        if mean_value != 0:

            mean_median_difference = (
                abs(mean_value - median_value)
                / abs(mean_value)
            ) * 100

        else:

            mean_median_difference = np.nan

        # Distribution interpretation
        if abs(skewness) < 0.5:

            distribution_shape = (
                "Approximately Symmetric"
            )

        elif skewness >= 0.5:

            distribution_shape = (
                "Right Skewed"
            )

        else:

            distribution_shape = (
                "Left Skewed"
            )

        records.append({

            "Column": column,

            "Count": int(series.count()),

            "Mean": round(
                float(mean_value),
                4
            ),

            "Median": round(
                float(median_value),
                4
            ),

            "Std Dev": round(
                float(std_value),
                4
            ),

            "Skewness": round(
                float(skewness),
                4
            ),

            "Kurtosis": round(
                float(kurtosis),
                4
            ),

            "Mean-Median Difference %":
                round(
                    float(mean_median_difference),
                    4
                )
                if not pd.isna(
                    mean_median_difference
                )
                else np.nan,

            "Distribution Shape":
                distribution_shape

        })

    return pd.DataFrame(records)

numerical_distribution_df = (
    analyze_numerical_distributions(df)
)

display(
    numerical_distribution_df
)

def analyze_categorical_distributions(df):

    categorical_columns = [
        column
        for column in df.columns
        if (
            df[column].dtype == "object"
            or
            pd.api.types.is_categorical_dtype(
                df[column]
            )
        )
    ]

    if len(categorical_columns) == 0:

        print(
            "No categorical columns detected."
        )

        return pd.DataFrame()

    records = []

    for column in categorical_columns:

        series = df[column].dropna()

        if series.empty:
            continue

        frequencies = (
            series.value_counts()
        )

        percentages = (
            series.value_counts(
                normalize=True
            ) * 100
        )

        number_of_categories = (
            len(frequencies)
        )

        most_frequent_percentage = (
            percentages.iloc[0]
        )

        # Percentage of categories
        # required to cover 80% of records
        cumulative_percentage = (
            percentages
            .cumsum()
        )

        categories_for_80_percent = (
            (
                cumulative_percentage <= 80
            ).sum()
            + 1
        )

        # Top category concentration
        top_3_percentage = (
            percentages
            .head(3)
            .sum()
        )

        records.append({

            "Column": column,

            "Number of Categories":
                int(number_of_categories),

            "Most Frequent Category":
                str(frequencies.index[0]),

            "Most Frequent Percentage":
                round(
                    float(
                        most_frequent_percentage
                    ),
                    2
                ),

            "Top 3 Concentration %":
                round(
                    float(top_3_percentage),
                    2
                ),

            "Categories for 80%":
                int(
                    min(
                        categories_for_80_percent,
                        number_of_categories
                    )
                )

        })

    return pd.DataFrame(records)

categorical_distribution_df = (
    analyze_categorical_distributions(df)
)

display(
    categorical_distribution_df
)

def detailed_category_distribution(df):

    report = {}

    categorical_columns = [
        column
        for column in df.columns
        if df[column].dtype == "object"
    ]

    for column in categorical_columns:

        counts = (
            df[column]
            .value_counts(
                dropna=False
            )
        )

        percentages = (
            df[column]
            .value_counts(
                normalize=True,
                dropna=False
            ) * 100
        )

        records = []

        for category in counts.index:

            if pd.isna(category):

                category_name = "MISSING"

            else:

                category_name = str(
                    category
                )

            records.append({

                "Category":
                    category_name,

                "Count":
                    int(
                        counts.loc[category]
                    ),

                "Percentage":
                    round(
                        float(
                            percentages.loc[
                                category
                            ]
                        ),
                        2
                    )

            })

        report[column] = records

    return report

detailed_distribution = (
    detailed_category_distribution(df)
)

display(
    pd.DataFrame(
        detailed_distribution["status"]
    )
)

def calculate_distribution_concentration(df):

    records = []

    categorical_columns = [
        column
        for column in df.columns
        if df[column].dtype == "object"
    ]

    for column in categorical_columns:

        percentages = (
            df[column]
            .dropna()
            .value_counts(
                normalize=True
            ) * 100
        )

        if percentages.empty:
            continue

        top_category = (
            percentages.iloc[0]
        )

        top_two = (
            percentages
            .head(2)
            .sum()
        )

        top_three = (
            percentages
            .head(3)
            .sum()
        )

        records.append({

            "Column": column,

            "Top Category %":
                round(
                    float(top_category),
                    2
                ),

            "Top 2 Categories %":
                round(
                    float(top_two),
                    2
                ),

            "Top 3 Categories %":
                round(
                    float(top_three),
                    2
                )

        })

    return pd.DataFrame(records)

concentration_df = (
    calculate_distribution_concentration(df)
)

display(
    concentration_df
)

def plot_all_categorical_distributions(df):

    categorical_columns = [
        column
        for column in df.columns
        if df[column].dtype == "object"
    ]

    for column in categorical_columns:

        counts = (
            df[column]
            .value_counts(
                dropna=False
            )
        )

        plt.figure(
            figsize=(10, 5)
        )

        plt.bar(
            counts.index.astype(str),
            counts.values
        )

        plt.xlabel(column)

        plt.ylabel("Count")

        plt.title(
            f"Distribution of {column}"
        )

        plt.xticks(
            rotation=45,
            ha="right"
        )

        plt.tight_layout()

        plt.show()

plot_all_categorical_distributions(df)

def plot_numerical_distributions(df):

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    if len(numerical_columns) == 0:

        print(
            "No numerical columns available."
        )

        return

    for column in numerical_columns:

        series = pd.to_numeric(
            df[column],
            errors="coerce"
        ).dropna()

        if series.empty:
            continue

        plt.figure(
            figsize=(10, 5)
        )

        plt.hist(
            series,
            bins=30
        )

        plt.xlabel(column)

        plt.ylabel("Frequency")

        plt.title(
            f"Numerical Distribution - {column}"
        )

        plt.tight_layout()

        plt.show()

plot_numerical_distributions(df)

numerical_distribution_df.to_csv(
    "reports/numerical_distribution_analysis.csv",
    index=False
)

categorical_distribution_df.to_csv(
    "reports/categorical_distribution_analysis.csv",
    index=False
)

concentration_df.to_csv(
    "reports/distribution_concentration.csv",
    index=False
)

with open(
    "reports/detailed_distribution.json",
    "w"
) as file:

    json.dump(
        detailed_distribution,
        file,
        indent=4,
        default=str
    )

print(
    "Distribution reports saved successfully."
)

dataset_report["distribution"] = {

    "numerical":
        numerical_distribution_df.to_dict(
            orient="records"
        ),

    "categorical":
        categorical_distribution_df.to_dict(
            orient="records"
        ),

    "concentration":
        concentration_df.to_dict(
            orient="records"
        ),

    "detailed":
        detailed_distribution

}

print(
    json.dumps(
        dataset_report["distribution"],
        indent=4,
        default=str
    )[:5000]
)

# ============================================================
# Data Quality Score Engine
# ============================================================

def calculate_completeness_score(df):
    """
    Completeness score:
    100 = no missing values
    0   = every value is missing
    """

    total_cells = df.shape[0] * df.shape[1]

    if total_cells == 0:
        return 0.0

    missing_cells = int(
        df.isnull().sum().sum()
    )

    completeness = (
        1 - (missing_cells / total_cells)
    ) * 100

    return round(
        max(0, min(100, completeness)),
        2
    )

def calculate_uniqueness_score(df):
    """
    100 = no duplicate rows
    0   = all rows are duplicates
    """

    total_rows = len(df)

    if total_rows == 0:
        return 0.0

    duplicate_rows = int(
        df.duplicated().sum()
    )

    uniqueness = (
        1 - duplicate_rows / total_rows
    ) * 100

    return round(
        max(0, min(100, uniqueness)),
        2
    )

def calculate_datetime_validity_score(df):
    """
    Measures validity of columns that look like
    dates or times.

    If there are no detectable date/time columns,
    returns 100 because there is nothing invalid to penalize.
    """

    scores = []

    for column in df.columns:

        series = df[column]

        # ----------------------------------------
        # Date check
        # ----------------------------------------

        parsed_date = pd.to_datetime(
            series,
            errors="coerce"
        )

        date_rate = parsed_date.notna().mean()

        if date_rate >= 0.80:

            scores.append(
                date_rate * 100
            )

            continue

        # ----------------------------------------
        # Time check
        # ----------------------------------------

        parsed_time = pd.to_datetime(
            series.astype(str),
            format="%H:%M:%S",
            errors="coerce"
        )

        time_rate = parsed_time.notna().mean()

        if time_rate >= 0.80:

            scores.append(
                time_rate * 100
            )

    if not scores:
        return 100.0

    return round(
        float(np.mean(scores)),
        2
    )

def calculate_column_quality_score(df):
    """
    Penalizes completely empty and constant columns.
    """

    total_columns = len(df.columns)

    if total_columns == 0:
        return 0.0

    problematic_columns = 0

    for column in df.columns:

        # Completely empty
        if df[column].isnull().all():

            problematic_columns += 1

            continue

        # Constant
        if df[column].nunique(
            dropna=False
        ) <= 1:

            problematic_columns += 1

    score = (
        1 -
        problematic_columns / total_columns
    ) * 100

    return round(
        max(0, min(100, score)),
        2
    )

def calculate_categorical_consistency_score(df):
    """
    Detects potentially inconsistent categorical values
    caused by differences in case or surrounding whitespace.
    """

    categorical_columns = [
        column
        for column in df.columns
        if df[column].dtype == "object"
    ]

    if not categorical_columns:

        return 100.0

    column_scores = []

    for column in categorical_columns:

        series = df[column].dropna()

        if series.empty:

            continue

        original_unique = (
            series.astype(str).nunique()
        )

        normalized_unique = (
            series
            .astype(str)
            .str.strip()
            .str.lower()
            .nunique()
        )

        if original_unique == 0:

            continue

        consistency = (
            normalized_unique /
            original_unique
        ) * 100

        # If normalization reduces the number
        # of categories, there are possible
        # inconsistencies.
        score = (
            normalized_unique /
            original_unique
        ) * 100

        column_scores.append(
            min(100, score)
        )

    if not column_scores:

        return 100.0

    return round(
        float(np.mean(column_scores)),
        2
    )

def find_inconsistent_categories(df):

    inconsistencies = []

    categorical_columns = [
        column
        for column in df.columns
        if df[column].dtype == "object"
    ]

    for column in categorical_columns:

        series = df[column].dropna()

        if series.empty:
            continue

        grouped = {}

        for value in series.astype(str).unique():

            normalized = (
                value.strip().lower()
            )

            grouped.setdefault(
                normalized,
                []
            ).append(value)

        for normalized, values in grouped.items():

            unique_variants = list(
                set(values)
            )

            if len(unique_variants) > 1:

                inconsistencies.append({

                    "Column": column,

                    "Normalized Value":
                        normalized,

                    "Variants":
                        unique_variants,

                    "Variant Count":
                        len(unique_variants)

                })

    return pd.DataFrame(
        inconsistencies
    )

inconsistent_categories_df = (
    find_inconsistent_categories(df)
)

display(
    inconsistent_categories_df
)

completeness_score = (
    calculate_completeness_score(df)
)

uniqueness_score = (
    calculate_uniqueness_score(df)
)

datetime_validity_score = (
    calculate_datetime_validity_score(df)
)

column_quality_score = (
    calculate_column_quality_score(df)
)

categorical_consistency_score = (
    calculate_categorical_consistency_score(df)
)

print(
    "Completeness:",
    completeness_score
)

print(
    "Uniqueness:",
    uniqueness_score
)

print(
    "Date/Time Validity:",
    datetime_validity_score
)

print(
    "Column Quality:",
    column_quality_score
)

print(
    "Categorical Consistency:",
    categorical_consistency_score
)

QUALITY_WEIGHTS = {

    "completeness": 0.30,

    "uniqueness": 0.20,

    "datetime_validity": 0.15,

    "column_quality": 0.15,

    "categorical_consistency": 0.20

}

overall_quality_score = (

    completeness_score *
    QUALITY_WEIGHTS["completeness"]

    +

    uniqueness_score *
    QUALITY_WEIGHTS["uniqueness"]

    +

    datetime_validity_score *
    QUALITY_WEIGHTS["datetime_validity"]

    +

    column_quality_score *
    QUALITY_WEIGHTS["column_quality"]

    +

    categorical_consistency_score *
    QUALITY_WEIGHTS["categorical_consistency"]

)

overall_quality_score = round(
    overall_quality_score,
    2
)

print(
    "Overall Data Quality Score:",
    overall_quality_score
)

def get_quality_grade(score):

    if score >= 90:
        return "Excellent"

    elif score >= 75:
        return "Good"

    elif score >= 60:
        return "Fair"

    elif score >= 40:
        return "Poor"

    else:
        return "Critical"

quality_grade = get_quality_grade(
    overall_quality_score
)

print(
    "Quality Grade:",
    quality_grade
)

quality_report = {

    "overall_score":
        overall_quality_score,

    "grade":
        quality_grade,

    "component_scores": {

        "completeness":
            completeness_score,

        "uniqueness":
            uniqueness_score,

        "datetime_validity":
            datetime_validity_score,

        "column_quality":
            column_quality_score,

        "categorical_consistency":
            categorical_consistency_score

    },

    "weights":
        QUALITY_WEIGHTS

}

print(
    json.dumps(
        quality_report,
        indent=4
    )
)

quality_components = {

    "Completeness":
        completeness_score,

    "Uniqueness":
        uniqueness_score,

    "Date/Time Validity":
        datetime_validity_score,

    "Column Quality":
        column_quality_score,

    "Categorical Consistency":
        categorical_consistency_score

}

plt.figure(
    figsize=(10, 5)
)

plt.bar(
    quality_components.keys(),
    quality_components.values()
)

plt.ylim(
    0,
    100
)

plt.ylabel(
    "Score"
)

plt.title(
    "Dataset Quality Components"
)

plt.xticks(
    rotation=25
)

plt.tight_layout()

plt.show()

with open(
    "reports/data_quality_report.json",
    "w"
) as file:

    json.dump(
        quality_report,
        file,
        indent=4
    )

inconsistent_categories_df.to_csv(
    "reports/inconsistent_categories.csv",
    index=False
)

print(
    "Data quality reports saved successfully."
)

dataset_report["quality"] = {

    "overall_score":
        overall_quality_score,

    "grade":
        quality_grade,

    "component_scores":
        quality_report[
            "component_scores"
        ],

    "weights":
        QUALITY_WEIGHTS,

    "inconsistent_categories":
        inconsistent_categories_df.to_dict(
            orient="records"
        )

}

print(
    json.dumps(
        dataset_report["quality"],
        indent=4,
        default=str
    )
)

!pip install -q ydata-profiling

from ydata_profiling import ProfileReport

# ============================================================
# Automated Dataset Profile Report
# ============================================================

PROFILE_OUTPUT = "profile/dataset_profile.html"

profile = ProfileReport(
    df,
    title="Aventra Shield - Dataset Understanding Report",
    explorative=True,
    minimal=True
)

profile.to_file(
    PROFILE_OUTPUT
)

print(
    f"Profile report generated successfully:\n{PROFILE_OUTPUT}"
)

import os

if os.path.exists(PROFILE_OUTPUT):

    file_size = os.path.getsize(
        PROFILE_OUTPUT
    )

    print("Profile report exists.")
    print(
        f"Size: {file_size / 1024:.2f} KB"
    )

else:

    raise FileNotFoundError(
        "Profile report was not created."
    )

# ============================================================
# Final Dataset Metadata
# ============================================================

dataset_report["metadata"]["finalized_at"] = (
    str(datetime.now())
)

dataset_report["metadata"]["dataset_shape"] = {
    "rows": int(df.shape[0]),
    "columns": int(df.shape[1])
}

dataset_report["metadata"]["column_count"] = {
    "total": int(len(df.columns)),
    "numeric": int(
        len(
            df.select_dtypes(
                include=np.number
            ).columns
        )
    ),
    "categorical": int(
        len(
            df.select_dtypes(
                include=["object", "category"]
            ).columns
        )
    )
}

dataset_report["summary"]["quality"] = {

    "overall_score": float(
        overall_quality_score
    ),

    "grade": quality_grade

}

from collections import Counter

feature_type_counts = Counter(
    feature_types.values()
)

dataset_report["summary"][
    "feature_type_counts"
] = dict(
    feature_type_counts
)

# ============================================================
# Save Complete Dataset Understanding Report
# ============================================================

FINAL_REPORT_PATH = (
    "reports/dataset_understanding_report.json"
)

with open(
    FINAL_REPORT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        dataset_report,
        file,
        indent=4,
        ensure_ascii=False,
        default=str
    )

print(
    f"Final report saved:\n{FINAL_REPORT_PATH}"
)

if not os.path.exists(
    FINAL_REPORT_PATH
):

    raise FileNotFoundError(
        "Final JSON report was not created."
    )

with open(
    FINAL_REPORT_PATH,
    "r",
    encoding="utf-8"
) as file:

    verification_report = json.load(
        file
    )

print(
    "JSON report verification successful."
)

print(
    "Top-level sections:"
)

print(
    list(
        verification_report.keys()
    )
)

# ============================================================
# Final Dataset Understanding Summary
# ============================================================

def generate_final_summary(
    df,
    feature_types,
    quality_score,
    quality_grade,
    dataset_report
):

    summary = {}

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    summary["dataset"] = {

        "rows": int(df.shape[0]),

        "columns": int(df.shape[1]),

        "memory_mb": round(
            df.memory_usage(
                deep=True
            ).sum() / (1024 ** 2),
            2
        )

    }

    # --------------------------------------------------------
    # Feature Types
    # --------------------------------------------------------

    feature_counts = Counter(
        feature_types.values()
    )

    summary["feature_types"] = dict(
        feature_counts
    )

    # --------------------------------------------------------
    # Data Quality
    # --------------------------------------------------------

    summary["quality"] = {

        "score": float(
            quality_score
        ),

        "grade": quality_grade

    }

    # --------------------------------------------------------
    # Missing Values
    # --------------------------------------------------------

    summary["missing"] = {

        "total": int(
            df.isnull().sum().sum()
        ),

        "columns_affected": int(
            (
                df.isnull().sum() > 0
            ).sum()
        )

    }

    # --------------------------------------------------------
    # Duplicates
    # --------------------------------------------------------

    summary["duplicates"] = {

        "count": int(
            df.duplicated().sum()
        ),

        "percentage": round(
            (
                df.duplicated().sum()
                /
                len(df)
            ) * 100,
            2
        )

        if len(df) > 0
        else 0

    }

    # --------------------------------------------------------
    # Identifiers
    # --------------------------------------------------------

    summary["identifiers"] = [
        column
        for column, feature_type
        in feature_types.items()
        if feature_type == "Identifier"
    ]

    # --------------------------------------------------------
    # Dates
    # --------------------------------------------------------

    summary["date_columns"] = [
        column
        for column, feature_type
        in feature_types.items()
        if feature_type == "Date"
    ]

    # --------------------------------------------------------
    # Time
    # --------------------------------------------------------

    summary["time_columns"] = [
        column
        for column, feature_type
        in feature_types.items()
        if feature_type == "Time"
    ]

    # --------------------------------------------------------
    # Numerical
    # --------------------------------------------------------

    summary["numerical_columns"] = [
        column
        for column, feature_type
        in feature_types.items()
        if feature_type in [
            "Continuous Numeric",
            "Discrete Numeric"
        ]
    ]

    # --------------------------------------------------------
    # Categorical
    # --------------------------------------------------------

    summary["categorical_columns"] = [
        column
        for column, feature_type
        in feature_types.items()
        if feature_type == "Categorical"
    ]

    return summary

final_summary = generate_final_summary(
    df=df,
    feature_types=feature_types,
    quality_score=overall_quality_score,
    quality_grade=quality_grade,
    dataset_report=dataset_report
)

print(
    json.dumps(
        final_summary,
        indent=4,
        default=str
    )
)

dataset_report["final_summary"] = (
    final_summary
)

FINAL_SUMMARY_PATH = (
    "reports/final_dataset_summary.json"
)

with open(
    FINAL_SUMMARY_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        final_summary,
        file,
        indent=4,
        ensure_ascii=False,
        default=str
    )

print(
    f"Final summary saved:\n{FINAL_SUMMARY_PATH}"
)

print("=" * 70)
print("        AVENTRA SHIELD")
print("        DATASET UNDERSTANDING COMPLETE")
print("=" * 70)

print()

print(
    f"Rows              : {df.shape[0]}"
)

print(
    f"Columns           : {df.shape[1]}"
)

print(
    f"Missing Values    : "
    f"{final_summary['missing']['total']}"
)

print(
    f"Duplicate Rows    : "
    f"{final_summary['duplicates']['count']}"
)

print()

print("FEATURE TYPES")
print("-" * 70)

for feature_type, count in (
    final_summary["feature_types"].items()
):

    print(
        f"{feature_type:<25}: {count}"
    )

print()

print("IDENTIFIERS")
print("-" * 70)

for column in final_summary["identifiers"]:

    print(
        f"  • {column}"
    )

print()

print("DATE COLUMNS")
print("-" * 70)

for column in final_summary["date_columns"]:

    print(
        f"  • {column}"
    )

print()

print("TIME COLUMNS")
print("-" * 70)

for column in final_summary["time_columns"]:

    print(
        f"  • {column}"
    )

print()

print("CATEGORICAL COLUMNS")
print("-" * 70)

for column in final_summary[
    "categorical_columns"
]:

    print(
        f"  • {column}"
    )

print()

print("DATA QUALITY")
print("-" * 70)

print(
    f"Score             : "
    f"{overall_quality_score}/100"
)

print(
    f"Grade             : "
    f"{quality_grade}"
)

print()

print("=" * 70)
print("        REPORTS GENERATED SUCCESSFULLY")
print("=" * 70)

print("Generated files:")
print()

for root, dirs, files_in_folder in os.walk(
    "reports"
):

    for file_name in files_in_folder:

        file_path = os.path.join(
            root,
            file_name
        )

        print(
            f"✓ {file_path}"
        )

print()

if os.path.exists(
    PROFILE_OUTPUT
):

    print(
        f"✓ {PROFILE_OUTPUT}"
    )

