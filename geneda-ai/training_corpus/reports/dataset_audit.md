# Aventra Shield — Financial Dataset Discovery and Audit Report

**Generated:** `2026-09-06`  
**Audited Files Count:** `1`  

---

## Dataset: `AAPL.csv`

### 1. File Metadata & Overview
- **File Path:** `C:\Users\menen\Desktop\Aventra Shield\geneda-ai\training_corpus\raw\AAPL.csv`
- **File Size:** `1.0344 MB` (1,084,653 bytes)
- **SHA-256 Hash:** `0e2a15eddb1af2dabd0e544ceb6466cde12c0a8ea1e98da4c5b711d753e0f11a`
- **Total Rows:** `9,909`
- **Total Columns:** `7`
- **Memory Footprint:** `1.0869 MB`
- **Exact Duplicate Rows:** `0`

### 2. Temporal & Date Characteristics
- **Date Column:** `Date`
- **Date Range:** `1980-12-12` to `2020-04-01` (14355 calendar days)
- **Chronologically Sorted (Ascending):** `✓ Yes`
- **Strictly Increasing (No duplicate dates):** `✓ Yes`
- **Duplicate Dates Count:** `0`
- **Invalid / Unparseable Dates:** `0`

### 3. Column Schema & Missing Values

| Column Name | Pandas Dtype | Missing Count | Missing % | Unique Count |
| :--- | :--- | :--- | :--- | :--- |
| `Date` | `object` | `0` | `0.00%` | `9,909` |
| `Open` | `float64` | `0` | `0.00%` | `5,280` |
| `High` | `float64` | `0` | `0.00%` | `5,220` |
| `Low` | `float64` | `0` | `0.00%` | `5,197` |
| `Close` | `float64` | `0` | `0.00%` | `5,387` |
| `Adj Close` | `float64` | `0` | `0.00%` | `6,915` |
| `Volume` | `int64` | `0` | `0.00%` | `9,350` |

### 4. Numerical Column Statistics

| Column | Min | Max | Mean | Median | Std Dev | Skewness | Kurtosis | Zeroes | Negatives |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Open` | 0.1987 | 324.7400 | 32.6068 | 1.7293 | 58.4158 | 2.17 | 4.46 | 0 | 0 |
| `High` | 0.1987 | 327.8500 | 32.9361 | 1.7589 | 59.0016 | 2.18 | 4.50 | 0 | 0 |
| `Low` | 0.1964 | 323.3500 | 32.2776 | 1.6964 | 57.8830 | 2.17 | 4.45 | 0 | 0 |
| `Close` | 0.1964 | 327.2000 | 32.6180 | 1.7321 | 58.4719 | 2.18 | 4.49 | 0 | 0 |
| `Adj Close` | 0.1556 | 327.2000 | 30.5766 | 1.4662 | 56.7463 | 2.32 | 5.31 | 0 | 0 |
| `Volume` | 347200.0000 | 1855410200.0000 | 85829159.2996 | 57664900.0000 | 85971948.7614 | 3.49 | 29.38 | 0 | 0 |

### 5. OHLC Invariant Integrity Audit
- **Overall OHLC Validity Rate:** `100.0000%`
- **Total Invariant Violations:** `0`
  - `Low > Open`: `0`
  - `Low > Close`: `0`
  - `High < Open`: `0`
  - `High < Close`: `0`
  - `Low > High`: `0`
  - `Non-Positive Prices (<= 0)`: `0`
  - `Negative Volume (< 0)`: `0`

### 6. Derived Financial Dynamics & Volatility
- **Daily Return Distribution:**
  - Mean: `0.1041%` | Median: `0.0000%` | Std: `2.8738%`
  - Min Daily Return: `-51.87%` | Max Daily Return: `33.23%`
  - Return Skewness: `-0.38` | Kurtosis: `18.01`
- **20-Day Annualized Volatility:**
  - Mean Volatility: `40.84%` | Median: `37.18%`
  - Min / Max Volatility: `7.23%` / `272.82%`
- **Intraday High-Low Spread (% of Open):**
  - Mean Spread: `3.19%` | Max Spread: `32.94%`

### 7. Quality Alerts & Observations
- ⚠️ **Alert:** Extreme single-day return jumps detected (Min: -51.87%, Max: 33.23%). Check for stock splits or market anomalies.

---
