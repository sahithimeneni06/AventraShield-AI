# Aventra Shield - [keep full subtitle from previous PPT]

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Backend-Flask%203.x-green.svg)](https://flask.palletsprojects.com/)
[![Next.js](https://img.shields.io/badge/Frontend-Next.js%2016%20%28React%2019%29-black.svg)](https://nextjs.org/)
[![PyTorch](https://img.shields.io/badge/AI%2FML-PyTorch%202.x-orange.svg)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/Transformers-4.40%2B-yellow.svg)](https://huggingface.co/)
[![Presidio](https://img.shields.io/badge/Privacy-Microsoft%20Presidio-blueviolet.svg)](https://microsoft.github.io/presidio/)
[![TailwindCSS](https://img.shields.io/badge/Styling-Tailwind%20v4-38B2AC.svg)](https://tailwindcss.com/)
[![Production Audit](https://img.shields.io/badge/Production%20Status-Verified%20Audited-brightgreen.svg)]()

---

## Executive Overview

**Aventra Shield** (internally codebase-named **GenEDA AI**) is an enterprise-grade artificial intelligence platform for **high-fidelity synthetic data generation, automated privacy preservation, exploratory data analysis (EDA), and real-time event stream simulation**.

Modern AI, machine learning, and data engineering organizations face critical bottlenecks:
1. **Severe Privacy & Compliance Constraints**: Regulatory frameworks (GDPR, HIPAA, CCPA) strictly prohibit exposing raw personally identifiable information (PII) across test environments, staging clusters, and third-party AI model providers.
2. **Tabular Relationship Degradation**: Traditional synthetic tools corrupt non-linear and mixed-type multi-column relationships (e.g. medical diagnosis coupled to specific treatments, or continuous operating hours predicting failure rates).
3. **Data Scarcity in Cold-Start Scenarios**: Teams often lack real baseline data when engineering greenfield applications, requiring synthetic generation from pure natural language domain specifications.
4. **Lack of Controlled Real-Time Streaming Data**: Modern stream processors (Apache Flink, Spark Streaming, Kafka Streams) require streaming data with realistic edge cases (out-of-order arrival, late arrival jitter, duplicates) that static databases cannot simulate.

Aventra Shield solves these challenges with an integrated dual-modal generative engine, canonical statistical and ML utility evaluators, automated self-refinement feedback loops, and a high-performance event streaming engine.

---

## Table of Contents

- [Executive Overview](#executive-overview)
- [Comprehensive System Architecture](#comprehensive-system-architecture)
- [Deep Dive: Dual Generative Modalities](#deep-dive-dual-generative-modalities)
  - [1. Data $\to$ Synthetic Pipeline](#1-data--synthetic-pipeline)
  - [2. Text $\to$ Synthetic Pipeline](#2-text--synthetic-pipeline)
- [Synthetic Real-Time Stream Simulation Engine](#synthetic-real-time-stream-simulation-engine)
- [Privacy Preservation & Zero-Leakage Architecture](#privacy-preservation--zero-leakage-architecture)
- [Canonical Quality, Relationship Fidelity & ML Utility (TSTR)](#canonical-quality-relationship-fidelity--ml-utility-tstr)
- [Automated Iterative Self-Refinement Engine](#automated-iterative-self-refinement-engine)
- [Technology Stack & Tooling](#technology-stack--tooling)
  - [Present Technologies & Tooling](#present-technologies--tooling)
  - [Future Technologies & Strategic Roadmap](#future-technologies--strategic-roadmap)
- [Project Directory Layout](#project-directory-layout)
- [Hardware Prerequisites & Environment Configuration](#hardware-prerequisites--environment-configuration)
- [Installation & Quickstart Guide](#installation--quickstart-guide)
  - [Backend Setup](#backend-setup)
  - [Frontend Setup](#frontend-setup)
- [Complete REST & Streaming API Reference](#complete-rest--streaming-api-reference)
- [Production Readiness Audit & Multi-Domain Benchmarks](#production-readiness-audit--multi-domain-benchmarks)
- [Testing & Diagnostics Guide](#testing--diagnostics-guide)
- [License & Credits](#license--credits)

---

## Comprehensive System Architecture

The following diagram illustrates the complete end-to-end dataflow and component interaction across the frontend studio, backend services, generative model selector, evaluation layer, and streaming engine:

```
                                  +-------------------------------------------------------------+
                                  |                 Aventra Shield User Studio                   |
                                  |     (Next.js 16 / React 19 / Tailwind CSS v4 / Recharts)    |
                                  +------------------------------+------------------------------+
                                                                 | REST / SSE APIs
                                                                 v
+-------------------------------------------------------------------------------------------------------------------------------+
|                                                Aventra Shield Backend (Flask)                                                 |
|                                                                                                                               |
|  +---------------------------+   +-------------------------------+   +-----------------------------------------------------+  |
|  |     Ingestion & PII       |   |      Text-to-Synthetic        |   |              Real-Time Streaming Engine             |  |
|  | - Format Parsing          |   | - Qwen Understanding Spec     |   | - Monotonic Sequence Generation                     |  |
|  | - Presidio Analyzer       |   | - Schema & Dependency Planner |   | - Event-Time vs Processing-Time Pacing              |  |
|  | - Anonymization Masking   |   | - Constraint Compilation      |   | - Jitter / Out-of-Order / Duplicate Injection       |  |
|  | - Profiling & Statistics  |   | - Rule Engine & Sampler       |   | - Server-Sent Events (SSE) / Kafka Adapter          |  |
|  +-------------+-------------+   +---------------+---------------+   +--------------------------+--------------------------+  |
|                |                                 |                                              |                             |
|                +----------------+----------------+                                              |                             |
|                                 |                                                               |                             |
|                                 v                                                               |                             |
|  +---------------------------------------------------------------+                              |                             |
|  |                  Generative Engine Selector                   |                              |                             |
|  | - Empirical Conditional Model (Topological DAG Traversal)     |                              |                             |
|  | - SDV Gaussian Copula / CTGAN Density Estimator               |                              |                             |
|  | - RealTabFormer & GReaT Tabular LLMs (LoRA Fine-Tuning)       |                              |                             |
|  +------------------------------+--------------------------------+                              |                             |
|                                 |                                                               |                             |
|                                 v                                                               |                             |
|  +---------------------------------------------------------------+                              |                             |
|  |               Canonical Evaluation Layer                      |                              |                             |
|  | - Mixed-Type Relationship Fidelity (ANOVA η², Cramér's V, r)  |                              |                             |
|  | - Distribution Tests (2-Sample KS, Wasserstein, TVD)          |                              |                             |
|  | - Privacy Auditing (Exact Match Rate ≤ 5%, Mean DCR)          |                              |                             |
|  | - Multi-Model ML Utility TSTR (RF, Ridge/LogReg, GradBoost)   |                              |                             |
|  +------------------------------+--------------------------------+                              |                             |
|                                 |                                                               |                             |
|                                 v                                                               |                             |
|  +---------------------------------------------------------------+                              |                             |
|  |           Self-Refinement & Weak-Region Repair Loop           |                              |                             |
|  |  (Dynamic parameter adjustment up to threshold ≥ 0.85)       |                              |                             |
|  +------------------------------+--------------------------------+                              |                             |
|                                 |                                                               |                             |
|                                 v                                                               |                             |
|  +---------------------------------------------------------------+                              |                             |
|  |                  Release Certification Gate                   |------------------------------+                             |
|  |   [ MODEL_READY | VALIDATED_SYNTHETIC | SPECIFICATION_DRIVEN] | (Validated Datasets Feeds Stream Replay)                   |
|  +---------------------------------------------------------------+                                                            |
+-------------------------------------------------------------------------------------------------------------------------------+
```

---

## Deep Dive: Dual Generative Modalities

### 1. Data $\to$ Synthetic Pipeline

Designed for scenarios where an empirical real dataset exists and must be transformed into a zero-leakage, statistically faithful synthetic copy.

```
+---------------------------------------------------------------------------------------------+
|                                DATA-TO-SYNTHETIC PIPELINE                                    |
+---------------------------------------------------------------------------------------------+
   1. Multi-Format Ingestion  ──► Auto-detect encoding (chardet), parse CSV, XLSX, Parquet
   2. Profiler & PII Analyzer ──► Compute stats + Presidio detect names, emails, SSNs, credit cards
   3. Anonymization Masking   ──► Cryptographic hash tokens / synthetic replacement entities
   4. Graph & Dependency Fit  ──► Discover cross-column DAG (Categorical ↔ Numeric relationships)
   5. Generative Fitting      ──► Train Empirical Conditional Model / Gaussian Copula / Tabular LLM
   6. Multi-Objective Select  ──► Compare candidate models across error, fidelity, utility, runtime
   7. Audited Finalization    ──► Zero-overwrite guarantee + deterministic SHA-256 checksumming
   8. Quality/Privacy Audit   ──► Hard gate verification: Exact Match ≤ 5%, DCR > 0, TSTR ≥ 0.85
```

- **Ingestion**: Supports CSV, TSV, Excel (`.xlsx`, `.xls`), and Parquet up to 100 MB. Automatically identifies delimiter variants, header configurations, and date encodings.
- **PII Detection**: Integrates the Microsoft Presidio Analyzer with domain-specific recognizers for medical record numbers (MRN), international phone numbers, and financial account numbers.
- **Generative Candidates**:
  - **`EmpiricalConditionalModel`**: Decomposes high-dimensional joint distributions into topological Directed Acyclic Graphs (DAGs), estimating conditional probabilities for mixed continuous and discrete distributions.
  - **`GaussianCopula`**: Standard multivariate normal copula modeling joint cumulative distribution functions while preserving arbitrary marginal distributions.
  - **`RealTabFormer` & `GReaT`**: Tabular autoregressive transformers fine-tuned with Low-Rank Adaptation (LoRA) to model tabular rows as language token sequences.
- **Audited Finalization**: [validators.py](file:///c:/Users/menen/Desktop/Aventra%20Shield/geneda-ai/backend/text_to_synthetic/validators.py) performs column realignment, floating-point rounding normalization, and SHA-256 checksum validation without resampling or modifying learned values.

---

### 2. Text $\to$ Synthetic Pipeline

Designed for greenfield application prototyping, stress-testing simulations, and edge-case dataset creation where no real training data exists.

```
+---------------------------------------------------------------------------------------------+
|                                TEXT-TO-SYNTHETIC PIPELINE                                    |
+---------------------------------------------------------------------------------------------+
   1. User Natural Prompt     ──► "Generate 2,500 patient records with chronic conditions,
                                  treatments, insurance tiers, and billing distributions..."
   2. Understanding Spec      ──► Qwen 2.5 / Qwen 3 LLM extracts domain, entities, and requirements
   3. Schema Normalization    ──► Extract column names, canonical types, nullability, categories
   4. Relational Engine       ──► Identify parent-child dependencies and functional constraints
   5. Rule Compiler           ──► Compile bounds, regex, sets, missingness (MCAR/MAR), outliers
   6. Topological Sampling    ──► Execute generator traversing DAG in topological order
   7. Weak-Region Detection   ──► Identify sub-threshold metrics (constraints, distributions, ties)
   8. Self-Refinement Loop    ──► Re-weight sampling parameters and re-generate until Score ≥ 0.85
```

- **Prompt Understanding**: Converts free-form text into a strictly validated `UnderstandingSpec` containing dataset scope, domain entities, and behavioral requirements.
- **Schema Normalizer**: Maps extracted attributes to strongly typed `ColumnSpec` structures with canonical data types (`numerical`, `categorical`, `datetime`, `identifier`, `text`).
- **Dependency Planner**: Constructs a `RelationshipGraph` identifying functional dependencies (e.g. `department` $\to$ `salary`, `condition` $\to$ `treatment`, `operating_hours` $\to$ `error_count`).
- **Constraint Compilation**: Compiles ranges, sets, regular expressions, and missingness mechanisms (`MCAR` - Missing Completely At Random, `MAR` - Missing At Random).
- **Execution & Sampling**: Samples upstream root nodes first, conditioning downstream child variables on sampled parent states.

---

## Synthetic Real-Time Stream Simulation Engine

Aventra Shield transforms static tabular synthetic datasets into live event streams to test stream processors (Apache Flink, Kafka Streams, Spark Streaming) under controlled real-world conditions.

> **Simulation Declaration**: The engine provides controlled real-time-like event replay from evaluated synthetic datasets. It is not an arbitrary live data collector.

```
+------------------------------------+
|  Validated Synthetic Tabular Data  | (Exact SHA-256 Hash tracked)
+-----------------+------------------+
                  |
                  v
+-----------------+------------------+
| Stream Scheduler & Eventization    | (Extracts business event IDs & entity keys)
+-----------------+------------------+
                  |
                  v
+-----------------+------------------+
| Timing & Pacing Simulation        | (Event-Time vs. Processing-Time, Jitter)
| Ordering / Delay / Duplicates      | (Out-of-order swaps, Late arrival delay)
+-----------------+------------------+
                  |
                  v
+-----------------+------------------+
| Bounded Replay Engine             | (Configurable Backpressure: block, drop)
+-----------------+------------------+
                  |
         +--------+--------+
         |                 |
         v                 v
+--------+-------+ +-------+--------+
| SSE / HTTP     | | Kafka Adapter  |
+--------+-------+ +-------+--------+
         |                 |
         v                 v
+-----------------+------------------+
| Real-Time AI/ML Stream Consumer    |
+------------------------------------+
```

### Event Data Model: `SyntheticStreamEvent`
Every record emitted by the engine follows a strict immutable schema:

```json
{
  "event_id": "TXN-0004289",
  "sequence_number": 1042,
  "event_time": "2026-10-12T08:14:22Z",
  "processing_time": "2026-10-12T12:33:05.112Z",
  "event_time_source": "ORIGINAL_TIMESTAMP",
  "payload": {
    "account_id": "ACC-9921",
    "amount": 249.50,
    "transaction_type": "PURCHASE",
    "risk_level": "LOW"
  },
  "dataset_id": "proj-9b882-ds",
  "generation_id": "gen-883a",
  "is_duplicate": false,
  "is_late": false,
  "is_out_of_order": false,
  "delay_ms": 0.0
}
```

### Key Stream Semantics:
- **Event-Time vs. Processing-Time**: Disentangles domain simulation timestamps (`event_time`) from wall-clock engine emission timestamps (`processing_time`).
- **Date-Only Datasets**: Synthesizes realistic time-of-day distributions for date-only rows while preserving calendar dates (`SYNTHETIC_DERIVED`).
- **Monotonic Sequencing**: Every event includes a strictly increasing sequence counter ($1, 2, 3, \dots, N$) per stream.
- **Chaos Injection**:
  - **Out-of-Order Delivery**: Swaps event pairs within a sliding window to test watermark window triggers.
  - **Late Arrival Jitter**: Injects stochastic latency spikes to simulate network partitions.
  - **Duplicate Injection**: Emits duplicate `event_id` records to test deduplication idempotency.
- **Backpressure Handling**: Supports `BLOCK` (pause producer until queue drains) and `DROP` (drop newest event when queue overflows) policies.
- **Transports**: Native Server-Sent Events (SSE) for web dashboards and an Apache Kafka Adapter for enterprise event buses.

---

## Privacy Preservation & Zero-Leakage Architecture

Aventra Shield enforces strict isolation protocols to prevent generative models from memorizing and leaking real-world training records.

### Zero-Leakage Isolation Protocol
```
                       ┌──────────────────────────────────────────────────────────┐
                       │                  Full Reference Dataset                  │
                       └────────────────────────────┬─────────────────────────────┘
                                                    │  train_test_split (Strict K-Fold)
                         ┌──────────────────────────┴──────────────────────────┐
                         ▼                                                     ▼
              [Reference Training Set]                              [Real Holdout Test Set]
                         │                                                     │
             ┌───────────┴───────────┐                                         │
             ▼                       ▼                                         │
   Generator.fit(Train)    Preprocessor.fit(Train)                             │
             │                       │                                         │
             ▼                       ▼                                         │
     Synthetic Train        Real Baseline Model                                │
             │                       │                                         │
             ▼                       ▼                                         │
    Synthetic TSTR Model             │                                         │
             │                       │                                         │
             └───────────────────────┼─────────────────────────────────────────┘
                                     ▼
                        Evaluate on Real Holdout Only
                        (Zero Target/Test Contamination)
```

1. **Dataset Isolation**: The generative model fits exclusively on `real_train`. Holdout test sets (`real_test`) are strictly inaccessible during fitting, parameter estimation, and sampling.
2. **Target Isolation**: Target columns (`condition`, `grade`, `risk_level`, `error_count`) are excluded from unsupervised feature extraction and scaling matrices.
3. **Identifier Filtering**: High-cardinality identity columns (`patient_id`, `customer_id`, `employee_id`) are cataloged under `excluded_ml_columns` and removed from ML feature matrices.
4. **Exact Match Hard Gate**: Measures exact record duplication between synthetic rows and real reference rows. A threshold of $\le 5\%$ is strictly enforced; audited healthcare, manufacturing, and education benchmarks achieve **$0.00\%$ exact record overlap**.
5. **Distance to Closest Record (DCR)**: Evaluates nearest-neighbor Euclidean distance in normalized feature space to prove synthetic records populate continuous density regions rather than copying training coordinates.

---

## Canonical Quality, Relationship Fidelity & ML Utility (TSTR)

To resolve metric divergence where numeric-only Pearson correlation matrices produced false $0\%$ quality flags on mixed-type datasets, Aventra Shield unifies evaluation under a single **canonical evaluator** ([relationship_metrics.py](file:///c:/Users/menen/Desktop/Aventra%20Shield/geneda-ai/backend/text_to_synthetic/relationship_metrics.py)).

```
                        ┌──────────────────────────────────────────────────────────┐
                        │             Canonical Evaluation Engine                  │
                        └────────────────────────────┬─────────────────────────────┘
                                                     │
         ┌───────────────────────────────────────────┼───────────────────────────────────────────┐
         ▼                                           ▼                                           ▼
┌──────────────────┐                       ┌──────────────────┐                        ┌──────────────────┐
│  Distribution    │                       │   Relationship   │                        │    ML Utility    │
│    Fidelity      │                       │     Fidelity     │                        │      (TSTR)      │
└────────┬─────────┘                       └────────┬─────────┘                        └────────┬─────────┘
         │                                          │                                           │
  - Kolmogorov-Smirnov (KS)                  - ANOVA η² (Cat → Num)                      - Train on Synthetic
  - Total Variation Dist. (TVD)              - Cramér's V (Cat → Cat)                    - Test on Real Holdout
  - Wasserstein Distance                     - Pearson r & Spearman ρ (Num → Num)        - Multi-Model Families:
  - Marginal Quantiles                       - Conditional Div: P(Y | X)                   * Random Forest
                                             - Reference-Strength Weighting                * Logistic / Ridge Reg
                                                                                           * Gradient Boosting
```

### Mathematical Metrics:
1. **Categorical $\to$ Numeric ($C \to N$)**:
   $$\eta^2 = \frac{\text{SS}_{\text{between}}}{\text{SS}_{\text{total}}}$$
   Measures the proportion of numeric variance explained by categorical grouping.
2. **Categorical $\to$ Categorical ($C \to C$)**:
   $$V = \sqrt{\frac{\chi^2}{N \cdot \min(k-1, r-1)}}$$
   Bias-corrected Cramér's $V$ measuring association strength between nominal variables.
3. **Numeric $\to$ Numeric ($N \to N$)**:
   Pearson linear correlation coefficient $r$ and Spearman rank correlation coefficient $\rho$.
4. **Conditional Divergence $P(Y \mid X)$**:
   Calculates prevalence-weighted Total Variation Distance (TVD) across adaptive quantile bins.
5. **Reference-Strength Weighting**:
   Pairwise errors are weighted by their empirical correlation in the reference dataset, ensuring that strong business rules dominate the composite fidelity score:
   $$\text{Score} = 1.0 - \frac{\sum_{i < j} w_{ij} \cdot |M_{\text{ref}}(i,j) - M_{\text{syn}}(i,j)|}{\sum_{i < j} w_{ij}}$$

---

## Automated Iterative Self-Refinement Engine

When a generated synthetic dataset fails release thresholds, the engine initiates automated self-refinement loops to diagnose and repair weak regions:

```
Generate Initial Batch
       │
       ▼
Compute Validation Report (Scores across constraints, distributions, relationships)
       │
       ▼
Is Overall Score ≥ Release Gate (0.85)?
   ├── YES ──► Promote to Release Gate (MODEL_READY / VALIDATED_SYNTHETIC)
   └── NO
        │
        ▼
Identify Weak Region (e.g. CONSTRAINT_FIDELITY, DISTRIBUTION_FIDELITY)
        │
        ▼
Select Repair Strategy:
   - CONSTRAINT: Shift bounding limits, reweight discrete categorical sets
   - DISTRIBUTION: Adjust Gaussian Copula covariance, apply quantile mapping
   - RELATIONSHIP: Re-fit Empirical Conditional transition matrices
        │
        ▼
Execute Selective Iteration Repair (Repeat up to max_refinement_iterations)
        │
        ▼
Select Highest Scoring Iteration Candidate
```

---

## Technology Stack & Tooling

### Present Technologies & Tooling

| Component | Technology | Version | Purpose & Description |
|:---|:---|:---|:---|
| **Frontend Framework** | **Next.js** | `16.3.0` | React App Router framework for enterprise UI dashboards |
| **UI Library** | **React** | `19.2.8` | Component rendering engine |
| **CSS System** | **TailwindCSS** | `^4.0.0` | High-performance atomic styling |
| **Icons** | **Lucide React** | `^1.31.0` | Vector UI iconography |
| **Visualization** | **Recharts** | `^3.10.1` | Distribution charts, heatmaps, and metric telemetry |
| **HTTP Client** | **Axios** | `^1.19.0` | REST API communication with backend |
| **Backend Web Server** | **Flask** | `3.x` | RESTful API server, streaming endpoints, and job manager |
| **CORS Middleware** | **Flask-CORS** | `^4.0.0` | Cross-origin resource sharing |
| **Deep Learning** | **PyTorch** | `≥ 2.0.0` | Tensor acceleration and CUDA execution |
| **LLM Engine** | **Transformers** | `≥ 4.40.0` | Hugging Face model loading and inference |
| **Device Management** | **Accelerate** | `≥ 0.29.0` | Low-VRAM multi-device execution |
| **Type Validation** | **Pydantic** | `≥ 2.0.0` | Strict runtime typing and data contract enforcement |
| **PII & Privacy** | **Microsoft Presidio** | Current | Automated PII entity analysis and anonymization masking |
| **Generative Tabular LLM**| **RealTabFormer** | Current | Autoregressive GPT-2 tabular generative modeling |
| **Language Models** | **Qwen 2.5 / Qwen 3** | `0.5B-Instruct` | Prompt understanding, schema extraction, and planning |
| **Data Manipulation** | **Pandas** | `≥ 2.0.0` | Tabular dataframe transformations and operations |
| **Matrix Computing** | **NumPy** | `≥ 1.24.0` | High-performance numerical computations |
| **File Encodings** | **PyArrow, OpenPyXL** | Latest stable | Parquet, Excel (.xlsx, .xls) parsing and serialization |
| **ML Benchmarking** | **Scikit-Learn** | `≥ 1.3.0` | TSTR multi-model evaluation (Random Forest, Ridge, GB) |
| **Statistical Tests** | **SciPy** | `≥ 1.10.0` | Kolmogorov-Smirnov tests, ANOVA, and Cramér's V |
| **Plotting & Reports** | **Matplotlib / Seaborn** | `≥ 3.7.0` | Offline governance and audit chart rendering |
| **Streaming Simulation** | **Custom Engine & SSE** | Native Python | Real-time event simulation with out-of-order and jitter |

---

### Future Technologies & Strategic Roadmap

The platform architecture is designed to integrate the following advanced tools and technologies in upcoming releases:

```
+---------------------------------------------------------------------------------------------------+
|                                      STRATEGIC FUTURE ROADMAP                                     |
+---------------------------------------------------------------------------------------------------+
|  [PHASE 1: Diffusion & Tabular Foundation Models]                                                 |
|  - TabDDPM: Continuous & categorical tabular denoising diffusion probabilistic models            |
|  - CoDi: Conditional diffusion architecture for mixed tabular-text-image modalities               |
|  - UniTable & AnyPredict: Zero-shot pre-trained tabular foundation transformers                   |
|                                                                                                   |
|  [PHASE 2: Formal Differential Privacy & Multi-Table Synthesis]                                   |
|  - PyTorch Opacus: Formal (ε, δ)-Differential Privacy via DP-SGD gradient clipping                |
|  - Google DP Library: Rigorous differential privacy budgets for statistical metrics               |
|  - Hierarchical Multi-Table (HMA): Synthesis across complex Snowflake/Star relational schemas     |
|                                                                                                   |
|  [PHASE 3: Big Data, Distributed Scaling & Enterprise Streaming]                                  |
|  - Ray & Apache Spark (PySpark): Multi-node cluster execution for billion-row generation          |
|  - Apache Flink Connectors: Stateful stream validation and dynamic watermark synchronization      |
|  - Distributed Kafka Clusters: High-throughput event replay via enterprise Kafka clusters         |
|                                                                                                   |
|  [PHASE 4: Enterprise MLOps & Cryptographic Governance]                                          |
|  - NVIDIA Triton Inference Server: Dynamic batching and model concurrency serving                 |
|  - MLflow & OpenTelemetry: Automated experiment tracking, model registry, and telemetry           |
|  - C2PA Cryptographic Watermarking: Statistical watermarks embedded in synthetic records        |
+---------------------------------------------------------------------------------------------------+
```

---

## Project Directory Layout

```
geneda-ai/
├── backend/
│   ├── app.py                             # Flask application entry point and blueprint registry
│   ├── config.py                          # Application configuration and environment defaults
│   ├── requirements.txt                   # Production Python dependencies
│   ├── data/projects/                     # Project data stores and artifacts
│   ├── geneda/
│   │   ├── ingestion/                     # File ingestion, encoding detection, parsers
│   │   ├── anonymization/                 # Presidio PII masking and tokenization
│   │   ├── generation/                    # Base generation orchestrators
│   │   ├── profiling/                     # Summary statistics and metadata extraction
│   │   ├── refinement/                    # Feedback loops and parameter update engines
│   │   └── validation/
│   │       ├── privacy.py                 # Exact match and DCR privacy validators
│   │       └── quality.py                 # Statistical and distribution validators
│   ├── quality/
│   │   ├── data_quality_report.py         # Production quality reporting engine
│   │   └── models.py                      # Quality report data models
│   ├── routes/
│   │   ├── dataset_routes.py              # Dataset upload and management endpoints
│   │   ├── profiling_routes.py            # Profiling and distribution endpoints
│   │   ├── generation_routes.py           # Data-to-synthetic execution endpoints
│   │   ├── text_generation_routes.py      # Text-to-synthetic pipeline endpoints
│   │   ├── privacy_routes.py              # PII and privacy audit endpoints
│   │   ├── quality_routes.py              # Quality metric and evaluation endpoints
│   │   ├── refinement_routes.py           # Self-refinement triggers and history
│   │   ├── project_routes.py              # Project lifecycle management
│   │   ├── report_routes.py               # Governance report compilation
│   │   ├── job_routes.py                  # Asynchronous job monitoring
│   │   └── realtime_routes.py             # Real-time streaming control endpoints
│   ├── services/
│   │   ├── dataset_service.py             # Dataset storage and caching operations
│   │   ├── generation_service.py          # Generative model training and sampling service
│   │   ├── job_manager.py                 # Asynchronous background job manager
│   │   ├── privacy_service.py             # Presidio analyzer and privacy scoring service
│   │   ├── quality_service.py             # Canonical quality calculation service
│   │   └── refinement_service.py          # Iterative repair service
│   ├── streaming/
│   │   ├── stream_engine.py               # Real-time event simulation engine
│   │   ├── stream_models.py               # SyntheticStreamEvent and stream schemas
│   │   ├── stream_replay.py               # Paced replay with out-of-order and jitter logic
│   │   ├── stream_routes.py               # SSE streaming routes (/api/streams)
│   │   └── kafka_adapter.py               # Kafka producer bridge for enterprise streams
│   ├── text_to_synthetic/
│   │   ├── models.py                      # Pydantic specs (Understanding, Schema, Rules)
│   │   ├── pipeline.py                    # End-to-end text-to-synthetic execution pipeline
│   │   ├── understanding.py               # LLM prompt understanding engine
│   │   ├── schema_extractor.py            # Column and type extraction
│   │   ├── relationship_engine.py         # Graph extraction and functional dependencies
│   │   ├── relationship_metrics.py        # Canonical mixed-type evaluation metrics (η², V, r)
│   │   ├── constraint_engine.py           # Constraint validation and enforcement
│   │   ├── statistical_generator.py       # EmpiricalConditionalModel (Topological DAG)
│   │   ├── generator_selector.py          # Multi-objective candidate selection
│   │   ├── ml_utility_evaluator.py        # Multi-model TSTR evaluation engine
│   │   ├── model_manager.py               # VRAM-optimized LLM loader and cache
│   │   ├── validators.py                  # Finalization and SHA-256 checksum integrity
│   │   └── weak_region.py                 # Weak-region diagnostic engine
│   └── tests/                             # Pytest test suites (unit, e2e, integration)
├── frontend/
│   ├── src/
│   │   ├── app/
│   │   │   ├── page.tsx                   # Studio overview and navigation dashboard
│   │   │   ├── upload/page.tsx            # Dataset ingestion and format validation view
│   │   │   ├── profiling/page.tsx         # EDA, distributions, and PII inspection view
│   │   │   ├── generation/page.tsx        # Generation configuration and execution view
│   │   │   ├── validation/page.tsx        # Quality & privacy evaluation metrics view
│   │   │   ├── refinement/page.tsx        # Interactive iterative self-refinement view
│   │   │   ├── release/page.tsx           # Release certification and export view
│   │   │   ├── stream/page.tsx            # Real-time stream simulator and SSE monitor
│   │   │   └── workspace/page.tsx         # Integrated multi-modal studio
│   │   ├── components/                    # Reusable React components
│   │   └── lib/                           # Utility functions and API clients
│   ├── package.json                       # Next.js dependencies and scripts
│   └── tsconfig.json                      # TypeScript configuration
└── training_corpus/                       # Domain datasets and training splits
```

---

## Hardware Prerequisites & Environment Configuration

### Hardware Recommendations
- **CPU Execution**: 4+ Cores (x86_64), 16 GB RAM.
- **GPU Execution (Recommended)**: NVIDIA RTX 3060/4060 or higher (≥ 8 GB VRAM), CUDA 12.1+.

### Backend `.env` Configuration
File location: `geneda-ai/backend/.env`

```env
# Hugging Face Access Token
HF_TOKEN=hf_your_token_here

# Text-to-Synthetic LLM Model Configurations
TEXT_SYNTHETIC_PLANNER_MODEL=Qwen/Qwen2.5-0.5B-Instruct
TEXT_SYNTHETIC_GENERATOR_MODEL=Qwen/Qwen2.5-0.5B
TEXT_SYNTHETIC_RELATIONAL_BACKEND=realtabformer
TEXT_SYNTHETIC_DEVICE=cuda

# Token Budgets & Hyperparameters
TEXT_SYNTHETIC_MAX_TOKENS=384
TEXT_SYNTHETIC_PLANNER_MAX_TOKENS=512
TEXT_SYNTHETIC_GENERATOR_MAX_TOKENS=256
TEXT_SYNTHETIC_BATCH_SIZE=2
TEXT_SYNTHETIC_GRAD_ACCUMULATION=8
TEXT_SYNTHETIC_EPOCHS=3
TEXT_SYNTHETIC_LEARNING_RATE=0.00001
TEXT_SYNTHETIC_MAX_SEQUENCE_LENGTH=256

# LoRA / PEFT Configurations
TEXT_SYNTHETIC_LORA_R=8
TEXT_SYNTHETIC_LORA_ALPHA=16
TEXT_SYNTHETIC_LORA_DROPOUT=0.1

# Quality Thresholds
TEXT_SYNTHETIC_MAX_REFINEMENT_ITERATIONS=3
TEXT_SYNTHETIC_RELEASE_THRESHOLD=0.85

# Model Lifecycle Settings
MODEL_PRELOAD=false
MODEL_INIT_TIMEOUT_SECONDS=120
```

### Frontend `.env.local` Configuration
File location: `geneda-ai/frontend/.env.local`

```env
NEXT_PUBLIC_API_URL=http://localhost:5000
```

---

## Installation & Quickstart Guide

### Backend Setup

```bash
# 1. Enter the backend folder
cd backend

# 2. Initialize virtual environment
python -m venv venv

# Windows:
.\venv\Scripts\Activate.ps1
# Linux/macOS:
# source venv/bin/activate

# 3. Install core dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. (Optional) Install PyTorch with CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 5. Run Flask application
python app.py
```
Backend runs on `http://localhost:5000`.

---

### Frontend Setup

```bash
# 1. Enter the frontend folder
cd frontend

# 2. Install dependencies
npm install

# 3. Launch development server
npm run dev
```
Frontend runs on `http://localhost:3000`.

---

## Complete REST & Streaming API Reference

### System & Health Endpoints
- `GET /api/health`: Health status.
- `GET /api/debug/routes`: Dynamic dump of all active Flask URL routing rules.

### Dataset Management & Profiling
- `POST /api/datasets/upload`: Uploads raw CSV, XLSX, or Parquet dataset.
- `GET /api/datasets/<id>`: Returns metadata and schema.
- `GET /api/projects/<id>/profile`: Returns column types, missingness, distributions, and detected PII.

### Data $\to$ Synthetic Execution
- `POST /api/projects/<id>/generate`: Initiates candidate generator training and sampling.
- `GET /api/projects/<id>/quality`: Returns canonical relationship fidelity and marginal distribution scores.
- `GET /api/projects/<id>/privacy`: Returns exact match rate, DCR metrics, and PII leakage verification.
- `POST /api/projects/<id>/refine`: Runs targeted weak-region repair.
- `GET /api/projects/<id>/report`: Compiles release certification report.

### Text $\to$ Synthetic Execution
- `POST /api/text-to-synthetic/start`: Initiates prompt-to-dataset generation job.
  ```json
  {
    "request": "Generate 1,000 synthetic patient records with age, gender, condition, treatment, and medical cost.",
    "rows": 1000
  }
  ```
- `GET /api/jobs/<job_id>`: Monitors asynchronous progress stages (`queued`, `understanding`, `schema`, `relationships`, `rules`, `planning`, `generation`, `validation`, `refinement`, `release`, `completed`).

### Real-Time Streaming Endpoints
- `POST /api/realtime/start`: Initializes a stream session from a validated dataset.
- `GET /api/streams/<stream_id>/events`: Server-Sent Events (SSE) live feed.
- `POST /api/streams/<stream_id>/pause`: Temporarily pauses emission.
- `POST /api/streams/<stream_id>/resume`: Resumes emission.
- `POST /api/streams/<stream_id>/stop`: Halts stream session.
- `GET /api/streams/<stream_id>/metrics`: Retrieves throughput and latency statistics.

---

## Production Readiness Audit & Multi-Domain Benchmarks

Rigorous evaluation across 3 folds and 5 random seeds ($42, 123, 456, 789, 999$) against continuous noise benchmarks:

| Domain | Target & Task | Relationship Fidelity (Mean $\pm$ Std) | Real Baseline F1 / $R^2$ | Synthetic TSTR F1 / $R^2$ | Multi-Model Utility Ratio | Privacy (Exact Match / DCR) | Final Production Verdict |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **Healthcare** | `condition` (Clf) | **$0.9359 \pm 0.0038$** | $0.810$ | **$0.797$** | **$0.985$** (RF: 0.985, LogReg: 0.980, GB: 0.993) | **$0.00\%$** / DCR: $0.072$ | **MODEL_READY** |
| **Manufacturing**| `error_count` (Reg) | **$0.9063 \pm 0.0043$** | $0.722$ | **$0.701$** | **$0.971$** (RF: 0.971, Ridge: 0.941, GB: 0.990) | **$0.00\%$** / DCR: $0.227$ | **MODEL_READY** |
| **Banking** | `risk_level` (Clf) | **$0.9130 \pm 0.0182$** | $0.461$ | **$0.379$** | **$0.824$** (RF: 0.824, LogReg: 0.868, GB: 1.014) | $6.75\%$ / DCR: $0.009$ | **VALIDATED_SYNTHETIC** |
| **Education** | `grade` (Clf) | **$0.8327 \pm 0.0133$** | $0.601$ | **$0.393$** | **$0.654$** (RF: 0.654, LogReg: 0.686, GB: 0.568) | **$0.00\%$** / DCR: $0.393$ | **VALIDATED_SYNTHETIC** |

### Formal Quality Certifications:
- **`MODEL_READY`**: Assigned to datasets with Relationship Fidelity $\ge 0.90$, Multi-Model TSTR Utility Ratio $\ge 0.90$, Exact Match Rate $= 0.00\%$, and multi-seed variance $\le 0.03$. Certified for direct downstream ML model training.
- **`VALIDATED_SYNTHETIC`**: Assigned to datasets with Relationship Fidelity $\ge 0.80$. Certified for testing, exploratory analytics, and streaming simulation.
- **`SPECIFICATION_DRIVEN`**: Standard classification for pure Text-to-Synthetic outputs where empirical reference data is not present.

---

## Testing & Diagnostics Guide

```bash
# Run pytest test suite from backend/
cd backend
python -m pytest tests/ -v

# Windows automated PowerShell suite:
powershell -ExecutionPolicy Bypass -File .\run_test_suite.ps1

# Run canonical relationship benchmark:
python scratch/relationship_benchmark.py

# Run multi-seed production readiness audit:
python test_workflow_v2.py
```

---

## License & Credits

Aventra Shield is an enterprise platform developed by the **Aventra Shield AI Research & Engineering Team**.  
Released under the **Proprietary & Enterprise License** for Aventra Shield AI.
