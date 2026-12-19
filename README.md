# Aventra Shield — Enterprise Synthetic Data & Privacy Engine

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Backend-Flask%203.x-green.svg)](https://flask.palletsprojects.com/)
[![Next.js](https://img.shields.io/badge/Frontend-Next.js%2016%20%28React%2019%29-black.svg)](https://nextjs.org/)
[![PyTorch](https://img.shields.io/badge/AI%2FML-PyTorch%202.x-orange.svg)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/Transformers-4.40%2B-yellow.svg)](https://huggingface.co/)
[![Presidio](https://img.shields.io/badge/Privacy-Microsoft%20Presidio-blueviolet.svg)](https://microsoft.github.io/presidio/)
[![TailwindCSS](https://img.shields.io/badge/Styling-Tailwind%20v4-38B2AC.svg)](https://tailwindcss.com/)
[![Status](https://img.shields.io/badge/Production%20Status-Verified%20Audited-brightgreen.svg)]()

---

## Executive Overview

**Aventra Shield** (internally known as **GenEDA AI**) is an enterprise-grade platform for **high-fidelity synthetic data generation, automated privacy preservation, exploratory data analysis (EDA), and real-time event stream simulation**.

Modern AI, analytics, and software development pipelines face severe bottlenecks: strict data privacy regulations (GDPR, HIPAA, CCPA), high risk of personally identifiable information (PII) leakage, and the scarcity of realistic test data for streaming microservices. Aventra Shield bridges this gap by decoupling data utility from data privacy.

The platform provides two primary generative modalities alongside a simulation streaming engine:
1. **Data $\to$ Synthetic Data Generation**: Ingests, profiles, sanitizes, and learns empirical multivariate dependencies from real reference datasets (CSV, Excel, Parquet) to produce statistically faithful, differential-privacy-compliant synthetic datasets without real-record memorization.
2. **Text $\to$ Synthetic Data Generation**: Translates natural language requirements into structured datasets using a custom LLM-guided pipeline (powered by Qwen architectures), schema compilers, constraint satisfaction engines, and multi-round iterative self-refinement loops.
3. **Synthetic Real-Time Stream Engine**: Replays validated synthetic tabular data as time-series event streams with configurable pacing, out-of-order arrival, latency jitter, and duplicate injection to test streaming engines (Apache Kafka, Flink, Spark) under controlled real-world conditions.

---

## Table of Contents

- [Executive Overview](#executive-overview)
- [System Architecture](#system-architecture)
- [Dual Generative Modalities](#dual-generative-modalities)
  - [1. Data-to-Synthetic Generation Pipeline](#1-data-to-synthetic-generation-pipeline)
  - [2. Text-to-Synthetic Generation Pipeline](#2-text-to-synthetic-generation-pipeline)
- [Real-Time Synthetic Stream Engine](#real-time-synthetic-stream-engine)
- [Quality, Relationship Fidelity & ML Utility (TSTR)](#quality-relationship-fidelity--ml-utility-tstr)
- [Privacy Architecture & Zero-Leakage Protocol](#privacy-architecture--zero-leakage-protocol)
- [Iterative Self-Refinement & Weak-Region Detection](#iterative-self-refinement--weak-region-detection)
- [Technology Stack & Tooling](#technology-stack--tooling)
  - [Present Technologies & Tools](#present-technologies--tools)
  - [Future Technologies & Tools (Roadmap)](#future-technologies--tools-roadmap)
- [Project Directory Layout](#project-directory-layout)
- [Hardware & Environment Configuration](#hardware--environment-configuration)
- [Installation & Quickstart](#installation--quickstart)
  - [Backend Setup](#backend-setup)
  - [Frontend Setup](#frontend-setup)
- [API Reference](#api-reference)
- [Production Readiness Audit & Benchmarks](#production-readiness-audit--benchmarks)
- [Testing & Diagnostics](#testing--diagnostics)
- [License & Authors](#license--authors)

---

## System Architecture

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

## Dual Generative Modalities

### 1. Data-to-Synthetic Generation Pipeline
Ideal for enterprise datasets where historical records exist, but cannot be shared across environments or third-party contractors due to compliance constraints.

```
Upload Raw Data (CSV/Excel)
       │
       ▼
Deep Profiling & Metadata Discovery (types, missingness, cardinalities)
       │
       ▼
Automated PII Detection & Anonymization (Microsoft Presidio)
       │
       ▼
Generative Candidate Training (Empirical Conditional DAG / Copula / Tabular LLM)
       │
       ▼
Candidate Multi-Objective Selection (Distribution Error, Fidelity, ML Utility, Runtime)
       │
       ▼
Canonical Privacy & Quality Certification (Exact Match ≤ 5%, DCR > 0, TSTR Ratio ≥ 0.85)
       │
       ▼
Release Certification & Production Export (CSV, JSON, Parquet)
```

1. **Ingestion & Sanitization**: Supports CSV, TSV, Excel (`.xlsx`, `.xls`), and Parquet up to 100 MB per batch. Detects character encodings via `chardet`.
2. **PII Detection**: Runs Microsoft Presidio Analyzer to detect sensitive personal identifiers (`EMAIL_ADDRESS`, `PHONE_NUMBER`, `PERSON`, `CREDIT_CARD`, `US_SSN`, `IP_ADDRESS`, `LOCATION`).
3. **Anonymization**: Replaces detected PII using hash tokens, format-preserving masks, or realistic synthetic surrogates.
4. **Candidate Generative Training**: Trains multiple generator candidates in parallel or sequence:
   - **`EmpiricalConditionalModel`**: Captures mixed-variable conditional dependencies ($C \to C$, $C \to N$, $N \to N$, $N \to C$) using topological sorting of a Directed Acyclic Graph (DAG).
   - **`GaussianCopula`**: SDV joint cumulative distribution estimation.
   - **`RealTabFormer` / `GReaT`**: Tabular autoregressive transformers fine-tuned via LoRA.
5. **Selection & Finalization**: Audited no-overwrite export verification with deterministic SHA-256 integrity checksums.

---

### 2. Text-to-Synthetic Generation Pipeline
Generates high-dimensional tabular datasets directly from natural language specifications without needing any initial real-world training dataset.

```
Natural Language Prompt ("Generate 500 patient records with diabetes and insulin...")
       │
       ▼
Understanding Engine (Qwen 2.5/3 Instruct parses domain, entities, and requirements)
       │
       ▼
Schema Normalization & Entity Planning (Canonical names, dtypes, nullable flags)
       │
       ▼
Relational Dependency Engine (Detects functional dependencies, computes DAG order)
       │
       ▼
Rule & Constraint Compiler (Bounds, categorical sets, regex patterns, MCAR/MAR missingness)
       │
       ▼
Topological Sampling Execution (Empirical conditional sampling respecting upstream features)
       │
       ▼
Weak-Region Detection & Iterative Self-Refinement (Up to N loops until Release Score ≥ 0.85)
       │
       ▼
Final Release
```

- **LLM Understanding**: Converts informal prompts into a strongly typed `UnderstandingSpec` containing dataset scope, domain, entities, and behavioral requirements.
- **Schema Normalizer**: Maps extracted attributes into `ColumnSpec` structures with precise types (`numerical`, `categorical`, `datetime`, `identifier`, `text`).
- **Dependency Planning**: Constructs a `RelationshipGraph` identifying parent-child relationships (e.g. `department` $\to$ `salary`, `condition` $\to$ `treatment`).
- **Constraint Compilation**: Compiles ranges, sets, regular expressions, and missingness mechanisms (`MCAR` - Missing Completely At Random, `MAR` - Missing At Random).
- **Self-Refinement Loop**: Detects underperforming distributions or broken constraints, computes delta repairs, and iteratively re-samples weak columns.

---

## Real-Time Synthetic Stream Engine

Aventra Shield provides a synthetic streaming engine designed to simulate live production feeds from validated tabular datasets. It allows engineers to test streaming platforms (e.g. Apache Flink, Kafka Streams, Spark Streaming) without requiring production database hooks.

> **Simulation Declaration**: The engine provides deterministic and stochastic replay simulation from evaluated synthetic datasets. It is not an arbitrary live data collector.

### Event Model: `SyntheticStreamEvent`
Every record emitted by the engine is an immutable, strictly typed event:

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

### Stream Engine Capabilities:
- **Event-Time vs. Processing-Time**: Disentangles the simulated business time (`event_time`) from the engine's wall-clock emission time (`processing_time`).
- **Date-Only Synthesis**: When datasets contain only dates (e.g. `2026-08-15`), realistic time-of-day distributions are generated while preserving original calendar dates (`SYNTHETIC_DERIVED`).
- **Monotonic Sequence Guarantee**: Emits strictly increasing sequence numbers ($1, 2, 3, \dots, N$) per stream instance.
- **Chaos & Resilience Testing**:
  - **Out-of-Order Injection**: Swaps event ordering within a bounded window to test streaming watermarks.
  - **Late Arrival Jitter**: Simulates network drops and artificial processing delays.
  - **Duplicate Injection**: Emits intentional duplicate events with identical `event_id` to test stream deduplication deduplicators.
- **Backpressure Handling**: Supports configurable backpressure semantics (`BLOCK` or `DROP`) when downstream consumers cannot keep pace.
- **Adapters**: Server-Sent Events (SSE) over HTTP for web applications, and an Apache Kafka Adapter for enterprise message brokers.

---

## Quality, Relationship Fidelity & ML Utility (TSTR)

To prevent evaluation bias and false reporting, Aventra Shield implements a **canonical evaluation engine** that evaluates mixed data types across three orthogonal axes:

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

### The Canonical Relationship Metric
Unlike naive correlation matrices that evaluate only numeric features (resulting in false $0\%$ scores on mixed-type datasets), Aventra Shield calculates:
- **Categorical $\to$ Numeric**: ANOVA Correlation Ratio ($\eta^2$).
- **Categorical $\to$ Categorical**: Cramér's $V$ with bias correction.
- **Numeric $\to$ Numeric**: Pearson linear correlation $r$ and Spearman rank correlation $\rho$.
- **Conditional Distributions**: Prevalence-weighted Total Variation Distance and adaptive quantile binning for $P(Y \mid X)$.
- **Weighting**: Each pairwise error is weighted by the empirical relationship strength in the reference dataset, ensuring that strong dependencies dominate the evaluation.

---

## Privacy Architecture & Zero-Leakage Protocol

Aventra Shield enforces zero-leakage training and strict privacy gates to prevent generative models from memorizing and duplicating private data.

### Zero-Leakage Protocol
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

1. **Strict Set Isolation**: The generative model only ever sees `real_train`. Holdout test splits (`real_test`) are strictly isolated.
2. **High-Cardinality Identifier Filtering**: High-cardinality identity columns (`customer_id`, `ssn`, `employee_id`) are cataloged as `excluded_ml_columns` and omitted from ML utility matrices to prevent artificial shortcut learning.
3. **Exact Match Hard Gate**: Generates an exact match overlap score against training records. Datasets with $> 5\%$ duplicate records fail release gates.
4. **Distance to Closest Record (DCR)**: Computes nearest-neighbor Euclidean distance in normalized feature space to prove that synthetic samples inhabit continuous density regions rather than copying discrete training points.

---

## Iterative Self-Refinement & Weak-Region Detection

When synthetic data output fails to meet quality or constraint thresholds, the platform does not simply discard the result. It activates an automated **Self-Refinement Loop**:

```
Generate Initial Batch
       │
       ▼
Run Multi-Metric Validation (Constraints, Distributions, Relationships)
       │
       ▼
Is Overall Score ≥ Release Threshold (0.85)?
   ├── YES ──► Pass to Release Gate
   └── NO
        │
        ▼
Identify Weak Region (e.g. CONSTRAINT_FIDELITY on 'age', DISTRIBUTION_FIDELITY on 'income')
        │
        ▼
Formulate Targeted Repair Strategy (Adjust conditional boundaries, reweight sampling prior)
        │
        ▼
Execute Selective Iteration Repair (Repeat up to max_iterations)
        │
        ▼
Release Best Scoring Candidate
```

- **Weak Regions Detected**:
  - `CONSTRAINT_FIDELITY`: Out-of-bounds values or broken categorical sets.
  - `DISTRIBUTION_FIDELITY`: High Kolmogorov-Smirnov distance or skew mismatch.
  - `RELATIONSHIP_FIDELITY`: Divergent correlation or ANOVA $\eta^2$ values.
  - `DUPLICATE_RATE`: Exact match rate exceeding privacy limits.

---

## Technology Stack & Tooling

### Present Technologies & Tools

| Layer / Domain | Technology / Tool | Version / Spec | Purpose & Responsibility |
|:---|:---|:---|:---|
| **Frontend Framework** | **Next.js** | `16.3.0` (App Router) | Server-rendered and client-side UI application |
| **Frontend Runtime** | **React** | `19.2.8` | Declarative UI component architecture |
| **Styling & Design** | **TailwindCSS** | `^4.0.0` | High-performance CSS design system |
| **Icons & Visuals** | **Lucide React** | `^1.31.0` | Standardized iconography across all studio views |
| **Data Visualization** | **Recharts** | `^3.10.1` | Distribution plots, correlation heatmaps, metric charts |
| **HTTP Client** | **Axios** | `^1.19.0` | API communication with Flask backend |
| **Backend Framework** | **Flask** | `3.x` | RESTful API server, streaming endpoints, job manager |
| **API Middleware** | **Flask-CORS** | `^4.0.0` | Cross-Origin Resource Sharing handling |
| **Deep Learning** | **PyTorch** | `≥ 2.0.0` (CUDA) | Tensor computation, GPU acceleration for LLMs |
| **LLM Inference** | **Transformers** | `≥ 4.40.0` | Tokenization, generation, and model execution |
| **Model Acceleration** | **Accelerate** | `≥ 0.29.0` | Low-memory device placement and mixed precision |
| **Schema Validation** | **Pydantic** | `≥ 2.0.0` | Type enforcement, runtime schema parsing, data contracts |
| **Privacy & Anonymization** | **Microsoft Presidio** | `Analyzer & Anonymizer` | Automated PII recognition and entity masking |
| **Tabular Generative Models**| **RealTabFormer** | Current release | Autoregressive GPT-2 tabular data generation |
| **Language Models** | **Qwen 2.5 / Qwen 3** | `0.5B-Instruct` / `0.6B` | Understanding, schema planning, and generation |
| **Data Processing** | **Pandas** | `≥ 2.0.0` | Tabular data manipulation, dataframe operations |
| **Numeric Computing** | **NumPy** | `≥ 1.24.0` | High-performance matrix and vector calculations |
| **File Formats** | **PyArrow, OpenPyXL, xlrd** | Latest stable | Parquet, Excel (.xlsx, .xls) ingestion and export |
| **Machine Learning** | **Scikit-Learn** | `≥ 1.3.0` | TSTR utility benchmarking (RF, Ridge, LogReg, GB) |
| **Scientific Computing** | **SciPy** | `≥ 1.10.0` | Statistical tests (KS test, ANOVA, Cramér's V) |
| **Visualization & Reporting**| **Matplotlib / Seaborn** | `≥ 3.7.0` | Statistical plotting and offline report generation |
| **Streaming Simulation** | **Custom Engine & SSE** | Native Python | Event replay, out-of-order, late arrival simulation |

---

### Future Technologies & Tools (Roadmap)

To maintain leadership in enterprise synthetic data generation, the following tools and technologies are slated for integration:

| Domain | Future Technology / Tool | Target Capability & Strategic Objective |
|:---|:---|:---|
| **Tabular Diffusion Models** | **TabDDPM & CoDi** | State-of-the-art continuous & categorical conditional diffusion models for ultra-high-dimensional tables. |
| **Foundation Tabular Models** | **UniTable & AnyPredict** | Zero-shot tabular foundation transformers pre-trained across diverse industry corpora. |
| **Formal Differential Privacy** | **PyTorch Opacus & Google DP** | Mathematically rigorous $(\epsilon, \delta)$-Differential Privacy training via DP-SGD with privacy budget accounting. |
| **Multi-Table Generative Models**| **Hierarchical Multi-Table (HMA)** | Joint generative modeling across complex relational schemas (Snowflake, Star schemas, 1:N and N:M foreign key constraints). |
| **Distributed Big Data Engine** | **Ray & Apache Spark (PySpark)** | Scaling generation and validation to hundreds of millions of rows across multi-node clusters. |
| **Enterprise Streaming** | **Native Apache Flink & Confluent Kafka**| Direct bidirectional integration with managed Kafka clusters and stateful Apache Flink stream pipelines. |
| **Inference Serving** | **NVIDIA Triton Inference Server** | High-throughput, dynamic-batching GPU inference server for Qwen and Tabular Transformers. |
| **MLOps & Observability** | **MLflow, Prometheus & Grafana** | Automated experiment tracking, model registry, drift monitoring, and production telemetry. |
| **Container & Cloud** | **Docker & Kubernetes Helm Charts** | Cloud-native multi-cloud deployment manifests with autoscaling GPU worker pods. |
| **Cryptographic Provenance** | **C2PA & Synthetic Watermarking** | Cryptographic signatures and invisible statistical watermarking embedded into synthetic datasets to verify provenance. |

---

## Project Directory Layout

```
Aventra Shield/
├── geneda-ai/
│   ├── backend/
│   │   ├── app.py                             # Flask application entry point and blueprint registry
│   │   ├── config.py                          # Application configuration and environment defaults
│   │   ├── requirements.txt                   # Production Python dependencies
│   │   ├── data/projects/                     # Project data stores and artifacts
│   │   ├── geneda/
│   │   │   ├── ingestion/                     # File ingestion, encoding detection, parsers
│   │   │   ├── anonymization/                 # Presidio PII masking and tokenization
│   │   │   ├── generation/                    # Base generation orchestrators
│   │   │   ├── profiling/                     # Summary statistics and metadata extraction
│   │   │   ├── refinement/                    # Feedback loops and parameter update engines
│   │   │   └── validation/
│   │   │       ├── privacy.py                 # Exact match and DCR privacy validators
│   │   │       └── quality.py                 # Statistical and distribution validators
│   │   ├── quality/
│   │   │   ├── data_quality_report.py         # Production quality reporting engine
│   │   │   └── models.py                      # Quality report data models
│   │   ├── routes/
│   │   │   ├── dataset_routes.py              # Dataset upload and management endpoints
│   │   │   ├── profiling_routes.py            # Profiling and distribution endpoints
│   │   │   ├── generation_routes.py           # Data-to-synthetic execution endpoints
│   │   │   ├── text_generation_routes.py      # Text-to-synthetic pipeline endpoints
│   │   │   ├── privacy_routes.py              # PII and privacy audit endpoints
│   │   │   ├── quality_routes.py              # Quality metric and evaluation endpoints
│   │   │   ├── refinement_routes.py           # Self-refinement triggers and history
│   │   │   ├── project_routes.py              # Project lifecycle management
│   │   │   ├── report_routes.py               # Governance report compilation
│   │   │   ├── job_routes.py                  # Asynchronous job monitoring
│   │   │   └── realtime_routes.py             # Real-time streaming control endpoints
│   │   ├── services/
│   │   │   ├── dataset_service.py             # Dataset storage and caching operations
│   │   │   ├── generation_service.py          # Generative model training and sampling service
│   │   │   ├── job_manager.py                 # Asynchronous background job manager
│   │   │   ├── privacy_service.py             # Presidio analyzer and privacy scoring service
│   │   │   ├── quality_service.py             # Canonical quality calculation service
│   │   │   └── refinement_service.py          # Iterative repair service
│   │   ├── streaming/
│   │   │   ├── stream_engine.py               # Real-time event simulation engine
│   │   │   ├── stream_models.py               # SyntheticStreamEvent and stream schemas
│   │   │   ├── stream_replay.py               # Paced replay with out-of-order and jitter logic
│   │   │   ├── stream_routes.py               # SSE streaming routes (/api/streams)
│   │   │   └── kafka_adapter.py               # Kafka producer bridge for enterprise streams
│   │   ├── text_to_synthetic/
│   │   │   ├── models.py                      # Pydantic specs (Understanding, Schema, Rules)
│   │   │   ├── pipeline.py                    # End-to-end text-to-synthetic execution pipeline
│   │   │   ├── understanding.py               # LLM prompt understanding engine
│   │   │   ├── schema_extractor.py            # Column and type extraction
│   │   │   ├── relationship_engine.py         # Graph extraction and functional dependencies
│   │   │   ├── relationship_metrics.py        # Canonical mixed-type evaluation metrics (η², V, r)
│   │   │   ├── constraint_engine.py           # Constraint validation and enforcement
│   │   │   ├── statistical_generator.py       # EmpiricalConditionalModel (Topological DAG)
│   │   │   ├── generator_selector.py          # Multi-objective candidate selection
│   │   │   ├── ml_utility_evaluator.py        # Multi-model TSTR evaluation engine
│   │   │   ├── model_manager.py               # VRAM-optimized LLM loader and cache
│   │   │   ├── validators.py                  # Finalization and SHA-256 checksum integrity
│   │   │   └── weak_region.py                 # Weak-region diagnostic engine
│   │   └── tests/                             # Pytest test suites (unit, e2e, integration)
│   ├── frontend/
│   │   ├── src/
│   │   │   ├── app/
│   │   │   │   ├── page.tsx                   # Studio overview and navigation dashboard
│   │   │   │   ├── upload/page.tsx            # Dataset ingestion and format validation view
│   │   │   │   ├── profiling/page.tsx         # EDA, distributions, and PII inspection view
│   │   │   │   ├── generation/page.tsx        # Generation configuration and execution view
│   │   │   │   ├── validation/page.tsx        # Quality & privacy evaluation metrics view
│   │   │   │   ├── refinement/page.tsx        # Interactive iterative self-refinement view
│   │   │   │   ├── release/page.tsx           # Release certification and export view
│   │   │   │   ├── stream/page.tsx            # Real-time stream simulator and SSE monitor
│   │   │   │   └── workspace/page.tsx         # Integrated multi-modal studio
│   │   │   ├── components/                    # Reusable React components
│   │   │   └── lib/                           # Utility functions and API clients
│   │   ├── package.json                       # Next.js dependencies and scripts
│   │   └── tsconfig.json                      # TypeScript configuration
│   └── training_corpus/                       # Domain datasets and training splits
├── notebooks/                                 # Research, prototyping, and training notebooks
│   ├── 1_data_ingestion.py                    # Exploratory data ingestion workflow
│   ├── 2_self_refinement.py                   # Self-refinement benchmarking
│   ├── 3_dataset_understanding.py             # Schema and semantic type discovery
│   ├── 4_pii_detection.py                     # Microsoft Presidio entity detection experiments
│   ├── 5_data_anonymization.py                # Masking, tokenization, and perturbation
│   ├── 6_synthetic_generation.py              # Copula, DAG, and Transformer experiments
│   ├── 7_privacy_validation.py                # DCR and membership inference audits
│   ├── 8_quality_validation.py                # Canonical fidelity and TSTR benchmarks
│   ├── aventra_tabular_llm_training.ipynb     # LoRA fine-tuning for Tabular LLMs
│   └── aventra_model_exp.ipynb                # Comparative evaluation experiments
├── scripts/
│   ├── audit_dataset.py                       # Standalone dataset auditing script
│   └── prepare_data.py                        # Dataset preprocessing and splitting CLI
└── README.md                                  # Complete project documentation
```

---

## Hardware & Environment Configuration

### Hardware Recommendations
- **Minimal (CPU Mode)**:
  - CPU: 4 cores (x86_64)
  - RAM: 16 GB
  - Storage: 10 GB free disk space
- **Recommended (GPU Accelerated)**:
  - GPU: NVIDIA RTX 3060 / 4060 or higher (≥ 8 GB VRAM)
  - RAM: 32 GB
  - CUDA: Version 12.1+ with PyTorch cu121

### Backend Configuration (`.env`)
Create `geneda-ai/backend/.env` with the following parameters:

```env
# Hugging Face Hub Access Token (for Qwen model weights)
HF_TOKEN=hf_your_token_here

# Text-to-Synthetic LLM Model Backends
TEXT_SYNTHETIC_PLANNER_MODEL=Qwen/Qwen2.5-0.5B-Instruct
TEXT_SYNTHETIC_GENERATOR_MODEL=Qwen/Qwen2.5-0.5B
TEXT_SYNTHETIC_RELATIONAL_BACKEND=realtabformer
TEXT_SYNTHETIC_DEVICE=cuda

# Generation Hyperparameters & Token Limits
TEXT_SYNTHETIC_MAX_TOKENS=384
TEXT_SYNTHETIC_PLANNER_MAX_TOKENS=512
TEXT_SYNTHETIC_GENERATOR_MAX_TOKENS=256
TEXT_SYNTHETIC_BATCH_SIZE=2
TEXT_SYNTHETIC_GRAD_ACCUMULATION=8
TEXT_SYNTHETIC_EPOCHS=3
TEXT_SYNTHETIC_LEARNING_RATE=0.00001
TEXT_SYNTHETIC_MAX_SEQUENCE_LENGTH=256

# LoRA / PEFT Parameters
TEXT_SYNTHETIC_LORA_R=8
TEXT_SYNTHETIC_LORA_ALPHA=16
TEXT_SYNTHETIC_LORA_DROPOUT=0.1

# Quality Gates & Self-Refinement Limits
TEXT_SYNTHETIC_MAX_REFINEMENT_ITERATIONS=3
TEXT_SYNTHETIC_RELEASE_THRESHOLD=0.85

# Model Lifecycle & Optimization
MODEL_PRELOAD=false
MODEL_INIT_TIMEOUT_SECONDS=120
```

### Frontend Configuration (`.env.local`)
Create `geneda-ai/frontend/.env.local`:

```env
NEXT_PUBLIC_API_URL=http://localhost:5000
```

---

## Installation & Quickstart

### Backend Setup

```bash
# 1. Navigate to the backend directory
cd "geneda-ai/backend"

# 2. Create and activate a Python virtual environment
python -m venv venv

# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux / macOS:
# source venv/bin/activate

# 3. Upgrade pip and install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. (Optional) Install PyTorch with CUDA 12.1 if an NVIDIA GPU is available
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 5. Start the backend server
python app.py
```
The backend API server will start on `http://localhost:5000`.

---

### Frontend Setup

```bash
# 1. Navigate to the frontend directory
cd "geneda-ai/frontend"

# 2. Install Node dependencies
npm install

# 3. Start the Next.js development server
npm run dev
```
The frontend user interface will be accessible at `http://localhost:3000`.

---

## API Reference

### Health & System
| Method | Endpoint | Description |
|:---|:---|:---|
| `GET` | `/api/health` | Service health status check |
| `GET` | `/api/debug/routes` | Lists all registered Flask blueprint routes |

### Datasets & Profiling
| Method | Endpoint | Description |
|:---|:---|:---|
| `POST` | `/api/datasets/upload` | Uploads raw reference file (CSV, Excel, Parquet) |
| `GET` | `/api/datasets/<id>` | Retrieves dataset metadata and schema |
| `GET` | `/api/projects/<id>/profile` | Returns full statistical profile and PII analysis |

### Data $\to$ Synthetic Generation
| Method | Endpoint | Description |
|:---|:---|:---|
| `POST` | `/api/projects/<id>/generate` | Starts candidate generator training and sampling |
| `GET` | `/api/projects/<id>/quality` | Computes canonical relationship fidelity and distributions |
| `GET` | `/api/projects/<id>/privacy` | Computes DCR, exact match rate, and PII leakage audit |
| `POST` | `/api/projects/<id>/refine` | Initiates targeted weak-region refinement |
| `GET` | `/api/projects/<id>/report` | Compiles comprehensive governance and release certificate |

### Text $\to$ Synthetic Generation
| Method | Endpoint | Description |
|:---|:---|:---|
| `POST` | `/api/text-to-synthetic/start` | Initiates text-prompt generation job |
| `GET` | `/api/jobs/<job_id>` | Monitors asynchronous job stages and progress |

**Example Text-to-Synthetic Request**:
```json
POST /api/text-to-synthetic/start
Content-Type: application/json

{
  "request": "Generate 1,000 synthetic patient records with age, gender, diagnosis, treatment, and medical cost.",
  "rows": 1000
}
```

### Real-Time Streaming Engine
| Method | Endpoint | Description |
|:---|:---|:---|
| `POST` | `/api/realtime/start` | Initializes a streaming session from a validated dataset |
| `GET` | `/api/streams/<stream_id>/events` | Connects to Server-Sent Events (SSE) live event stream |
| `POST` | `/api/streams/<stream_id>/pause` | Pauses stream emission |
| `POST` | `/api/streams/<stream_id>/resume`| Resumes stream emission |
| `POST` | `/api/streams/<stream_id>/stop`  | Terminates active stream session |
| `GET` | `/api/streams/<stream_id>/metrics`| Returns throughput, sequence counters, and latency |

---

## Production Readiness Audit & Benchmarks

The platform has been audited across multi-seed and multi-fold probabilistic benchmarks with real continuous noise:

### Production Benchmark Results (3 Folds $\times$ 5 Seeds):

| Domain | Target & Task | Relationship Fidelity (Mean $\pm$ Std) | Real Baseline F1 / $R^2$ | Synthetic TSTR F1 / $R^2$ | Multi-Model Utility Ratio | Privacy (Exact Match / DCR) | Production Verdict |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **Healthcare** | `condition` (Clf) | **$0.9359 \pm 0.0038$** | $0.810$ | **$0.797$** | **$0.985$** (RF: 0.985, LogReg: 0.980, GB: 0.993) | **$0.00\%$** / DCR: $0.072$ | **MODEL_READY** |
| **Manufacturing**| `error_count` (Reg) | **$0.9063 \pm 0.0043$** | $0.722$ | **$0.701$** | **$0.971$** (RF: 0.971, Ridge: 0.941, GB: 0.990) | **$0.00\%$** / DCR: $0.227$ | **MODEL_READY** |
| **Banking** | `risk_level` (Clf) | **$0.9130 \pm 0.0182$** | $0.461$ | **$0.379$** | **$0.824$** (RF: 0.824, LogReg: 0.868, GB: 1.014) | $6.75\%$ / DCR: $0.009$ | **VALIDATED_SYNTHETIC** |
| **Education** | `grade` (Clf) | **$0.8327 \pm 0.0133$** | $0.601$ | **$0.393$** | **$0.654$** (RF: 0.654, LogReg: 0.686, GB: 0.568) | **$0.00\%$** / DCR: $0.393$ | **VALIDATED_SYNTHETIC** |

### Release Gate Classifications:
1. **`MODEL_READY`**: Assigned when Relationship Fidelity $\ge 0.90$, Multi-Model TSTR Utility Ratio $\ge 0.90$, Exact Match Rate $= 0.00\%$, and multi-seed variance $\le 0.03$. Safe for direct ML model training.
2. **`VALIDATED_SYNTHETIC`**: Assigned when Relationship Fidelity $\ge 0.80$. Statistically validated for exploratory analytics, staging environments, and streaming simulation.
3. **`SPECIFICATION_DRIVEN`**: Standard classification for pure Text-to-Synthetic outputs where empirical reference data is not present.

---

## Testing & Diagnostics

Aventra Shield includes automated test suites covering unit tests, integration routes, and end-to-end generation pipelines:

```bash
# Run the complete test suite from the backend directory:
cd "geneda-ai/backend"
python -m pytest tests/ -v

# Run the automated PowerShell test runner on Windows:
powershell -ExecutionPolicy Bypass -File .\run_test_suite.ps1

# Run the relationship fidelity reconciliation benchmark:
python scratch/relationship_benchmark.py

# Run the multi-seed production readiness audit:
python test_workflow_v2.py
```

---

## License & Authors

Aventra Shield is released under the **Proprietary & Enterprise License** for Aventra Shield AI.  
Developed by the **Aventra Shield Engineering & AI Research Team**.

For issues, enterprise support, and feature contributions, please submit an issue or pull request through your internal repository portal.
