# Aventra Shield: Synthetic Data Generation

Aventra Shield is an advanced platform for synthetic data generation and privacy preservation. It supports two main generation modes:

## Generation Modes

### 1. Data → Synthetic Data Generation
Uses existing dataset uploads (CSV) to profile, learn, and generate highly realistic synthetic copies that preserve multivariate relationships without exposing PII.
- **Workflow**: Upload -> Profile -> Configure Objective -> Generate -> Validate Privacy & Quality -> Release
- **Backend Flow**: Handled via standard `dataset_service`, `generation_service`, etc. Uses standard SDV/tabular architectures.

### 2. Text → Synthetic Data Generation
Generates synthetic data from pure natural language descriptions without needing an initial dataset. It uses a custom text-understanding architecture backed by a large language model.
- **Workflow**: Provide Text Prompt -> Configure Rows -> Generate -> Validate Constraints/Distributions -> Iteratively Refine -> Release
- **Backend Flow**: Handled via `backend/text_to_synthetic`. 
  - **Understanding**: Parses raw text to `UnderstandingSpec` (via Qwen3-1.7B).
  - **Schema/Relationships**: Extracts exact schema types, constraints, and dependencies.
  - **Generator**: Scalable generator executing rules dynamically, keeping constraints intact.
  - **Refinement**: Implements self-refinement loops to repair weak regions iteratively until the release gate score (default 0.85) is met.

## Architecture

- **Frontend**: Next.js (React), TailwindCSS.
- **Backend**: Python (Flask).
- **Core Engine**: PyTorch, Transformers, pandas.

## Configuration

Set the following environment variables in `.env.local` or environment for Text->Synthetic behaviors:
- `TEXT_SYNTHETIC_LLM_MODEL`: (Default: `Qwen/Qwen3-1.7B`) The LLM used for understanding text, extracting schema, and inferring categorical specs.
- `TEXT_SYNTHETIC_MAX_ROWS`: Maximum rows allowed.
- `TEXT_SYNTHETIC_BATCH_SIZE`: Generation batch size (Default: `100`).
- `TEXT_SYNTHETIC_MAX_REFINEMENT_ITERATIONS`: Limits self-refinement loops (Default: `5`).
- `TEXT_SYNTHETIC_MIN_RELEASE_SCORE`: Passing threshold (Default: `0.85`).

## API Endpoints

### Data to Synthetic
- `POST /api/projects/<project_id>/generate`
- `GET /api/jobs/<job_id>`

### Text to Synthetic
- `POST /api/text-to-synthetic/start`: Initiates a Text->Synthetic job. Requires `{"request": "prompt string", "rows": 1000}`.
- `GET /api/jobs/<job_id>`: Monitors standard progress states (`queued`, `understanding`, `schema`, `relationships`, `rules`, `planning`, `generation`, `validation`, `refinement`, `release`, `completed`).

## Testing

Run tests using pytest from the `backend/` directory:
```bash
cd backend
python -m pytest tests/
```
