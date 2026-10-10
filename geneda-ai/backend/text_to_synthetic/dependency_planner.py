import json
import logging
from typing import Optional, Dict, Any, List
from .models import DatasetSpecification, TargetSpecification, DependencyGraph
from .model_manager import get_planner

logger = logging.getLogger(__name__)

def plan_dependencies(spec: DatasetSpecification, user_prompt: str, reference_stats: Optional[Dict[str, Any]] = None) -> (DependencyGraph, Optional[TargetSpecification]):
    """
    Infers target column and inter-column dependencies from the prompt and specification.
    Does NOT use domain-specific hardcoded rules.
    """
    logger.info("Running Dependency Planner...")
    planner = get_planner()
    
    # Construct a schema summary
    columns_summary = []
    for col in spec.schema.columns:
        desc = getattr(col, 'description', '')
        columns_summary.append(f"- {col.name} ({col.data_type}): {desc}")
        
    schema_text = "\n".join(columns_summary)
    
    ref_info = ""
    if reference_stats:
        ref_info = f"\n\nReference Data Associations:\n{json.dumps(reference_stats, indent=2)}"
        
    prompt = f"""You are a generic data dependency planning engine. Analyze the following user prompt and schema to infer the likely machine learning target and the predictive dependencies between columns.

User Prompt:
"{user_prompt}"

Dataset Schema:
{schema_text}{ref_info}

Task 1: Detect if the user wants to predict a specific target/outcome (e.g. churn, risk, price, grade, defect). If so, specify the column name and task_type ('classification' or 'regression'). If no target is implied, leave it empty.
Task 2: List the logical dependencies where one or more features strongly influence another column. Pay particular attention to explicit user requests (e.g., "risk depends on transaction amount").
- For relationship descriptors, use one of: "positive_probability", "negative_probability", "monotonic", "conditional", "threshold", "category_conditional", "temporal", "entity_conditional".
- If a dependency is explicitly requested by the user prompt, set "source_origin" to "USER_PROMPT". Otherwise, "SEMANTIC".
- Do NOT create loops.

Return ONLY a valid JSON object matching this structure exactly (no markdown formatting, no explanation):
{{
    "target": {{
        "column": "column_name",
        "task_type": "classification" // or regression
    }},
    "dependencies": [
        {{
            "source": "feature_column",
            "target": "affected_column",
            "type": "positive_probability",
            "strength": "high", // high, medium, low
            "source_origin": "USER_PROMPT" // or SEMANTIC
        }}
    ]
}}
If there is no target, set "target" to null.
"""

    try:
        response = planner.generate(prompt)
        # Clean response if it contains markdown code blocks
        if "```json" in response:
            response = response.split("```json")[1].split("```")[0].strip()
        elif "```" in response:
            response = response.split("```")[1].strip()
            
        plan_dict = json.loads(response)
        
        # Parse Target
        target_spec = None
        if plan_dict.get("target") and plan_dict["target"].get("column"):
            t_col = plan_dict["target"]["column"]
            # Verify the column exists in schema
            if any(c.name == t_col for c in spec.schema.columns):
                target_spec = TargetSpecification(
                    target_column=t_col,
                    task_type=plan_dict["target"].get("task_type", "classification"),
                    candidate_features=[d["source"] for d in plan_dict.get("dependencies", []) if d["target"] == t_col],
                    expected_relationships=[]
                )
                logger.info(f"[DEPENDENCY PLANNER] Target detected: {t_col} ({target_spec.task_type})")
            
        # Parse Dependencies
        dependencies = []
        for d in plan_dict.get("dependencies", []):
            dependencies.append(d) # For now we just keep them as raw dicts or cast them
            
        # Convert to a basic DependencyGraph object
        # In a full implementation, we'd map this to a formal Pydantic model
        dep_graph = DependencyGraph(dependencies=dependencies)
        
        return dep_graph, target_spec
        
    except Exception as e:
        logger.warning(f"[DEPENDENCY PLANNER] Failed to parse dependency plan: {e}. Defaulting to no dependencies.")
        return DependencyGraph(dependencies=[]), None
