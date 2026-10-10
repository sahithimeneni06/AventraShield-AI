import pandas as pd
import numpy as np
import logging
from typing import Dict, Any, List, Optional

from .models import GeneratorContext, ColumnSpec, ValidationReport
from .categorical_engine import sample_categorical, get_domain_priors

logger = logging.getLogger(__name__)

from .identifier_strategy import IdentifierStrategy

def _get_id_prefix(col_name: str) -> str:
    """Generate a prefix for identifier columns based on column name."""
    return IdentifierStrategy.get_prefix(col_name).rstrip("-")

def _normalize_semantic_type(raw: str, col_name: str = "") -> str:
    """Normalize semantic type strings to standard types."""
    lower_col = col_name.lower() if col_name else ""
    
    # Check identifier first to ensure ID columns are never misclassified as text/categorical
    if IdentifierStrategy.is_identifier_column(col_name, raw):
        return "identifier"
        
    _KNOWN = {"identifier", "categorical", "integer", "float", "date", "time", "datetime", "boolean", "text", "numeric"}
    _ALIASES = {
        "number": "float", "enum": "categorical", "string": "text", "str": "text",
        "int": "integer", "bool": "boolean", "timestamp": "datetime", "id": "identifier",
        "varchar": "text", "decimal": "float", "double": "float",
    }
    cleaned = raw.strip().lower().split("|")[0].strip()
    
    if cleaned in _KNOWN:
        return cleaned
    if cleaned in _ALIASES:
        return _ALIASES[cleaned]
        
    # Explicit E-commerce Temporal Rules
    if any(k in lower_col for k in ["delivery_time", "delivery_days", "shipping_days", "duration", "lead_time"]):
        return "integer"
    if any(k in lower_col for k in ["purchase_date", "order_date", "transaction_date", "delivery_date", "ship_date"]):
        return "datetime"
        
    if "date" in lower_col or "time" in lower_col or "date" in cleaned or "time" in cleaned:
        return "datetime"
        
    if "price" in lower_col or "amount" in lower_col or "cost" in lower_col or "total" in lower_col or "balance" in lower_col:
        return "float"
        
    if "quantity" in lower_col or "qty" in lower_col or "count" in lower_col or "age" in lower_col:
        return "integer"
        
    if "status" in lower_col or "reason" in lower_col or "category" in lower_col or "type" in lower_col or "state" in lower_col:
        return "categorical"
        
    return "text"

def _generate_column(col_name: str, norm_type: str, col_spec: ColumnSpec, context: GeneratorContext, row_count: int, rng: np.random.Generator) -> np.ndarray:
    is_entity = getattr(col_spec, 'is_entity_key', False) or IdentifierStrategy.is_entity_key(col_name)
    if is_entity or norm_type == "identifier" or IdentifierStrategy.is_identifier_column(col_name, norm_type):
        return IdentifierStrategy.generate_identifiers(
            col_name=col_name,
            row_count=row_count,
            rng=rng,
            is_entity=is_entity
        )
    
    if norm_type == "categorical":
        cats = col_spec.categories if col_spec.categories else (context.categorical_specs.get(col_name) or [])
        if not cats:
            prior = get_domain_priors(col_name.lower())
            if prior:
                cats = list(prior.keys())
            else:
                cats = ["A", "B", "C"]
        return np.array(sample_categorical(col_name.lower(), cats, row_count, rng=rng))
        
    if norm_type in ("integer", "float", "numeric"):
        min_val = float(col_spec.min_value) if col_spec.min_value is not None else 1.0
        max_val = float(col_spec.max_value) if col_spec.max_value is not None else 1000.0
        if "amount" in col_name.lower() or "balance" in col_name.lower() or "salary" in col_name.lower():
            # Log-normal distribution
            mu, sigma = 4.8, 0.9
            amounts = rng.lognormal(mean=mu, sigma=sigma, size=row_count)
            amounts = np.clip(amounts, min_val, max_val)
            if norm_type == "integer":
                return np.round(amounts).astype(int)
            return np.round(amounts, 2)
        else:
            if norm_type == "integer":
                return rng.integers(int(min_val), int(max_val) + 1, size=row_count)
            return rng.uniform(min_val, max_val, size=row_count)
            
    if norm_type in ("date", "datetime", "time"):
        start = pd.Timestamp("2024-01-01").value // 10**9
        end = pd.Timestamp("2025-12-31").value // 10**9
        times = rng.integers(start, end, size=row_count)
        return pd.to_datetime(times, unit='s').strftime("%Y-%m-%d").values
        
    if norm_type == "boolean":
        return rng.choice([True, False], size=row_count)
        
    # Generic text fallback without leaking schema labels
    if "name" in col_name.lower():
        firsts = ["John", "Jane", "Alice", "Bob", "Charlie", "Diana"]
        lasts = ["Smith", "Doe", "Johnson", "Brown", "Taylor", "Anderson"]
        return np.array([f"{rng.choice(firsts)} {rng.choice(lasts)}" for _ in range(row_count)])
    elif "city" in col_name.lower():
        cities = ["New York", "London", "Tokyo", "Paris", "Berlin", "Sydney"]
        return rng.choice(cities, size=row_count)
    elif "country" in col_name.lower():
        countries = ["USA", "UK", "Japan", "France", "Germany", "Australia"]
        return rng.choice(countries, size=row_count)
    else:
        prior = get_domain_priors(col_name.lower())
        if prior:
            cats = list(prior.keys())
            return np.array(sample_categorical(col_name.lower(), cats, row_count, rng=rng))
            
        # Safe Fallback Mechanism
        logger.info(f"[DOMAIN PRIOR] Falling back safely for unknown canonical column '{col_name}' with semantic type '{norm_type}'")
        if norm_type == "categorical":
            cats = [f"Type {chr(65+i)}" for i in range(5)]
            return rng.choice(cats, size=row_count)
        elif norm_type in ("integer", "float", "numeric"):
            if norm_type == "integer":
                return rng.integers(1, 1000, size=row_count)
            return np.round(rng.uniform(1.0, 1000.0, size=row_count), 2)
        elif norm_type in ("date", "datetime"):
            start = pd.Timestamp("2024-01-01").value // 10**9
            end = pd.Timestamp("2024-12-31").value // 10**9
            times = rng.integers(start, end, size=row_count)
            return pd.to_datetime(times, unit='s').strftime("%Y-%m-%d %H:%M:%S").values
        elif norm_type == "boolean":
            return rng.choice([True, False], size=row_count)
        
        # Absolute last resort generic text — use IdentifierStrategy or clean alphanumeric tokens (NO Greek letters)
        if IdentifierStrategy.is_identifier_column(col_name):
            return IdentifierStrategy.generate_identifiers(col_name, row_count, rng)
            
        return np.array([f"VAL-{rng.integers(10000, 99999)}" for _ in range(row_count)])

class EmpiricalConditionalModel:
    """Learns multivariate empirical conditional distributions from reference data or deterministic priors."""
    def __init__(self):
        self.cat_to_cat = {}
        self.cat_to_num = {}
        self.num_to_num = {}
        self.num_to_cat = {}
        self.multivariate_models = {} # tgt -> (model, feature_cols, residual_std, min_val, max_val)

    def fit(self, ref_df: pd.DataFrame, dependencies: List[Dict[str, Any]]):
        if ref_df is None or len(ref_df) == 0:
            return
            
        # Group dependencies by target
        target_to_deps = {}
        for dep in dependencies:
            tgt = dep.get("target") if isinstance(dep, dict) else getattr(dep, "target", None)
            if tgt:
                target_to_deps.setdefault(tgt, []).append(dep)
                
        for dep in dependencies:
            src = dep.get("source") if isinstance(dep, dict) else getattr(dep, "source", None)
            tgt = dep.get("target") if isinstance(dep, dict) else getattr(dep, "target", None)
            if not src or not tgt or src not in ref_df.columns or tgt not in ref_df.columns:
                continue
                
            src_is_num = pd.api.types.is_numeric_dtype(ref_df[src]) and ref_df[src].nunique() > 8
            tgt_is_num = pd.api.types.is_numeric_dtype(ref_df[tgt]) and ref_df[tgt].nunique() > 8
            
            clean = ref_df[[src, tgt]].dropna()
            if len(clean) < 5:
                continue
                
            # 1. Cat -> Cat (with Laplace smoothing)
            if not src_is_num and not tgt_is_num:
                ct = pd.crosstab(clean[src], clean[tgt])
                # Laplace smoothing alpha=0.01
                ct_smoothed = (ct + 0.01).div(ct.sum(axis=1) + 0.01 * ct.shape[1], axis=0)
                self.cat_to_cat[(src, tgt)] = ct_smoothed.to_dict(orient="index")
                
            # 2. Cat -> Num (with Bayesian shrinkage for sparse categories)
            elif not src_is_num and tgt_is_num:
                stats = {}
                global_mean = float(clean[tgt].mean())
                global_std = float(clean[tgt].std()) if clean[tgt].std() > 0 else 1.0
                
                for cat_val, grp in clean.groupby(src):
                    k = len(grp)
                    m = float(grp[tgt].mean())
                    s = float(grp[tgt].std()) if k > 1 else (global_std * 0.2)
                    if np.isnan(s) or s == 0:
                        s = global_std * 0.2
                        
                    # Bayesian shrinkage: shrink toward global distribution if count is small
                    if k < 5:
                        weight = k / 5.0
                        m = weight * m + (1.0 - weight) * global_mean
                        s = weight * s + (1.0 - weight) * global_std
                        
                    stats[cat_val] = (m, s, float(grp[tgt].min()), float(grp[tgt].max()))
                self.cat_to_num[(src, tgt)] = stats
                
            # 3. Num -> Num (Linear / Piecewise regression with residual variance)
            elif src_is_num and tgt_is_num:
                x = pd.to_numeric(clean[src], errors="coerce").values
                y = pd.to_numeric(clean[tgt], errors="coerce").values
                if np.std(x) > 0:
                    slope, intercept = np.polyfit(x, y, deg=1)
                    residuals = y - (slope * x + intercept)
                    res_std = float(np.std(residuals))
                    self.num_to_num[(src, tgt)] = (float(slope), float(intercept), res_std, float(clean[tgt].min()), float(clean[tgt].max()))
                    
            # 4. Num -> Cat (Adaptive quantile bin transition matrix)
            elif src_is_num and not tgt_is_num:
                try:
                    q_bins = min(5, clean[src].nunique())
                    if q_bins >= 2:
                        _, bin_edges = pd.qcut(clean[src], q=q_bins, retbins=True, duplicates="drop")
                        bin_edges[0] = -np.inf
                        bin_edges[-1] = np.inf
                        clean["_bin"] = pd.cut(clean[src], bins=bin_edges)
                        ct = pd.crosstab(clean["_bin"], clean[tgt])
                        ct_smoothed = (ct + 0.01).div(ct.sum(axis=1) + 0.01 * ct.shape[1], axis=0)
                        self.num_to_cat[(src, tgt)] = (bin_edges, ct_smoothed)
                except Exception:
                    pass

    def sample_conditioned(
        self,
        tgt: str,
        norm_type: str,
        col_spec: ColumnSpec,
        df: pd.DataFrame,
        dependencies: List[Dict[str, Any]],
        row_count: int,
        rng: np.random.Generator,
        context: GeneratorContext
    ) -> np.ndarray:
        for dep in dependencies:
            src = dep.get("source") if isinstance(dep, dict) else getattr(dep, "source", None)
            if not src or src not in df.columns:
                continue
                
            # Cat -> Cat
            if (src, tgt) in self.cat_to_cat:
                trans = self.cat_to_cat[(src, tgt)]
                src_vals = df[src].values
                result = []
                for val in src_vals:
                    probs_dict = trans.get(val)
                    if probs_dict:
                        cats = list(probs_dict.keys())
                        probs = list(probs_dict.values())
                        sum_p = sum(probs)
                        norm_p = [p / sum_p for p in probs] if sum_p > 0 else None
                        result.append(rng.choice(cats, p=norm_p))
                    else:
                        result.append(_generate_column(tgt, norm_type, col_spec, context, 1, rng)[0])
                return np.array(result)
                
            # Cat -> Num (Preserves exact group means, stds, and quantiles)
            if (src, tgt) in self.cat_to_num:
                stats = self.cat_to_num[(src, tgt)]
                src_vals = df[src].values
                result = []
                for val in src_vals:
                    if val in stats:
                        m, s, mi, ma = stats[val]
                        sampled = rng.normal(m, max(s, 1e-4))
                        result.append(np.clip(sampled, mi, ma))
                    else:
                        result.append(_generate_column(tgt, norm_type, col_spec, context, 1, rng)[0])
                res_arr = np.array(result)
                if norm_type == "integer":
                    return np.round(res_arr).astype(int)
                return np.round(res_arr, 2)
                
            # Num -> Num
            if (src, tgt) in self.num_to_num:
                slope, intercept, res_std, mi, ma = self.num_to_num[(src, tgt)]
                src_vals = pd.to_numeric(df[src], errors="coerce").values
                pred = slope * src_vals + intercept
                noise = rng.normal(0, max(res_std, 1e-4), size=len(src_vals))
                res_arr = np.clip(pred + noise, mi, ma)
                if norm_type == "integer":
                    return np.round(res_arr).astype(int)
                return np.round(res_arr, 2)
                
            # Num -> Cat
            if (src, tgt) in self.num_to_cat:
                bin_edges, ct = self.num_to_cat[(src, tgt)]
                src_vals = pd.to_numeric(df[src], errors="coerce").values
                binned = pd.cut(src_vals, bins=bin_edges)
                result = []
                for b in binned:
                    if b in ct.index:
                        row_probs = ct.loc[b].to_dict()
                        cats = list(row_probs.keys())
                        probs = list(row_probs.values())
                        sum_p = sum(probs)
                        norm_p = [p / sum_p for p in probs] if sum_p > 0 else None
                        result.append(rng.choice(cats, p=norm_p))
                    else:
                        result.append(_generate_column(tgt, norm_type, col_spec, context, 1, rng)[0])
                return np.array(result)
                
        # Default specification-driven conditioned generator if no empirical model exists
        return _generate_conditioned_column(tgt, norm_type, col_spec, df, dependencies, row_count, rng, context)


def _generate_conditioned_column(
    col_name: str, 
    norm_type: str, 
    col_spec: ColumnSpec, 
    df: pd.DataFrame, 
    dependencies: List[Dict[str, Any]], 
    row_count: int, 
    rng: np.random.Generator,
    context: GeneratorContext
) -> np.ndarray:
    """Generate column values conditioned on its source dependencies for Text-Only mode."""
    base_score = np.zeros(row_count)
    for dep in dependencies:
        source_col = dep.get("source")
        if not source_col or source_col not in df.columns:
            continue
            
        source_series = df[source_col]
        if pd.api.types.is_numeric_dtype(source_series):
            s_min, s_max = source_series.min(), source_series.max()
            if s_max > s_min:
                normalized = (source_series - s_min) / (s_max - s_min)
            else:
                normalized = np.zeros(row_count)
        else:
            cats = sorted(source_series.dropna().unique())
            n_c = len(cats)
            cat_weights = {c: (i / max(1, n_c - 1) * 2.0 - 1.0) for i, c in enumerate(cats)}
            normalized = source_series.map(cat_weights).fillna(0).values
            
        rel_type = dep.get("type", "positive_probability")
        if rel_type in ("positive_probability", "monotonic"):
            base_score += normalized * 1.5
        elif rel_type == "negative_probability":
            base_score -= normalized * 1.5
        else:
            base_score += normalized
            
    if base_score.max() > base_score.min():
        base_score = 4 * ((base_score - base_score.min()) / (base_score.max() - base_score.min())) - 2
    
    if norm_type == "categorical":
        cats = col_spec.categories if col_spec.categories else (context.categorical_specs.get(col_name) or [])
        if not cats:
            prior = get_domain_priors(col_name.lower())
            cats = list(prior.keys()) if prior else ["A", "B", "C"]
            
        if len(cats) == 2:
            p1 = 1 / (1 + np.exp(-base_score))
            choices = (rng.random(row_count) < p1).astype(int)
            return np.array([cats[1] if c == 1 else cats[0] for c in choices])
        else:
            n_classes = len(cats)
            class_indices = np.arange(n_classes)
            centered_indices = class_indices - (n_classes - 1) / 2.0
            logits = np.outer(base_score, centered_indices)
            exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            cum_probs = np.cumsum(probs, axis=1)
            random_vals = rng.random((row_count, 1))
            choices = (random_vals > cum_probs).sum(axis=1)
            choices = np.clip(choices, 0, n_classes - 1)
            return np.array([cats[c] for c in choices])
            
    elif norm_type in ("integer", "float", "numeric"):
        min_val = float(col_spec.min_value) if col_spec.min_value is not None else 1.0
        max_val = float(col_spec.max_value) if col_spec.max_value is not None else 1000.0
        
        # Center-based regression sampling
        center = min_val + (max_val - min_val) * (base_score + 2.0) / 4.0
        std = (max_val - min_val) * 0.15
        vals = rng.normal(center, std)
        vals = np.clip(vals, min_val, max_val)
        
        if norm_type == "integer":
            return np.round(vals).astype(int)
        return np.round(vals, 2)
        
    return _generate_column(col_name, norm_type, col_spec, context, row_count, rng)


def generate_statistical_dataset(
    context: GeneratorContext, 
    row_count: int, 
    rng: np.random.Generator,
    target_spec = None,
    dependency_graph = None,
    reference_df: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    import time
    t0 = time.time()

    schema_map = {col.name: col for col in context.dataset_schema.columns}
    df = pd.DataFrame(index=range(row_count))
    
    deps = dependency_graph.dependencies if dependency_graph else []
    
    # Fit empirical conditional model if reference data is available
    cond_model = None
    if reference_df is not None and deps:
        cond_model = EmpiricalConditionalModel()
        cond_model.fit(reference_df, deps)
    
    # Topological Sort for generation order
    adj = {col: [] for col in schema_map}
    in_degree = {col: 0 for col in schema_map}
    
    for d in deps:
        src = d.get("source") if isinstance(d, dict) else getattr(d, "source", None)
        tgt = d.get("target") if isinstance(d, dict) else getattr(d, "target", None)
        if src in schema_map and tgt in schema_map:
            adj[src].append(tgt)
            in_degree[tgt] += 1
            
    queue = [col for col in schema_map if in_degree[col] == 0]
    generation_order = []
    
    while queue:
        curr = queue.pop(0)
        generation_order.append(curr)
        for neighbor in adj[curr]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)
                
    for col in schema_map:
        if col not in generation_order:
            generation_order.append(col)
            
    # Generate Data in Dependency Order
    for col_name in generation_order:
        col_spec = schema_map[col_name]
        norm_type = _normalize_semantic_type(col_spec.semantic_type, col_name)
        
        col_deps = [d for d in deps if (d.get("target") if isinstance(d, dict) else getattr(d, "target", None)) == col_name]
        
        if col_deps and cond_model is not None:
            df[col_name] = cond_model.sample_conditioned(col_name, norm_type, col_spec, df, col_deps, row_count, rng, context)
        elif col_deps:
            df[col_name] = _generate_conditioned_column(col_name, norm_type, col_spec, df, col_deps, row_count, rng, context)
        else:
            df[col_name] = _generate_column(col_name, norm_type, col_spec, context, row_count, rng)

    logger.info(f"[TEXT-SYNTHETIC][STAT-GENERATOR] Generated {row_count} rows in {time.time() - t0:.3f}s")
    return df

