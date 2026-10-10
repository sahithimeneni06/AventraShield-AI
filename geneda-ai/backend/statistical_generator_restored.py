        else:
            df.loc[outlier_idx, col] = rng.uniform(df[col].max() * 2, df[col].max() * 4, size=len(outlier_idx))

def generate_statistical_dataset(context: GeneratorContext, row_count: int, rng: np.random.Generator) -> pd.DataFrame:
    import time
    t0 = time.time()

    schema_map: Dict[str, ColumnSpec] = {col.name: col for col in context.schema.columns}
    
    # Identify Entity Columns vs Event Columns
    entity_keys = []
    entity_features = []
    event_columns = []
    
    for col in context.schema.columns:
        if getattr(col, 'is_entity_key', False):
            entity_keys.append(col.name)
        elif getattr(col, 'is_entity_feature', False):
            entity_features.append(col.name)
        else:
            event_columns.append(col.name)
            
    # Fallback if no entity structure is detected
    if not entity_keys:
        logger.info("[TEXT-SYNTHETIC] No entity structure detected. Falling back to flat generation.")
        entity_keys = [c for c in schema_map if _normalize_semantic_type(schema_map[c].semantic_type, c) == "identifier"]
        event_columns = [c for c in schema_map if c not in entity_keys]

    # --- Pass 1: Entity Generation ---
    # Heuristic: pool size is roughly 1/5th of total rows to ensure repeats
    entity_pool_size = max(5, row_count // 5)
    entity_df = pd.DataFrame(index=range(entity_pool_size))
    
    for col_name in entity_keys:
        prefix = _get_id_prefix(col_name)
        entity_df[col_name] = np.array([f"{prefix}-{str(i).zfill(5)}" for i in range(entity_pool_size)])
        
    for col_name in entity_features:
        col_spec = schema_map[col_name]
        norm_type = _normalize_semantic_type(col_spec.semantic_type, col_name)
        entity_df[col_name] = _generate_column(col_name, norm_type, col_spec, context, entity_pool_size, rng)

    # --- Pass 2: Event Generation ---
    df = pd.DataFrame(index=range(row_count))
    
    # Assign entity keys to event rows (many-to-one relationship)
    for col_name in entity_keys:
        df[col_name] = rng.choice(entity_df[col_name].values, size=row_count)
        
    # Join entity features so they are completely stable per entity
    if entity_features and entity_keys:
        # Merge on the first entity key
        merge_key = entity_keys[0]
        df = df.merge(entity_df, on=merge_key, how='left')
        
    # Generate event columns
    for col_name in event_columns:
        if col_name in df.columns:
            continue # Might have been merged if it was an entity feature
        col_spec = schema_map[col_name]
        norm_type = _normalize_semantic_type(col_spec.semantic_type, col_name)
        
        # Check conditional probabilities first
        rel = next((r for r in context.relationship_graph.relationships if r.target == col_name and r.conditional_probabilities), None)
        if rel and rel.source in df.columns:
            source_col = rel.source
            # Use conditional logic
            res = np.empty(row_count, dtype=object)
            cats = col_spec.categories if col_spec.categories else _DOMAIN_CATEGORIES.get(col_name.lower(), ["A", "B", "C"])
            
            for source_val, probs in rel.conditional_probabilities.items():
                mask = (df[source_col] == source_val)
                count = mask.sum()
                if count > 0:
                    # align probs to cats
                    p_array = [probs.get(c, 0.0) for c in cats]
                    s = sum(p_array)
                    if s > 0:
                        p_array = [p/s for p in p_array]
                        res[mask] = rng.choice(cats, size=count, p=p_array)
                    else:
                        res[mask] = rng.choice(cats, size=count)
            # Fill remaining
            unfilled_mask = pd.isna(res)
            if unfilled_mask.sum() > 0:
                res[unfilled_mask] = rng.choice(cats, size=unfilled_mask.sum())
            df[col_name] = res
        else:
            # Independent generation
            df[col_name] = _generate_column(col_name, norm_type, col_spec, context, row_count, rng)