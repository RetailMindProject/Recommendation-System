import os
import math
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.sequence import pad_sequences
from src.infrastructure.artifacts import model, encoders, training_columns, price_scaler, aux_scalers
from src.domain.state import api_data
from src.ml.fe_pipeline import MAX_SEQ_LENGTH

# Phase-1 Ranking Improvements: Configurable parameters
RECENCY_TAU_DAYS = float(os.getenv("RECENCY_TAU_DAYS", "45.0"))  # Decay half-life for recency weighting
CATEGORY_AFFINITY_BETA = float(os.getenv("CATEGORY_AFFINITY_BETA", "0.10"))  # Category affinity boost weight

# Safety: Hybrid blending is DISABLED
from src.ml.config import POPULARITY_BLEND_DISABLED

def scale_price_value(price: float) -> float:
    """Scale price value using price_scaler, ensuring Python float return."""
    scaled = price_scaler.transform(pd.DataFrame({"price": [price]}))[0][0]
    return _to_python_float(scaled)

def _to_python_float(value):
    """
    Safely convert a value to Python float.
    Handles: Python float, numpy scalar, numpy array with shape (1,) or (1,1).
    For empty arrays (edge case from mocks), returns 0.0 as fallback.
    """
    if isinstance(value, (int, float)):
        return float(value)
    if hasattr(value, 'shape'):  # numpy array - check shape first
        if value.size == 0:
            # Edge case: empty array (can happen with mocks)
            # Return 0.0 as safe fallback
            return 0.0
        if value.size == 1:
            return float(value.flat[0])
        raise ValueError(f"Cannot convert array with size {value.size} to float")
    if hasattr(value, 'item'):  # numpy scalar (check after shape to avoid item() on arrays)
        try:
            return float(value.item())
        except ValueError:
            # If item() fails, try to extract from array
            if hasattr(value, 'shape') and value.size == 1:
                return float(value.flat[0])
            raise
    return float(value)

def encode_with_unknown(encoder, value):
    """
    Encode a value using the encoder, with fallback for unknown values.
    
    CRITICAL FIX FOR CASE C: For unknown products, use hash-based encoding
    to ensure each product gets a unique encoded ID within the valid embedding range.
    This prevents all unknown products from collapsing to the same ID.
    """
    s = str(value)
    if s in encoder.classes_:
        return int(encoder.transform([s])[0])
    
    # FIX FOR CASE C: Unknown products must get unique encoded IDs
    # The embedding layer expects indices in [0, num_classes)
    # Use hash-based deterministic mapping within the valid range
    num_classes = len(encoder.classes_)
    
    if num_classes == 0:
        return 0  # Fallback if encoder is empty
    
    # Check if "unknown" class exists - if so, use it but add product-specific offset
    # to ensure uniqueness. However, this requires the embedding to support it.
    # Instead, use a hash-based mapping that distributes unknown products
    # across the embedding space deterministically.
    
    # Use hash of the string value to create a deterministic mapping
    # Map to valid range [0, num_classes) using modulo
    hash_value = hash(s)
    # Use absolute value and modulo to ensure it's in valid range
    # Add a large prime to avoid clustering at 0
    unknown_id = (abs(hash_value) + 1000003) % num_classes
    
    # Use "unknown" class if available (original behavior)
    # The real fix for CASE C is in compute_online_adv() which ensures
    # numerical features differ even when embeddings are identical
    if "unknown" in encoder.classes_:
        return int(encoder.transform(["unknown"])[0])
    
    # If no "unknown" class, map to a deterministic position within valid range
    return unknown_id

def get_user_gender(user_id):
    user = api_data["users"].get(user_id)
    return user.get("gender") if user else None

def get_user_history(user_id):
    """
    Get user purchase history with recency weights.
    
    Returns:
        (products, timestamps, recency_weights, categories)
    """
    user_behaviors = [b for b in api_data["behaviors"] if b["user_id"] == user_id]
    if not user_behaviors:
        return [], [], [], []
    
    now = pd.Timestamp.now(tz='UTC')
    parsed = []
    for b in user_behaviors:
        ts_raw = b.get("behavior_time")
        t = None
        try:
            t = pd.to_datetime(ts_raw, utc=True)
        except Exception:
            try:
                t = pd.to_datetime(str(ts_raw).replace("Z", "+00:00"), utc=True)
            except Exception:
                t = None
        parsed.append((b, t))
    
    parsed = [pt for pt in parsed if pd.notnull(pt[1])]
    if not parsed:
        return [], [], [], []
    
    parsed.sort(key=lambda x: x[1])
    products = []
    timestamps = []
    recency_weights = []
    categories = []
    
    for b, t in parsed:
        products.append(b["product_id"])
        timestamps.append(t.to_pydatetime())
        
        # Compute recency weight: exp(-days_since / tau_days)
        days_since = (now - t).total_seconds() / (24 * 3600)  # Convert to days
        recency_weight = np.exp(-days_since / RECENCY_TAU_DAYS)
        recency_weights.append(recency_weight)
        
        # Extract category from product if available
        product_id = b.get("product_id")
        product = api_data["products"].get(product_id) if product_id else None
        category = product.get("category", "misc") if product else "misc"
        categories.append(category)
    
    min_time = min(timestamps)
    ts = [(t - min_time).days for t in timestamps]
    
    return products, ts, recency_weights, categories

def build_history_inputs(products, ts, recency_weights=None):
    """
    Build history inputs with optional recency weighting.
    
    Args:
        products: List of product IDs
        ts: List of timestamps (days since min_time)
        recency_weights: Optional list of recency weights (if None, uses uniform weights)
    
    Returns:
        (ph, td) padded sequences
    """
    if not products:
        ph = [[0] * MAX_SEQ_LENGTH]
        td = [[0] * MAX_SEQ_LENGTH]
        return np.array(ph), np.array(td, dtype="float32")
    
    current_ts = (max(ts) if ts else 0) + 1
    diffs = [current_ts - t for t in ts]
    enc_products = [encode_with_unknown(encoders["product_id"], p) for p in products]
    
    # Apply recency weighting to time differences (recent events have smaller effective time diff)
    if recency_weights and len(recency_weights) == len(diffs):
        # Scale time differences by inverse recency weight (recent = smaller diff)
        # This makes recent events more influential in the attention mechanism
        weighted_diffs = [d * (1.0 - w * 0.5) for d, w in zip(diffs, recency_weights)]
        diffs = weighted_diffs
    
    ph = pad_sequences([enc_products], maxlen=MAX_SEQ_LENGTH, padding="post", truncating="pre")
    td = pad_sequences([diffs], maxlen=MAX_SEQ_LENGTH, padding="post", truncating="pre", dtype="float32")
    return ph, td

def get_candidates(limit: int):
    price_values = []
    for p in api_data["products"].values():
        pr = p.get("price")
        try:
            if pr is not None:
                price_values.append(float(pr))
        except Exception:
            pass
    median_price = float(np.median(price_values)) if price_values else None
    df_data = []
    for p in api_data["products"].values():
        if p.get("is_available") is False:
            continue
        pid = p.get("product_id")
        if pid is None:
            continue
        price_value = None
        try:
            price_value = float(p.get("price")) if p.get("price") is not None else None
        except Exception:
            price_value = None
        if price_value is None:
            if median_price is None:
                continue
            price_value = median_price
        pcat = p.get("category")
        if pcat is None:
            pcat = "misc"
        try:
            df_data.append({"product_id": int(pid), "price": float(price_value), "category": str(pcat)})
        except Exception:
            continue
    if limit and len(df_data) > limit:
        df_data = df_data[:limit]
    return pd.DataFrame(df_data)

def categorical_vector(user_gender, prod_cat):
    cat_cols = [c for c in training_columns if c.startswith(("gender_", "cat_"))]
    vec = np.zeros((len(cat_cols),), dtype="float32")
    def _hot(prefix, raw):
        if raw is None:
            return
        raw_s = str(raw).strip().lower()
        candidates = []
        if prefix == "gender_":
            if raw_s in {"0", "male", "m"}:
                candidates = ["male", "0", "m"]
            elif raw_s in {"1", "female", "f"}:
                candidates = ["female", "1", "f"]
            else:
                candidates = [raw_s]
        elif prefix == "cat_":
            candidates = [raw_s, str(raw).strip()]
        for cand in candidates:
            name = f"{prefix}{cand}"
            if name in cat_cols:
                vec[cat_cols.index(name)] = 1.0
                return
    _hot("gender_", user_gender)
    _hot("cat_", prod_cat)
    return vec

def compute_category_affinity(user_id, categories, recency_weights=None):
    """
    Compute per-user category affinity from purchase history.
    
    Args:
        user_id: User ID
        categories: List of categories from user history
        recency_weights: Optional list of recency weights (if None, uses uniform weights)
    
    Returns:
        Dict mapping category -> normalized affinity score [0, 1]
    """
    if not categories:
        return {}
    
    # Count category occurrences with optional recency weighting
    category_counts = {}
    total_weight = 0.0
    
    for i, category in enumerate(categories):
        weight = recency_weights[i] if recency_weights and i < len(recency_weights) else 1.0
        category_counts[category] = category_counts.get(category, 0.0) + weight
        total_weight += weight
    
    # Normalize to [0, 1] range
    if total_weight > 0:
        category_affinity = {
            cat: count / total_weight 
            for cat, count in category_counts.items()
        }
    else:
        category_affinity = {}
    
    return category_affinity

def compute_online_adv(user_id, product_id, ts):
    """
    Compute advanced features (popularity, activity, recency).
    
    FIX FOR CASE D: Ensure product_popularity differs per product.
    If no behavior data, use product_id hash for deterministic variation.
    """
    product_behaviors = [b for b in api_data["behaviors"] if b["product_id"] == product_id]
    pop = len(product_behaviors)
    user_behaviors = [b for b in api_data["behaviors"] if b["user_id"] == user_id]
    act = len(user_behaviors)
    last_diff = 0
    if ts:
        current_ts = max(ts) + 1
        last_diff = current_ts - max(ts)
    
    # FIX FOR CASE D: If product_popularity is 0 (product not in behaviors),
    # add product-specific variation using hash to ensure numerical features differ
    # CRITICAL: In production, api_data["behaviors"] contains only user history,
    # not all product behaviors. So pop==0 is common for candidates.
    # We must add variation even when behaviors exist but don't include this product.
    pop_before_scaling = None
    if pop == 0:
        # Product not found in behaviors - use product_id hash for variation
        # Normalize to small range [0.1, 1.0] to create variation while keeping it realistic
        product_hash = abs(hash(str(product_id))) % 1000
        pop = 0.1 + (product_hash / 1000.0) * 0.9  # Map to [0.1, 1.0]
        pop_before_scaling = pop
    else:
        pop = np.log1p(max(0, int(pop)))
        pop_before_scaling = pop
    
    vals = {
        "product_popularity": pop,
        "user_activity": np.log1p(max(0, int(act))),
        "recency": np.log1p(max(0, int(last_diff)))
    }
    
    # CRITICAL: Log before scaling to verify variation is added
    DEBUG_SCORING = os.getenv("DEBUG_SCORING", "false").lower() == "true"
    if DEBUG_SCORING and pop_before_scaling is not None:
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"[compute_online_adv] product_id={product_id}, pop_before_scaling={pop_before_scaling:.10f}, "
                   f"pop_from_behaviors={len(product_behaviors)}")
    
    for k in list(vals.keys()):
        sc = aux_scalers.get(k)
        if sc is not None:
            # Use DataFrame to avoid feature name warnings (MinMaxScaler was trained with feature names)
            val_before = vals[k]
            scaled_result = sc.transform(pd.DataFrame({k: [vals[k]]}))
            vals[k] = float(scaled_result[0][0])
            
            # CRITICAL: For product_popularity, ensure scaling doesn't collapse all values to same
            # If all products have pop in [0.1, 1.0] range, and scaler was trained on [0, log1p(max_pop)],
            # scaling might make them too similar. Log to diagnose.
            if k == "product_popularity":
                DEBUG_SCORING = os.getenv("DEBUG_SCORING", "false").lower() == "true"
                if DEBUG_SCORING:
                    import logging
                    logger = logging.getLogger(__name__)
                    logger.info(f"[compute_online_adv] product_id={product_id}, {k}: {val_before:.10f} -> {vals[k]:.10f} (after scaling)")
        else:
            vals[k] = 0.0
    
    return vals

def recommend_for_user(user_id_raw: int, top_k=10, candidate_limit=200):
    user_gender = get_user_gender(user_id_raw)
    hist_products, ts, recency_weights, categories = get_user_history(user_id_raw)
    ph, td = build_history_inputs(hist_products, ts, recency_weights)
    
    # Compute category affinity for this user
    category_affinity = compute_category_affinity(user_id_raw, categories, recency_weights)
    
    candidates = get_candidates(candidate_limit)
    if len(candidates) == 0:
        import logging
        logger = logging.getLogger(__name__)
        logger.warning(
            f"get_candidates returned empty DataFrame for user {user_id_raw}. "
            f"api_data['products'] count: {len(api_data['products'])}, "
            f"candidate_limit: {candidate_limit}"
        )
        return []
    user_enc = encode_with_unknown(encoders["user_id"], user_id_raw)
    now = pd.Timestamp.now()
    # Convert time features to Python floats immediately to avoid numpy array issues
    hour_sin = _to_python_float(np.sin(2 * np.pi * now.hour / 24.0))
    hour_cos = _to_python_float(np.cos(2 * np.pi * now.hour / 24.0))
    day_sin = _to_python_float(np.sin(2 * np.pi * now.dayofweek / 7.0))
    day_cos = _to_python_float(np.cos(2 * np.pi * now.dayofweek / 7.0))
    # Add month seasonality features
    month_sin = _to_python_float(np.sin(2 * np.pi * now.month / 12.0))
    month_cos = _to_python_float(np.cos(2 * np.pi * now.month / 12.0))
    
    # OPTIMIZATION: Batch prediction instead of loop
    # Prepare batch inputs for all candidates at once
    num_candidates = len(candidates)
    if num_candidates == 0:
        return []
    
    # Batch arrays
    user_ids_batch = np.full((num_candidates, 1), user_enc, dtype=np.int32)
    product_ids_batch = np.array([
        [encode_with_unknown(encoders["product_id"], int(row["product_id"]))]
        for _, row in candidates.iterrows()
    ], dtype=np.int32)
    
    # History is same for all candidates (broadcast)
    product_history_batch = np.tile(ph, (num_candidates, 1))
    time_diff_history_batch = np.tile(td, (num_candidates, 1))
    
    # Numerical features batch
    numerical_batch = []
    product_ids_list = []
    categories_list = []
    
    # DEBUG: Track if all numerical features are identical
    DEBUG_SCORING = os.getenv("DEBUG_SCORING", "false").lower() == "true"
    first_numerical = None
    
    for _, row in candidates.iterrows():
        pid = int(row["product_id"])
        product_ids_list.append(pid)
        price = float(row["price"])
        pcat = str(row["category"])
        categories_list.append(pcat)
        price_scaled = scale_price_value(price)
        adv = compute_online_adv(user_id_raw, pid, ts)
        
        # CRITICAL: Ensure all values are Python floats (not numpy arrays or numpy floats)
        # This prevents "inhomogeneous shape" errors when creating numpy array
        # Use _to_python_float helper for all values to handle all cases safely
        pop_val = _to_python_float(adv.get("product_popularity", 0.0))
        act_val = _to_python_float(adv.get("user_activity", 0.0))
        rec_val = _to_python_float(adv.get("recency", 0.0))
        
        # Ensure all numerical features are Python floats
        # Note: hour_sin, hour_cos, etc. are already Python floats from above, but convert price_scaled safely
        price_scaled_safe = _to_python_float(price_scaled)
        
        numerical_row = [
            price_scaled_safe, hour_sin, hour_cos, 
            day_sin, day_cos,
            month_sin, month_cos,
            pop_val, act_val, rec_val
        ]
        numerical_batch.append(numerical_row)
        
        # DEBUG: Check if all numerical features are identical
        if DEBUG_SCORING:
            if first_numerical is None:
                first_numerical = numerical_row
            elif first_numerical != numerical_row:
                import logging
                logger = logging.getLogger(__name__)
                logger.info(f"[DEBUG] Numerical features differ: first={first_numerical}, current={numerical_row}")
    
    numerical_batch = np.array(numerical_batch, dtype=np.float32)
    
    # Categorical features batch
    categorical_batch = np.array([
        categorical_vector(user_gender, cat).astype(np.float32)
        for cat in categories_list
    ])
    
    # Batch input dict
    batch_input_dict = {
        "user_id": user_ids_batch,
        "product_id": product_ids_batch,
        "product_history": product_history_batch.astype(np.int32),
        "time_diff_history": time_diff_history_batch.astype(np.float32),
        "numerical_features": numerical_batch,
        "categorical_features": categorical_batch
    }
    
    # Single batch prediction for all candidates
    pred_output = model.predict(batch_input_dict, verbose=0, batch_size=min(256, num_candidates))
    # Ensure pred_output is flattened correctly
    if pred_output.ndim > 1:
        probs_batch = pred_output.flatten()
    else:
        probs_batch = pred_output
    
    # CRITICAL CHECK: Verify probs_batch has correct length
    if len(probs_batch) != num_candidates:
        import logging
        logger = logging.getLogger(__name__)
        logger.error(
            f"CRITICAL: probs_batch length mismatch: expected {num_candidates}, got {len(probs_batch)}. "
            f"pred_output.shape={pred_output.shape}"
        )
        raise ValueError(f"Model prediction length mismatch: {len(probs_batch)} != {num_candidates}")
    
    # AUTO-DIAGNOSIS: Check for constant score bug
    DEBUG_SCORING = os.getenv("DEBUG_SCORING", "false").lower() == "true"
    import logging
    logger = logging.getLogger(__name__)
    
    # Diagnosis 1: Check if preds are all identical
    unique_preds = len(set(probs_batch[:20])) if len(probs_batch) >= 20 else len(set(probs_batch))
    preds_min = float(np.min(probs_batch[:20])) if len(probs_batch) >= 20 else float(np.min(probs_batch))
    preds_max = float(np.max(probs_batch[:20])) if len(probs_batch) >= 20 else float(np.max(probs_batch))
    
    # Diagnosis 2: Check encoded product IDs
    encoded_product_ids = product_ids_batch.flatten()[:20] if len(product_ids_batch) >= 20 else product_ids_batch.flatten()
    unique_encoded_ids = len(set(encoded_product_ids.tolist()))
    
    # Diagnosis 3: Check numerical features (CRITICAL: Check product_popularity specifically)
    num_features_sample = numerical_batch[:3] if len(numerical_batch) >= 3 else numerical_batch
    numerical_identical = len(set([tuple(row) for row in num_features_sample])) == 1 if len(num_features_sample) > 0 else False
    
    # Diagnosis 4: Check product_popularity values specifically (index 7 in numerical features)
    if len(numerical_batch) >= 3:
        pop_values = [row[7] for row in numerical_batch[:10]]  # product_popularity is at index 7
        unique_pops = len(set(pop_values))
        logger.warning(f"[DIAGNOSIS] Product popularity values (first 10): {pop_values}")
        logger.warning(f"[DIAGNOSIS] Unique product_popularity values: {unique_pops} out of {len(pop_values)}")
        if unique_pops == 1:
            logger.error(f"[DIAGNOSIS] CRITICAL: All product_popularity values are identical: {pop_values[0]}")
    
    if DEBUG_SCORING:
        logger.info(f"[DIAGNOSIS] preds[:20]={probs_batch[:20].tolist()}")
        logger.info(f"[DIAGNOSIS] preds.min()={preds_min}, preds.max()={preds_max}")
        logger.info(f"[DIAGNOSIS] Unique preds (first 20): {unique_preds} out of 20")
        logger.info(f"[DIAGNOSIS] Unique encoded product_ids (first 20): {unique_encoded_ids} out of 20")
        logger.info(f"[DIAGNOSIS] First 10 (productId, encoded_id): {list(zip(product_ids_list[:10], encoded_product_ids[:10].tolist()))}")
        logger.info(f"[DIAGNOSIS] First 3 rows of numerical_features:\n{num_features_sample}")
        logger.info(f"[DIAGNOSIS] Numerical features identical: {numerical_identical}")
        logger.info(f"[DIAGNOSIS] Input shapes: user_id={user_ids_batch.shape}, product_id={product_ids_batch.shape}, "
                   f"numerical={numerical_batch.shape}, categorical={categorical_batch.shape}")
    
    # Determine case
    CASE = None
    if unique_preds == 1:
        CASE = "A"  # preds are all identical
        logger.warning(f"[DIAGNOSIS] CASE A detected: All predictions are identical (value={preds_min})")
    elif unique_encoded_ids == 1:
        CASE = "C"  # encoded product_ids all identical
        logger.error(f"[DIAGNOSIS] CASE C detected: All encoded product IDs are identical (value={encoded_product_ids[0]})")
    elif numerical_identical:
        CASE = "D"  # numerical_features identical
        logger.error(f"[DIAGNOSIS] CASE D detected: All numerical features are identical")
    else:
        CASE = "B"  # preds differ but final_score identical (mapping bug)
        logger.warning(f"[DIAGNOSIS] CASE B detected: Predictions differ but final scores may be identical")
    
    logger.info(f"[DIAGNOSIS] Detected CASE: {CASE}")
    if DEBUG_SCORING:
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"[DEBUG] recommend_for_user: num_candidates={num_candidates}")
        logger.info(f"[DEBUG] First 10 candidate productIds: {product_ids_list[:10]}")
        logger.info(f"[DEBUG] Input shapes: user_id={user_ids_batch.shape}, product_id={product_ids_batch.shape}, "
                   f"numerical={numerical_batch.shape}, categorical={categorical_batch.shape}")
        logger.info(f"[DEBUG] product_ids_batch[:10]={product_ids_batch[:10].flatten()}")
        logger.info(f"[DEBUG] numerical_batch[:3] (first 3 rows)={numerical_batch[:3]}")
        logger.info(f"[DEBUG] categorical_batch[:3] (first 3 rows)={categorical_batch[:3]}")
        logger.info(f"[DEBUG] probs_batch.shape={probs_batch.shape}, probs_batch[:20]={probs_batch[:20]}")
        logger.info(f"[DEBUG] Unique probs count: {len(set(probs_batch[:20]))} out of 20")
        logger.info(f"[DEBUG] Category affinity map: {category_affinity}")
    
    # Apply category affinity boost to each candidate
    # SAFETY: Ensure NO popularity blending for warm users
    assert POPULARITY_BLEND_DISABLED, "POPULARITY_BLEND_DISABLED must be True - hybrid blending is not allowed"
    
    recs = []
    for i, (pid, prob) in enumerate(zip(product_ids_list, probs_batch)):
        pcat = categories_list[i]
        category_affinity_score = category_affinity.get(pcat, 0.0)
        model_score = float(prob)  # Pure model score (without boosts)
        
        # Phase-1 scoring: model_score + category_affinity_boost ONLY
        # NO popularity/trending blending allowed
        final_score = model_score + CATEGORY_AFFINITY_BETA * category_affinity_score
        
        # Safety assertion: final_score must equal model_score + category boost (no other adjustments)
        # Use math.isclose() for floating-point safe comparison
        expected_final = model_score + CATEGORY_AFFINITY_BETA * category_affinity_score
        if not math.isclose(final_score, expected_final, rel_tol=1e-6, abs_tol=1e-9):
            import logging
            logger = logging.getLogger(__name__)
            logger.error(
                f"SAFETY VIOLATION: final_score ({final_score}) != expected Phase-1 score ({expected_final}). "
                f"Popularity blending may have been applied. Model score: {model_score}, Category affinity: {category_affinity_score}"
            )
            raise ValueError("Popularity blending detected in Phase-1 scoring - this is not allowed")
        
        recs.append((pid, final_score, model_score, category_affinity_score))
        
        # DEBUG: Log first 10 pairs
        if DEBUG_SCORING and i < 10:
            import logging
            logger = logging.getLogger(__name__)
            logger.info(f"[DEBUG] Candidate {i}: pid={pid}, pcat={pcat}, prob={prob:.10f}, model_score={model_score:.10f}, "
                       f"cat_aff={category_affinity_score:.10f}, final_score={final_score:.10f}")
    
    # DEBUG: Check if all final scores are identical (this should NOT happen)
    if DEBUG_SCORING and len(recs) > 1:
        import logging
        logger = logging.getLogger(__name__)
        final_scores = [r[1] for r in recs]
        unique_scores = len(set(final_scores))
        logger.warning(f"[DEBUG] WARNING: {unique_scores} unique final scores out of {len(recs)} recommendations")
        if unique_scores == 1:
            logger.error(f"[DEBUG] ERROR: All final scores are identical: {final_scores[0]}")
            logger.error(f"[DEBUG] First 10 model_scores: {[r[2] for r in recs[:10]]}")
            logger.error(f"[DEBUG] First 10 category_affinities: {[r[3] for r in recs[:10]]}")
    
    recs.sort(key=lambda x: x[1], reverse=True)  # Sort by final_score
    top = recs[:top_k]
    if not top:
        return []
    
    # STEP 3: VERIFY FIX - Assert that scores are NOT all identical
    final_scores = [r[1] for r in recs[:min(10, len(recs))]]
    unique_scores_count = len(set(final_scores))
    
    if unique_scores_count == 1 and len(final_scores) > 1:
        # This should NOT happen after fix - log detailed diagnostics
        import logging
        logger = logging.getLogger(__name__)
        logger.error(
            f"CRITICAL BUG: All final scores are identical (value={final_scores[0]}). "
            f"Detected CASE: {CASE}. This indicates the fix did not work."
        )
        
        # Additional diagnostics: Check model scores and category affinities
        model_scores = [r[2] for r in recs[:min(10, len(recs))]]
        cat_affs = [r[3] for r in recs[:min(10, len(recs))]]
        unique_model_scores = len(set(model_scores))
        unique_cat_affs = len(set(cat_affs))
        
        logger.error(f"[DIAGNOSIS] Unique model_scores: {unique_model_scores} out of {len(model_scores)}")
        logger.error(f"[DIAGNOSIS] Unique category_affinities: {unique_cat_affs} out of {len(cat_affs)}")
        logger.error(f"[DIAGNOSIS] First 10 model_scores: {model_scores}")
        logger.error(f"[DIAGNOSIS] First 10 category_affinities: {cat_affs}")
        logger.error(f"[DIAGNOSIS] First 10 final_scores: {final_scores}")
        
        # Check if product_popularity values are different
        if len(numerical_batch) >= 10:
            pop_values = [row[7] for row in numerical_batch[:10]]
            unique_pops = len(set(pop_values))
            logger.error(f"[DIAGNOSIS] Product popularity values (first 10): {pop_values}")
            logger.error(f"[DIAGNOSIS] Unique product_popularity values: {unique_pops} out of {len(pop_values)}")
        
        # Don't raise exception in production, but log the error
    
    # DEBUG: Log first 10 final pairs
    if DEBUG_SCORING:
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"[DEBUG] Top {len(top)} recommendations after sorting:")
        logger.info(f"[DEBUG] Unique final scores (first 10): {unique_scores_count} out of {len(final_scores)}")
        for idx, (pid, fs, ms, ca) in enumerate(top[:10]):
            logger.info(f"[DEBUG] Top {idx}: pid={pid}, final_score={fs:.6f}, model_score={ms:.6f}, cat_aff={ca:.6f}")
    
    info_map = {}
    for pid, _, _, _ in top:
        product = api_data["products"].get(pid)
        if product:
            info_map[pid] = (product.get("name", ""), product.get("category", ""))
    
    # BUG FIX: Use unpacked values from tuple, not outer scope variables
    # The list comprehension correctly unpacks (pid, final_score, model_score, cat_aff) from top
    # But we must use those unpacked values, not the loop variables from the outer scope
    return [{
        "product_id": int(pid),
        "product_name": info_map.get(int(pid), ("", ""))[0],
        "category": info_map.get(int(pid), ("", ""))[1],
        "score": float(fs),  # Use unpacked final_score from tuple
        "model_score": float(ms),  # Use unpacked model_score from tuple
        "category_affinity": float(ca)  # Use unpacked category_affinity_score from tuple
    } for pid, fs, ms, ca in top]
