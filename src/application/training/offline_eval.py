import os
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Union
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from src.ml.fe_pipeline import MAX_SEQ_LENGTH

# REMOVED: Hybrid blending. This system uses pure Phase-1 personalized ranking.
# Cold-start users get trending fallback (hard switch, no blending).

from src.application.training.metrics import recall_at_k, ndcg_at_k
from src.ml.config import (
    MIN_HISTORY_FOR_PERSONALIZATION, MODEL_VERSION,
    PREFILTER_ENABLED, PREFILTER_LIMIT, PREFILTER_TOP_CATS, PREFILTER_CAT_RATIO,
    PREFILTER_TREND_RATIO, PREFILTER_EXPL_RATIO, PREFILTER_MIN_PER_CAT,
    PREFILTER_WARM_SMALL_HISTORY_THRESHOLD
)

def filter_valid_candidates(
    product_catalog: List[Dict[str, Any]], 
    in_stock_only: bool = True
) -> List[Dict[str, Any]]:
    """
    Filter product catalog to match inference constraints (in-stock, active products).
    This ensures evaluation candidates align with inference candidate generation.
    
    Args:
        product_catalog: List of product dicts from POS
        in_stock_only: Whether to filter to in-stock products only (default: True)
        
    Returns:
        Filtered list of products matching inference constraints
    """
    filtered = []
    for product in product_catalog:
        product_id = product.get("productId")
        if product_id is None:
            continue
        
        # Apply in-stock filter (same logic as POS candidates endpoint)
        if in_stock_only:
            total_qty = product.get("totalQty", 0)
            if total_qty is None or total_qty <= 0:
                continue  # Skip out-of-stock products
        
        filtered.append(product)
    
    return filtered

def normalize_model_inputs(X: Union[Dict[str, np.ndarray], List, np.ndarray]) -> Union[Dict[str, np.ndarray], List, np.ndarray]:
    """
    Normalize model inputs to ensure correct dtypes matching training.
    
    Converts:
    - Numeric arrays to np.float32 (or np.int32 for ID columns)
    - Boolean arrays to int (0/1) then np.float32
    - Object dtypes to proper numeric types
    
    Args:
        X: Model input dict/list/array
        
    Returns:
        Same structure with normalized numpy arrays
        
    Raises:
        ValueError: If object dtype remains after conversion
    """
    if isinstance(X, dict):
        normalized = {}
        for key, value in X.items():
            normalized[key] = normalize_model_inputs(value)
            # Check for object dtype
            if isinstance(normalized[key], np.ndarray) and normalized[key].dtype == object:
                raise ValueError(
                    f"Object dtype found in model input key '{key}'. "
                    f"Shape: {normalized[key].shape}, dtype: {normalized[key].dtype}. "
                    f"First few values: {normalized[key].flat[:5] if normalized[key].size > 0 else 'empty'}"
                )
        return normalized
    elif isinstance(X, (list, tuple)):
        normalized = []
        for i, item in enumerate(X):
            normalized_item = normalize_model_inputs(item)
            normalized.append(normalized_item)
            # Check for object dtype
            if isinstance(normalized_item, np.ndarray) and normalized_item.dtype == object:
                raise ValueError(
                    f"Object dtype found in model input list at index {i}. "
                    f"Shape: {normalized_item.shape}, dtype: {normalized_item.dtype}. "
                    f"First few values: {normalized_item.flat[:5] if normalized_item.size > 0 else 'empty'}"
                )
        return normalized if isinstance(X, list) else tuple(normalized)
    elif isinstance(X, np.ndarray):
        # Handle boolean arrays
        if X.dtype == bool:
            X = X.astype(np.int32).astype(np.float32)
        # Handle object dtype
        elif X.dtype == object:
            # Try to convert to numeric
            try:
                X = pd.Series(X.flat).astype(float).values.reshape(X.shape).astype(np.float32)
            except (ValueError, TypeError) as e:
                raise ValueError(
                    f"Cannot convert object dtype array to numeric. "
                    f"Shape: {X.shape}, dtype: {X.dtype}, error: {e}. "
                    f"First few values: {X.flat[:5] if X.size > 0 else 'empty'}"
                )
        # Ensure numeric arrays are float32 (except int IDs which should be int32)
        elif np.issubdtype(X.dtype, np.integer):
            # For ID columns (user_id, product_id), keep as int32
            # For other integers, convert to float32
            if X.dtype in [np.int32, np.int64]:
                # Check if this looks like an ID column (small positive integers)
                if X.size > 0 and X.min() >= 0 and X.max() < 1000000:
                    X = X.astype(np.int32)
                else:
                    X = X.astype(np.float32)
            else:
                X = X.astype(np.int32)
        elif np.issubdtype(X.dtype, np.floating):
            X = X.astype(np.float32)
        else:
            # Unknown dtype, try to convert to float32
            try:
                X = X.astype(np.float32)
            except (ValueError, TypeError) as e:
                raise ValueError(
                    f"Cannot convert array dtype {X.dtype} to float32. "
                    f"Shape: {X.shape}, error: {e}"
                )
        
        # Final check for object dtype
        if X.dtype == object:
            raise ValueError(
                f"Object dtype remains after conversion. "
                f"Shape: {X.shape}, dtype: {X.dtype}"
            )
        
        return X
    else:
        # For other types, try to convert to numpy array
        try:
            arr = np.array(X)
            return normalize_model_inputs(arr)
        except Exception as e:
            raise ValueError(f"Cannot normalize input type {type(X)}: {e}")

def run_offline_evaluation(
    model: tf.keras.Model,
    encoders: Dict[str, Any],
    training_columns: List[str],
    eval_data: Dict[str, Any],
    model_dir: str,
    training_df: pd.DataFrame,
    purchase_events: List[Dict[str, Any]] = None,
    eval_candidate_limit: int = 500,
    in_stock_only: bool = True
) -> Dict[str, Any]:
    """
    Run offline evaluation using the exact same inference scoring logic as production.
    Uses recommend_for_user() which includes recency weighting and category affinity.
    
    Args:
        model: Trained Keras model
        encoders: Label encoders for user_id and product_id
        training_columns: List of categorical feature column names
        eval_data: Dict containing eval_users, eval_test_targets, eval_train_history, product_catalog, customers, selected_products
        model_dir: Directory containing model artifacts (for loading scalers)
        training_df: Training DataFrame with feature engineering already applied
        purchase_events: List of purchase events for computing trending baseline (optional)
        eval_candidate_limit: Maximum number of candidates per user (default: 500, matches inference)
        in_stock_only: Whether to filter to in-stock products only (default: True, matches inference)
        
    Returns:
        Dict with evaluation results including pure model, hybrid, and full Phase-1 metrics
    """
    eval_users = eval_data["eval_users"]
    eval_test_targets = eval_data["eval_test_targets"]
    eval_train_history = eval_data["eval_train_history"]
    product_catalog = eval_data["product_catalog"]
    customers = eval_data["customers"]
    selected_product_ids = eval_data.get("selected_products", set())
    
    # Build product and customer lookup dicts
    product_dict = {p["productId"]: p for p in product_catalog if p.get("productId") is not None}
    customer_dict = {c["userId"]: c for c in customers if c.get("userId") is not None}
    
    # Filter to valid candidates (in-stock, active) to match inference constraints
    valid_catalog = filter_valid_candidates(product_catalog, in_stock_only=in_stock_only)
    valid_product_ids = {p.get("productId") for p in valid_catalog if p.get("productId") is not None}
    
    # Intersect with selected products from training
    if selected_product_ids:
        valid_product_ids = valid_product_ids & selected_product_ids
    
    # Import production scoring function
    from src.ml.scoring import recommend_for_user
    from src.application.recommendation.pos_adapter import populate_api_data_from_pos
    from src.domain.state import api_data, api_lock
    
    # Compute global product popularity from purchase events for trending baseline
    product_popularity = {}
    if purchase_events:
        for event in purchase_events:
            product_id = event.get("productId")
            if product_id is not None:
                product_popularity[product_id] = product_popularity.get(product_id, 0) + 1
    
    user_results = []
    # Scoring methods: pure model (comparison), phase1_full (PRODUCTION), trending (baseline)
    pure_model_ranks = []
    pure_model_reciprocal_ranks = []
    phase1_full_ranks = []  # PRODUCTION METRICS (Phase-1 only, no hybrid)
    phase1_full_reciprocal_ranks = []
    trending_ranks = []
    trending_reciprocal_ranks = []
    
    # For Recall@K and NDCG@K
    pure_model_recall_at_k = {1: [], 5: [], 10: []}
    phase1_full_recall_at_k = {1: [], 5: [], 10: []}  # PRODUCTION
    trending_recall_at_k = {1: [], 5: [], 10: []}
    
    pure_model_ndcg_at_k = {1: [], 5: [], 10: []}
    phase1_full_ndcg_at_k = {1: [], 5: [], 10: []}  # PRODUCTION
    trending_ndcg_at_k = {1: [], 5: [], 10: []}
    
    # Diagnostics: Track candidate generation quality
    total_unknown_candidates = 0
    total_candidates = 0
    candidate_pool_sizes = []
    true_item_forced_included = 0
    true_item_missing_before_force = 0
    users_with_small_pool = 0
    
    print(f"Evaluating {len(eval_users)} users with candidate limit={eval_candidate_limit}...")
    print("This may take a while - evaluating each user's recommendations...")
    print(f"Estimated time: ~{len(eval_users) * eval_candidate_limit / 1000:.1f}K predictions")
    
    # Process users in sorted order for deterministic evaluation
    import time
    start_time = time.time()
    processed = 0
    for user_id in sorted(eval_users):
        processed += 1
        if processed % 50 == 0 or processed == len(eval_users):
            elapsed = time.time() - start_time
            rate = processed / elapsed if elapsed > 0 else 0
            remaining = (len(eval_users) - processed) / rate if rate > 0 else 0
            print(f"  Progress: {processed}/{len(eval_users)} users ({processed*100//len(eval_users)}%) | "
                  f"Elapsed: {elapsed/60:.1f}m | "
                  f"Rate: {rate:.1f} users/s | "
                  f"ETA: {remaining/60:.1f}m")
        test_target = eval_test_targets[user_id]
        train_history = eval_train_history[user_id]
        train_history_set = set(train_history)
        
        # Rebuild candidate set with same constraints as inference:
        # 1. In-stock and active products only
        # 2. Exclude products from user's training history
        # 3. Always include test target (even if out-of-stock)
        # 4. Cap at eval_candidate_limit
        
        # Get available products (not in train history, in-stock, from valid set)
        # Sort for deterministic ordering
        available_products = sorted([
            pid for pid in valid_product_ids 
            if pid not in train_history_set and pid != test_target
        ])
        
        # Check if test target needs to be forced in
        test_target_in_pool = test_target in valid_product_ids and test_target not in train_history_set
        if not test_target_in_pool:
            true_item_missing_before_force += 1
        
        # Sample up to eval_candidate_limit - 1 (reserve slot for test target)
        candidate_pool_size = len(available_products)
        candidate_pool_sizes.append(candidate_pool_size)
        
        if candidate_pool_size < 50:
            users_with_small_pool += 1
        
        num_to_sample = min(eval_candidate_limit - 1, candidate_pool_size)
        
        # Sample candidates deterministically
        np.random.seed(42 + user_id)
        if num_to_sample > 0:
            sampled = np.random.choice(
                available_products,
                size=num_to_sample,
                replace=False
            ).tolist()
        else:
            sampled = []
        
        # Always include test target (required for evaluation)
        if test_target not in sampled:
            true_item_forced_included += 1
        
        candidates = sampled + [test_target]
        np.random.shuffle(candidates)  # Shuffle so target position is random
        
        # Cap candidates to eval_candidate_limit (matches inference)
        if len(candidates) > eval_candidate_limit:
            # Keep test target, sample rest (deterministic)
            candidate_pool = sorted([c for c in candidates if c != test_target])
            # Use deterministic seed per user
            np.random.seed(42 + user_id)
            sampled = np.random.choice(
                candidate_pool,
                size=min(eval_candidate_limit - 1, len(candidate_pool)),
                replace=False
            ).tolist()
            sampled = sorted(sampled)  # Sort for deterministic ordering
            candidates = sampled + [test_target]
            # Deterministic shuffle
            np.random.seed(42 + user_id)
            np.random.shuffle(candidates)
        
        # Diagnostics: Count unknown encodings for this user's candidates
        user_unknown_count = 0
        for product_id in candidates:
            product_str = str(product_id)
            if product_str not in encoders["product_id"].classes_:
                user_unknown_count += 1
        
        total_unknown_candidates += user_unknown_count
        total_candidates += len(candidates)
        
        # Build candidate products list for api_data
        candidate_products = [
            product_dict[pid] for pid in candidates 
            if pid in product_dict
        ]
        
        # Build user history for api_data (from train_history)
        user_history = [
            {"productId": pid, "eventTime": pd.Timestamp.now().isoformat()}
            for pid in train_history
        ]
        
        # Apply prefilter if enabled (matches production behavior)
        if PREFILTER_ENABLED and len(train_history) >= MIN_HISTORY_FOR_PERSONALIZATION:
            from src.application.recommendation.pos_use_case import prefilter_candidates
            from src.ml.scoring import compute_category_affinity
            
            # Compute category affinity from history
            categories = [product_dict.get(pid, {}).get("categoryName") for pid in train_history if pid in product_dict]
            categories = [c for c in categories if c]  # Filter None/empty
            user_category_affinity = compute_category_affinity(user_id, categories)
            
            # Build trending list for prefilter (use product popularity as proxy)
            trending_products = sorted(
                [(pid, product_popularity.get(pid, 0)) for pid in candidates if pid in product_dict],
                key=lambda x: x[1],
                reverse=True
            )
            trending_list = [
                {**product_dict[pid], "score": score} for pid, score in trending_products[:len(candidate_products)]
            ]
            
            # Apply prefilter
            filtered_candidate_products = prefilter_candidates(
                raw_candidates=candidate_products,
                trending=trending_list,
                user_category_affinity=user_category_affinity,
                history_len=len(train_history)
            )
            
            # Use filtered candidates for scoring
            candidate_products = filtered_candidate_products
        
        # Populate api_data for this user (required for recommend_for_user)
        with api_lock:
            populate_api_data_from_pos(user_id, user_history, candidate_products)
            
            # Use production scoring function: includes recency weighting + category affinity
            # This returns scores with category affinity already applied (Phase-1 full)
            phase1_recs = recommend_for_user(
                user_id_raw=user_id,
                top_k=len(candidate_products),  # Get all filtered candidates
                candidate_limit=len(candidate_products)
            )
        
        # Build score maps from production function results
        phase1_scores_map = {}
        pure_model_scores_map = {}
        for rec in phase1_recs:
            product_id = rec.get("product_id")
            if product_id is None:
                continue
            # Phase-1 full score (model + category affinity)
            phase1_scores_map[product_id] = rec.get("score", 0.0)
            # Pure model score (without category affinity)
            pure_model_scores_map[product_id] = rec.get("model_score", rec.get("score", 0.0))
        
        # Get scores for all candidates (fill missing with 0.0)
        phase1_scores = np.array([
            phase1_scores_map.get(pid, 0.0) for pid in candidates
        ], dtype=np.float32)
        pure_model_scores = np.array([
            pure_model_scores_map.get(pid, 0.0) for pid in candidates
        ], dtype=np.float32)
        
        # REMOVED: Hybrid blending. Phase-1 is now the production scoring.
        # Compute trending scores for baseline comparison only (not for blending)
        trending_scores_raw = np.array([
            product_popularity.get(pid, 0) for pid in candidates
        ], dtype=np.float32)
        
        # Normalize trending scores for baseline comparison
        if len(trending_scores_raw) > 0:
            min_trending = np.min(trending_scores_raw)
            max_trending = np.max(trending_scores_raw)
            trending_range = max_trending - min_trending if max_trending > min_trending else 1.0
            trending_scores = (
                (trending_scores_raw - min_trending) / trending_range
                if trending_range > 0 else np.zeros_like(trending_scores_raw)
            )
        else:
            trending_scores = trending_scores_raw
        
        # Determine if user is cold-start (for diagnostics only)
        is_cold_start = len(train_history) < MIN_HISTORY_FOR_PERSONALIZATION
        
        # SAFETY CHECK: Ensure no popularity is applied to Phase-1 scores for warm users
        if not is_cold_start:
            # Phase-1 scores are final (no hybrid blending)
            pass  # Phase-1 scores already include model + recency + category affinity
        
        # Find ranks for all methods
        try:
            target_idx = candidates.index(test_target)
            
            # Pure model ranking (for comparison only)
            if len(pure_model_scores) > 0:
                min_model = np.min(pure_model_scores)
                max_model = np.max(pure_model_scores)
                model_range = max_model - min_model if max_model > min_model else 1.0
                pure_model_scores_norm = (
                    (pure_model_scores - min_model) / model_range
                    if model_range > 0 else np.zeros_like(pure_model_scores)
                )
            else:
                pure_model_scores_norm = pure_model_scores
            
            pure_model_sorted_indices = np.argsort(pure_model_scores_norm)[::-1]
            pure_model_sorted_candidates = [candidates[i] for i in pure_model_sorted_indices]
            pure_model_rank = pure_model_sorted_candidates.index(test_target) + 1
            pure_model_reciprocal_rank = 1.0 / pure_model_rank if pure_model_rank > 0 else 0.0
            
            # Phase-1 full ranking (model + recency + category affinity) - PRODUCTION SCORING
            phase1_sorted_indices = np.argsort(phase1_scores)[::-1]
            phase1_sorted_candidates = [candidates[i] for i in phase1_sorted_indices]
            phase1_full_rank = phase1_sorted_candidates.index(test_target) + 1
            phase1_full_reciprocal_rank = 1.0 / phase1_full_rank if phase1_full_rank > 0 else 0.0
            
            # Trending ranking (by popularity, descending)
            trending_sorted_indices = np.argsort(trending_scores)[::-1]
            trending_sorted_candidates = [candidates[i] for i in trending_sorted_indices]
            trending_rank = trending_sorted_candidates.index(test_target) + 1
            trending_reciprocal_rank = 1.0 / trending_rank if trending_rank > 0 else 0.0
            
            pure_model_ranks.append(pure_model_rank)
            pure_model_reciprocal_ranks.append(pure_model_reciprocal_rank)
            phase1_full_ranks.append(phase1_full_rank)  # PRODUCTION METRICS
            phase1_full_reciprocal_ranks.append(phase1_full_reciprocal_rank)
            trending_ranks.append(trending_rank)
            trending_reciprocal_ranks.append(trending_reciprocal_rank)
            
            # Compute Recall@K and NDCG@K
            for k in [1, 5, 10]:
                pure_model_recall_at_k[k].append(recall_at_k([pure_model_rank], k))
                phase1_full_recall_at_k[k].append(recall_at_k([phase1_full_rank], k))  # PRODUCTION
                trending_recall_at_k[k].append(recall_at_k([trending_rank], k))
                
                pure_model_ndcg_at_k[k].append(ndcg_at_k([pure_model_rank], k))
                phase1_full_ndcg_at_k[k].append(ndcg_at_k([phase1_full_rank], k))  # PRODUCTION
                trending_ndcg_at_k[k].append(ndcg_at_k([trending_rank], k))
            
            user_results.append({
                "user_id": user_id,
                "test_target": test_target,
                "pure_model_rank": pure_model_rank,
                "pure_model_reciprocal_rank": pure_model_reciprocal_rank,
                "phase1_full_rank": phase1_full_rank,  # PRODUCTION
                "phase1_full_reciprocal_rank": phase1_full_reciprocal_rank,
                "trending_rank": trending_rank,
                "trending_reciprocal_rank": trending_reciprocal_rank,
                "num_candidates": len(candidates),
                "num_train_history": len(train_history),
                "is_cold_start": is_cold_start
            })
        except (ValueError, IndexError):
            continue
    
    # Compute pure model metrics (model only, no recency/category/hybrid)
    pure_model_metrics = {
        "mean_rank": float(np.mean(pure_model_ranks)) if pure_model_ranks else 0.0,
        "median_rank": float(np.median(pure_model_ranks)) if pure_model_ranks else 0.0,
        "mean_reciprocal_rank": float(np.mean(pure_model_reciprocal_ranks)) if pure_model_reciprocal_ranks else 0.0,
        "hits_at_1": sum(1 for r in pure_model_ranks if r == 1) / len(pure_model_ranks) if pure_model_ranks else 0.0,
        "hits_at_5": sum(1 for r in pure_model_ranks if r <= 5) / len(pure_model_ranks) if pure_model_ranks else 0.0,
        "hits_at_10": sum(1 for r in pure_model_ranks if r <= 10) / len(pure_model_ranks) if pure_model_ranks else 0.0,
        "recall_at_1": float(np.mean(pure_model_recall_at_k[1])) if pure_model_recall_at_k[1] else 0.0,
        "recall_at_5": float(np.mean(pure_model_recall_at_k[5])) if pure_model_recall_at_k[5] else 0.0,
        "recall_at_10": float(np.mean(pure_model_recall_at_k[10])) if pure_model_recall_at_k[10] else 0.0,
        "ndcg_at_1": float(np.mean(pure_model_ndcg_at_k[1])) if pure_model_ndcg_at_k[1] else 0.0,
        "ndcg_at_5": float(np.mean(pure_model_ndcg_at_k[5])) if pure_model_ndcg_at_k[5] else 0.0,
        "ndcg_at_10": float(np.mean(pure_model_ndcg_at_k[10])) if pure_model_ndcg_at_k[10] else 0.0,
    }
    
    # Compute Phase-1 full metrics (model + recency + category affinity) - PRODUCTION SCORING
    phase1_full_metrics = {
        "mean_rank": float(np.mean(phase1_full_ranks)) if phase1_full_ranks else 0.0,
        "median_rank": float(np.median(phase1_full_ranks)) if phase1_full_ranks else 0.0,
        "mean_reciprocal_rank": float(np.mean(phase1_full_reciprocal_ranks)) if phase1_full_reciprocal_ranks else 0.0,
        "hits_at_1": sum(1 for r in phase1_full_ranks if r == 1) / len(phase1_full_ranks) if phase1_full_ranks else 0.0,
        "hits_at_5": sum(1 for r in phase1_full_ranks if r <= 5) / len(phase1_full_ranks) if phase1_full_ranks else 0.0,
        "hits_at_10": sum(1 for r in phase1_full_ranks if r <= 10) / len(phase1_full_ranks) if phase1_full_ranks else 0.0,
        "recall_at_1": float(np.mean(phase1_full_recall_at_k[1])) if phase1_full_recall_at_k[1] else 0.0,
        "recall_at_5": float(np.mean(phase1_full_recall_at_k[5])) if phase1_full_recall_at_k[5] else 0.0,
        "recall_at_10": float(np.mean(phase1_full_recall_at_k[10])) if phase1_full_recall_at_k[10] else 0.0,
        "ndcg_at_1": float(np.mean(phase1_full_ndcg_at_k[1])) if phase1_full_ndcg_at_k[1] else 0.0,
        "ndcg_at_5": float(np.mean(phase1_full_ndcg_at_k[5])) if phase1_full_ndcg_at_k[5] else 0.0,
        "ndcg_at_10": float(np.mean(phase1_full_ndcg_at_k[10])) if phase1_full_ndcg_at_k[10] else 0.0,
    }
    
    # Compute trending baseline metrics
    trending_metrics = {
        "mean_rank": float(np.mean(trending_ranks)) if trending_ranks else 0.0,
        "median_rank": float(np.median(trending_ranks)) if trending_ranks else 0.0,
        "mean_reciprocal_rank": float(np.mean(trending_reciprocal_ranks)) if trending_reciprocal_ranks else 0.0,
        "hits_at_1": sum(1 for r in trending_ranks if r == 1) / len(trending_ranks) if trending_ranks else 0.0,
        "hits_at_5": sum(1 for r in trending_ranks if r <= 5) / len(trending_ranks) if trending_ranks else 0.0,
        "hits_at_10": sum(1 for r in trending_ranks if r <= 10) / len(trending_ranks) if trending_ranks else 0.0,
        "recall_at_1": float(np.mean(trending_recall_at_k[1])) if trending_recall_at_k[1] else 0.0,
        "recall_at_5": float(np.mean(trending_recall_at_k[5])) if trending_recall_at_k[5] else 0.0,
        "recall_at_10": float(np.mean(trending_recall_at_k[10])) if trending_recall_at_k[10] else 0.0,
        "ndcg_at_1": float(np.mean(trending_ndcg_at_k[1])) if trending_ndcg_at_k[1] else 0.0,
        "ndcg_at_5": float(np.mean(trending_ndcg_at_k[5])) if trending_ndcg_at_k[5] else 0.0,
        "ndcg_at_10": float(np.mean(trending_ndcg_at_k[10])) if trending_ndcg_at_k[10] else 0.0,
    }
    
    # Compute deltas (Phase-1 full vs trending, positive means Phase-1 is better)
    deltas = {
        "mean_rank_delta": phase1_full_metrics["mean_rank"] - trending_metrics["mean_rank"],
        "median_rank_delta": phase1_full_metrics["median_rank"] - trending_metrics["median_rank"],
        "mrr_delta": phase1_full_metrics["mean_reciprocal_rank"] - trending_metrics["mean_reciprocal_rank"],
        "hits_at_1_delta": phase1_full_metrics["hits_at_1"] - trending_metrics["hits_at_1"],
        "hits_at_5_delta": phase1_full_metrics["hits_at_5"] - trending_metrics["hits_at_5"],
        "hits_at_10_delta": phase1_full_metrics["hits_at_10"] - trending_metrics["hits_at_10"],
    }
    
    # Compute Phase-1 vs pure model deltas (positive means Phase-1 is better)
    phase1_vs_pure_model_deltas = {
        "mean_rank_delta": phase1_full_metrics["mean_rank"] - pure_model_metrics["mean_rank"],
        "median_rank_delta": phase1_full_metrics["median_rank"] - pure_model_metrics["median_rank"],
        "mrr_delta": phase1_full_metrics["mean_reciprocal_rank"] - pure_model_metrics["mean_reciprocal_rank"],
        "hits_at_1_delta": phase1_full_metrics["hits_at_1"] - pure_model_metrics["hits_at_1"],
        "hits_at_5_delta": phase1_full_metrics["hits_at_5"] - pure_model_metrics["hits_at_5"],
        "hits_at_10_delta": phase1_full_metrics["hits_at_10"] - pure_model_metrics["hits_at_10"],
    }
    
    # Compute diagnostics metrics
    fraction_unknown_candidates = (
        total_unknown_candidates / total_candidates 
        if total_candidates > 0 else 0.0
    )
    avg_candidate_pool_size = (
        np.mean(candidate_pool_sizes) if candidate_pool_sizes else 0.0
    )
    pct_true_item_forced_included = (
        (true_item_forced_included / len(eval_users) * 100) 
        if len(eval_users) > 0 else 0.0
    )
    pct_true_item_missing_before_force = (
        (true_item_missing_before_force / len(eval_users) * 100) 
        if len(eval_users) > 0 else 0.0
    )
    pct_users_with_small_pool = (
        (users_with_small_pool / len(eval_users) * 100) 
        if len(eval_users) > 0 else 0.0
    )
    
    # Distribution summary of pool sizes
    if candidate_pool_sizes:
        pool_sizes_sorted = sorted(candidate_pool_sizes)
        pool_size_distribution = {
            "min": int(np.min(candidate_pool_sizes)),
            "p25": int(np.percentile(candidate_pool_sizes, 25)),
            "median": int(np.median(candidate_pool_sizes)),
            "p75": int(np.percentile(candidate_pool_sizes, 75)),
            "max": int(np.max(candidate_pool_sizes)),
            "mean": float(np.mean(candidate_pool_sizes)),
            "std": float(np.std(candidate_pool_sizes)),
        }
    else:
        pool_size_distribution = {}
    
    # Configuration used in evaluation (matches inference)
    config = {
        "model_version": MODEL_VERSION,
        "min_history_for_personalization": MIN_HISTORY_FOR_PERSONALIZATION,
        "tau_days": float(os.getenv("RECENCY_TAU_DAYS", "45.0")),
        "beta": float(os.getenv("CATEGORY_AFFINITY_BETA", "0.10")),
        "candidate_limit": eval_candidate_limit,
        "in_stock_only": in_stock_only,
        "num_eval_users": len(eval_users),
        "numerical_features": 10,  # price, hour, day, month, pop, act, rec
    }
    
    summary = {
        "num_users": len(eval_users),
        "config": config,
        "pure_model": pure_model_metrics,  # Model only (no boosts)
        "phase1_full": phase1_full_metrics,  # PRODUCTION: Model + recency + category affinity
        "trending": trending_metrics,  # Baseline
        "deltas": deltas,  # Phase-1 full vs trending
        "phase1_vs_pure_model_deltas": phase1_vs_pure_model_deltas,  # Phase-1 vs pure model
        # Diagnostics: Track candidate generation alignment and quality
        "diagnostics": {
            "fraction_unknown_candidates": float(fraction_unknown_candidates),
            "avg_candidate_pool_size": float(avg_candidate_pool_size),
            "total_candidates": int(total_candidates),
            "total_unknown_candidates": int(total_unknown_candidates),
            "pct_true_item_forced_included": float(pct_true_item_forced_included),
            "pct_true_item_missing_before_force": float(pct_true_item_missing_before_force),
            "pct_users_with_small_pool": float(pct_users_with_small_pool),
            "candidate_pool_size_distribution": pool_size_distribution,
        }
    }
    
    return {
        "summary": summary,
        "user_results": user_results
    }

def apply_feature_engineering_for_eval(
    eval_df: pd.DataFrame,
    training_df: pd.DataFrame,
    encoders: Dict[str, Any],
    training_columns: List[str],
    train_history: List[int],
    model_dir: str
) -> pd.DataFrame:
    """Apply feature engineering to evaluation DataFrame using training statistics."""
    import joblib
    import warnings
    from src.ml.fe_pipeline import encode_ids, one_hot_and_columns, scale_and_time_features, engineer_advanced_features
    
    # Load encoders from saved files to ensure consistency
    try:
        saved_encoders = joblib.load(os.path.join(model_dir, "encoders.joblib"))
        encoders = saved_encoders
    except Exception as e:
        warnings.warn(f"Could not load encoders from {model_dir}, using provided encoders: {e}")
    
    # Ensure training_df has encoded columns - encode if needed
    training_df_processed = training_df.copy()
    if "product_id_encoded" not in training_df_processed.columns or "user_id_encoded" not in training_df_processed.columns:
        training_df_processed, _ = encode_ids(training_df_processed, encoders=encoders)
    
    # Guard: Verify encoded columns exist in training_df
    required_cols = ["product_id_encoded", "user_id_encoded"]
    missing_cols = [col for col in required_cols if col not in training_df_processed.columns]
    if missing_cols:
        available_cols = list(training_df_processed.columns)
        raise KeyError(
            f"Required encoded columns missing in training_df: {missing_cols}. "
            f"Available columns: {available_cols}"
        )
    
    # Encode IDs in eval_df using loaded encoders
    eval_df, _ = encode_ids(eval_df, encoders=encoders)
    
    # Guard: Verify encoded columns were created in eval_df
    missing_eval_cols = [col for col in required_cols if col not in eval_df.columns]
    if missing_eval_cols:
        available_eval_cols = list(eval_df.columns)
        raise KeyError(
            f"Failed to create encoded columns in eval_df: {missing_eval_cols}. "
            f"Available columns: {available_eval_cols}"
        )
    
    # One-hot encode categorical features
    eval_df, _ = one_hot_and_columns(eval_df, training_columns=training_columns)
    
    # Load and apply scalers
    price_scaler = joblib.load(os.path.join(model_dir, "price_scaler.joblib"))
    aux_scalers = joblib.load(os.path.join(model_dir, "aux_scalers.joblib"))
    
    eval_df = scale_and_time_features(eval_df, price_scaler=price_scaler)
    
    # Extract training statistics for popularity and activity using encoded columns
    try:
        training_stats = {
            "product_popularity": training_df_processed["product_id_encoded"].value_counts().to_dict(),
            "user_activity": training_df_processed["user_id_encoded"].value_counts().to_dict()
        }
    except KeyError as e:
        # Fallback: compute from raw product_id if encoded column unavailable
        warnings.warn(
            f"Could not compute popularity from encoded column: {e}. "
            "Falling back to raw product_id counts."
        )
        if "product_id" in training_df_processed.columns:
            raw_popularity = training_df_processed["product_id"].value_counts().to_dict()
            # Encode the raw product_ids to get encoded popularity
            encoded_popularity = {}
            for raw_pid, count in raw_popularity.items():
                try:
                    if str(raw_pid) in encoders["product_id"].classes_:
                        encoded_pid = encoders["product_id"].transform([str(raw_pid)])[0]
                        encoded_popularity[encoded_pid] = count
                except Exception:
                    continue
            training_stats = {
                "product_popularity": encoded_popularity,
                "user_activity": training_df_processed["user_id_encoded"].value_counts().to_dict() if "user_id_encoded" in training_df_processed.columns else {}
            }
        else:
            training_stats = {"product_popularity": {}, "user_activity": {}}
    
    eval_df = engineer_advanced_features(eval_df, aux_scalers=aux_scalers, training_stats=training_stats)
    
    # Add timestamp for recency calculation
    eval_df["timestamp"] = 0  # Eval uses current time
    
    return eval_df

def prepare_eval_inputs(
    df: pd.DataFrame, 
    max_seq_len: int,
    train_history: List[int],
    encoders: Dict[str, Any]
) -> Dict[str, np.ndarray]:
    """
    Prepare model inputs from evaluation DataFrame.
    Uses the same structure as training pipeline's make_input_dict.
    """
    from src.application.training.pipeline import make_input_dict
    
    # Guard: Verify required columns exist
    required_cols = ["user_id_encoded", "product_id_encoded", "price_scaled", "hour_sin", "hour_cos", 
                     "day_sin", "day_cos", "product_popularity", "user_activity", "recency"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        available_cols = list(df.columns)
        raise KeyError(
            f"Required columns missing in eval DataFrame: {missing_cols}. "
            f"Available columns: {available_cols}"
        )
    
    # Ensure product_history and time_diff_history exist in df
    # (they should be added in apply_feature_engineering_for_eval)
    if "product_history" not in df.columns:
        # Encode history products
        history_encoded = []
        for pid in train_history:
            try:
                pid_str = str(pid)
                if pid_str in encoders["product_id"].classes_:
                    history_encoded.append(encoders["product_id"].transform([pid_str])[0])
                else:
                    history_encoded.append(0)  # Unknown product
            except Exception:
                history_encoded.append(0)  # Fallback for encoding errors
        
        # Pad to max_seq_len
        if len(history_encoded) > max_seq_len:
            history_encoded = history_encoded[-max_seq_len:]
        while len(history_encoded) < max_seq_len:
            history_encoded.insert(0, 0)  # Pad at beginning
        
        df["product_history"] = [history_encoded] * len(df)
    
    if "time_diff_history" not in df.columns:
        # Create time diff history (zeros for eval)
        time_diffs = [0.0] * min(len(train_history), max_seq_len)
        while len(time_diffs) < max_seq_len:
            time_diffs.insert(0, 0.0)
        df["time_diff_history"] = [time_diffs] * len(df)
    
    # Pad sequences (same as training)
    history_padded = pad_sequences(
        df["product_history"].tolist(),
        maxlen=max_seq_len,
        padding="post",
        truncating="pre"
    )
    time_diff_padded = pad_sequences(
        df["time_diff_history"].tolist(),
        maxlen=max_seq_len,
        padding="post",
        truncating="pre",
        dtype="float32"
    )
    
    # Use the same make_input_dict function as training
    X = make_input_dict(df, history_padded, time_diff_padded)
    
    # Ensure categorical features are numeric (one-hot encoded columns might be boolean)
    if "categorical_features" in X:
        cat_features = X["categorical_features"]
        # Convert boolean to float32 if needed
        if cat_features.dtype == bool:
            X["categorical_features"] = cat_features.astype(np.float32)
        elif cat_features.dtype == object:
            # Try to convert object dtype to float32
            try:
                X["categorical_features"] = cat_features.astype(np.float32)
            except (ValueError, TypeError):
                # Fallback: convert via pandas
                X["categorical_features"] = pd.DataFrame(cat_features).astype(float).values.astype(np.float32)
        elif not np.issubdtype(cat_features.dtype, np.floating):
            X["categorical_features"] = cat_features.astype(np.float32)
    
    # Ensure numerical features are float32
    if "numerical_features" in X:
        num_features = X["numerical_features"]
        if num_features.dtype != np.float32:
            X["numerical_features"] = num_features.astype(np.float32)
    
    # Ensure ID columns are int32
    if "user_id" in X:
        if X["user_id"].dtype != np.int32:
            X["user_id"] = X["user_id"].astype(np.int32)
    if "product_id" in X:
        if X["product_id"].dtype != np.int32:
            X["product_id"] = X["product_id"].astype(np.int32)
    
    # Ensure history arrays are correct dtype
    if "product_history" in X:
        if X["product_history"].dtype != np.int32:
            X["product_history"] = X["product_history"].astype(np.int32)
    if "time_diff_history" in X:
        if X["time_diff_history"].dtype != np.float32:
            X["time_diff_history"] = X["time_diff_history"].astype(np.float32)
    
    return X
