import os
import json
import shutil
import random
import pandas as pd
import numpy as np
import tensorflow as tf
from datetime import datetime
from collections import defaultdict
from typing import List, Dict, Any, Tuple
from src.infrastructure.pos_training_client import POSTrainingClient
from src.application.training.pos_dataset import build_pos_training_dataset
from src.application.training.pipeline import run

# Global random seed for reproducibility
RANDOM_SEED = 42

from src.ml.config import MODEL_VERSION  # Use v2 for new features
ARTIFACTS = [
    "final_recommendation_model.keras",
    "encoders.joblib",
    "training_columns.joblib",
    "price_scaler.joblib",
    "aux_scalers.joblib"
]

# Environment variable defaults
POS_TRAIN_MAX_EVENTS = int(os.getenv("POS_TRAIN_MAX_EVENTS", "200000"))
POS_TRAIN_MAX_USERS = int(os.getenv("POS_TRAIN_MAX_USERS", "2000"))
POS_TRAIN_MAX_PRODUCTS = int(os.getenv("POS_TRAIN_MAX_PRODUCTS", "5000"))
POS_EVAL_MAX_USERS = int(os.getenv("POS_EVAL_MAX_USERS", "500"))
POS_NEG_RATIO = int(os.getenv("POS_NEG_RATIO", "3"))
POS_BATCH_SIZE = int(os.getenv("POS_BATCH_SIZE", "128"))
POS_EPOCHS = int(os.getenv("POS_EPOCHS", "20"))

def filter_valid_candidates(
    product_catalog: List[Dict[str, Any]], 
    in_stock_only: bool = True
) -> List[Dict[str, Any]]:
    """
    Filter product catalog to match inference constraints (in-stock, active products).
    This ensures training/evaluation candidates align with inference candidate generation.
    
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

def load_and_sample_data_from_pos() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load and sample training data from POS endpoints.
    
    Returns:
        Tuple of (training_df, eval_data_dict) where eval_data_dict contains:
        - eval_users: List of user IDs for evaluation
        - eval_test_targets: Dict mapping user_id to test target product_id
        - eval_train_history: Dict mapping user_id to list of product_ids
        - eval_candidates: Dict mapping user_id to list of candidate product_ids
        - selected_products: Set of selected product IDs
    """
    client = POSTrainingClient()
    
    # Read Authorization header from environment variable if available
    auth_header = os.getenv("POS_AUTH_TOKEN") or os.getenv("AUTHORIZATION")
    
    print(f"Fetching purchase events from POS (max: {POS_TRAIN_MAX_EVENTS})...")
    purchase_events = client.fetch_all_purchase_events(
        auth_header=auth_header, 
        max_events=POS_TRAIN_MAX_EVENTS
    )
    print(f"Fetched {len(purchase_events)} purchase events")
    
    if not purchase_events:
        raise RuntimeError("No purchase events found in POS. Cannot train model.")
    
    # Select most active users
    user_purchase_counts = defaultdict(int)
    for event in purchase_events:
        user_id = event.get("userId")
        if user_id is not None:
            user_purchase_counts[user_id] += 1
    
    # Sort by purchase count (descending), then by user_id (ascending) for deterministic tie-breaking
    sorted_users = sorted(user_purchase_counts.items(), key=lambda x: (-x[1], x[0]))
    selected_user_ids = {user_id for user_id, _ in sorted_users[:POS_TRAIN_MAX_USERS]}
    selected_user_ids_list = sorted(list(selected_user_ids))  # Sorted list for reproducibility
    print(f"Selected {len(selected_user_ids)} most active users (max: {POS_TRAIN_MAX_USERS})")
    
    # Filter events to selected users
    filtered_events = [
        e for e in purchase_events 
        if e.get("userId") in selected_user_ids
    ]
    print(f"Filtered to {len(filtered_events)} events for selected users")
    
    # Fetch product catalog
    print("Fetching product catalog from POS...")
    product_catalog = client.fetch_all_product_catalog(auth_header=auth_header)
    print(f"Fetched {len(product_catalog)} products")
    
    if not product_catalog:
        raise RuntimeError("No products found in POS catalog. Cannot train model.")
    
    # Filter to valid candidates (in-stock, active) to match inference constraints
    # This ensures training data aligns with what model will see in production
    print("Filtering products to match inference constraints (in-stock only)...")
    valid_catalog = filter_valid_candidates(product_catalog, in_stock_only=True)
    print(f"Filtered to {len(valid_catalog)} in-stock products")
    
    if not valid_catalog:
        raise RuntimeError("No in-stock products found after filtering. Cannot train model.")
    
    # Limit products: select most popular products (by purchase count in events)
    # Only consider products that are in valid_catalog (in-stock)
    valid_product_ids = {p.get("productId") for p in valid_catalog if p.get("productId") is not None}
    
    product_purchase_counts = defaultdict(int)
    for event in filtered_events:
        product_id = event.get("productId")
        if product_id is not None and product_id in valid_product_ids:
            product_purchase_counts[product_id] += 1
    
    # Sort by popularity (descending), then by product_id (ascending) for deterministic tie-breaking
    sorted_products = sorted(product_purchase_counts.items(), key=lambda x: (-x[1], x[0]))
    selected_product_ids = {pid for pid, _ in sorted_products[:POS_TRAIN_MAX_PRODUCTS]}
    
    # If we have fewer popular products than max, add products from valid catalog (deterministic: sorted)
    remaining_products = sorted(list(valid_product_ids - selected_product_ids))
    if len(selected_product_ids) < POS_TRAIN_MAX_PRODUCTS and remaining_products:
        needed = POS_TRAIN_MAX_PRODUCTS - len(selected_product_ids)
        # Take first N products (deterministic, no random sampling)
        additional = remaining_products[:needed]
        selected_product_ids.update(additional)
    
    selected_product_ids_list = sorted(list(selected_product_ids))  # Sorted list for reproducibility
    print(f"Selected {len(selected_product_ids)} products (max: {POS_TRAIN_MAX_PRODUCTS})")
    
    # Filter product catalog to selected products (already filtered to valid/in-stock)
    filtered_catalog = [
        p for p in valid_catalog 
        if p.get("productId") in selected_product_ids
    ]
    
    # Fetch customers only for selected users
    print("Fetching customers from POS...")
    all_customers = client.fetch_all_customers(auth_header=auth_header)
    filtered_customers = [
        c for c in all_customers 
        if c.get("userId") in selected_user_ids
    ]
    print(f"Filtered to {len(filtered_customers)} customers for selected users")
    
    # Build training dataset
    print("Building training dataset...")
    df = build_pos_training_dataset(
        filtered_events, 
        filtered_catalog, 
        filtered_customers,
        neg_ratio=POS_NEG_RATIO
    )
    print(f"Built dataset with {len(df)} samples")
    
    if len(df) == 0:
        raise RuntimeError("Training dataset is empty after processing. Cannot train model.")
    
    # Build time-based evaluation split
    print("Building time-based evaluation split...")
    max_candidates = int(os.getenv("POS_EVAL_MAX_CANDIDATES", "500"))
    eval_data = build_time_based_eval_split(
        filtered_events, 
        selected_user_ids, 
        selected_product_ids,
        filtered_catalog,  # Pass catalog for candidate filtering
        max_eval_users=POS_EVAL_MAX_USERS,
        max_candidates=max_candidates
    )
    
    # Add product catalog and customers to eval_data
    eval_data["product_catalog"] = filtered_catalog
    eval_data["customers"] = filtered_customers
    eval_data["purchase_events"] = filtered_events  # For trending baseline computation
    eval_data["selected_user_ids"] = selected_user_ids_list  # Save for reproducibility
    eval_data["selected_product_ids"] = selected_product_ids_list  # Save for reproducibility
    
    return df, eval_data

def build_time_based_eval_split(
    purchase_events: List[Dict[str, Any]],
    selected_user_ids: set,
    selected_product_ids: set,
    product_catalog: List[Dict[str, Any]],
    max_eval_users: int = 500,
    max_candidates: int = 500
) -> Dict[str, Any]:
    """
    Build time-based evaluation split for offline evaluation.
    
    For each user with >=5 purchases:
    - Sort by eventTime
    - Use last 1 purchase as TEST target
    - Use previous purchases as TRAIN-HISTORY
    - Build candidate sets using same filtering logic as inference (in-stock only)
    
    Args:
        purchase_events: List of purchase events
        selected_user_ids: Set of selected user IDs
        selected_product_ids: Set of selected product IDs
        product_catalog: Product catalog for filtering valid candidates
        max_eval_users: Maximum number of evaluation users
        max_candidates: Maximum number of candidates per user
        
    Returns:
        Dict with eval_users, eval_test_targets, eval_train_history, eval_candidates
    """
    # Group events by user
    user_events = defaultdict(list)
    for event in purchase_events:
        user_id = event.get("userId")
        product_id = event.get("productId")
        event_time = event.get("eventTime")
        
        if user_id in selected_user_ids and product_id in selected_product_ids:
            if event_time is not None:
                user_events[user_id].append({
                    "productId": product_id,
                    "eventTime": event_time
                })
    
    # Filter users with >=5 purchases and sort by time
    eval_users = []
    eval_test_targets = {}
    eval_train_history = {}
    
    for user_id, events in user_events.items():
        if len(events) >= 5:
            # Sort by eventTime
            try:
                events_sorted = sorted(
                    events, 
                    key=lambda x: pd.to_datetime(x["eventTime"], utc=True)
                )
            except Exception:
                continue  # Skip if can't parse time
            
            # Last purchase is test target
            test_event = events_sorted[-1]
            train_events = events_sorted[:-1]
            
            eval_users.append(user_id)
            eval_test_targets[user_id] = test_event["productId"]
            eval_train_history[user_id] = [e["productId"] for e in train_events]
    
    # Cap to max_eval_users (deterministic: sort first, then take first N)
    if len(eval_users) > max_eval_users:
        eval_users_sorted = sorted(eval_users)  # Deterministic ordering
        eval_users = eval_users_sorted[:max_eval_users]
        eval_test_targets = {uid: eval_test_targets[uid] for uid in eval_users}
        eval_train_history = {uid: eval_train_history[uid] for uid in eval_users}
    
    print(f"Selected {len(eval_users)} users for evaluation (max: {max_eval_users})")
    
    # Filter product catalog to valid candidates (in-stock) to match inference
    # This ensures evaluation candidates align with production candidate generation
    valid_catalog = filter_valid_candidates(product_catalog, in_stock_only=True)
    valid_product_ids = {p.get("productId") for p in valid_catalog if p.get("productId") is not None}
    
    # Intersect with selected products to ensure we only use products from training
    valid_selected_product_ids = selected_product_ids & valid_product_ids
    print(f"Valid candidates for evaluation: {len(valid_selected_product_ids)} products (in-stock)")
    
    # Build candidate sets for each eval user using same filtering logic as inference
    eval_candidates = {}
    # Use deterministic seed per user for reproducibility
    for user_id in sorted(eval_users):  # Process in sorted order for determinism
        train_history_set = set(eval_train_history[user_id])
        test_target = eval_test_targets[user_id]
        
        # Get available products (not in train history, in-stock, from selected set)
        # This matches inference candidate generation constraints
        available_products = sorted([
            pid for pid in valid_selected_product_ids 
            if pid not in train_history_set
        ])  # Sort for deterministic ordering
        
        # Ensure test target is in selected products (required for evaluation)
        if test_target not in selected_product_ids:
            # Test target not in training set, skip this user
            continue
        
        # Sample up to max_candidates, always include test target
        # Prioritize in-stock candidates, but include test target even if out-of-stock
        candidate_pool = sorted([pid for pid in available_products if pid != test_target])
        num_candidates = min(max_candidates - 1, len(candidate_pool))  # -1 for test target
        
        if num_candidates > 0:
            # Deterministic: use seed based on user_id, take first N from sorted list
            np.random.seed(RANDOM_SEED + user_id)
            # Use random choice with fixed seed for reproducibility
            sampled = np.random.choice(candidate_pool, size=num_candidates, replace=False).tolist()
            sampled = sorted(sampled)  # Sort for deterministic ordering
        else:
            sampled = []
        
        # Always include test target (for evaluation realism, even if out-of-stock)
        candidates = sorted(sampled) + [test_target]
        # Deterministic shuffle: use seed based on user_id
        np.random.seed(RANDOM_SEED + user_id)
        np.random.shuffle(candidates)
        eval_candidates[user_id] = candidates
    
    return {
        "eval_users": eval_users,
        "eval_test_targets": eval_test_targets,
        "eval_train_history": eval_train_history,
        "eval_candidates": eval_candidates,
        "selected_products": selected_product_ids
    }

def main():
    # Set random seeds for reproducibility (Python, NumPy, TensorFlow)
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)
    # Set TensorFlow to use deterministic operations (may impact performance)
    os.environ['PYTHONHASHSEED'] = str(RANDOM_SEED)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    
    os.makedirs("models", exist_ok=True)
    os.makedirs("artifacts", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    
    # Load and sample data from POS
    df, eval_data = load_and_sample_data_from_pos()
    
    # Run training pipeline
    print("Starting training pipeline...")
    model, encoders, training_columns, test_results = run(
        df, 
        batch_size=POS_BATCH_SIZE,
        epochs=POS_EPOCHS
    )
    
    auc = float(test_results.get("auc", 0.0))
    loss = float(test_results.get("loss", 0.0))
    
    # Save to versioned directory
    version_dir = os.path.join("models", MODEL_VERSION)
    os.makedirs(version_dir, exist_ok=True)
    checkpoint_dir = os.path.join(version_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    print(f"Saving model artifacts to {version_dir}...")
    for artifact_name in ARTIFACTS:
        if os.path.exists(artifact_name):
            shutil.copy2(artifact_name, os.path.join(version_dir, artifact_name))
    
    # Save metrics
    metrics_path = os.path.join(version_dir, "test_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({
            "auc": auc,
            "loss": loss,
            "report": test_results.get("report"),
            "confusion_matrix": test_results.get("confusion_matrix"),
            "model_version": MODEL_VERSION,
            "trained_at": datetime.now().isoformat(),
            "random_seed": RANDOM_SEED,
            "selected_user_ids": eval_data.get("selected_user_ids", []),
            "selected_product_ids": eval_data.get("selected_product_ids", []),
        }, f, ensure_ascii=False, indent=2)
    
    print(f"\nTraining complete!")
    print(f"Model version: {MODEL_VERSION}")
    print(f"Training AUC: {auc:.4f}")
    print(f"Training Loss: {loss:.4f}")
    print(f"\nArtifacts saved to: {version_dir}")
    print(f"\nTo run evaluation, use:")
    print(f"  python -m scripts.evaluate_from_pos --model_version {MODEL_VERSION}")

if __name__ == "__main__":
    main()
