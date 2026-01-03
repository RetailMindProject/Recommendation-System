"""
Offline evaluation script for POS recommendation model.

This script evaluates a trained model on a held-out test set.
It can be run independently after training, or with a specific model version.

Usage:
    python -m scripts.evaluate_from_pos
    python -m scripts.evaluate_from_pos --model_version pos_v2
    python -m scripts.evaluate_from_pos --model_version pos_v2 --eval_candidate_limit 500
"""
import os
import sys
import json
import argparse
import random
import pandas as pd
import numpy as np
import tensorflow as tf
from datetime import datetime
from collections import defaultdict
from typing import List, Dict, Any
import joblib

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.infrastructure.pos_training_client import POSTrainingClient
from src.application.training.offline_eval import run_offline_evaluation
from src.ml.config import MODEL_VERSION
from src.ml.custom_layers import TimeDecayAttentionLayer

# Global random seed for reproducibility
RANDOM_SEED = 42

# Environment variable defaults
POS_TRAIN_MAX_EVENTS = int(os.getenv("POS_TRAIN_MAX_EVENTS", "200000"))
POS_TRAIN_MAX_USERS = int(os.getenv("POS_TRAIN_MAX_USERS", "2000"))
POS_TRAIN_MAX_PRODUCTS = int(os.getenv("POS_TRAIN_MAX_PRODUCTS", "5000"))
POS_EVAL_MAX_USERS = int(os.getenv("POS_EVAL_MAX_USERS", "200"))  # Reduced to 50 for faster evaluation
POS_EVAL_MAX_CANDIDATES = int(os.getenv("POS_EVAL_MAX_CANDIDATES", "500"))

def filter_valid_candidates(
    product_catalog: List[Dict[str, Any]], 
    in_stock_only: bool = True
) -> List[Dict[str, Any]]:
    """
    Filter product catalog to match inference constraints (in-stock, active products).
    """
    if not in_stock_only:
        return product_catalog
    
    filtered = []
    for product in product_catalog:
        total_qty = product.get("totalQty", 0)
        if total_qty is not None and total_qty > 0:
            filtered.append(product)
    return filtered

def load_eval_data_from_pos(model_version: str, max_eval_users: int = None) -> Dict[str, Any]:
    """
    Load evaluation data from POS API.
    This recreates the same data split used during training.
    """
    print("Loading evaluation data from POS...")
    
    # Set random seeds for reproducibility (must match training)
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)
    os.environ['PYTHONHASHSEED'] = str(RANDOM_SEED)
    
    base_url = os.getenv("POS_BASE_URL", "http://localhost:8081")
    auth_token = os.getenv("POS_AUTH_TOKEN")
    auth_header = auth_token if auth_token else None
    
    client = POSTrainingClient(base_url=base_url)
    
    # Fetch purchase events (same limits as training)
    print(f"Fetching purchase events from POS (max: {POS_TRAIN_MAX_EVENTS})...")
    purchase_events = client.fetch_all_purchase_events(auth_header=auth_header, max_events=POS_TRAIN_MAX_EVENTS)
    print(f"Fetched {len(purchase_events)} purchase events")
    
    # Select most active users (same logic as training)
    user_purchase_counts = defaultdict(int)
    for event in purchase_events:
        user_id = event.get("userId")
        if user_id is not None:
            user_purchase_counts[user_id] += 1
    
    # Sort by purchase count (desc) then user_id (asc) for deterministic tie-breaking
    sorted_users = sorted(
        user_purchase_counts.items(),
        key=lambda x: (-x[1], x[0])  # Negative count for descending
    )
    selected_user_ids = {uid for uid, _ in sorted_users[:POS_TRAIN_MAX_USERS]}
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
    
    # Filter to in-stock products (match inference constraints)
    print("Filtering products to match inference constraints (in-stock only)...")
    valid_catalog = filter_valid_candidates(product_catalog, in_stock_only=True)
    print(f"Filtered to {len(valid_catalog)} in-stock products")
    
    # Select products (same logic as training: most popular)
    product_purchase_counts = defaultdict(int)
    for event in filtered_events:
        product_id = event.get("productId")
        if product_id is not None:
            product_purchase_counts[product_id] += 1
    
    # Sort by popularity (desc) then product_id (asc) for deterministic tie-breaking
    sorted_products = sorted(
        product_purchase_counts.items(),
        key=lambda x: (-x[1], x[0])  # Negative count for descending
    )
    selected_product_ids = {pid for pid, _ in sorted_products[:POS_TRAIN_MAX_PRODUCTS]}
    
    # Fill remaining from valid catalog if needed
    if len(selected_product_ids) < POS_TRAIN_MAX_PRODUCTS:
        remaining = POS_TRAIN_MAX_PRODUCTS - len(selected_product_ids)
        valid_product_ids = {p.get("productId") for p in valid_catalog if p.get("productId") is not None}
        available = sorted(valid_product_ids - selected_product_ids)
        selected_product_ids.update(available[:remaining])
    
    print(f"Selected {len(selected_product_ids)} products (max: {POS_TRAIN_MAX_PRODUCTS})")
    
    # Fetch customers
    print("Fetching customers from POS...")
    customers = client.fetch_all_customers(auth_header=auth_header)
    filtered_customers = [
        c for c in customers
        if c.get("userId") in selected_user_ids
    ]
    print(f"Filtered to {len(filtered_customers)} customers for selected users")
    
    # Build time-based evaluation split
    print("Building time-based evaluation split...")
    eval_max_users = max_eval_users if max_eval_users is not None else POS_EVAL_MAX_USERS
    eval_data = build_time_based_eval_split(
        filtered_events,
        selected_user_ids,
        selected_product_ids,
        valid_catalog,
        max_eval_users=eval_max_users,
        max_candidates=POS_EVAL_MAX_CANDIDATES
    )
    
    eval_data["purchase_events"] = filtered_events
    eval_data["product_catalog"] = valid_catalog
    eval_data["customers"] = filtered_customers
    eval_data["selected_user_ids"] = list(selected_user_ids)
    eval_data["selected_product_ids"] = list(selected_product_ids)
    
    return eval_data

def build_time_based_eval_split(
    purchase_events: List[Dict[str, Any]],
    selected_user_ids: set,
    selected_product_ids: set,
    product_catalog: List[Dict[str, Any]],
    max_eval_users: int = 500,
    max_candidates: int = 500
) -> Dict[str, Any]:
    """
    Build time-based evaluation split (same logic as training script).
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
        available_products = sorted([
            pid for pid in valid_selected_product_ids 
            if pid not in train_history_set
        ])  # Sort for deterministic ordering
        
        # Ensure test target is in selected products (required for evaluation)
        if test_target not in selected_product_ids:
            # Test target not in training set, skip this user
            continue
        
        # Sample up to max_candidates, always include test target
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

def load_model_artifacts(model_version: str):
    """
    Load model and artifacts from versioned directory.
    """
    version_dir = os.path.join("models", model_version)
    
    if not os.path.exists(version_dir):
        # Try to find available model versions
        models_dir = "models"
        available_versions = []
        if os.path.exists(models_dir):
            for item in os.listdir(models_dir):
                item_path = os.path.join(models_dir, item)
                if os.path.isdir(item_path):
                    model_file = os.path.join(item_path, "final_recommendation_model.keras")
                    if os.path.exists(model_file):
                        available_versions.append(item)
        
        error_msg = (
            f"Model version '{model_version}' not found in {version_dir}.\n"
            f"Please train the model first or specify a valid model version.\n"
        )
        if available_versions:
            error_msg += f"Available model versions: {', '.join(sorted(available_versions))}\n"
            error_msg += f"Example: python -m scripts.evaluate_from_pos --model_version {available_versions[-1]}"
        else:
            error_msg += "No trained models found. Please run: python -m scripts.train_from_pos"
        
        raise FileNotFoundError(error_msg)
    
    model_path = os.path.join(version_dir, "final_recommendation_model.keras")
    encoders_path = os.path.join(version_dir, "encoders.joblib")
    training_columns_path = os.path.join(version_dir, "training_columns.joblib")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not os.path.exists(encoders_path):
        raise FileNotFoundError(f"Encoders file not found: {encoders_path}")
    if not os.path.exists(training_columns_path):
        raise FileNotFoundError(f"Training columns file not found: {training_columns_path}")
    
    print(f"Loading model from {version_dir}...")
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={"TimeDecayAttentionLayer": TimeDecayAttentionLayer}
    )
    encoders = joblib.load(encoders_path)
    training_columns = joblib.load(training_columns_path)
    
    print(f"Model loaded successfully (version: {model_version})")
    return model, encoders, training_columns, version_dir

def print_evaluation_summary(eval_results: Dict[str, Any]):
    """
    Print formatted evaluation summary.
    """
    summary = eval_results.get('summary', {})
    if not summary:
        print("No evaluation summary available.")
        return
    
    print(f"\n=== Evaluation Results ===")
    print(f"Number of users evaluated: {summary.get('num_users', 0)}")
    
    config = summary.get('config', {})
    print(f"\n=== Evaluation Configuration ===")
    print(f"  Alpha Static: {config.get('alpha_static', 0.85)}")
    print(f"  Use Dynamic Alpha: {config.get('use_dynamic_alpha', True)}")
    if config.get('use_dynamic_alpha'):
        print(f"  Alpha Range: [{config.get('alpha_min', 0.2)}, {config.get('alpha_max', 0.85)}]")
    print(f"  Tau Days (recency): {config.get('tau_days', 45.0)}")
    print(f"  Beta (category affinity): {config.get('beta', 0.10)}")
    print(f"  Candidate Limit: {config.get('candidate_limit', 500)}")
    print(f"  In Stock Only: {config.get('in_stock_only', True)}")
    print(f"  Num Eval Users: {config.get('num_eval_users', 0)}")
    
    pure_model_metrics = summary.get('pure_model', {})
    print(f"\n--- Pure Model Metrics (model only) ---")
    print(f"  Mean Rank: {pure_model_metrics.get('mean_rank', 0):.2f}")
    print(f"  Median Rank: {pure_model_metrics.get('median_rank', 0):.2f}")
    print(f"  MRR: {pure_model_metrics.get('mean_reciprocal_rank', 0):.4f}")
    print(f"  Hits@1: {pure_model_metrics.get('hits_at_1', 0):.4f}")
    print(f"  Hits@5: {pure_model_metrics.get('hits_at_5', 0):.4f}")
    print(f"  Hits@10: {pure_model_metrics.get('hits_at_10', 0):.4f}")
    print(f"  Recall@1: {pure_model_metrics.get('recall_at_1', 0):.4f}")
    print(f"  Recall@5: {pure_model_metrics.get('recall_at_5', 0):.4f}")
    print(f"  Recall@10: {pure_model_metrics.get('recall_at_10', 0):.4f}")
    print(f"  NDCG@1: {pure_model_metrics.get('ndcg_at_1', 0):.4f}")
    print(f"  NDCG@5: {pure_model_metrics.get('ndcg_at_5', 0):.4f}")
    print(f"  NDCG@10: {pure_model_metrics.get('ndcg_at_10', 0):.4f}")
    
    hybrid_metrics = summary.get('hybrid', {})
    print(f"\n--- Hybrid Metrics (pure model + trending) ---")
    print(f"  Mean Rank: {hybrid_metrics.get('mean_rank', 0):.2f}")
    print(f"  Median Rank: {hybrid_metrics.get('median_rank', 0):.2f}")
    print(f"  MRR: {hybrid_metrics.get('mean_reciprocal_rank', 0):.4f}")
    print(f"  Hits@1: {hybrid_metrics.get('hits_at_1', 0):.4f}")
    print(f"  Hits@5: {hybrid_metrics.get('hits_at_5', 0):.4f}")
    print(f"  Hits@10: {hybrid_metrics.get('hits_at_10', 0):.4f}")
    
    phase1_full_metrics = summary.get('phase1_full', {})
    print(f"\n--- Phase-1 Full Metrics (model + recency + category, before hybrid) ---")
    print(f"  Mean Rank: {phase1_full_metrics.get('mean_rank', 0):.2f}")
    print(f"  Median Rank: {phase1_full_metrics.get('median_rank', 0):.2f}")
    print(f"  MRR: {phase1_full_metrics.get('mean_reciprocal_rank', 0):.4f}")
    print(f"  Hits@1: {phase1_full_metrics.get('hits_at_1', 0):.4f}")
    print(f"  Hits@5: {phase1_full_metrics.get('hits_at_5', 0):.4f}")
    print(f"  Hits@10: {phase1_full_metrics.get('hits_at_10', 0):.4f}")
    print(f"  Recall@1: {phase1_full_metrics.get('recall_at_1', 0):.4f}")
    print(f"  Recall@5: {phase1_full_metrics.get('recall_at_5', 0):.4f}")
    print(f"  Recall@10: {phase1_full_metrics.get('recall_at_10', 0):.4f}")
    print(f"  NDCG@1: {phase1_full_metrics.get('ndcg_at_1', 0):.4f}")
    print(f"  NDCG@5: {phase1_full_metrics.get('ndcg_at_5', 0):.4f}")
    print(f"  NDCG@10: {phase1_full_metrics.get('ndcg_at_10', 0):.4f}")
    
    hybrid_phase1_metrics = summary.get('hybrid_phase1', {})
    if hybrid_phase1_metrics:
        print(f"\n--- Hybrid+Phase1 Metrics (production: final_score + hybrid) ---")
        print(f"  Mean Rank: {hybrid_phase1_metrics.get('mean_rank', 0):.2f}")
        print(f"  Median Rank: {hybrid_phase1_metrics.get('median_rank', 0):.2f}")
        print(f"  MRR: {hybrid_phase1_metrics.get('mean_reciprocal_rank', 0):.4f}")
        print(f"  Hits@1: {hybrid_phase1_metrics.get('hits_at_1', 0):.4f}")
        print(f"  Hits@5: {hybrid_phase1_metrics.get('hits_at_5', 0):.4f}")
        print(f"  Hits@10: {hybrid_phase1_metrics.get('hits_at_10', 0):.4f}")
        print(f"  Recall@1: {hybrid_phase1_metrics.get('recall_at_1', 0):.4f}")
        print(f"  Recall@5: {hybrid_phase1_metrics.get('recall_at_5', 0):.4f}")
        print(f"  Recall@10: {hybrid_phase1_metrics.get('recall_at_10', 0):.4f}")
        print(f"  NDCG@1: {hybrid_phase1_metrics.get('ndcg_at_1', 0):.4f}")
        print(f"  NDCG@5: {hybrid_phase1_metrics.get('ndcg_at_5', 0):.4f}")
        print(f"  NDCG@10: {hybrid_phase1_metrics.get('ndcg_at_10', 0):.4f}")
    
    trending_metrics = summary.get('trending', {})
    print(f"\n--- Trending Baseline Metrics ---")
    print(f"  Mean Rank: {trending_metrics.get('mean_rank', 0):.2f}")
    print(f"  Median Rank: {trending_metrics.get('median_rank', 0):.2f}")
    print(f"  MRR: {trending_metrics.get('mean_reciprocal_rank', 0):.4f}")
    print(f"  Hits@1: {trending_metrics.get('hits_at_1', 0):.4f}")
    print(f"  Hits@5: {trending_metrics.get('hits_at_5', 0):.4f}")
    print(f"  Hits@10: {trending_metrics.get('hits_at_10', 0):.4f}")
    
    deltas = summary.get('deltas', {})
    print(f"\n--- Phase-1 Full vs Trending Deltas ---")
    print(f"  Mean Rank Δ: {deltas.get('mean_rank_delta', 0):.2f} (negative is better)")
    print(f"  Median Rank Δ: {deltas.get('median_rank_delta', 0):.2f} (negative is better)")
    print(f"  MRR Δ: {deltas.get('mrr_delta', 0):.4f} (positive is better)")
    print(f"  Hits@1 Δ: {deltas.get('hits_at_1_delta', 0):.4f} (positive is better)")
    print(f"  Hits@5 Δ: {deltas.get('hits_at_5_delta', 0):.4f} (positive is better)")
    print(f"  Hits@10 Δ: {deltas.get('hits_at_10_delta', 0):.4f} (positive is better)")

def main():
    parser = argparse.ArgumentParser(description="Run offline evaluation for POS recommendation model")
    parser.add_argument(
        "--model_version",
        type=str,
        default=None,  # Will auto-detect latest available
        help=f"Model version to evaluate (default: latest available or {MODEL_VERSION})"
    )
    parser.add_argument(
        "--eval_max_users",
        type=int,
        default=POS_EVAL_MAX_USERS,
        help=f"Maximum number of users to evaluate (default: {POS_EVAL_MAX_USERS})"
    )
    parser.add_argument(
        "--eval_candidate_limit",
        type=int,
        default=POS_EVAL_MAX_CANDIDATES,
        help=f"Maximum candidates per user (default: {POS_EVAL_MAX_CANDIDATES})"
    )
    parser.add_argument(
        "--in_stock_only",
        type=bool,
        default=True,
        help="Filter to in-stock products only (default: True)"
    )
    
    args = parser.parse_args()
    
    # Determine model version to use (auto-detect if not specified)
    if args.model_version is None:
        # Try to find latest available model version
        models_dir = "models"
        available_versions = []
        if os.path.exists(models_dir):
            for item in os.listdir(models_dir):
                item_path = os.path.join(models_dir, item)
                if os.path.isdir(item_path):
                    model_file = os.path.join(item_path, "final_recommendation_model.keras")
                    if os.path.exists(model_file):
                        available_versions.append(item)
        
        if available_versions:
            # Use latest version (sorted, highest first)
            available_versions.sort(reverse=True)
            args.model_version = available_versions[0]
            print(f"No model version specified. Using latest available: {args.model_version}")
        else:
            # Fall back to MODEL_VERSION from config
            args.model_version = MODEL_VERSION
            print(f"No trained models found. Will try to use: {args.model_version}")
    
    # Set random seeds for reproducibility
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)
    os.environ['PYTHONHASHSEED'] = str(RANDOM_SEED)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    
    os.makedirs("reports", exist_ok=True)
    
    # Load model artifacts
    model, encoders, training_columns, version_dir = load_model_artifacts(args.model_version)
    
    # Load evaluation data from POS
    eval_data = load_eval_data_from_pos(args.model_version, max_eval_users=args.eval_max_users)
    
    # Create dummy training DataFrame (needed for evaluation function)
    # This is a minimal DataFrame with required columns
    df = pd.DataFrame({
        "user_id": [],
        "product_id": [],
        "label": []
    })
    
    # Run offline evaluation
    print("\nRunning offline evaluation...")
    purchase_events_for_trending = eval_data.get("purchase_events", [])
    
    eval_results = run_offline_evaluation(
        model, 
        encoders, 
        training_columns, 
        eval_data, 
        version_dir, 
        df,
        purchase_events=purchase_events_for_trending,
        eval_candidate_limit=args.eval_candidate_limit,
        in_stock_only=args.in_stock_only
    )
    
    # Save evaluation report
    eval_report_path = os.path.join("reports", f"offline_eval_{args.model_version}.json")
    # Add reproducibility metadata to evaluation results
    eval_results["reproducibility"] = {
        "random_seed": RANDOM_SEED,
        "selected_user_ids": eval_data.get("selected_user_ids", []),
        "selected_product_ids": eval_data.get("selected_product_ids", []),
        "num_selected_users": len(eval_data.get("selected_user_ids", [])),
        "num_selected_products": len(eval_data.get("selected_product_ids", [])),
        "evaluated_at": datetime.now().isoformat(),
        "model_version": args.model_version,
    }
    with open(eval_report_path, "w", encoding="utf-8") as f:
        json.dump(eval_results, f, ensure_ascii=False, indent=2)
    
    # Save evaluation CSV
    eval_csv_path = os.path.join("reports", f"offline_eval_{args.model_version}.csv")
    eval_df = pd.DataFrame(eval_results["user_results"])
    eval_df.to_csv(eval_csv_path, index=False)
    
    # Print summary
    print_evaluation_summary(eval_results)
    
    print(f"\nEvaluation complete!")
    print(f"Evaluation report saved to: {eval_report_path}")
    print(f"Evaluation CSV saved to: {eval_csv_path}")

if __name__ == "__main__":
    main()

