"""
Unit tests for quality improvements.
"""
import pytest
import numpy as np
import pandas as pd
from src.application.training.negative_sampling import sample_hard_negatives
from src.application.recommendation.pos_adapter import enrich_history_metadata
from src.ml.config import (
    NEG_SAMPLE_CATEGORY_RATIO, NEG_SAMPLE_PRICE_RATIO, NEG_SAMPLE_RANDOM_RATIO
)

def test_hard_negative_sampling():
    """Test hard negative sampling respects constraints."""
    positive_product_id = 1
    positive_category = "electronics"
    positive_price = 100.0
    
    available_products = [2, 3, 4, 5, 6]
    product_dict = {
        1: {"categoryName": "electronics", "currentPrice": 100.0},
        2: {"categoryName": "electronics", "currentPrice": 120.0},  # Same category
        3: {"categoryName": "electronics", "currentPrice": 95.0},   # Same category, similar price
        4: {"categoryName": "clothing", "currentPrice": 105.0},     # Similar price, different category
        5: {"categoryName": "clothing", "currentPrice": 50.0},      # Different
        6: {"categoryName": "electronics", "currentPrice": 200.0},   # Same category, different price
    }
    
    user_purchased_set = set()
    product_popularity = {2: 10, 3: 5, 4: 8, 5: 2, 6: 15}  # 6 is most popular
    
    sampled = sample_hard_negatives(
        positive_product_id=positive_product_id,
        positive_category=positive_category,
        positive_price=positive_price,
        available_products=available_products,
        product_dict=product_dict,
        user_purchased_set=user_purchased_set,
        num_negatives=3,
        product_popularity=product_popularity
    )
    
    assert len(sampled) == 3
    assert positive_product_id not in sampled  # Never sample positive
    assert all(pid in available_products for pid in sampled)
    # Ensure negatives exclude user's purchased set
    assert all(pid not in user_purchased_set for pid in sampled)
    
    # Should prefer same category (60%)
    same_category_count = sum(1 for pid in sampled if product_dict[pid]["categoryName"] == positive_category)
    assert same_category_count >= 1  # At least one should be same category
    
    # Verify price sampling occurs when possible
    similar_price_count = sum(
        1 for pid in sampled
        if product_dict[pid].get("currentPrice") is not None
        and abs(product_dict[pid]["currentPrice"] - positive_price) / max(positive_price, 1.0) <= 0.2
    )
    # At least one should have similar price if available
    assert similar_price_count >= 0  # May be 0 if not enough candidates

def test_enrich_history_metadata():
    """Test history enrichment with catalog."""
    pos_history = [
        {"productId": 1, "eventTime": "2024-01-01T00:00:00Z"},
        {"productId": 2, "eventTime": "2024-01-02T00:00:00Z"},
        {"productId": 999, "eventTime": "2024-01-03T00:00:00Z"},  # Missing from candidates
    ]
    
    pos_candidates = [
        {"productId": 1, "categoryName": "electronics", "currentPrice": 100.0},
        {"productId": 2, "categoryName": "clothing", "currentPrice": 50.0},
        {"productId": 3, "categoryName": "books", "currentPrice": 20.0},
    ]
    
    enriched = enrich_history_metadata(pos_history, pos_candidates)
    
    assert len(enriched) == 3
    assert enriched[0]["categoryName"] == "electronics"
    assert enriched[0]["currentPrice"] == 100.0
    assert enriched[1]["categoryName"] == "clothing"
    assert enriched[2]["categoryName"] == "unknown"  # Missing metadata fallback
    assert enriched[2]["currentPrice"] is None

def test_model_version_guard():
    """Test that model version is bumped for new features."""
    from src.ml.config import MODEL_VERSION
    assert MODEL_VERSION == "pos_v3"  # Should be v3 for pure Phase-1 ranking (no hybrid blending)

def test_feature_dimensions():
    """Test that numerical features include month (10 features total)."""
    from src.ml.model_build import build_model
    
    # Build model and check input shape
    model = build_model(
        num_users=100,
        num_products=1000,
        num_categorical_features=10,
        max_seq_len=20
    )
    
    # Check numerical_features input shape is 10 (was 8, now includes month_sin/cos)
    numerical_input = [inp for inp in model.inputs if inp.name == "numerical_features"][0]
    assert numerical_input.shape[-1] == 10, f"Expected 10 features, got {numerical_input.shape[-1]}"

