"""
Regression test for constant score bug fix.

This test verifies that recommend_for_user returns different scores
for different products, not the same score for all.
"""
import pytest
import numpy as np
import pandas as pd
from unittest.mock import MagicMock, patch
from src.ml.scoring import recommend_for_user

# Mock encoders
mock_encoders = {
    "user_id": MagicMock(),
    "product_id": MagicMock()
}
mock_encoders["user_id"].classes_ = ["1", "2", "3"]
mock_encoders["user_id"].transform = MagicMock(return_value=np.array([0]))
mock_encoders["product_id"].classes_ = [str(i) for i in range(1, 100)]
mock_encoders["product_id"].transform = MagicMock(side_effect=lambda x: np.array([int(x[0]) % 10]))

# Mock model that returns different predictions for different products
mock_model = MagicMock()
# Return different probabilities for different products (0.5, 0.6, 0.7, 0.8, 0.9)
mock_model.predict = MagicMock(return_value=np.array([[0.5], [0.6], [0.7], [0.8], [0.9]]))

# Mock API data
mock_api_data = {
    "behaviors": [
        {"user_id": 1, "product_id": 10, "behavior_time": "2024-01-01T00:00:00Z"},
        {"user_id": 1, "product_id": 20, "behavior_time": "2024-01-02T00:00:00Z"},
        {"user_id": 1, "product_id": 30, "behavior_time": "2024-01-03T00:00:00Z"},
    ],
    "products": {
        1: {"name": "Product 1", "category": "Electronics", "price": 100.0, "is_available": True},
        2: {"name": "Product 2", "category": "Books", "price": 50.0, "is_available": True},
        3: {"name": "Product 3", "category": "Electronics", "price": 120.0, "is_available": True},
        4: {"name": "Product 4", "category": "Home", "price": 200.0, "is_available": True},
        5: {"name": "Product 5", "category": "Books", "price": 70.0, "is_available": True},
        10: {"name": "Product 10", "category": "Electronics", "price": 100.0, "is_available": True},
        20: {"name": "Product 20", "category": "Books", "price": 50.0, "is_available": True},
        30: {"name": "Product 30", "category": "Electronics", "price": 120.0, "is_available": True},
    },
    "users": {1: {"gender": "Male"}}
}

# Mock scalers
mock_price_scaler = MagicMock()
mock_price_scaler.transform = MagicMock(side_effect=lambda x: np.array([[0.5]]))

mock_aux_scalers = {
    "product_popularity": MagicMock(),
    "user_activity": MagicMock(),
    "recency": MagicMock()
}
for scaler in mock_aux_scalers.values():
    scaler.transform = MagicMock(side_effect=lambda x: np.array([[0.5]]))

mock_training_columns = ["gender_male", "gender_female", "cat_electronics", "cat_books", "cat_home"]

@pytest.fixture(autouse=True)
def mock_globals():
    """Mock all global dependencies."""
    with patch('src.ml.scoring.encoders', mock_encoders), \
         patch('src.ml.scoring.model', mock_model), \
         patch('src.ml.scoring.api_data', mock_api_data), \
         patch('src.ml.scoring.price_scaler', mock_price_scaler), \
         patch('src.ml.scoring.aux_scalers', mock_aux_scalers), \
         patch('src.ml.scoring.training_columns', mock_training_columns), \
         patch('src.ml.scoring.encode_with_unknown', lambda enc, val: int(str(val)) % 10), \
         patch('src.ml.scoring.scale_price_value', lambda price: 0.5), \
         patch('src.ml.scoring.compute_online_adv', lambda u, p, ts: {
             "product_popularity": 0.5, "user_activity": 0.5, "recency": 0.5
         }), \
         patch('src.ml.scoring.categorical_vector', lambda g, c: np.array([1.0, 0.0, 1.0, 0.0, 0.0]) if c == "Electronics" else np.array([1.0, 0.0, 0.0, 1.0, 0.0])), \
         patch('src.ml.scoring.get_user_gender', lambda u: "Male"), \
         patch('src.ml.scoring.get_user_history', lambda u: (
             [10, 20, 30], [1, 2, 3], [1.0, 1.0, 1.0], ["Electronics", "Books", "Electronics"]
         )), \
         patch('src.ml.scoring.build_history_inputs', lambda p, t, w: (
             np.array([[10, 20, 30, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]),
             np.array([[1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
         )), \
         patch('src.ml.scoring.compute_category_affinity', lambda u, c, w: {"Electronics": 0.6, "Books": 0.4}), \
         patch('src.ml.scoring.get_candidates', lambda limit: pd.DataFrame([
             {"product_id": 1, "price": 100.0, "category": "Electronics"},
             {"product_id": 2, "price": 50.0, "category": "Books"},
             {"product_id": 3, "price": 120.0, "category": "Electronics"},
             {"product_id": 4, "price": 200.0, "category": "Home"},
             {"product_id": 5, "price": 70.0, "category": "Books"},
         ])), \
         patch('src.ml.scoring.pd.Timestamp', MagicMock(now=lambda: pd.Timestamp("2024-01-10"))):
        yield

def test_scores_are_not_all_identical():
    """
    Test that recommend_for_user returns different scores for different products.
    This is a regression test for the constant score bug.
    """
    # Reset mock to return different predictions for each candidate
    # The model.predict will be called once with a batch, so we need to return a flat array
    mock_model.predict.return_value = np.array([0.5, 0.6, 0.7, 0.8, 0.9])
    
    recs = recommend_for_user(user_id_raw=1, top_k=5, candidate_limit=5)
    
    # Verify we got recommendations
    assert len(recs) == 5, f"Expected 5 recommendations, got {len(recs)}"
    
    # Extract scores
    scores = [r["score"] for r in recs]
    model_scores = [r["model_score"] for r in recs]
    
    # Verify scores are not all identical
    assert len(set(scores)) > 1, f"All scores are identical: {scores}"
    assert len(set(model_scores)) > 1, f"All model_scores are identical: {model_scores}"
    
    # Verify scores are in reasonable range [0, 1]
    for score in scores:
        assert 0.0 <= score <= 1.0, f"Score {score} is out of range [0, 1]"
    
    # Verify scores are sorted descending
    assert scores == sorted(scores, reverse=True), f"Scores are not sorted descending: {scores}"
    
    # Verify each recommendation has required fields
    for rec in recs:
        assert "product_id" in rec
        assert "score" in rec
        assert "model_score" in rec
        assert "category_affinity" in rec

def test_scores_preserve_per_item_mapping():
    """
    Test that each product gets its own score (no mapping bug).
    """
    # Create distinct predictions for each product
    mock_model.predict.return_value = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    
    recs = recommend_for_user(user_id_raw=1, top_k=5, candidate_limit=5)
    
    # Verify each product has a unique score (or at least different products have different scores)
    product_scores = {r["product_id"]: r["score"] for r in recs}
    
    # Since we have 5 different products with different model predictions,
    # and different categories (some Electronics, some Books, some Home),
    # the scores should differ
    assert len(product_scores) == 5, "Expected 5 unique products"
    
    # At least some scores should be different (not all identical)
    unique_scores = set(product_scores.values())
    assert len(unique_scores) > 1, f"All products have the same score: {product_scores}"

def test_constant_score_bug_regression():
    """
    STEP 4: Regression test for constant score bug.
    Creates ≥5 candidates with different productIds and prices,
    mocks model.predict() to return different preds,
    and asserts returned scores are NOT all equal.
    """
    # Create 10 distinct candidates with different product IDs and prices
    mock_candidates_df = pd.DataFrame([
        {"product_id": 100, "price": 10.0, "category": "Electronics"},
        {"product_id": 200, "price": 20.0, "category": "Books"},
        {"product_id": 300, "price": 30.0, "category": "Electronics"},
        {"product_id": 400, "price": 40.0, "category": "Home"},
        {"product_id": 500, "price": 50.0, "category": "Books"},
        {"product_id": 600, "price": 60.0, "category": "Electronics"},
        {"product_id": 700, "price": 70.0, "category": "Home"},
        {"product_id": 800, "price": 80.0, "category": "Books"},
        {"product_id": 900, "price": 90.0, "category": "Electronics"},
        {"product_id": 1000, "price": 100.0, "category": "Home"},
    ])
    
    # Mock model to return DIFFERENT predictions for each candidate
    # Use distinct values: 0.5, 0.51, 0.52, ..., 0.59
    distinct_preds = np.array([0.5 + i * 0.01 for i in range(10)])
    mock_model.predict.return_value = distinct_preds
    
    # Mock compute_online_adv to return FINAL scaled values (after scaling)
    # This completely bypasses the real function's scaling logic
    # CRITICAL: Must return Python floats, not numpy arrays or numpy floats
    def mock_compute_online_adv(user_id, product_id, ts):
        # Return different product_popularity based on product_id to ensure variation
        product_hash = abs(hash(str(product_id))) % 1000
        pop_scaled = 0.1 + (product_hash / 1000.0) * 0.9  # Map to [0.1, 1.0]
        # Return FINAL values (already scaled) - ensure they are Python floats
        return {
            "product_popularity": float(pop_scaled),  # Different per product
            "user_activity": float(0.5),  # Same for all
            "recency": float(0.5)  # Same for all
        }
    
    # Mock scale_price_value to return different values based on price
    def mock_scale_price_value(price):
        return float(price / 200.0)  # Normalized price
    
    # Mock aux_scalers.transform to return numpy array (for safety, even though compute_online_adv is mocked)
    def mock_scaler_transform(scaler_name):
        def _transform(x):
            # x is pd.DataFrame({k: [val]})
            # Return np.array([[val]]) so that [0][0] gives val
            if isinstance(x, pd.DataFrame):
                col_name = x.columns[0]
                val = float(x[col_name].iloc[0])
                return np.array([[val]])
            return np.array([[0.5]])
        return _transform
    
    mock_aux_scalers_patched = {
        "product_popularity": MagicMock(),
        "user_activity": MagicMock(),
        "recency": MagicMock()
    }
    for k, scaler in mock_aux_scalers_patched.items():
        scaler.transform = MagicMock(side_effect=mock_scaler_transform(k))
    
    # CRITICAL: Patch compute_online_adv FIRST to override fixture's mock
    with patch('src.ml.scoring.compute_online_adv', side_effect=mock_compute_online_adv), \
         patch('src.ml.scoring.get_candidates', return_value=mock_candidates_df), \
         patch('src.ml.scoring.scale_price_value', side_effect=mock_scale_price_value), \
         patch('src.ml.scoring.aux_scalers', mock_aux_scalers_patched):
        recs = recommend_for_user(user_id_raw=1, top_k=10, candidate_limit=10)
    
    # CRITICAL ASSERTION: Scores must NOT all be equal
    assert len(recs) == 10, f"Expected 10 recommendations, got {len(recs)}"
    
    scores = [r["score"] for r in recs]
    unique_scores = set(scores)
    
    # Assert that we have more than 1 unique score
    assert len(unique_scores) > 1, (
        f"CRITICAL BUG: All scores are identical (value={scores[0]}). "
        f"This indicates the constant-score bug is present. "
        f"Scores: {scores}"
    )
    
    # Verify scores are in reasonable range
    for score in scores:
        assert 0.0 <= score <= 1.0, f"Score {score} is out of range [0, 1]"
    
    # Verify scores are sorted descending
    assert scores == sorted(scores, reverse=True), f"Scores are not sorted descending: {scores}"

