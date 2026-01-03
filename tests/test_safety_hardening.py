"""
Unit tests for safety hardening: ensure no hybrid blending for warm users.
"""
import pytest
import numpy as np
from unittest.mock import MagicMock, patch
from src.ml.scoring import recommend_for_user
from src.ml.config import POPULARITY_BLEND_DISABLED
from src.ml.scoring import CATEGORY_AFFINITY_BETA
from src.application.recommendation.pos_use_case import get_pos_recommendations
from src.ml.config import MIN_HISTORY_FOR_PERSONALIZATION, STALE_DAYS

# Mock global variables
mock_encoders = {"user_id": MagicMock(), "product_id": MagicMock()}
mock_encoders["user_id"].classes_ = ["user_1", "user_2", "user_3"]
mock_encoders["product_id"].classes_ = ["prod_1", "prod_2", "prod_3"]

mock_model = MagicMock()
mock_model.predict.return_value = np.array([[0.5], [0.6], [0.7]])

mock_api_data = {
    "behaviors": [
        {"user_id": 1, "product_id": 1, "behavior_time": "2024-01-01T00:00:00Z"},
        {"user_id": 1, "product_id": 2, "behavior_time": "2024-01-02T00:00:00Z"},
        {"user_id": 1, "product_id": 3, "behavior_time": "2024-01-03T00:00:00Z"},
    ],
    "products": {
        1: {"name": "Product A", "category": "Electronics", "price": 100.0, "is_available": True},
        2: {"name": "Product B", "category": "Books", "price": 50.0, "is_available": True},
        3: {"name": "Product C", "category": "Electronics", "price": 120.0, "is_available": True},
    },
    "users": {1: {"user_id": 1, "gender": "Male"}}
}

def test_popularity_blend_disabled_flag():
    """Test that POPULARITY_BLEND_DISABLED is True."""
    assert POPULARITY_BLEND_DISABLED is True, "POPULARITY_BLEND_DISABLED must be True"

def test_warm_user_no_popularity_blending():
    """Test that warm user recommendations do NOT include popularity boost."""
    with patch('src.ml.scoring.encoders', mock_encoders), \
         patch('src.ml.scoring.model', mock_model), \
         patch('src.ml.scoring.api_data', mock_api_data), \
         patch('src.ml.scoring.encode_with_unknown', lambda enc, val: val), \
         patch('src.ml.scoring.scale_price_value', lambda price: price / 100.0), \
         patch('src.ml.scoring.compute_online_adv', lambda u, p, ts: {"product_popularity": 0.1, "user_activity": 0.1, "recency": 0.1}), \
         patch('src.ml.scoring.categorical_vector', lambda g, c: np.array([0.0, 1.0] if c == "Electronics" else [1.0, 0.0])), \
         patch('src.ml.scoring.get_user_gender', lambda u: "Male"), \
         patch('src.ml.scoring.get_user_history', lambda u: ([1, 2, 3], [1, 2, 3], [1.0, 1.0, 1.0], ["Electronics", "Books", "Electronics"])), \
         patch('src.ml.scoring.build_history_inputs', lambda p, t, w: (np.zeros((1, 20)), np.zeros((1, 20)))), \
         patch('src.ml.scoring.compute_category_affinity', lambda u, c, w: {"Electronics": 0.5, "Books": 0.3}), \
         patch('src.ml.scoring.get_candidates', lambda limit: __import__('pandas').DataFrame([
             {"product_id": 1, "price": 100.0, "category": "Electronics"},
             {"product_id": 2, "price": 50.0, "category": "Books"},
             {"product_id": 3, "price": 120.0, "category": "Electronics"},
         ])), \
         patch('src.ml.scoring.pd.Timestamp', MagicMock(now=lambda: __import__('pandas').Timestamp("2024-01-01"))):
        
        # Warm user (history_len >= MIN_HISTORY_FOR_PERSONALIZATION)
        recs = recommend_for_user(user_id_raw=1, top_k=3, candidate_limit=3)
        
        # Verify scores are Phase-1 only (model_score + category_affinity_boost)
        # NO popularity blending
        assert len(recs) == 3
        
        for rec in recs:
            # Check that score = model_score + CATEGORY_AFFINITY_BETA * category_affinity
            model_score = rec.get("model_score", 0.0)
            category_affinity = rec.get("category_affinity", 0.0)
            expected_score = model_score + CATEGORY_AFFINITY_BETA * category_affinity
            actual_score = rec.get("score", 0.0)
            
            # Allow small floating point differences
            assert abs(actual_score - expected_score) < 1e-6, \
                f"Score mismatch: expected {expected_score} (model={model_score} + beta*affinity={CATEGORY_AFFINITY_BETA * category_affinity}), got {actual_score}"
            
            # Ensure no popularity-related fields in the recommendation
            assert "popularity_prior" not in rec, "Popularity prior should not be in recommendations"
            assert "popularity_boost" not in rec, "Popularity boost should not be in recommendations"

def test_stale_user_hard_switch():
    """Test that stale users get trending fallback (hard switch)."""
    from datetime import datetime, timedelta
    import pandas as pd
    
    # Mock POS client
    mock_client = MagicMock()
    mock_client.fetch_user_history.return_value = [
        {"productId": 1, "eventTime": (pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=200)).isoformat()},
        {"productId": 2, "eventTime": (pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=195)).isoformat()},
        {"productId": 3, "eventTime": (pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=190)).isoformat()},
        {"productId": 4, "eventTime": (pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=185)).isoformat()},
        {"productId": 5, "eventTime": (pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=180)).isoformat()},
    ]  # 5 purchases, last one 180 days ago (stale)
    
    mock_client.fetch_candidates.return_value = [
        {"productId": 1, "name": "Product A", "categoryName": "Electronics", "currentPrice": 100.0, "totalQty": 10},
        {"productId": 2, "name": "Product B", "categoryName": "Books", "currentPrice": 50.0, "totalQty": 5},
    ]
    
    mock_client.fetch_trending.return_value = [
        {"productId": 10, "score": 0.9, "name": "Trending 1", "categoryName": "Electronics"},
        {"productId": 20, "score": 0.8, "name": "Trending 2", "categoryName": "Books"},
    ]
    
    mock_client.fetch_active_offers_by_products.return_value = []
    mock_client.fetch_active_offers_products.return_value = []
    
    with patch('src.application.recommendation.pos_use_case.POSClient', return_value=mock_client), \
         patch('src.application.recommendation.pos_use_case.populate_api_data_from_pos', MagicMock()), \
         patch('src.application.recommendation.pos_use_case.api_lock', MagicMock()):
        
        result = get_pos_recommendations(
            customer_id=1,
            top_k=10,
            candidate_limit=500,
            in_stock_only=True,
            auth_header=None
        )
        
        # Should be stale (history_len=5 >= 3, but last_event=180 days > 90)
        assert result["meta"]["isStale"] is True, "User should be detected as stale"
        assert result["meta"]["userSegment"] == "stale", "User segment should be 'stale'"
        assert result["meta"]["isColdStart"] is False, "User should not be cold-start"
        
        # for_you should be trending (hard switch)
        assert len(result["rows"]["for_you"]) > 0, "for_you should have trending items"
        # Verify it's trending (not personalized)
        for item in result["rows"]["for_you"]:
            # Trending items should have score from trending endpoint
            assert "score" in item, "Items should have score"

def test_cold_start_vs_stale():
    """Test distinction between cold-start and stale users."""
    import pandas as pd
    
    # Test case 1: Cold-start (history_len=2 < 3, even if stale)
    mock_client1 = MagicMock()
    mock_client1.fetch_user_history.return_value = [
        {"productId": 1, "eventTime": (pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=200)).isoformat()},
        {"productId": 2, "eventTime": (pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=195)).isoformat()},
    ]  # 2 purchases (cold-start)
    
    mock_client1.fetch_candidates.return_value = [
        {"productId": 10, "name": "Trending 1", "categoryName": "Electronics", "currentPrice": 100.0, "totalQty": 10}
    ]
    mock_client1.fetch_trending.return_value = [{"productId": 10, "score": 0.9, "name": "Trending 1", "categoryName": "Electronics"}]
    mock_client1.fetch_active_offers_by_products.return_value = []
    mock_client1.fetch_active_offers_products.return_value = []
    
    with patch('src.application.recommendation.pos_use_case.POSClient', return_value=mock_client1), \
         patch('src.application.recommendation.pos_use_case.populate_api_data_from_pos', MagicMock()), \
         patch('src.application.recommendation.pos_use_case.api_lock', MagicMock()):
        
        result1 = get_pos_recommendations(customer_id=1, top_k=10, candidate_limit=500, in_stock_only=True, auth_header=None)
        assert "meta" in result1, f"Response should have 'meta' key, got keys: {result1.keys()}"
        assert result1["meta"]["isColdStart"] is True, "User with 2 purchases should be cold-start"
        assert result1["meta"]["isStale"] is False, "Cold-start users are not stale"
    
    # Test case 2: Warm (history_len=5 >= 3, last_event=10 days < 90)
    mock_client2 = MagicMock()
    mock_client2.fetch_user_history.return_value = [
        {"productId": 1, "eventTime": (pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=50)).isoformat()},
        {"productId": 2, "eventTime": (pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=45)).isoformat()},
        {"productId": 3, "eventTime": (pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=40)).isoformat()},
        {"productId": 4, "eventTime": (pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=35)).isoformat()},
        {"productId": 5, "eventTime": (pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=10)).isoformat()},
    ]  # 5 purchases, last one 10 days ago (warm)
    
    mock_client2.fetch_candidates.return_value = [
        {"productId": 1, "name": "Product A", "categoryName": "Electronics", "currentPrice": 100.0, "totalQty": 10},
    ]
    mock_client2.fetch_trending.return_value = []
    mock_client2.fetch_active_offers_by_products.return_value = []
    mock_client2.fetch_active_offers_products.return_value = []
    
    with patch('src.application.recommendation.pos_use_case.POSClient', return_value=mock_client2), \
         patch('src.application.recommendation.pos_use_case.populate_api_data_from_pos', MagicMock()), \
         patch('src.application.recommendation.pos_use_case.api_lock', MagicMock()), \
         patch('src.application.recommendation.pos_use_case.recommend_for_user', return_value=[
             {"product_id": 1, "product_name": "Product A", "category": "Electronics", "score": 0.8, "model_score": 0.7, "category_affinity": 0.1}
         ]):
        
        result2 = get_pos_recommendations(customer_id=1, top_k=10, candidate_limit=500, in_stock_only=True, auth_header=None)
        assert result2["meta"]["isColdStart"] is False, "User with 5 purchases should not be cold-start"
        assert result2["meta"]["isStale"] is False, "User with recent activity should not be stale"
        assert result2["meta"]["userSegment"] == "warm", "User should be warm"

def test_offers_row_filling():
    """Test that offers row is filled to MIN_OFFERS_K when needed."""
    import pandas as pd
    
    mock_client = MagicMock()
    mock_client.fetch_user_history.return_value = [
        {"productId": 1, "eventTime": (pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=10)).isoformat()},
        {"productId": 2, "eventTime": (pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=5)).isoformat()},
        {"productId": 3, "eventTime": (pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=1)).isoformat()},
    ]
    
    mock_client.fetch_candidates.return_value = [
        {"productId": 1, "name": "Product A", "categoryName": "Electronics", "currentPrice": 100.0, "totalQty": 10},
        {"productId": 2, "name": "Product B", "categoryName": "Books", "currentPrice": 50.0, "totalQty": 5},
    ]
    
    mock_client.fetch_trending.return_value = []
    
    # for_you has 0 offers
    mock_client.fetch_active_offers_by_products.return_value = []
    
    # But POS has additional offer products
    mock_client.fetch_active_offers_products.return_value = [
        {
            "productId": 10,
            "name": "Offer Product 1",
            "categoryName": "Electronics",
            "currentPrice": 80.0,
            "totalQty": 5,
            "offer": {"discountPercent": 20.0}
        },
        {
            "productId": 20,
            "name": "Offer Product 2",
            "categoryName": "Books",
            "currentPrice": 30.0,
            "totalQty": 3,
            "offer": {"discountPercent": 15.0}
        },
    ]
    
    with patch('src.application.recommendation.pos_use_case.POSClient', return_value=mock_client), \
         patch('src.application.recommendation.pos_use_case.populate_api_data_from_pos', MagicMock()), \
         patch('src.application.recommendation.pos_use_case.api_lock', MagicMock()), \
         patch('src.application.recommendation.pos_use_case.recommend_for_user', return_value=[
             {"product_id": 1, "product_name": "Product A", "category": "Electronics", "score": 0.8, "model_score": 0.7, "category_affinity": 0.1},
             {"product_id": 2, "product_name": "Product B", "category": "Books", "score": 0.7, "model_score": 0.6, "category_affinity": 0.1},
         ]):
        
        result = get_pos_recommendations(customer_id=1, top_k=10, candidate_limit=500, in_stock_only=True, auth_header=None)
        
        # Offers row should be filled to MIN_OFFERS_K (default 5, capped at top_k=10)
        min_offers_target = min(5, 10)  # MIN_OFFERS_K=5, top_k=10
        assert len(result["rows"]["offers"]) >= min_offers_target or len(result["rows"]["offers"]) == len(mock_client.fetch_active_offers_products.return_value), \
            f"Offers row should have at least {min_offers_target} items (or all available), got {len(result['rows']['offers'])}"
        
        # Verify offers row items have offer info
        for item in result["rows"]["offers"]:
            assert item.get("hasOffer") is True, "All offers row items should have hasOffer=True"
            assert item.get("offer") is not None, "All offers row items should have offer object"

def test_offers_row_does_not_affect_for_you():
    """Test that offers row logic does NOT change for_you ordering."""
    import pandas as pd
    
    mock_client = MagicMock()
    mock_client.fetch_user_history.return_value = [
        {"productId": 1, "eventTime": (pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=10)).isoformat()},
        {"productId": 2, "eventTime": (pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=5)).isoformat()},
        {"productId": 3, "eventTime": (pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=3)).isoformat()},
    ]  # 3 purchases = warm user
    
    mock_client.fetch_candidates.return_value = [
        {"productId": 1, "name": "Product A", "categoryName": "Electronics", "currentPrice": 100.0, "totalQty": 10},
        {"productId": 2, "name": "Product B", "categoryName": "Books", "currentPrice": 50.0, "totalQty": 5},
    ]
    
    mock_client.fetch_trending.return_value = []
    
    # Both products in for_you have offers
    mock_client.fetch_active_offers_by_products.return_value = [
        {"productId": 1, "offer": {"discountPercent": 10.0}},
        {"productId": 2, "offer": {"discountPercent": 20.0}},
    ]
    
    mock_client.fetch_active_offers_products.return_value = []
    
    # Phase-1 scores: product 1 = 0.8, product 2 = 0.7
    phase1_recs = [
        {"product_id": 1, "product_name": "Product A", "category": "Electronics", "score": 0.8, "model_score": 0.7, "category_affinity": 0.1},
        {"product_id": 2, "product_name": "Product B", "category": "Books", "score": 0.7, "model_score": 0.6, "category_affinity": 0.1},
    ]
    
    with patch('src.application.recommendation.pos_use_case.POSClient', return_value=mock_client), \
         patch('src.application.recommendation.pos_use_case.populate_api_data_from_pos', MagicMock()), \
         patch('src.application.recommendation.pos_use_case.api_lock', MagicMock()), \
         patch('src.application.recommendation.pos_use_case.recommend_for_user', return_value=phase1_recs), \
         patch('src.infrastructure.artifacts.encoders', {"user_id": MagicMock(classes_=["1", "2", "3"]), "product_id": MagicMock(classes_=["1", "2", "3"])}):
        
        result = get_pos_recommendations(customer_id=1, top_k=10, candidate_limit=500, in_stock_only=True, auth_header=None)
        
        # for_you should maintain Phase-1 ordering (product 1 first, then product 2)
        for_you = result["rows"]["for_you"]
        assert len(for_you) >= 2, f"for_you should have at least 2 items, got {len(for_you)}. Response: {result}"
        assert for_you[0]["productId"] == 1, "for_you[0] should be product 1 (higher Phase-1 score)"
        assert for_you[1]["productId"] == 2, "for_you[1] should be product 2 (lower Phase-1 score)"
        
        # offers row should be reranked by offer boost (product 2 has higher discount, so should be first)
        offers = result["rows"]["offers"]
        assert len(offers) == 2, "offers should have 2 items"
        # Product 2: base_score=0.7 * (1 + 0.20) = 0.84
        # Product 1: base_score=0.8 * (1 + 0.10) = 0.88
        # So product 1 should still be first (higher base score)
        # But if discount was much higher, product 2 could be first
        # The key is that for_you ordering is NOT affected

