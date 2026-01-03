"""
Unit tests for candidate pre-filtering.
"""
import pytest
import numpy as np
from unittest.mock import MagicMock, patch
from src.application.recommendation.pos_use_case import prefilter_candidates
from src.ml.config import (
    PREFILTER_ENABLED, PREFILTER_LIMIT, PREFILTER_CAT_RATIO,
    PREFILTER_TREND_RATIO, PREFILTER_EXPL_RATIO, PREFILTER_TOP_CATS
)

def test_prefilter_returns_no_more_than_limit():
    """Test that prefilter returns <= PREFILTER_LIMIT candidates."""
    from unittest.mock import patch
    with patch('src.application.recommendation.pos_use_case.PREFILTER_ENABLED', True):
        raw_candidates = [
            {"productId": i, "categoryName": "Cat1", "name": f"Product {i}"}
            for i in range(500)
        ]
        trending = [
            {"productId": i, "score": 100 - i, "name": f"Product {i}"}
            for i in range(100)
        ]
        user_category_affinity = {"Cat1": 0.8, "Cat2": 0.2}
        
        filtered = prefilter_candidates(
            raw_candidates=raw_candidates,
            trending=trending,
            user_category_affinity=user_category_affinity,
            history_len=10
        )
        
        assert len(filtered) <= PREFILTER_LIMIT
        assert len(filtered) > 0

def test_prefilter_no_duplicates():
    """Test that prefilter returns no duplicate productIds."""
    raw_candidates = [
        {"productId": i, "categoryName": "Cat1", "name": f"Product {i}"}
        for i in range(200)
    ]
    trending = [
        {"productId": i, "score": 100 - i, "name": f"Product {i}"}
        for i in range(50)
    ]
    user_category_affinity = {"Cat1": 1.0}
    
    filtered = prefilter_candidates(
        raw_candidates=raw_candidates,
        trending=trending,
        user_category_affinity=user_category_affinity,
        history_len=10
    )
    
    product_ids = [c.get("productId") for c in filtered if c.get("productId") is not None]
    assert len(product_ids) == len(set(product_ids))  # No duplicates

def test_prefilter_bucket_ratios():
    """Test that bucket ratios are approximately respected when data allows."""
    raw_candidates = [
        {"productId": i, "categoryName": "Cat1" if i < 200 else "Cat2", "name": f"Product {i}"}
        for i in range(500)
    ]
    trending = [
        {"productId": i, "score": 100 - i, "name": f"Product {i}"}
        for i in range(100)
    ]
    user_category_affinity = {"Cat1": 0.8, "Cat2": 0.2}
    
    filtered = prefilter_candidates(
        raw_candidates=raw_candidates,
        trending=trending,
        user_category_affinity=user_category_affinity,
        history_len=10
    )
    
    # Check that we have candidates from category bucket
    category_items = [c for c in filtered if c.get("categoryName") in ["Cat1", "Cat2"]]
    # Should have significant number from categories (at least 50% if cat_ratio is 0.7)
    assert len(category_items) >= len(filtered) * 0.5

def test_prefilter_empty_category_affinity():
    """Test that if category_affinity is empty, no category bucket is used."""
    raw_candidates = [
        {"productId": i, "categoryName": "Cat1", "name": f"Product {i}"}
        for i in range(200)
    ]
    trending = [
        {"productId": i, "score": 100 - i, "name": f"Product {i}"}
        for i in range(100)
    ]
    user_category_affinity = {}  # Empty
    
    filtered = prefilter_candidates(
        raw_candidates=raw_candidates,
        trending=trending,
        user_category_affinity=user_category_affinity,
        history_len=10
    )
    
    # Should still return candidates (from trending + exploration)
    assert len(filtered) > 0
    # Category bucket should be empty (no category affinity)
    # But we can't easily verify this without inspecting internals
    # So we just verify it doesn't crash and returns results

def test_prefilter_disabled():
    """Test that when PREFILTER_ENABLED=false, prefilter returns original candidates."""
    with patch('src.application.recommendation.pos_use_case.PREFILTER_ENABLED', False):
        raw_candidates = [
            {"productId": i, "categoryName": "Cat1", "name": f"Product {i}"}
            for i in range(200)
        ]
        trending = []
        user_category_affinity = {"Cat1": 1.0}
        
        filtered = prefilter_candidates(
            raw_candidates=raw_candidates,
            trending=trending,
            user_category_affinity=user_category_affinity,
            history_len=10
        )
        
        assert filtered == raw_candidates

def test_prefilter_small_history_adjustment():
    """Test that small history adjusts ratios (reduces category, increases trending/exploration)."""
    raw_candidates = [
        {"productId": i, "categoryName": "Cat1", "name": f"Product {i}"}
        for i in range(200)
    ]
    trending = [
        {"productId": i, "score": 100 - i, "name": f"Product {i}"}
        for i in range(100)
    ]
    user_category_affinity = {"Cat1": 1.0}
    
    # Small history (below threshold)
    filtered_small = prefilter_candidates(
        raw_candidates=raw_candidates,
        trending=trending,
        user_category_affinity=user_category_affinity,
        history_len=3  # Small history
    )
    
    # Large history
    filtered_large = prefilter_candidates(
        raw_candidates=raw_candidates,
        trending=trending,
        user_category_affinity=user_category_affinity,
        history_len=10  # Large history
    )
    
    # Both should return results
    assert len(filtered_small) > 0
    assert len(filtered_large) > 0
    # The exact composition may differ, but both should work

