"""
Hard negative sampling for training dataset.
"""
import numpy as np
from typing import List, Dict, Any, Set
from collections import defaultdict
from src.ml.config import (
    NEG_SAMPLE_CATEGORY_RATIO,
    NEG_SAMPLE_PRICE_RATIO,
    NEG_SAMPLE_RANDOM_RATIO,
    NEG_SAMPLE_PRICE_TOLERANCE
)

def sample_hard_negatives(
    positive_product_id: int,
    positive_category: str,
    positive_price: float,
    available_products: List[int],
    product_dict: Dict[int, Dict[str, Any]],
    user_purchased_set: Set[int],
    num_negatives: int,
    product_popularity: Dict[int, int] = None
) -> List[int]:
    """
    Sample hard negatives with preferences: category, price, trending.
    
    Args:
        positive_product_id: The positive product ID (to avoid sampling)
        positive_category: Category of positive product
        positive_price: Price of positive product
        available_products: List of available product IDs (not purchased by user)
        product_dict: Dict mapping product_id -> product info
        user_purchased_set: Set of products purchased by user
        num_negatives: Number of negatives to sample
        product_popularity: Optional dict mapping product_id -> popularity count
        
    Returns:
        List of negative product IDs
    """
    if not available_products or num_negatives <= 0:
        return []
    
    # Filter out positive product and user purchases
    candidates = [
        pid for pid in available_products
        if pid != positive_product_id and pid not in user_purchased_set
    ]
    
    if not candidates:
        return []
    
    # Categorize candidates
    same_category = []
    similar_price = []
    trending = []
    random_pool = []
    
    for pid in candidates:
        product = product_dict.get(pid)
        if product is None:
            continue
        
        cat = product.get("categoryName") or product.get("category", "unknown")
        price = product.get("currentPrice") or product.get("price")
        
        # Same category
        if cat == positive_category:
            same_category.append(pid)
        
        # Similar price (within tolerance)
        if price is not None and positive_price is not None:
            try:
                price_val = float(price)
                pos_price_val = float(positive_price)
                if abs(price_val - pos_price_val) / max(pos_price_val, 1.0) <= NEG_SAMPLE_PRICE_TOLERANCE:
                    similar_price.append(pid)
            except (ValueError, TypeError):
                pass
        
        # Trending (popular items)
        if product_popularity and pid in product_popularity:
            trending.append(pid)
        
        # Random pool (all candidates)
        random_pool.append(pid)
    
    # Sample according to ratios
    sampled = []
    remaining = num_negatives
    
    # Category negatives (60%)
    num_category = int(num_negatives * NEG_SAMPLE_CATEGORY_RATIO)
    if same_category and num_category > 0:
        num_to_sample = min(num_category, len(same_category), remaining)
        if num_to_sample > 0:
            sampled_cat = np.random.choice(same_category, size=num_to_sample, replace=False).tolist()
            sampled.extend(sampled_cat)
            remaining -= len(sampled_cat)
    
    # Price negatives (30%)
    num_price = int(num_negatives * NEG_SAMPLE_PRICE_RATIO)
    if similar_price and num_price > 0:
        # Remove already sampled
        similar_price = [pid for pid in similar_price if pid not in sampled]
        num_to_sample = min(num_price, len(similar_price), remaining)
        if num_to_sample > 0:
            sampled_price = np.random.choice(similar_price, size=num_to_sample, replace=False).tolist()
            sampled.extend(sampled_price)
            remaining -= len(sampled_price)
    
    # Trending negatives (10% or fill remaining)
    if remaining > 0:
        # Remove already sampled
        trending = [pid for pid in trending if pid not in sampled]
        random_pool = [pid for pid in random_pool if pid not in sampled]
        
        # Prefer trending, fallback to random
        if trending:
            num_to_sample = min(remaining, len(trending))
            sampled_trending = np.random.choice(trending, size=num_to_sample, replace=False).tolist()
            sampled.extend(sampled_trending)
            remaining -= len(sampled_trending)
        
        # Fill remaining with random
        if remaining > 0 and random_pool:
            num_to_sample = min(remaining, len(random_pool))
            sampled_random = np.random.choice(random_pool, size=num_to_sample, replace=False).tolist()
            sampled.extend(sampled_random)
    
    return sampled[:num_negatives]  # Ensure we don't exceed requested

