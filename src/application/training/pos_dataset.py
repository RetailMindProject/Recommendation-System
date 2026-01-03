import pandas as pd
import numpy as np
from typing import List, Dict, Any
from collections import defaultdict
from src.application.training.negative_sampling import sample_hard_negatives
from src.ml.config import WEIGHT_QUANTITY_ENABLED, WEIGHT_REPEAT_ENABLED, WEIGHT_REPEAT_MAX_BONUS

def build_pos_training_dataset(
    purchase_events: List[Dict[str, Any]],
    product_catalog: List[Dict[str, Any]],
    customers: List[Dict[str, Any]],
    neg_ratio: int = 3
) -> pd.DataFrame:
    """
    Build training dataset from POS data with positive and negative samples.
    
    Args:
        purchase_events: List of {userId, productId, eventTime}
        product_catalog: List of {productId, name, categoryName, currentPrice, totalQty}
        customers: List of {userId, gender}
        
    Returns:
        DataFrame with columns matching existing training format:
        user_id, gender, product_id, behavior_type, product_name, category, price, 
        date, hour, day_of_week
    """
    # Build lookup dictionaries
    product_dict = {p["productId"]: p for p in product_catalog if p.get("productId") is not None}
    customer_dict = {c["userId"]: c for c in customers if c.get("userId") is not None}
    
    # Build user purchase sets for negative sampling and repeat counting
    user_purchases = defaultdict(set)
    user_product_counts = defaultdict(lambda: defaultdict(int))  # user_id -> product_id -> count
    product_popularity = defaultdict(int)  # product_id -> purchase count
    
    for event in purchase_events:
        user_id = event.get("userId")
        product_id = event.get("productId")
        if user_id is not None and product_id is not None:
            user_purchases[user_id].add(product_id)
            user_product_counts[user_id][product_id] += 1
            product_popularity[product_id] += 1
    
    # Get all product IDs for negative sampling
    all_product_ids = list(product_dict.keys())
    
    # Build positive samples
    positive_samples = []
    for event in purchase_events:
        user_id = event.get("userId")
        product_id = event.get("productId")
        event_time = event.get("eventTime")
        
        if user_id is None or product_id is None or event_time is None:
            continue
        
        product = product_dict.get(product_id)
        if product is None:
            continue  # Skip if product not in catalog
        
        customer = customer_dict.get(user_id, {})
        
        # Parse event time
        try:
            dt = pd.to_datetime(event_time, utc=True)
        except Exception:
            try:
                dt = pd.to_datetime(str(event_time).replace("Z", "+00:00"), utc=True)
            except Exception:
                continue  # Skip if can't parse time
        
        # Extract features
        category_name = product.get("categoryName")
        if not category_name or str(category_name).strip() == "":
            category_name = "misc"
        
        price = product.get("currentPrice")
        
        # Compute sample weight for positive
        quantity = event.get("quantity", 1)  # Default to 1 if not available
        repeat_count = user_product_counts[user_id].get(product_id, 1) - 1  # Exclude current purchase
        
        sample_weight = 1.0
        if WEIGHT_QUANTITY_ENABLED:
            sample_weight += np.log1p(float(quantity))
        if WEIGHT_REPEAT_ENABLED:
            repeat_bonus = min(WEIGHT_REPEAT_MAX_BONUS, np.log1p(repeat_count))
            sample_weight += repeat_bonus
        
        positive_samples.append({
            "user_id": user_id,
            "gender": customer.get("gender"),
            "product_id": product_id,
            "behavior_type": "purchase",
            "product_name": product.get("name", ""),
            "category": category_name,
            "price": price,
            "date": dt.date(),
            "hour": dt.hour,
            "day_of_week": dt.dayofweek,
            "label": 1,  # Direct label assignment for positives
            "sample_weight": sample_weight,
            "quantity": quantity,
            "repeat_count": repeat_count,
        })
    
    # Build negative samples (neg_ratio per positive) using hard negative sampling
    negative_samples = []
    # Seed is set in pipeline.py, but ensure it here for safety
    np.random.seed(42)  # For reproducibility
    
    for pos_sample in positive_samples:
        user_id = pos_sample["user_id"]
        purchased_set = user_purchases.get(user_id, set())
        positive_product_id = pos_sample["product_id"]
        positive_category = pos_sample["category"]
        positive_price = pos_sample["price"]
        
        # Get products user hasn't purchased
        available_products = [pid for pid in all_product_ids if pid not in purchased_set]
        
        if not available_products:
            continue  # Skip if no available products for negative sampling
        
        # Sample hard negatives (category/price/trending preferences)
        num_negatives = min(neg_ratio, len(available_products))
        negative_product_ids = sample_hard_negatives(
            positive_product_id=positive_product_id,
            positive_category=positive_category,
            positive_price=positive_price if positive_price is not None else 0.0,
            available_products=available_products,
            product_dict=product_dict,
            user_purchased_set=purchased_set,
            num_negatives=num_negatives,
            product_popularity=product_popularity
        )
        
        # Use the same event time as the positive sample for consistency
        event_time = pd.to_datetime(f"{pos_sample['date']} {pos_sample['hour']}:00:00")
        
        for neg_product_id in negative_product_ids:
            neg_product = product_dict.get(neg_product_id)
            if neg_product is None:
                continue
            
            category_name = neg_product.get("categoryName")
            if not category_name or str(category_name).strip() == "":
                category_name = "misc"
            
            price = neg_product.get("currentPrice")
            
            negative_samples.append({
                "user_id": user_id,
                "gender": pos_sample["gender"],  # Same user, same gender
                "product_id": neg_product_id,
                "behavior_type": "purchase",  # Use purchase for consistency, label will be 0
                "product_name": neg_product.get("name", ""),
                "category": category_name,
                "price": price,
                "date": pos_sample["date"],
                "hour": pos_sample["hour"],
                "day_of_week": pos_sample["day_of_week"],
                "label": 0,  # Direct label assignment for negatives
                "sample_weight": 1.0,  # Negatives have weight 1.0
                "quantity": 0,
                "repeat_count": 0,
            })
    
    # Combine and create DataFrame
    all_samples = positive_samples + negative_samples
    df = pd.DataFrame(all_samples)
    
    # Handle missing prices: compute median and fill
    if len(df) > 0:
        prices = df["price"].dropna()
        if len(prices) > 0:
            median_price = float(np.median(prices))
            df["price"] = df["price"].fillna(median_price)
        else:
            # If no prices at all, set to 1.0 (will be filtered later if needed)
            df["price"] = df["price"].fillna(1.0)
        
        # Filter out rows with price <= 0 (matching existing pipeline)
        df = df[df["price"] > 0]
        
        # Remove duplicates
        df.drop_duplicates(inplace=True)
    
    return df

