from typing import List, Dict, Any, Optional
import numpy as np
from src.domain.state import api_data

def adapt_pos_history_to_behaviors(pos_history: List[Dict[str, Any]], customer_id: int) -> List[Dict[str, Any]]:
    """
    Convert POS history format to internal behavior format.
    
    Args:
        pos_history: List from POS endpoint [{productId, eventTime}]
        customer_id: Customer ID
        
    Returns:
        List of behavior dicts compatible with existing system.
    """
    behaviors = []
    for item in pos_history:
        product_id = item.get("productId")
        event_time = item.get("eventTime")
        if product_id is None or event_time is None:
            continue
        behaviors.append({
            "user_id": customer_id,
            "product_id": product_id,
            "behavior_type": "purchase",  # POS only has purchases
            "behavior_time": event_time,
            "gender": None,  # Not available from POS history endpoint
        })
    return behaviors

def adapt_pos_candidates_to_products(pos_candidates: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    """
    Convert POS candidates format to internal product format.
    
    Args:
        pos_candidates: List from POS endpoint [{productId, sku, name, categoryName, currentPrice, totalQty}]
        
    Returns:
        Dict mapping product_id to product info.
    """
    products = {}
    for item in pos_candidates:
        product_id = item.get("productId")
        if product_id is None:
            continue
        
        category_name = item.get("categoryName")
        if not category_name or category_name.strip() == "":
            category_name = "misc"
        
        # Determine availability from totalQty
        total_qty = item.get("totalQty", 0)
        is_available = total_qty > 0 if total_qty is not None else True
        
        products[product_id] = {
            "product_id": product_id,
            "name": item.get("name", ""),
            "price": item.get("currentPrice"),
            "category": category_name,
            "is_available": is_available,
            "stock_quantity": total_qty,
        }
    return products

def compute_median_price(products: Dict[int, Dict[str, Any]]) -> Optional[float]:
    """
    Compute median price from products dict.
    
    Args:
        products: Dict of product_id -> product_info
        
    Returns:
        Median price or None if no prices available.
    """
    prices = []
    for product in products.values():
        price = product.get("price")
        if price is not None:
            try:
                prices.append(float(price))
            except (ValueError, TypeError):
                continue
    if prices:
        return float(np.median(prices))
    return None

def enrich_history_metadata(
    pos_history: List[Dict[str, Any]],
    pos_candidates: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Enrich history items with metadata from candidates/catalog.
    This avoids blind spots when catalog is incomplete.
    
    Args:
        pos_history: List from POS endpoint [{productId, eventTime}]
        pos_candidates: List from POS candidates endpoint (has metadata)
        
    Returns:
        Enriched history list with categoryName and price added where available
    """
    # Build lookup from candidates
    candidate_lookup = {}
    for item in pos_candidates:
        product_id = item.get("productId")
        if product_id is not None:
            candidate_lookup[product_id] = {
                "categoryName": item.get("categoryName", "unknown"),
                "currentPrice": item.get("currentPrice"),
            }
    
    enriched = []
    missing_metadata_count = 0
    
    for item in pos_history:
        product_id = item.get("productId")
        enriched_item = item.copy()
        
        if product_id in candidate_lookup:
            # Add metadata from candidates
            enriched_item["categoryName"] = candidate_lookup[product_id]["categoryName"]
            enriched_item["currentPrice"] = candidate_lookup[product_id]["currentPrice"]
        else:
            # Missing metadata - use fallbacks
            missing_metadata_count += 1
            enriched_item["categoryName"] = "unknown"
            enriched_item["currentPrice"] = None
        
        enriched.append(enriched_item)
    
    # Track enrichment statistics
    missing_category_count = 0
    missing_price_count = 0
    missing_product_count = missing_metadata_count
    
    for item in enriched:
        if item.get("categoryName") == "unknown":
            missing_category_count += 1
        if item.get("currentPrice") is None:
            missing_price_count += 1
    
    if missing_metadata_count > 0 or missing_category_count > 0 or missing_price_count > 0:
        import logging
        logger = logging.getLogger(__name__)
        total = len(pos_history)
        logger.warning(
            f"History enrichment stats: "
            f"missing_product={missing_product_count}/{total} ({missing_product_count/total*100:.1f}%), "
            f"missing_category={missing_category_count}/{total} ({missing_category_count/total*100:.1f}%), "
            f"missing_price={missing_price_count}/{total} ({missing_price_count/total*100:.1f}%)"
        )
    
    return enriched

def populate_api_data_from_pos(
    customer_id: int,
    pos_history: List[Dict[str, Any]],
    pos_candidates: List[Dict[str, Any]]
) -> None:
    """
    Populate api_data from POS endpoints.
    
    Args:
        customer_id: Customer ID
        pos_history: History from POS
        pos_candidates: Candidates from POS
    """
    # Clear existing data
    api_data["behaviors"].clear()
    api_data["products"].clear()
    api_data["users"].clear()
    
    # Convert history to behaviors
    behaviors = adapt_pos_history_to_behaviors(pos_history, customer_id)
    api_data["behaviors"].extend(behaviors)
    
    # Convert candidates to products
    products = adapt_pos_candidates_to_products(pos_candidates)
    api_data["products"].update(products)
    
    # Add user (gender not available, set to None)
    api_data["users"][customer_id] = {
        "user_id": customer_id,
        "gender": None,
    }
    
    # Compute median price for products missing price
    median_price = compute_median_price(products)
    if median_price is not None:
        for product_id, product in api_data["products"].items():
            if product.get("price") is None:
                product["price"] = median_price

