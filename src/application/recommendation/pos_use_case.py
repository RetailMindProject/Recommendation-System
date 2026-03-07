import os
import random
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Set
from src.infrastructure.pos_client import POSClient
from src.application.recommendation.pos_adapter import populate_api_data_from_pos, enrich_history_metadata
from src.domain.state import api_data, api_lock
from src.ml.scoring import recommend_for_user
from src.ml.config import (
    MIN_HISTORY_FOR_PERSONALIZATION, STALE_DAYS, MIN_OFFERS_K, POPULARITY_BLEND_DISABLED,
    PREFILTER_ENABLED, PREFILTER_LIMIT, PREFILTER_TOP_CATS, PREFILTER_CAT_RATIO,
    PREFILTER_TREND_RATIO, PREFILTER_EXPL_RATIO, PREFILTER_MIN_PER_CAT,
    PREFILTER_WARM_SMALL_HISTORY_THRESHOLD
)

logger = logging.getLogger(__name__)

# Segmentation rules:
# CASE 1 (warm):     history_len >= MIN_HISTORY_FOR_PERSONALIZATION → Phase-1 personalized, source="personalized"
# CASE 2 (new user): history_len <  MIN_HISTORY_FOR_PERSONALIZATION → surrogate warm user, source="random_user_preferences"
# Stale users (last purchase > STALE_DAYS ago) still have sufficient history → treated as CASE 1.

# Offers boost: final_score = base_score * (1 + offer_boost)
# offer_boost capped at 0.15, default 0.05 if offer details missing
OFFER_BOOST_MAX = 0.15
OFFER_BOOST_DEFAULT = 0.05

def prefilter_candidates(
    raw_candidates: List[Dict[str, Any]],
    trending: List[Dict[str, Any]],
    user_category_affinity: Dict[str, float],
    history_len: int,
    prefilter_limit: int = None,
    top_cats: int = None,
    cat_ratio: float = None,
    trend_ratio: float = None,
    expl_ratio: float = None,
    min_per_cat: int = None,
    warm_small_history_threshold: int = None
) -> List[Dict[str, Any]]:
    """
    Pre-filter candidates using category affinity, trending, and exploration buckets.
    
    This reduces candidate noise before Phase-1 scoring WITHOUT changing the scoring formula.
    
    Args:
        raw_candidates: Full candidate list from POS (already filtered for in-stock)
        trending: Trending products list (already filtered for in-stock)
        user_category_affinity: Dict mapping category -> affinity score (from compute_category_affinity)
        history_len: Number of purchases in user history
        prefilter_limit: Maximum number of candidates after filtering
        top_cats: Number of top categories to use
        cat_ratio: Ratio of candidates from category bucket
        trend_ratio: Ratio of candidates from trending bucket
        expl_ratio: Ratio of candidates from exploration bucket
        min_per_cat: Minimum candidates per category
        warm_small_history_threshold: History length threshold for adjusting ratios
        
    Returns:
        Filtered candidate list (deduplicated, stable ordering)
    """
    # Check if prefilter is enabled (respects global config)
    if not PREFILTER_ENABLED:
        return raw_candidates
    
    # Use defaults from config if not provided
    prefilter_limit = prefilter_limit or PREFILTER_LIMIT
    top_cats = top_cats or PREFILTER_TOP_CATS
    min_per_cat = min_per_cat or PREFILTER_MIN_PER_CAT
    warm_small_history_threshold = warm_small_history_threshold or PREFILTER_WARM_SMALL_HISTORY_THRESHOLD
    
    # Adjust ratios for small history
    if history_len < warm_small_history_threshold:
        # Reduce category ratio, increase trending/exploration
        cat_ratio = cat_ratio or (PREFILTER_CAT_RATIO * 0.7)  # Reduce to ~50%
        trend_ratio = trend_ratio or (PREFILTER_TREND_RATIO * 1.5)  # Increase to ~30%
        expl_ratio = expl_ratio or (PREFILTER_EXPL_RATIO * 1.5)  # Increase to ~15%
    else:
        cat_ratio = cat_ratio or PREFILTER_CAT_RATIO
        trend_ratio = trend_ratio or PREFILTER_TREND_RATIO
        expl_ratio = expl_ratio or PREFILTER_EXPL_RATIO
    
    # Normalize ratios to sum to 1.0
    total_ratio = cat_ratio + trend_ratio + expl_ratio
    if total_ratio > 0:
        cat_ratio /= total_ratio
        trend_ratio /= total_ratio
        expl_ratio /= total_ratio
    
    # Build candidate lookup by productId
    candidate_lookup = {c.get("productId"): c for c in raw_candidates if c.get("productId") is not None}
    trending_lookup = {t.get("productId"): t for t in trending if t.get("productId") is not None}
    
    # Get top categories from affinity
    top_categories = []
    if user_category_affinity:
        sorted_cats = sorted(user_category_affinity.items(), key=lambda x: x[1], reverse=True)
        top_categories = [cat for cat, _ in sorted_cats[:top_cats]]
    
    # Build buckets
    category_bucket = []
    trending_bucket = []
    exploration_bucket = []
    seen_product_ids = set()
    
    # CATEGORY bucket: items from top categories
    if top_categories:
        category_candidates = [
            c for c in raw_candidates
            if c.get("productId") is not None
            and c.get("categoryName") in top_categories
            and c.get("productId") not in seen_product_ids
        ]
        
        # Sort by category affinity (descending), then by productId for stability
        category_candidates.sort(
            key=lambda x: (
                user_category_affinity.get(x.get("categoryName", ""), 0.0),
                x.get("productId", 0)
            ),
            reverse=True
        )
        
        # Fill with minimum per category if possible
        category_bucket = []
        for cat in top_categories:
            cat_items = [c for c in category_candidates if c.get("categoryName") == cat]
            # Take at least min_per_cat items per category (if available)
            num_to_take = min(min_per_cat, len(cat_items))
            category_bucket.extend(cat_items[:num_to_take])
            seen_product_ids.update(c.get("productId") for c in cat_items[:num_to_take])
        
        # Fill remaining category quota proportionally
        remaining_cat_quota = int(prefilter_limit * cat_ratio) - len(category_bucket)
        if remaining_cat_quota > 0:
            remaining = [c for c in category_candidates if c.get("productId") not in seen_product_ids]
            category_bucket.extend(remaining[:remaining_cat_quota])
            seen_product_ids.update(c.get("productId") for c in remaining[:remaining_cat_quota])
    else:
        # No category affinity -> skip category bucket
        cat_ratio = 0.0
        # Redistribute ratios
        total_remaining = trend_ratio + expl_ratio
        if total_remaining > 0:
            trend_ratio /= total_remaining
            expl_ratio /= total_remaining
    
    # TRENDING bucket: items from trending list
    trend_quota = int(prefilter_limit * trend_ratio)
    trending_candidates = [
        candidate_lookup.get(pid) for pid in trending_lookup.keys()
        if pid in candidate_lookup and pid not in seen_product_ids
    ]
    # Sort by trending score (descending), then by productId for stability
    trending_candidates.sort(
        key=lambda x: (
            trending_lookup.get(x.get("productId"), {}).get("score", 0.0),
            x.get("productId", 0)
        ),
        reverse=True
    )
    trending_bucket = trending_candidates[:trend_quota]
    seen_product_ids.update(c.get("productId") for c in trending_bucket)
    
    # EXPLORATION bucket: random sample from remaining candidates
    expl_quota = int(prefilter_limit * expl_ratio)
    remaining_candidates = [
        c for c in raw_candidates
        if c.get("productId") is not None
        and c.get("productId") not in seen_product_ids
    ]
    # Deterministic shuffle for reproducibility (seed by sum of product IDs)
    if remaining_candidates:
        seed = sum(c.get("productId", 0) for c in remaining_candidates) % 10000
        np.random.seed(seed)
        np.random.shuffle(remaining_candidates)
    exploration_bucket = remaining_candidates[:expl_quota]
    seen_product_ids.update(c.get("productId") for c in exploration_bucket)
    
    # Combine buckets (category first, then trending, then exploration)
    filtered = category_bucket + trending_bucket + exploration_bucket
    
    # Deduplicate (shouldn't happen, but safety check)
    seen = set()
    deduplicated = []
    for c in filtered:
        pid = c.get("productId")
        if pid is not None and pid not in seen:
            seen.add(pid)
            deduplicated.append(c)
    
    # Cap to prefilter_limit
    filtered = deduplicated[:prefilter_limit]
    
    # Debug logging
    DEBUG_PREFILTER = os.getenv("DEBUG_PREFILTER", "false").lower() == "true"
    if DEBUG_PREFILTER:
        logger.info(
            f"Prefilter: raw={len(raw_candidates)}, filtered={len(filtered)}, "
            f"category={len(category_bucket)}, trending={len(trending_bucket)}, "
            f"exploration={len(exploration_bucket)}, top_cats={top_categories}"
        )
    
    return filtered

def _get_random_warm_user_id(exclude_id: int) -> int | None:
    """
    Return a random user ID from the encoder's known training users.
    Used to find a surrogate warm user for cold-start recommendations.

    Args:
        exclude_id: The requesting customer's ID (excluded from selection).

    Returns:
        A random integer user ID, or None if no candidates exist.
    """
    from src.infrastructure.artifacts import encoders
    candidates = [
        u for u in encoders["user_id"].classes_
        if u != "unknown" and str(u) != str(exclude_id)
    ]
    if not candidates:
        return None
    return int(random.choice(candidates))


def _normalize_product_item(item: Dict[str, Any], score: float | None = None) -> Dict[str, Any]:
    """
    Normalize product item to unified format.
    
    Args:
        item: Product dict from POS (may include offer info)
        score: Optional score to include
        
    Returns:
        Normalized dict with productId, name, categoryName, score, hasOffer, offer
    """
    normalized = {
        "productId": item.get("productId"),
        "name": item.get("name") or "",
        "categoryName": item.get("categoryName") or "",
        "hasOffer": item.get("offer") is not None,
        "offer": item.get("offer"),
        "imageUrl": item.get("imageUrl"),
        "imageAlt": item.get("imageAlt"),
    }
    if score is not None:
        normalized["score"] = float(score)
    return normalized

def get_pos_recommendations(
    customer_id: int,
    top_k: int = 10,
    candidate_limit: int = 500,
    in_stock_only: bool = True,
    auth_header: str | None = None
) -> Dict[str, Any]:
    """
    Get recommendations for a customer using POS backend.
    Returns unified response with for_you, popular, and offers rows.
    
    Args:
        customer_id: Customer ID
        top_k: Number of recommendations to return per row
        candidate_limit: Maximum number of candidates to consider
        in_stock_only: Whether to fetch only in-stock products
        auth_header: Optional Authorization header value to forward to POS backend
        
    Returns:
        Dict with user_id and rows (for_you, popular, offers) - uses snake_case for top-level keys
    """
    client = POSClient()
    
    # Fetch user history
    pos_history = client.fetch_user_history(customer_id, limit=20, auth_header=auth_header)
    
    # Fetch candidates
    pos_candidates = client.fetch_candidates(limit=candidate_limit, in_stock_only=in_stock_only, auth_header=auth_header)
    
    # Enrich history with metadata from candidates/catalog
    pos_history_enriched = enrich_history_metadata(pos_history, pos_candidates)
    
    # Build image lookup: productId → {imageUrl, imageAlt} from candidates
    _img_map: Dict[int, Dict[str, Any]] = {
        p["productId"]: {"imageUrl": p.get("imageUrl"), "imageAlt": p.get("imageAlt")}
        for p in pos_candidates
        if p.get("productId") is not None
    }

    # Fetch trending for "popular" row (separate non-personalized list)
    trending = client.fetch_trending(days=30, limit=candidate_limit, auth_header=auth_header)
    popular = [
        {**_normalize_product_item(item, score=item.get("score")), **_img_map.get(item["productId"], {})}
        for item in trending
        if item.get("productId") is not None
    ]

    # If no candidates, return error
    if not pos_candidates:
        return {
            "status": "error",
            "message": "No candidate products available",
            "user_id": customer_id,
        }
    
    # Safety check: Detect candidates with unknown encodings
    # This helps identify distribution mismatch between training and inference
    from src.infrastructure.artifacts import encoders
    
    unknown_user_count = 0
    unknown_product_count = 0
    
    # Check user encoding
    user_str = str(customer_id)
    if user_str not in encoders["user_id"].classes_:
        unknown_user_count = 1
        logger.warning(
            f"Unknown user encoding for customer_id={customer_id}. "
            f"User will be encoded as 'unknown'."
        )
    
    # Check product encodings
    for candidate in pos_candidates:
        product_id = candidate.get("productId")
        if product_id is not None:
            product_str = str(product_id)
            if product_str not in encoders["product_id"].classes_:
                unknown_product_count += 1
    
    # Log warning if unknown products exceed threshold (5% of candidates)
    unknown_threshold = max(1, int(len(pos_candidates) * 0.05))
    if unknown_product_count > unknown_threshold:
        logger.warning(
            f"High number of unknown product encodings: {unknown_product_count}/{len(pos_candidates)} "
            f"({unknown_product_count/len(pos_candidates)*100:.1f}%). "
            f"This may indicate distribution mismatch between training and inference candidates. "
            f"Threshold: {unknown_threshold}"
        )
    
    # ─────────────────────────────────────────────────────────────────────────
    # USER SEGMENTATION
    # CASE 1 (warm):     history_len >= MIN_HISTORY → Phase-1 personalized
    # CASE 2 (new user): history_len <  MIN_HISTORY → surrogate warm-user prefs
    # ─────────────────────────────────────────────────────────────────────────
    history_len = len(pos_history_enriched)
    is_cold_start = history_len < MIN_HISTORY_FOR_PERSONALIZATION

    # Stale detection (monitoring only — stale users still get personalization)
    days_since_last_event = None
    is_stale = False
    if pos_history_enriched:
        try:
            last_event_time = pd.to_datetime(pos_history_enriched[-1].get("eventTime", ""), utc=True)
            days_since_last_event = (pd.Timestamp.now(tz='UTC') - last_event_time).days
            is_stale = days_since_last_event > STALE_DAYS
        except Exception:
            days_since_last_event = None
            is_stale = False

    user_segment = "new_user" if is_cold_start else ("stale" if is_stale else "warm")

    logger.info(
        f"User {customer_id} segment: {user_segment} "
        f"(history_len={history_len}, days_since_last={days_since_last_event}, "
        f"MIN_HISTORY={MIN_HISTORY_FOR_PERSONALIZATION}, STALE_DAYS={STALE_DAYS})"
    )

    # ─────────────────────────────────────────────────────────────────────────
    # CASE 2 — NEW / LOW-HISTORY USER → surrogate warm-user preferences
    # ─────────────────────────────────────────────────────────────────────────
    if is_cold_start:
        logger.info(
            f"New user {customer_id}: history_len={history_len} < {MIN_HISTORY_FOR_PERSONALIZATION}. "
            f"Selecting a random surrogate warm user."
        )
        for_you = []
        surrogate_id = None

        for attempt in range(3):
            candidate_surrogate_id = _get_random_warm_user_id(exclude_id=customer_id)
            if candidate_surrogate_id is None:
                logger.warning(
                    f"No warm users found in encoder for surrogate selection "
                    f"(cold-start user {customer_id})."
                )
                break

            surrogate_history_raw = client.fetch_user_history(
                candidate_surrogate_id, limit=20, auth_header=auth_header
            )
            surrogate_history_enriched = enrich_history_metadata(surrogate_history_raw, pos_candidates)

            if len(surrogate_history_enriched) >= MIN_HISTORY_FOR_PERSONALIZATION:
                surrogate_id = candidate_surrogate_id
                logger.info(
                    f"Surrogate selected: user {surrogate_id} "
                    f"(history_len={len(surrogate_history_enriched)}) "
                    f"for cold-start user {customer_id}."
                )

                assert POPULARITY_BLEND_DISABLED, "POPULARITY_BLEND_DISABLED must be True"
                with api_lock:
                    populate_api_data_from_pos(surrogate_id, surrogate_history_enriched, pos_candidates)
                    phase1_recs = recommend_for_user(
                        user_id_raw=surrogate_id,
                        top_k=top_k,
                        candidate_limit=len(pos_candidates)
                    )

                seen_ids: Set[int] = set()
                for rec in phase1_recs:
                    pid = rec.get("product_id")
                    if pid is None or pid in seen_ids:
                        continue
                    seen_ids.add(pid)
                    _img = _img_map.get(pid, {})
                    for_you.append({
                        "productId": pid,
                        "name": rec.get("product_name") or "",
                        "categoryName": rec.get("category") or "",
                        "score": float(rec.get("score", 0.0)),
                        "source": "random_user_preferences",
                        "hasOffer": False,
                        "offer": None,
                        "imageUrl": _img.get("imageUrl"),
                        "imageAlt": _img.get("imageAlt"),
                    })
                break
            else:
                logger.warning(
                    f"Surrogate attempt {attempt + 1}: user {candidate_surrogate_id} has "
                    f"only {len(surrogate_history_enriched)} purchases — trying another."
                )

        # Last-resort fallback: if no valid surrogate found, use trending
        # (guarantees recommendedForYou is never empty)
        if not for_you:
            logger.warning(
                f"Cold-start user {customer_id}: no valid surrogate found; "
                f"using trending as last-resort fallback."
            )
            seen_ids = set()
            for item in trending[:top_k]:
                pid = item.get("productId")
                if pid is None or pid in seen_ids:
                    continue
                seen_ids.add(pid)
                product_meta = next(
                    (p for p in pos_candidates if p.get("productId") == pid), {}
                )
                for_you.append({
                    "productId": pid,
                    "name": product_meta.get("name", ""),
                    "categoryName": product_meta.get("categoryName", ""),
                    "score": float(item.get("score", 0.0)),
                    "source": "random_user_preferences",
                    "hasOffer": False,
                    "offer": None,
                    "imageUrl": product_meta.get("imageUrl"),
                    "imageAlt": product_meta.get("imageAlt"),
                })

    # ─────────────────────────────────────────────────────────────────────────
    # CASE 1 — EXISTING USER (warm or stale) → Phase-1 personalized ranking
    # ─────────────────────────────────────────────────────────────────────────
    else:
        assert POPULARITY_BLEND_DISABLED, "POPULARITY_BLEND_DISABLED must be True for warm users"
        logger.debug(f"Warm user {customer_id}: Phase-1 personalized ranking (NO hybrid blending)")

        categories = [h.get("categoryName") for h in pos_history_enriched if h.get("categoryName")]
        from src.ml.scoring import compute_category_affinity
        user_category_affinity = compute_category_affinity(customer_id, categories)

        filtered_candidates = prefilter_candidates(
            raw_candidates=pos_candidates,
            trending=trending,
            user_category_affinity=user_category_affinity,
            history_len=history_len,
        )
        candidates_for_scoring = filtered_candidates if PREFILTER_ENABLED else pos_candidates

        with api_lock:
            populate_api_data_from_pos(customer_id, pos_history_enriched, candidates_for_scoring)
            phase1_recs = recommend_for_user(
                user_id_raw=customer_id,
                top_k=top_k,
                candidate_limit=len(candidates_for_scoring),
            )

        if not phase1_recs:
            logger.warning(
                f"Warm user {customer_id} with {history_len} purchases: "
                f"recommend_for_user returned empty. "
                f"candidates_for_scoring={len(candidates_for_scoring)}, "
                f"pos_candidates={len(pos_candidates)}"
            )

        for_you = []
        seen_product_ids: Set[int] = set()
        for rec in phase1_recs:
            product_id = rec.get("product_id")
            if product_id is None or product_id in seen_product_ids:
                continue
            seen_product_ids.add(product_id)
            _img = _img_map.get(product_id, {})
            for_you.append({
                "productId": product_id,
                "name": rec.get("product_name") or "",
                "categoryName": rec.get("category") or "",
                "score": float(rec.get("score", 0.0)),
                "source": "personalized",
                "hasOffer": False,
                "offer": None,
                "imageUrl": _img.get("imageUrl"),
                "imageAlt": _img.get("imageAlt"),
            })
    
    # Build offers row: intersection of for_you + products with active offers
    # Then fill to MIN_OFFERS_K if needed
    for_you_product_ids = [item["productId"] for item in for_you if item.get("productId") is not None]
    offers_by_products = client.fetch_active_offers_by_products(for_you_product_ids, auth_header=auth_header)
    
    # Create mapping of productId -> offer data and compute offer boost
    offers_map = {}
    offer_boosts = {}
    
    for offer_item in offers_by_products:
        product_id = offer_item.get("productId")
        if product_id is None:
            continue
        
        offer_obj = offer_item.get("offer")
        offers_map[product_id] = offer_obj
        
        # Compute offer_boost from discount percent/value or offer_strength
        offer_boost = OFFER_BOOST_DEFAULT  # Default if offer details missing
        
        if offer_obj:
            # Try to extract discount percent
            discount_percent = offer_obj.get("discountPercent") or offer_obj.get("discount_percent") or offer_obj.get("discount")
            if discount_percent is not None:
                try:
                    discount_val = float(discount_percent)
                    # Normalize discount to [0, 1] and cap at OFFER_BOOST_MAX
                    offer_boost = min(OFFER_BOOST_MAX, discount_val / 100.0)
                except (ValueError, TypeError):
                    offer_boost = OFFER_BOOST_DEFAULT
            
            # If discount not available, try offer_strength
            elif offer_obj.get("offerStrength") or offer_obj.get("offer_strength") or offer_obj.get("strength"):
                try:
                    strength_val = float(offer_obj.get("offerStrength") or offer_obj.get("offer_strength") or offer_obj.get("strength"))
                    offer_boost = min(OFFER_BOOST_MAX, strength_val)
                except (ValueError, TypeError):
                    offer_boost = OFFER_BOOST_DEFAULT
        
        offer_boosts[product_id] = offer_boost
    
    # Build offers row: only products that are in for_you AND have active offers
    # Rerank by: final_score = base_score * (1 + offer_boost)
    offers_row = []
    for item in for_you:
        product_id = item.get("productId")
        if product_id in offers_map:
            base_score = item.get("score", 0.0)
            offer_boost = offer_boosts.get(product_id, OFFER_BOOST_DEFAULT)
            final_score = base_score * (1.0 + offer_boost)
            
            offers_row.append({
                "productId": product_id,
                "name": item.get("name", ""),
                "categoryName": item.get("categoryName", ""),
                "score": final_score,
                "baseScore": base_score,
                "offerBoost": offer_boost,
                "hasOffer": True,
                "offer": offers_map[product_id],
                "imageUrl": item.get("imageUrl"),
                "imageAlt": item.get("imageAlt"),
            })
    
    # Sort offers row by final_score descending (reranked by offer strength)
    offers_row.sort(key=lambda x: x["score"], reverse=True)
    
    # Fill offers row to MIN_OFFERS_K if needed (from additional offer products)
    min_offers_target = min(MIN_OFFERS_K, top_k)
    if len(offers_row) < min_offers_target:
        # Fetch additional offer products to fill the row
        additional_offers_needed = min_offers_target - len(offers_row)
        
        # Get product IDs already in offers_row to avoid duplicates
        offers_product_ids_set = {item["productId"] for item in offers_row if item.get("productId") is not None}
        for_you_product_ids_set = set(for_you_product_ids)
        
        # Fetch active offer products from POS
        additional_offers = client.fetch_active_offers_products(
            limit=additional_offers_needed * 2,  # Fetch extra to account for duplicates
            offset=0,
            auth_header=auth_header
        )
        
        # Filter: exclude products already in offers_row or for_you, prefer in-stock
        additional_items = []
        for offer_item in additional_offers:
            product_id = offer_item.get("productId")
            if product_id is None:
                continue
            if product_id in offers_product_ids_set or product_id in for_you_product_ids_set:
                continue  # Skip duplicates
            
            # Prefer in-stock products
            total_qty = offer_item.get("totalQty", 0)
            is_in_stock = total_qty > 0 if total_qty is not None else True
            
            # Extract discount percent for ranking
            offer_obj = offer_item.get("offer")
            discount_percent = 0.0
            if offer_obj:
                discount_percent = float(
                    offer_obj.get("discountPercent") or 
                    offer_obj.get("discount_percent") or 
                    offer_obj.get("discount") or 
                    0
                )
            
            # Try to get Phase-1 score if product is in for_you (shouldn't happen due to filter, but safe)
            phase1_score = None
            for item in for_you:
                if item.get("productId") == product_id:
                    phase1_score = item.get("score")
                    break
            
            # If not in for_you, try to get trending score
            trending_score = None
            if phase1_score is None:
                for item in trending:
                    if item.get("productId") == product_id:
                        trending_score = float(item.get("score", 0.0))
                        break
            
            # Use Phase-1 score if available, else trending, else 0
            base_score = phase1_score if phase1_score is not None else (trending_score if trending_score is not None else 0.0)
            
            # Compute offer boost
            offer_boost = OFFER_BOOST_DEFAULT
            if offer_obj:
                if discount_percent > 0:
                    offer_boost = min(OFFER_BOOST_MAX, discount_percent / 100.0)
                elif offer_obj.get("offerStrength") or offer_obj.get("offer_strength") or offer_obj.get("strength"):
                    try:
                        strength_val = float(offer_obj.get("offerStrength") or offer_obj.get("offer_strength") or offer_obj.get("strength"))
                        offer_boost = min(OFFER_BOOST_MAX, strength_val)
                    except (ValueError, TypeError):
                        offer_boost = OFFER_BOOST_DEFAULT
            
            final_score = base_score * (1.0 + offer_boost)
            
            additional_items.append({
                "productId": product_id,
                "name": offer_item.get("name", ""),
                "categoryName": offer_item.get("categoryName", ""),
                "score": final_score,
                "baseScore": base_score,
                "offerBoost": offer_boost,
                "hasOffer": True,
                "offer": offer_obj,
                "imageUrl": offer_item.get("imageUrl") or _img_map.get(product_id, {}).get("imageUrl"),
                "imageAlt": offer_item.get("imageAlt") or _img_map.get(product_id, {}).get("imageAlt"),
                "isInStock": is_in_stock,
                "discountPercent": discount_percent,
            })
        
        # Sort additional items: prefer in-stock, then by discount desc, then by score desc
        additional_items.sort(
            key=lambda x: (
                not x.get("isInStock", True),  # In-stock first (False < True)
                -x.get("discountPercent", 0.0),  # Higher discount first
                -x.get("score", 0.0)  # Higher score first
            )
        )
        
        # Add to offers_row up to min_offers_target
        for item in additional_items[:additional_offers_needed]:
            # Remove internal fields before adding to response
            item.pop("isInStock", None)
            item.pop("discountPercent", None)
            offers_row.append(item)
    
    # Final sort and limit
    offers_row.sort(key=lambda x: x["score"], reverse=True)
    offers_row = offers_row[:top_k]  # Keep topK
    
    # Update for_you items to include offer status
    for_you_product_ids_set = set(for_you_product_ids)
    for item in for_you:
        product_id = item.get("productId")
        if product_id in offers_map:
            item["hasOffer"] = True
            item["offer"] = offers_map[product_id]
    
    # ── TEMPORARY SEGMENTATION VERIFICATION LOG ──────────────────────────────
    sources_in_fy = list({item.get("source", "unknown") for item in for_you})
    _seg_msg = (
        f"[SEGMENTATION_CHECK] "
        f"user_id={customer_id} | "
        f"history_len={history_len} | "
        f"last_purchase_days_ago={days_since_last_event} | "
        f"segment={user_segment} | "
        f"is_cold_start={is_cold_start} | "
        f"is_stale={is_stale} | "
        f"recommendedForYou_len={len(for_you)} | "
        f"popular_len={len(popular[:top_k])} | "
        f"offers_len={len(offers_row)} | "
        f"sources_in_for_you={sources_in_fy}"
    )
    logger.warning(_seg_msg)
    # Also write to a temp file so tests can capture it regardless of log routing
    try:
        import tempfile, pathlib
        _log_path = pathlib.Path(tempfile.gettempdir()) / "resy_segmentation_check.log"
        with open(_log_path, "a", encoding="utf-8") as _f:
            import datetime
            _f.write(f"{datetime.datetime.now().isoformat()} {_seg_msg}\n")
    except Exception:
        pass
    # ─────────────────────────────────────────────────────────────────────────

    # Build response — three rows always returned
    return {
        "status": "success",
        "user_id": customer_id,
        "rows": {
            "recommendedForYou": for_you,        # CASE 1: source="personalized" | CASE 2: source="random_user_preferences"
            "popular": popular[:top_k],           # Store-level trending, always present
            "offers": offers_row,                 # Active offers, always present
        },
        "meta": {
            "topK": top_k,
            "candidateLimit": candidate_limit,
            "numRecommendedForYou": len(for_you),
            "numPopular": len(popular[:top_k]),
            "numOffers": len(offers_row),
            "userSegment": user_segment,          # "warm" | "stale" | "new_user"
            "isColdStart": is_cold_start,
            "isStale": is_stale,
            "daysSinceLastEvent": days_since_last_event,
            "minHistoryForPersonalization": MIN_HISTORY_FOR_PERSONALIZATION,
            "staleDays": STALE_DAYS,
            "recencyTauDays": float(os.getenv("RECENCY_TAU_DAYS", "45.0")),
            "categoryAffinityBeta": float(os.getenv("CATEGORY_AFFINITY_BETA", "0.10")),
            "popularityBlendDisabled": POPULARITY_BLEND_DISABLED,
            "minOffersK": MIN_OFFERS_K,
        }
    }

