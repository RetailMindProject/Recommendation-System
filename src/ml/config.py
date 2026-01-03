"""
Configuration constants for ML pipeline improvements.
"""
import os

# Model version for feature compatibility
MODEL_VERSION = "pos_v3"  # Pure Phase-1 personalized recommender (no hybrid blending)

# Negative sampling ratios (must sum to 1.0)
NEG_SAMPLE_CATEGORY_RATIO = float(os.getenv("NEG_SAMPLE_CATEGORY_RATIO", "0.6"))
NEG_SAMPLE_PRICE_RATIO = float(os.getenv("NEG_SAMPLE_PRICE_RATIO", "0.3"))
NEG_SAMPLE_RANDOM_RATIO = float(os.getenv("NEG_SAMPLE_RANDOM_RATIO", "0.1"))

# Price bucket tolerance for negative sampling
NEG_SAMPLE_PRICE_TOLERANCE = float(os.getenv("NEG_SAMPLE_PRICE_TOLERANCE", "0.2"))  # ±20%

# ============================================================================
# LEGACY: Dynamic alpha parameters (UNUSED in production)
# These were used for hybrid blending which has been removed.
# Kept for backward compatibility but NOT used in Phase-1 scoring.
# ============================================================================
ALPHA_MIN = float(os.getenv("ALPHA_MIN", "0.2"))  # LEGACY: Unused
ALPHA_MAX = float(os.getenv("ALPHA_MAX", "0.85"))  # LEGACY: Unused
ALPHA_HISTORY_THRESHOLD = int(os.getenv("ALPHA_HISTORY_THRESHOLD", "3"))  # LEGACY: Unused (use MIN_HISTORY_FOR_PERSONALIZATION instead)
ALPHA_STALE_DAYS = int(os.getenv("ALPHA_STALE_DAYS", "90"))  # LEGACY: Unused (use STALE_DAYS instead)

# Label weighting parameters
WEIGHT_QUANTITY_ENABLED = os.getenv("WEIGHT_QUANTITY_ENABLED", "True").lower() == "true"
WEIGHT_REPEAT_ENABLED = os.getenv("WEIGHT_REPEAT_ENABLED", "True").lower() == "true"
WEIGHT_REPEAT_MAX_BONUS = float(os.getenv("WEIGHT_REPEAT_MAX_BONUS", "2.0"))
WEIGHT_NEGATIVE = float(os.getenv("WEIGHT_NEGATIVE", "1.0"))  # Weight for negative samples

# Cold-start fallback threshold
MIN_HISTORY_FOR_PERSONALIZATION = int(os.getenv("MIN_HISTORY_FOR_PERSONALIZATION", "3"))  # Users with <3 purchases get trending fallback

# Stale-user hard switch threshold
STALE_DAYS = int(os.getenv("STALE_DAYS", "90"))  # Users with last event >90 days ago get trending fallback (hard switch)

# Offers row minimum count
MIN_OFFERS_K = int(os.getenv("MIN_OFFERS_K", "5"))  # Minimum number of offers to return in offers row (capped at top_k)

# Safety: Hybrid blending is DISABLED for warm users
POPULARITY_BLEND_DISABLED = True  # Hard constant: NO popularity blending in Phase-1 scoring

# Candidate pre-filtering configuration (disabled by default)
PREFILTER_ENABLED = os.getenv("PREFILTER_ENABLED", "false").lower() == "true"
PREFILTER_LIMIT = int(os.getenv("PREFILTER_LIMIT", "250"))
PREFILTER_TOP_CATS = int(os.getenv("PREFILTER_TOP_CATS", "3"))
PREFILTER_CAT_RATIO = float(os.getenv("PREFILTER_CAT_RATIO", "0.70"))
PREFILTER_TREND_RATIO = float(os.getenv("PREFILTER_TREND_RATIO", "0.20"))
PREFILTER_EXPL_RATIO = float(os.getenv("PREFILTER_EXPL_RATIO", "0.10"))
PREFILTER_MIN_PER_CAT = int(os.getenv("PREFILTER_MIN_PER_CAT", "20"))
PREFILTER_WARM_SMALL_HISTORY_THRESHOLD = int(os.getenv("PREFILTER_WARM_SMALL_HISTORY_THRESHOLD", "5"))

