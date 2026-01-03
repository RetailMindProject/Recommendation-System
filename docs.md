# Recommendation System Documentation

## A) System Overview

This recommendation system provides personalized product recommendations for a Point-of-Sale (POS) customer application. The system returns three rows of recommendations:

1. **forYou**: Personalized recommendations based on user purchase history (Phase-1 scoring)
2. **popular**: Non-personalized trending/popular products
3. **offersForYou**: Products from the forYou row that have active offers

### Why Phase-1 Only

The system uses **pure Phase-1 personalized ranking** for warm users. Hybrid blending (combining personalized scores with popularity/trending scores) was removed because:

- Phase-1 outperformed hybrid approaches in offline evaluation
- Hybrid blending degraded recommendation quality by diluting personalization signals
- Simpler architecture is easier to maintain and debug
- Cold-start and stale-user cases are handled via hard switches to trending, eliminating the need for blending

The production scoring formula for warm users is:

```
final_score = model_score + (CATEGORY_AFFINITY_BETA * category_affinity_score)
```

Recency is incorporated through the time-decay attention mechanism in the model architecture, not as an additive boost.

---

## B) Data & Signals

### Purchase Events

The system uses purchase events from the POS backend, each containing:
- `userId`: Customer identifier
- `productId`: Product identifier
- `quantity`: Number of items purchased
- `eventTime`: Timestamp of purchase
- `price`: Product price at time of purchase
- `categoryName`: Product category

### Recency Weighting

Recency is incorporated in two ways:

1. **Training**: Purchase history sequences are weighted by recency using exponential decay:
   ```
   recency_weight = exp(-days_since_purchase / RECENCY_TAU_DAYS)
   ```
   Where `RECENCY_TAU_DAYS` (default: 45) is the half-life decay parameter. Recent purchases have higher weights in the attention mechanism.

2. **Inference**: The model's `TimeDecayAttentionLayer` applies time-based attention to purchase history, giving more weight to recent events when computing user preferences.

### Category Affinity

Category affinity measures a user's preference for different product categories based on their purchase history. It is computed as:

1. Count category occurrences in user history, optionally weighted by recency
2. Normalize counts to sum to 1.0, producing affinity scores in [0, 1]
3. Use top categories (by affinity) to boost scores for matching products during inference

The category affinity boost is applied as:
```
category_boost = CATEGORY_AFFINITY_BETA * category_affinity_score
```

Where `CATEGORY_AFFINITY_BETA` (default: 0.10) controls the strength of the boost.

### Cold-Start Users

Users with fewer than `MIN_HISTORY_FOR_PERSONALIZATION` (default: 3) purchases are considered cold-start. They receive:
- Empty `forYou` row
- `popular` row filled with trending products
- Empty `offersForYou` row

This is a **hard switch**—no personalization is attempted for cold-start users.

### Stale Users

Users with sufficient history (`>= MIN_HISTORY_FOR_PERSONALIZATION`) but whose last purchase was more than `STALE_DAYS` (default: 90) ago are considered stale. They receive:
- Empty `forYou` row
- `popular` row filled with trending products
- Empty `offersForYou` row

This is also a **hard switch**—stale users are treated the same as cold-start users.

---

## C) Model & Features (pos_v3)

### Model Architecture

The model (`pos_v3`) is a deep learning recommender built with TensorFlow/Keras:

**Inputs:**
- `user_id`: User embedding (128-dim)
- `product_id`: Product embedding (128-dim)
- `product_history`: Sequence of past purchased product IDs (max length: 20)
- `time_diff_history`: Time differences for each history item
- `numerical_features`: 10 features:
  - `price_scaled`: Normalized product price
  - `hour_sin`, `hour_cos`: Time-of-day seasonality
  - `day_sin`, `day_cos`: Day-of-week seasonality
  - `month_sin`, `month_cos`: Month seasonality
  - `product_popularity`: Normalized purchase count for product
  - `user_activity`: Normalized purchase count for user
  - `recency`: Days since last purchase (normalized)
- `categorical_features`: One-hot encoded gender and category features

**Architecture:**
1. User and product embeddings (128-dim each)
2. History sequence processed through `TimeDecayAttentionLayer` (applies time-decay attention to purchase history)
3. User-product interaction via dot product
4. Concatenation of all features
5. Two dense layers (128 → 64 units) with ReLU activation and dropout
6. Output: Single sigmoid unit (purchase probability)

**Training:**
- Loss: Binary cross-entropy (optionally weighted)
- Optimizer: Adam (learning rate: 0.005)
- Regularization: L2 (strength: 0.01), Dropout (rate: 0.3)

### Label Weighting

During training, positive samples (actual purchases) can be weighted to emphasize:
- **Quantity**: Purchases with higher quantities receive higher weights
- **Repeat purchases**: Products purchased multiple times by the same user receive bonus weights (capped at `WEIGHT_REPEAT_MAX_BONUS`)

This helps the model learn from high-value and repeat-purchase signals.

### Negative Sampling

The training pipeline uses **hard negative sampling** to improve learning:

1. **Category-based negatives** (60%): Sample products from categories the user has purchased, but not the exact products
2. **Price-based negatives** (30%): Sample products in similar price ranges (±20% tolerance)
3. **Random negatives** (10%): Random products from the catalog

This ensures the model learns to distinguish between similar but different products, improving ranking quality.

### Versioning

The model version (`pos_v3`) is used to ensure feature compatibility. When loading a model, the system verifies that:
- Feature dimensions match expected values
- Encoders are compatible with the model version
- Categorical feature columns align

---

## D) End-to-End Flow (Production)

### 1. Fetch User History

The system fetches the user's purchase history from the POS backend (limit: 20 most recent purchases).

### 2. Cold/Stale Switch

The system checks:
- If `history_len < MIN_HISTORY_FOR_PERSONALIZATION` → **cold-start**: return trending only
- If `history_len >= MIN_HISTORY_FOR_PERSONALIZATION` AND `days_since_last_event > STALE_DAYS` → **stale**: return trending only
- Otherwise → proceed to personalized ranking

### 3. Fetch Candidates

The system fetches candidate products from the POS backend:
- Filter: in-stock only (`totalQty > 0`)
- Limit: 500 products (configurable via `candidate_limit`)

### 4. Phase-1 Scoring Formula

For warm users, the system scores each candidate:

```
1. Compute model_score = model.predict(user, product, history, features)
2. Compute category_affinity_score = category_affinity.get(product.category, 0.0)
3. final_score = model_score + (CATEGORY_AFFINITY_BETA * category_affinity_score)
```

**Important**: There is NO popularity/trending blending. The final score is purely:
- Model prediction (which includes recency via attention)
- Category affinity boost

### 5. Build Rows

**forYou row:**
- Top-K products ranked by `final_score` (Phase-1)
- Deduplicated by `productId`
- Limited to `top_k` (default: 10)

**popular row:**
- Top-K trending products from POS backend (separate endpoint)
- Non-personalized, same for all users
- Limited to `top_k`

**offersForYou row:**
- Products from `forYou` that have active offers
- Minimum `MIN_OFFERS_K` (default: 5) if available
- **Critical**: Offers row logic does NOT modify `forYou` ranking. Offers are a separate row only.

---

## E) Evaluation & Lessons Learned

### Metrics Used

The system is evaluated using standard ranking metrics:

- **MRR (Mean Reciprocal Rank)**: Average of 1/rank for the first relevant item
- **NDCG@10**: Normalized Discounted Cumulative Gain at rank 10
- **Hits@K**: Fraction of users with relevant item in top-K (K=1, 5, 10)
- **Mean Rank**: Average rank of the relevant item
- **Median Rank**: Median rank of the relevant item

### Observations

1. **Phase-1 outperformed trending**: Personalized recommendations (Phase-1) consistently outperformed non-personalized trending baselines across all metrics.

2. **Hybrid blending degraded quality**: Experiments with hybrid blending (combining Phase-1 scores with popularity scores) showed degraded performance. The system performs best with pure Phase-1 scoring.

3. **Prefilter did not improve metrics**: Candidate pre-filtering (reducing candidate set before scoring) was tested but did not improve offline metrics in our dataset. It is disabled by default.

4. **Top-K vs Hits@1**: While Hits@1 (fraction of users with relevant item at rank 1) is important for UX, NDCG@10 and MRR better capture the overall ranking quality across the full recommendation list.

---

## F) Configuration (Production Defaults)

### Active Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `MIN_HISTORY_FOR_PERSONALIZATION` | 3 | Minimum purchases for personalization |
| `STALE_DAYS` | 90 | Days since last purchase to mark user as stale |
| `CATEGORY_AFFINITY_BETA` | 0.10 | Category affinity boost weight |
| `RECENCY_TAU_DAYS` | 45.0 | Recency decay half-life |
| `MIN_OFFERS_K` | 5 | Minimum offers to return in offers row |
| `PREFILTER_ENABLED` | false | Enable candidate pre-filtering (disabled by default) |

### Deprecated/Legacy

The following configuration variables are **deprecated** and **not used in production**:

- `ALPHA_MIN`, `ALPHA_MAX`, `ALPHA_HISTORY_THRESHOLD`, `ALPHA_STALE_DAYS`: Legacy hybrid blending parameters (removed)
- `POPULARITY_BLEND_DISABLED`: Hard constant set to `True` (hybrid blending is permanently disabled)

These are kept in code for backward compatibility but have no effect on inference.

---

## G) How to Run

### Training

Train a new model from POS data:

```bash
export POS_AUTH_TOKEN="Bearer <token>"
python -m scripts.train_from_pos --model_version pos_v3
```

This will:
1. Fetch purchase events from POS backend
2. Build training/evaluation split
3. Train model with label weighting and negative sampling
4. Save model artifacts to `models/pos_v3/`

### Evaluation

Run offline evaluation:

```bash
export POS_AUTH_TOKEN="Bearer <token>"
python -m scripts.evaluate_from_pos --model_version pos_v3
```

This will:
1. Load model and evaluation data
2. Run evaluation on held-out test set
3. Compute metrics (MRR, NDCG@10, Hits@K, etc.)
4. Save results to `reports/offline_eval_pos_v3.json` and `.csv`

### Run Service Locally

Start the recommendation API:

```bash
export POS_AUTH_TOKEN="Bearer <token>"
python -m scripts.main_api
```

The API will be available at `http://localhost:8000` with endpoints:
- `GET /api/recommendations/{customer_id}`: Get recommendations for a customer
- `GET /health`: Health check

### Run Tests

Run all unit tests:

```bash
pytest -q
```

Run specific test file:

```bash
pytest tests/test_scoring_bug_fix.py -v
```

---

## H) Folder / Architecture Notes

### Directory Structure

```
.
├── src/
│   ├── ml/                    # ML model and scoring logic
│   │   ├── model_build.py     # Model architecture definition
│   │   ├── scoring.py         # Phase-1 scoring (recommend_for_user)
│   │   ├── fe_pipeline.py     # Feature engineering pipeline
│   │   ├── config.py          # Configuration constants
│   │   └── custom_layers.py   # TimeDecayAttentionLayer
│   ├── application/
│   │   ├── recommendation/    # Use-case layer
│   │   │   ├── pos_use_case.py    # Main recommendation logic (cold/stale switches, row building)
│   │   │   └── pos_adapter.py     # POS data adapter
│   │   └── training/          # Training pipeline
│   │       ├── pipeline.py        # Training pipeline
│   │       ├── label_weighting.py # Label weighting logic
│   │       ├── negative_sampling.py # Hard negative sampling
│   │       └── offline_eval.py    # Offline evaluation
│   ├── infrastructure/        # Infrastructure layer
│   │   ├── pos_client.py      # POS API client (production)
│   │   └── pos_training_client.py # POS API client (training)
│   └── domain/                # Domain layer
│       └── state.py           # Global state (api_data, locks)
├── scripts/                   # Scripts (training, evaluation, API)
├── tests/                     # Unit tests
├── models/                    # Saved model artifacts
└── reports/                   # Evaluation results
```

### Clean Architecture Rules

1. **No business logic in scripts/**: Scripts should only orchestrate calls to use-case and infrastructure layers.

2. **Layered dependencies**:
   - `src/ml/`: Pure ML logic, no dependencies on application/infrastructure
   - `src/application/`: Business logic, depends on `src/ml/` and `src/infrastructure/`
   - `src/infrastructure/`: External services (POS API), no business logic
   - `src/domain/`: Shared domain objects and state

3. **No dead code**: Unused functions, deprecated modules, and legacy code should be removed (except where explicitly marked as legacy for compatibility).

4. **No random scripts in core**: All production code must be in `src/`. Scripts in `scripts/` are for training, evaluation, and running the service.

5. **Configuration centralization**: All configuration constants should be in `src/ml/config.py` or environment variables, not scattered across files.

6. **Tests alongside code**: Unit tests should be in `tests/` and mirror the structure of `src/`.

---

## Summary

This recommendation system provides personalized product recommendations using a pure Phase-1 approach (model + category affinity). Cold-start and stale users receive trending fallbacks via hard switches. The system is designed for maintainability, with clear separation of concerns and no hybrid blending complexity.

