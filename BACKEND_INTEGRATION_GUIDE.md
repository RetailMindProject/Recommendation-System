# Backend Integration Guide

## 1) Purpose & Scope

### What This Recommender Service Does

This recommendation service provides personalized product recommendations for POS (Point-of-Sale) customer applications. It returns three rows of recommendations:

1. **for_you**: Personalized recommendations based on user purchase history (Phase-1 scoring) for warm users, or trending products for cold-start/stale users
2. **popular**: Non-personalized trending/popular products (same for all users)
3. **offers**: Products with active offers (reranked by offer strength)

The service uses a deep learning model (`pos_v3`) trained on purchase history to generate personalized scores. For cold-start and stale users, it falls back to trending products.

### What the POS Backend Must Do

The POS backend acts as a **gateway/client** that:
- Receives customer recommendation requests from the frontend
- Calls this recommender service with the customer ID
- Returns the recommendation response to the frontend
- Optionally forwards authentication headers to the recommender service

The recommender service, in turn, calls POS backend endpoints to fetch:
- User purchase history
- Candidate products
- Trending products
- Active offers

### What This Document Covers

- Exact HTTP endpoints exposed by the recommender service
- Request/response schemas (verified from code)
- POS backend endpoints that the recommender calls
- Authentication and security model
- Error handling and fallbacks
- Local testing procedures

### What This Document Does NOT Cover

- Model training procedures: Model training and experimentation are out of scope for backend integration.
- Internal ML pipeline details
- Database schema (recommender does not access DB directly)
- Frontend integration patterns

---

## 2) Verified Public API Endpoints

### Endpoint: Get Recommendations

**Defined in:** `src/presentation/api/routes/pos_recommend.py:6-51`  
**Router prefix:** `src/presentation/api/routes/pos_recommend.py:4`  
**App setup:** `src/presentation/api/app.py:4-5`

**Method:** `GET`

**Full Path:** `/recommendations/pos/customers/{customerId}`

**Path Parameters:**
- `customerId` (integer, required): Customer ID (must be > 0)

**Query Parameters:**
- `topK` (integer, default: 10): Number of recommendations to return per row (must be > 0)
- `candidateLimit` (integer, default: 500): Maximum number of candidates to consider (must be > 0)
- `inStockOnly` (boolean, default: true): Whether to fetch only in-stock products

**Request Headers:**
- `Authorization` (string, optional): Authorization header to forward to POS backend

**Input Validation:**
- `customerId <= 0` → HTTP 400: `{"detail": "customerId must be positive"}`
- `topK <= 0` → HTTP 400: `{"detail": "topK must be positive"}`
- `candidateLimit <= 0` → HTTP 400: `{"detail": "candidateLimit must be positive"}`

**Error Responses:**

**400 Bad Request:**
```json
{
  "detail": "customerId must be positive"
}
```
or
```json
{
  "detail": "topK must be positive"
}
```
or
```json
{
  "detail": "candidateLimit must be positive"
}
```

**500 Internal Server Error:**
```json
{
  "detail": "No candidate products available"
}
```
(Returned when `fetch_candidates()` returns empty list - `pos_use_case.py:290-296`)

**Health Check Endpoint:**

**NOT IMPLEMENTED** - There is no `/health` endpoint defined in the codebase. The service can be verified by calling the main recommendation endpoint with a test customer ID.

---

## 3) Verified Response Schema

**Defined in:** `src/application/recommendation/pos_use_case.py:629-654` (main response) and `268-288` (early return for no history)

### Response Structure

The response uses **snake_case** for top-level keys and row names, but **camelCase** for meta fields.

**Main Response (when history exists):**

```json
{
  "status": "success",
  "user_id": integer,
  "rows": {
    "for_you": [
      {
        "productId": integer,
        "name": string,
        "categoryName": string,
        "score": float,
        "hasOffer": boolean,
        "offer": object | null
      }
    ],
    "popular": [
      {
        "productId": integer,
        "name": string,
        "categoryName": string,
        "score": float,
        "hasOffer": boolean,
        "offer": object | null
      }
    ],
    "offers": [
      {
        "productId": integer,
        "name": string,
        "categoryName": string,
        "score": float,
        "baseScore": float,
        "offerBoost": float,
        "hasOffer": boolean,
        "offer": object
      }
    ]
  },
  "meta": {
    "topK": integer,
    "candidateLimit": integer,
    "numForYou": integer,
    "numPopular": integer,
    "numOffers": integer,
    "minHistoryForPersonalization": integer,
    "staleDays": integer,
    "isColdStart": boolean,
    "isStale": boolean,
    "userSegment": "cold-start" | "stale" | "warm",
    "daysSinceLastEvent": integer | null,
    "recencyTauDays": float,
    "categoryAffinityBeta": float,
    "popularityBlendDisabled": boolean,
    "minOffersK": integer
  }
}
```

**Early Return Response (no history at all):**

**Defined in:** `src/application/recommendation/pos_use_case.py:268-288`

When `pos_history` is empty (before any processing), the response includes an additional `reason` field:

```json
{
  "status": "success",
  "user_id": integer,
  "rows": {
    "for_you": [],
    "popular": [...],
    "offers": []
  },
  "meta": {
    "topK": integer,
    "candidateLimit": integer,
    "numForYou": 0,
    "numPopular": integer,
    "numOffers": 0,
    "reason": "no_user_history",
    "userSegment": "cold-start",
    "isColdStart": true,
    "isStale": false
  }
}
```

**Note:** The `reason` field is **only present** in the early return case (no history fetched from POS). The main response structure (line 629-654) does **not** include a `reason` field.

### JSON Naming Strategy (Backend Responsibility)

The recommender response uses **mixed naming conventions**:
- **snake_case** for top-level keys (`user_id`, `rows`, `meta`) and row names (`for_you`, `popular`, `offers`)
- **camelCase** for meta fields (`topK`, `candidateLimit`, `numForYou`, etc.)
- **camelCase** for item fields (`productId`, `categoryName`, `hasOffer`, etc.)

**POS backend responsibility:** The POS backend **MUST** map or normalize fields as needed before exposing them to the frontend. Frontend-facing APIs should prefer a single consistent convention (e.g., camelCase) to avoid confusion and maintain consistency across the application.

### Field Details

**Row Items (`for_you` and `popular`):**
- `productId` (integer): Product identifier
- `name` (string): Product name (empty string if missing)
- `categoryName` (string): Product category (empty string if missing)
- `score` (float): Recommendation score (Phase-1 score for warm users, trending score for cold/stale)
- `hasOffer` (boolean): Whether product has an active offer
- `offer` (object | null): Offer details object, or `null` if no offer

**Row Items (`offers` only):**
- All fields from `for_you`/`popular`, plus:
- `baseScore` (float): Original score before offer boost
- `offerBoost` (float): Offer boost multiplier (0.0 to 0.15)
- `hasOffer` (boolean): Always `true` for offers row
- `offer` (object): Always present (never `null`)

**Meta Fields:**
- All fields are **camelCase** (e.g., `topK`, `candidateLimit`, `numForYou`)
- `daysSinceLastEvent` can be `null` (for cold-start users or if date parsing fails)
- `userSegment` is one of: `"cold-start"`, `"stale"`, `"warm"`

### Example Response (Warm User)

```json
{
  "status": "success",
  "user_id": 123,
  "rows": {
    "for_you": [
      {
        "productId": 456,
        "name": "Product A",
        "categoryName": "Electronics",
        "score": 0.85,
        "hasOffer": true,
        "offer": {
          "discountPercent": 10.0
        }
      },
      {
        "productId": 789,
        "name": "Product B",
        "categoryName": "Books",
        "score": 0.72,
        "hasOffer": false,
        "offer": null
      }
    ],
    "popular": [
      {
        "productId": 111,
        "name": "Trending Product 1",
        "categoryName": "Electronics",
        "score": 0.95,
        "hasOffer": false,
        "offer": null
      }
    ],
    "offers": [
      {
        "productId": 456,
        "name": "Product A",
        "categoryName": "Electronics",
        "score": 0.935,
        "baseScore": 0.85,
        "offerBoost": 0.10,
        "hasOffer": true,
        "offer": {
          "discountPercent": 10.0
        }
      }
    ]
  },
  "meta": {
    "topK": 10,
    "candidateLimit": 500,
    "numForYou": 2,
    "numPopular": 1,
    "numOffers": 1,
    "minHistoryForPersonalization": 3,
    "staleDays": 90,
    "isColdStart": false,
    "isStale": false,
    "userSegment": "warm",
    "daysSinceLastEvent": 5,
    "recencyTauDays": 45.0,
    "categoryAffinityBeta": 0.10,
    "popularityBlendDisabled": true,
    "minOffersK": 5
  }
}
```

### Example Response (Cold-Start User - No History)

```json
{
  "status": "success",
  "user_id": 123,
  "rows": {
    "for_you": [],
    "popular": [
      {
        "productId": 111,
        "name": "Trending Product 1",
        "categoryName": "Electronics",
        "score": 0.95,
        "hasOffer": false,
        "offer": null
      }
    ],
    "offers": []
  },
  "meta": {
    "topK": 10,
    "candidateLimit": 500,
    "numForYou": 0,
    "numPopular": 1,
    "numOffers": 0,
    "reason": "no_user_history",
    "userSegment": "cold-start",
    "isColdStart": true,
    "isStale": false
  }
}
```

**Note:** This response structure is returned when `pos_history` is empty (before checking history length). The `reason` field is only present in this case.

### Example Response (Cold-Start User - History < 3)

**Defined in:** `src/application/recommendation/pos_use_case.py:368-395, 629-654`

When user has history but `history_len < 3`:

```json
{
  "status": "success",
  "user_id": 123,
  "rows": {
    "for_you": [
      {
        "productId": 111,
        "name": "Trending Product 1",
        "categoryName": "Electronics",
        "score": 0.95,
        "hasOffer": false,
        "offer": null
      }
    ],
    "popular": [...],
    "offers": []
  },
  "meta": {
    "topK": 10,
    "candidateLimit": 500,
    "numForYou": 1,
    "numPopular": 1,
    "numOffers": 0,
    "minHistoryForPersonalization": 3,
    "staleDays": 90,
    "isColdStart": true,
    "isStale": false,
    "userSegment": "cold-start",
    "daysSinceLastEvent": null,
    "recencyTauDays": 45.0,
    "categoryAffinityBeta": 0.10,
    "popularityBlendDisabled": true,
    "minOffersK": 5
  }
}
```

**Note:** Cold-start users (history_len < 3) get **trending products in `for_you`**, not empty. Only the early return case (no history fetched) returns empty `for_you`.

### Example Response (Stale User)

**Defined in:** `src/application/recommendation/pos_use_case.py:368-395, 629-654`

When user has `history_len >= 3` but `days_since_last_event > 90`:

```json
{
  "status": "success",
  "user_id": 123,
  "rows": {
    "for_you": [
      {
        "productId": 111,
        "name": "Trending Product 1",
        "categoryName": "Electronics",
        "score": 0.95,
        "hasOffer": false,
        "offer": null
      }
    ],
    "popular": [...],
    "offers": []
  },
  "meta": {
    "topK": 10,
    "candidateLimit": 500,
    "numForYou": 1,
    "numPopular": 1,
    "numOffers": 0,
    "minHistoryForPersonalization": 3,
    "staleDays": 90,
    "isColdStart": false,
    "isStale": true,
    "userSegment": "stale",
    "daysSinceLastEvent": 120,
    "recencyTauDays": 45.0,
    "categoryAffinityBeta": 0.10,
    "popularityBlendDisabled": true,
    "minOffersK": 5
  }
}
```

**Note:** Stale users get **trending products in `for_you`**, not empty. The `for_you` row is filled with trending products (same as `popular` row), but it is **not personalized**.

---

## 4) Verified Inference Behavior

### Input Validation Rules

**Defined in:** `src/presentation/api/routes/pos_recommend.py:28-33`

- `customerId` must be > 0
- `topK` must be > 0
- `candidateLimit` must be > 0

If validation fails, returns HTTP 400 with error detail.

### Candidate Generation

**Defined in:** `src/application/recommendation/pos_use_case.py:254`  
**POS Client:** `src/infrastructure/pos_client.py:46-71`

Candidates come from **POS backend API** (not database, not cached file):
- Endpoint: `GET {POS_BASE_URL}/api/reco/products/candidates`
- Parameters: `limit` (from `candidateLimit`), `inStockOnly` (converted to string "true"/"false")
- Expected response: JSON array of product dicts
- Returns empty list `[]` on failure (timeout or error)
- **Timeout:** 10 seconds (`pos_client.py:8`)

**Default limit:** 500 products (configurable via `candidateLimit` query param)

### Cold-Start Rule

**Defined in:** `src/application/recommendation/pos_use_case.py:334`

**Exact threshold:** `MIN_HISTORY_FOR_PERSONALIZATION = 3` (default, configurable via env var `MIN_HISTORY_FOR_PERSONALIZATION`)

**Rule:** If `history_len < 3`, user is cold-start:
- `for_you` row is **filled with trending products** (not empty) - `pos_use_case.py:376-395`
- `popular` row is filled with trending products
- `offers` row is empty
- `meta.isColdStart = true`
- `meta.userSegment = "cold-start"`

**Exception:** If `pos_history` is empty (no history fetched from POS), the early return (`pos_use_case.py:268-288`) returns:
- `for_you` row is **empty** `[]`
- `meta.reason = "no_user_history"` (only in this case)

### Stale-User Rule

**Defined in:** `src/application/recommendation/pos_use_case.py:337-343`

**Exact threshold:** `STALE_DAYS = 90` (default, configurable via env var `STALE_DAYS`)

**Rule:** If `history_len >= 3` AND `days_since_last_event > 90`, user is stale:
- `for_you` row is **filled with trending products** (not personalized) - `pos_use_case.py:376-395`
- `popular` row is filled with trending products
- `offers` row is empty
- `meta.isStale = true`
- `meta.userSegment = "stale"`
- `meta.daysSinceLastEvent = <days>` (integer, or `null` if date parsing fails)

**Calculation:** `days_since_last_event = (now - last_purchase_timestamp).days`  
**Date parsing:** Uses `pd.to_datetime()` with UTC timezone (`pos_use_case.py:341`)

**IMPORTANT:** Stale users get trending in `for_you`, not empty. The guide previously stated stale users get empty `for_you` - this is **incorrect**. Verified from code: `pos_use_case.py:376-395`.

### Scoring Formula for Warm Users

**Defined in:** `src/ml/scoring.py:582`

**Phase-1 scoring formula (explicit):**

```
final_score = model_score + (CATEGORY_AFFINITY_BETA * category_affinity_score)
```

Where:
- `model_score`: Neural network prediction (0.0 to 1.0) from `pos_v3` model
- `CATEGORY_AFFINITY_BETA`: Default 0.10 (configurable via env var `CATEGORY_AFFINITY_BETA`)
- `category_affinity_score`: User's affinity for product's category (0.0 to 1.0), computed from purchase history

**Important:** There is **NO popularity/trending blending** for warm users. The formula is purely:
- Model prediction (includes recency via time-decay attention)
- Category affinity boost

**Recency:** Incorporated via `TimeDecayAttentionLayer` in the model architecture, not as an additive boost.

**Hybrid Blending:** **NOT IMPLEMENTED** - `POPULARITY_BLEND_DISABLED = True` (hard constant, `config.py:43`)

### Sorting and Tie-Breaking

**Defined in:** `src/ml/scoring.py:580`

- Products are sorted by `final_score` in descending order
- No explicit tie-breaking logic (Python's stable sort preserves order for equal scores)
- Top-K products are selected: `recs[:top_k]`

### Row Construction

#### for_you Row

**Defined in:** `src/application/recommendation/pos_use_case.py:428-447` (warm users) or `376-395` (cold/stale)

- **Warm users:** Phase-1 recommendations (sorted by `final_score` desc)
- **Cold/Stale users:** Trending products (sorted by trending `score` desc)
- Deduplicated by `productId` (using `seen_product_ids` set)
- Limited to `topK` items
- Each item includes: `productId`, `name`, `categoryName`, `score`, `hasOffer`, `offer`

**Important:** Cold-start and stale users get **trending products in `for_you`**, not empty. Only the early return case (no history fetched) returns empty `for_you`.

#### popular Row

**Defined in:** `src/application/recommendation/pos_use_case.py:260-265`

- Always filled with trending products from POS backend
- Non-personalized (same for all users)
- Sorted by trending `score` desc
- Limited to `topK` items
- Each item includes: `productId`, `name`, `categoryName`, `score`, `hasOffer`, `offer`

#### offers Row

**Defined in:** `src/application/recommendation/pos_use_case.py:449-618`

**Step 1:** Extract products from `for_you` that have active offers
- Called: `POST {POS_BASE_URL}/api/reco/offers/active-by-products` with list of product IDs
- For each product with offer, compute: `final_score = base_score * (1 + offer_boost)`
- `offer_boost` computed from `discountPercent` (capped at 0.15, default 0.05) - `pos_use_case.py:466-488`

**Step 2:** Sort by `final_score` desc (reranked by offer strength) - `pos_use_case.py:512`

**Step 3:** Fill to `MIN_OFFERS_K` (default: 5) if needed - `pos_use_case.py:514-614`
- Called: `GET {POS_BASE_URL}/api/reco/offers/active-products` to fetch additional offer products
- Excludes products already in `offers` row or `for_you` row
- Prefers in-stock products, then sorts by discount desc, then by score desc

**Step 4:** Limit to `topK` items - `pos_use_case.py:618`

**Step 5:** Update `for_you` items to include offer status - `pos_use_case.py:620-626`
- Sets `hasOffer = true` and `offer = <offer_obj>` for products with offers

**Important:** Offers row logic does **NOT** modify `for_you` row ordering. Offers are a separate row only. The `for_you` row is updated to include offer information, but its ordering remains unchanged.

### Offer Fields

**Defined in:** `src/application/recommendation/pos_use_case.py:463-488`

- `hasOffer`: Boolean indicating if product has an active offer
- `offer`: Object containing offer details, or `null` if no offer

**Offer object structure (from POS backend):**
- `discountPercent` (or `discount_percent` or `discount`): Discount percentage (0-100)
- `offerStrength` (or `offer_strength` or `strength`): Alternative offer strength metric (0-1)

**Offer boost calculation:**
- If `discountPercent` is present: `offer_boost = min(0.15, discountPercent / 100.0)`
- Else if `offerStrength` is present: `offer_boost = min(0.15, offerStrength)`
- Else: `offer_boost = 0.05` (default)

**When offer is null:**
- Product has no active offer
- `hasOffer = false`
- `offer = null`

---

## 5) POS Backend Requirements (Verified)

The recommender service calls the following POS backend endpoints. All endpoints are called via HTTP requests with optional `Authorization` header forwarding.

**POS Base URL:** Configured via environment variable `POS_BASE_URL` (default: `http://localhost:8081`)  
**Defined in:** `src/config/settings.py:4`

**Timeout:** 10 seconds per request  
**Defined in:** `src/infrastructure/pos_client.py:8`

**No retries:** If a request fails or times out, the method returns an empty list `[]`.

### Endpoint 1: Fetch User History

**Called in:** `src/application/recommendation/pos_use_case.py:251`  
**Client method:** `src/infrastructure/pos_client.py:19-44`

**Method:** `GET`

**Path:** `{POS_BASE_URL}/api/reco/users/{customer_id}/history`

**Query Parameters:**
- `limit` (integer, default: 20): Maximum number of history items to return

**Request Headers:**
- `Authorization` (string, optional): Forwarded from recommender request

**Expected Response:**
- JSON array of purchase events
- Each event must have:
  - `productId` (integer)
  - `eventTime` (string, ISO 8601 format)

**Example Response:**
```json
[
  {
    "productId": 456,
    "eventTime": "2024-01-15T10:30:00Z"
  },
  {
    "productId": 789,
    "eventTime": "2024-01-10T14:20:00Z"
  }
]
```

**Failure Handling:** Returns empty list `[]` on timeout or error (10 second timeout)

### Endpoint 2: Fetch Candidates

**Called in:** `src/application/recommendation/pos_use_case.py:254`  
**Client method:** `src/infrastructure/pos_client.py:46-71`

**Method:** `GET`

**Path:** `{POS_BASE_URL}/api/reco/products/candidates`

**Query Parameters:**
- `limit` (integer, default: 500): Maximum number of products to return
- `inStockOnly` (string, "true" or "false"): Whether to return only in-stock products (converted from boolean to lowercase string)

**Request Headers:**
- `Authorization` (string, optional): Forwarded from recommender request

**Expected Response:**
- JSON array of product objects
- Each product must have:
  - `productId` (integer)
  - `sku` (string, optional)
  - `name` (string)
  - `categoryName` (string)
  - `type` (string, optional)
  - `currentPrice` (float)
  - `totalQty` (integer): Stock quantity (used for in-stock filtering)

**Example Response:**
```json
[
  {
    "productId": 123,
    "sku": "SKU-123",
    "name": "Product A",
    "categoryName": "Electronics",
    "type": "physical",
    "currentPrice": 99.99,
    "totalQty": 50
  }
]
```

**Failure Handling:** Returns empty list `[]` on timeout or error (10 second timeout). If empty, recommender returns error response: `{"status": "error", "message": "No candidate products available"}`

### Endpoint 3: Fetch Trending

**Called in:** `src/application/recommendation/pos_use_case.py:260`  
**Client method:** `src/infrastructure/pos_client.py:73-98`

**Method:** `GET`

**Path:** `{POS_BASE_URL}/api/reco/trending`

**Query Parameters:**
- `days` (integer, default: 30): Number of days to look back for trending calculation
- `limit` (integer, default: 20, but called with `candidate_limit` in use case): Maximum number of trending products to return

**Note:** The use case calls `fetch_trending(days=30, limit=candidate_limit, ...)` (`pos_use_case.py:260`), so the limit is actually the `candidateLimit` parameter, not the default 20.

**Request Headers:**
- `Authorization` (string, optional): Forwarded from recommender request

**Expected Response:**
- JSON array of trending products
- Each product must have:
  - `productId` (integer)
  - `name` (string)
  - `categoryName` (string)
  - `score` (float): Trending score

**Example Response:**
```json
[
  {
    "productId": 111,
    "name": "Trending Product 1",
    "categoryName": "Electronics",
    "score": 0.95
  }
]
```

**Failure Handling:** Returns empty list `[]` on timeout or error (10 second timeout)

### Endpoint 4: Fetch Active Offers by Products

**Called in:** `src/application/recommendation/pos_use_case.py:452`  
**Client method:** `src/infrastructure/pos_client.py:100-124`

**Method:** `POST`

**Path:** `{POS_BASE_URL}/api/reco/offers/active-by-products`

**Request Headers:**
- `Authorization` (string, optional): Forwarded from recommender request
- `Content-Type: application/json`

**Request Body:**
- JSON array of product IDs (integers)

**Example Request:**
```json
[456, 789, 123]
```

**Expected Response:**
- JSON array of offer objects
- Each offer must have:
  - `productId` (integer)
  - `offer` (object): Offer details with at least one of:
    - `discountPercent` (or `discount_percent` or `discount`): Discount percentage (0-100)
    - `offerStrength` (or `offer_strength` or `strength`): Offer strength (0-1)

**Example Response:**
```json
[
  {
    "productId": 456,
    "offer": {
      "discountPercent": 10.0
    }
  }
]
```

**Failure Handling:** Returns empty list `[]` on timeout or error (10 second timeout)

### Endpoint 5: Fetch Active Offer Products

**Called in:** `src/application/recommendation/pos_use_case.py:525`  
**Client method:** `src/infrastructure/pos_client.py:126-151`

**Method:** `GET`

**Path:** `{POS_BASE_URL}/api/reco/offers/active-products`

**Query Parameters:**
- `limit` (integer, default: 100): Maximum number of products to return
- `offset` (integer, default: 0): Pagination offset

**Request Headers:**
- `Authorization` (string, optional): Forwarded from recommender request

**Expected Response:**
- JSON array of products with offers
- Each product must have:
  - `productId` (integer)
  - `name` (string)
  - `categoryName` (string)
  - `totalQty` (integer): Stock quantity
  - `offer` (object): Offer details (same structure as Endpoint 4)

**Example Response:**
```json
[
  {
    "productId": 999,
    "name": "Offer Product",
    "categoryName": "Electronics",
    "totalQty": 10,
    "offer": {
      "discountPercent": 20.0
    }
  }
]
```

**Failure Handling:** Returns empty list `[]` on timeout or error (10 second timeout)

---

## 6) Authentication & Error Handling (Verified)

### Does the Recommender Expect Auth Header When Calling POS?

**Yes, optionally.** The recommender service accepts an `Authorization` header in incoming requests and forwards it to POS backend endpoints.

**Defined in:**
- `src/presentation/api/routes/pos_recommend.py:36` - Reads `Authorization` header from request
- `src/infrastructure/pos_client.py:12-17` - Forwards header to POS endpoints

**Behavior:**
- If `Authorization` header is present in recommender request, it is forwarded to all POS backend calls
- If `Authorization` header is absent, POS backend calls are made without auth header
- POS backend may reject requests without auth (depends on POS backend configuration)

### Does the Recommender Validate Customer Identity?

**No.** The recommender service does not validate customer identity. It trusts the `customerId` provided by the caller.

**Defined in:** `src/presentation/api/routes/pos_recommend.py:28-29`

**Validation:** Only checks that `customerId > 0` (positive integer validation)

**No protections present:**
- No customer ID verification against auth token
- No rate limiting
- No IP whitelisting

### Recommended Secure Integration Pattern

**This is a recommendation section—not implemented in code.**

The POS backend **MUST**:

1. **Derive customerId from authenticated user context:**
   - The POS backend **MUST** derive customerId from the authenticated user context.
   - The frontend must never be allowed to supply or override customerId.
   - Extract customer ID from the authenticated user's session/token
   - Do not trust customer ID from request parameters

2. **Call recommender server-to-server:**
   - POS backend calls recommender service internally (not exposed to frontend)
   - Use internal network or service mesh for communication
   - Do not expose recommender service directly to internet

3. **Forward auth header:**
   - Forward the original `Authorization` header to recommender service
   - Recommender forwards it to POS backend endpoints (for audit/logging)

4. **Implement rate limiting:**
   - POS backend should implement rate limiting per customer
   - Prevent abuse of recommendation endpoint

### Error Handling

**Defined in:** `src/presentation/api/routes/pos_recommend.py:46-47`

**Error Response Handling:**
- If `get_pos_recommendations()` returns `{"status": "error", ...}`, the endpoint raises HTTP 500
- Error message from result is included in response: `{"detail": result.get("message", "Internal error")}`

**POS Client Error Handling:**
- All POS client methods catch `requests.RequestException, ValueError, KeyError` and return empty list `[]`
- No retries are configured
- No error logging to external systems (only internal Python logging, if configured)

---

## 7) Local Run & Smoke Tests (Verified or Marked UNVERIFIED)

### How to Start the Recommender Service

**Defined in:** `scripts/main_api.py:6-7`

**Command:**
```bash
python -m scripts.main_api
```

**Default Configuration:**
- Host: `127.0.0.1`
- Port: `8000`
- Base URL: `http://localhost:8000`

**Environment Variables (optional):**
- `POS_BASE_URL`: POS backend base URL (default: `http://localhost:8081`)
- **UNVERIFIED:** `POS_AUTH_TOKEN` - This environment variable is mentioned in training/evaluation scripts (`scripts/evaluate_from_pos.py:74`, `scripts/train_from_pos.py:82`) but is **NOT used** in the POS client (`src/infrastructure/pos_client.py`). The POS client only uses the `auth_header` parameter passed to it. If you want to set a default auth token, you would need to modify the code to read `POS_AUTH_TOKEN` in the POS client, which is **NOT currently implemented**.

### Health Check

**NOT IMPLEMENTED** - There is no `/health` endpoint. Verify service is running by calling the main recommendation endpoint.

### Smoke Test 1: Warm User Request

**Command:**
```bash
curl -X GET "http://localhost:8000/recommendations/pos/customers/123?topK=10&candidateLimit=500&inStockOnly=true" \
  -H "Authorization: Bearer <token>"
```

**Expected:**
- `status: "success"`
- `meta.isColdStart: false`
- `meta.isStale: false`
- `meta.userSegment: "warm"`
- `rows.for_you`: Non-empty array (if user has >= 3 purchases)
- `rows.popular`: Non-empty array
- `rows.offers`: Array (may be empty if no offers)

**UNVERIFIED:** This test requires a POS backend running and a user with >= 3 purchases. Cannot verify without running environment.

### Smoke Test 2: Cold User Request (No History)

**Command:**
```bash
curl -X GET "http://localhost:8000/recommendations/pos/customers/999?topK=10&candidateLimit=500&inStockOnly=true" \
  -H "Authorization: Bearer <token>"
```

**Expected (if user has no history fetched from POS):**
- `status: "success"`
- `meta.isColdStart: true`
- `meta.isStale: false`
- `meta.userSegment: "cold-start"`
- `meta.reason: "no_user_history"` (only in this case)
- `rows.for_you`: Empty array `[]`
- `rows.popular`: Non-empty array (trending products)
- `rows.offers`: Empty array `[]`

**UNVERIFIED:** This test requires a POS backend running and a user with no purchase history. Cannot verify without running environment.

### Smoke Test 3: Cold User Request (History < 3)

**Command:**
```bash
curl -X GET "http://localhost:8000/recommendations/pos/customers/888?topK=10&candidateLimit=500&inStockOnly=true" \
  -H "Authorization: Bearer <token>"
```

**Expected (if user has 1-2 purchases):**
- `status: "success"`
- `meta.isColdStart: true`
- `meta.isStale: false`
- `meta.userSegment: "cold-start"`
- `meta.reason`: **NOT present** (only in no-history case)
- `rows.for_you`: **Non-empty array** (trending products, not personalized)
- `rows.popular`: Non-empty array (trending products)
- `rows.offers`: Empty array `[]`

**UNVERIFIED:** This test requires a POS backend running and a user with 1-2 purchases. Cannot verify without running environment.

### Smoke Test 4: Stale User Request

**Command:**
```bash
curl -X GET "http://localhost:8000/recommendations/pos/customers/456?topK=10&candidateLimit=500&inStockOnly=true" \
  -H "Authorization: Bearer <token>"
```

**Expected (if user has >= 3 purchases but last purchase > 90 days ago):**
- `status: "success"`
- `meta.isColdStart: false`
- `meta.isStale: true`
- `meta.userSegment: "stale"`
- `meta.daysSinceLastEvent: > 90`
- `rows.for_you`: **Non-empty array** (trending products, not personalized)
- `rows.popular`: Non-empty array (trending products)
- `rows.offers`: Empty array `[]`

**UNVERIFIED:** This test requires a POS backend running and a user with >= 3 purchases but last purchase > 90 days ago. Cannot verify without running environment.

---

## 8) Integration Checklist (Backend Team)

Use this checklist to verify integration:

- [ ] **Confirm base URL and port**
  - Recommender service: `http://localhost:8000` (or configured host/port)
  - POS backend: `http://localhost:8081` (or configured `POS_BASE_URL`)

- [ ] **Confirm endpoint path and query params**
  - Endpoint: `GET /recommendations/pos/customers/{customerId}`
  - Query params: `topK`, `candidateLimit`, `inStockOnly`
  - Path param: `customerId` (integer)

- [ ] **Confirm JSON keys and DTO mapping**
  - Response has: `status`, `user_id`, `rows`, `meta` (all snake_case for top-level, camelCase for meta)
  - `rows` has: `for_you`, `popular`, `offers` (all snake_case)
  - Each row item has: `productId`, `name`, `categoryName`, `score`, `hasOffer`, `offer`
  - `offers` items also have: `baseScore`, `offerBoost`
  - `meta` fields are camelCase: `topK`, `candidateLimit`, `numForYou`, etc.

- [ ] **Confirm POS endpoints used by recommender**
  - `GET /api/reco/users/{customer_id}/history?limit=20`
  - `GET /api/reco/products/candidates?limit=500&inStockOnly=true` (note: `inStockOnly` is lowercase string "true"/"false")
  - `GET /api/reco/trending?days=30&limit=500` (note: limit is `candidateLimit`, not default 20)
  - `POST /api/reco/offers/active-by-products` (with JSON array body)
  - `GET /api/reco/offers/active-products?limit=100&offset=0`

- [ ] **Confirm auth header forwarding (if needed)**
  - Recommender accepts `Authorization` header
  - Recommender forwards `Authorization` header to POS endpoints
  - POS backend validates auth header (if required)

- [ ] **Run smoke tests and verify rows returned**
  - Warm user: `for_you` has personalized recommendations
  - Cold user (no history): `for_you` is empty, `popular` has trending, `meta.reason` is present
  - Cold user (history < 3): `for_you` has trending (not personalized), `popular` has trending, `meta.reason` is NOT present
  - Stale user: `for_you` has trending (not personalized), `popular` has trending
  - All responses have correct JSON structure

---

## Appendix: Code References

### Main Files

- **API Route:** `src/presentation/api/routes/pos_recommend.py`
- **Use Case:** `src/application/recommendation/pos_use_case.py`
- **POS Client:** `src/infrastructure/pos_client.py`
- **Scoring:** `src/ml/scoring.py`
- **Config:** `src/ml/config.py`, `src/config/settings.py`
- **Server:** `scripts/main_api.py`

### Key Functions

- `get_pos_recommendations_endpoint()`: API endpoint handler (`pos_recommend.py:6`)
- `get_pos_recommendations()`: Main recommendation logic (`pos_use_case.py:227`)
- `recommend_for_user()`: Phase-1 scoring (`scoring.py:383`)
- `fetch_user_history()`: POS history fetch (`pos_client.py:19`)
- `fetch_candidates()`: POS candidates fetch (`pos_client.py:46`)
- `fetch_trending()`: POS trending fetch (`pos_client.py:73`)
- `fetch_active_offers_by_products()`: POS offers fetch (`pos_client.py:100`)
- `fetch_active_offers_products()`: POS additional offers fetch (`pos_client.py:126`)

---

## Corrections Made During Verification

1. **Stale user behavior:** Corrected - stale users get trending in `for_you`, not empty
2. **Cold-start behavior:** Clarified - two cases: (a) no history → empty `for_you` with `reason` field, (b) history < 3 → trending in `for_you` without `reason` field
3. **Response field naming:** Verified - snake_case for top-level and rows, camelCase for meta
4. **POS_AUTH_TOKEN:** Marked as UNVERIFIED - not used in POS client, only in training scripts
5. **Trending limit:** Corrected - use case passes `candidate_limit` to trending fetch, not default 20
6. **inStockOnly parameter:** Verified - converted to lowercase string "true"/"false" in POS client

---

**Document Version:** 2.0  
**Last Updated:** Verified against codebase as of final commit  
**Verification Status:** All technical details verified from actual implementation. Smoke tests marked UNVERIFIED as they require running environment.
