# Integration Status with POS Backend

## 1) Overview

This Recommendation Service provides personalized product recommendations to the POS Backend. It returns three rows of recommendations: `for_you` (personalized), `popular` (trending), and `offers` (products with active offers). The service uses a deep learning model trained on purchase history and falls back to trending products for cold-start or stale users.

## 2) Base URL / Ports / Environments

**Local Run:**
```bash
python -m scripts.main_api
```
- **Default Host:** `127.0.0.1`
- **Default Port:** `8000`
- **Base URL:** `http://127.0.0.1:8000`

**Environment Variables:**
- `POS_BASE_URL` (default: `http://localhost:8081`) - POS Backend base URL that this service calls
- `MIN_HISTORY_FOR_PERSONALIZATION` (default: `3`) - Minimum purchase history for personalized recommendations
- `STALE_DAYS` (default: `90`) - Days since last purchase to mark user as stale
- `MIN_OFFERS_K` (default: `5`) - Minimum offers to return in offers row
- `RECENCY_TAU_DAYS` (default: `45.0`) - Recency weighting parameter
- `CATEGORY_AFFINITY_BETA` (default: `0.10`) - Category affinity boost weight

**Production/Staging:** NOT FOUND - Deployment configuration not present in codebase.

## 3) Authentication & Security (CURRENT)

**Current Implementation:**
- **JWT/API Keys:** NOT IMPLEMENTED - No token verification in code
- **Required Headers:** NONE - No authentication required by this service
- **Authorization Header:** OPTIONAL - If provided, forwarded to POS Backend endpoints (for POS Backend's own auth)
- **Customer ID Validation:** Only validates `customerId > 0` (positive integer check)
- **Rate Limiting:** NOT IMPLEMENTED
- **IP Whitelisting:** NOT IMPLEMENTED

**Security Note:** This service trusts the `customerId` provided by the caller. POS Backend MUST derive `customerId` from authenticated user context and call this service server-to-server.

## 4) Public API Endpoints used by POS Backend

| Method | Path | Purpose | Required Headers/Auth | Request Params/Body | Response Shape (brief) |
|--------|------|---------|----------------------|---------------------|------------------------|
| GET | `/recommendations/pos/customers/{customerId}` | Get personalized recommendations for a customer | Optional: `Authorization` (forwarded to POS Backend) | Query: `topK` (int, default: 10), `candidateLimit` (int, default: 500), `inStockOnly` (bool, default: true)<br>Path: `customerId` (int, required, must be > 0) | JSON: `{status, user_id, rows: {for_you, popular, offers}, meta}` |

**Defined in:** `src/presentation/api/routes/pos_recommend.py:6`

**Note:** Only one public endpoint exists. No health check or status endpoints found in codebase.

## 5) Data Contract (DTO / Schema)

### Main Response Fields

**Top-Level (snake_case):**
- `status` (string): `"success"` or `"error"`
- `user_id` (integer): Customer ID
- `rows` (object): Three recommendation rows
- `meta` (object): Metadata about the response

**Rows Object:**
- `for_you` (array): Personalized recommendations (empty for cold-start with no history, trending for cold-start with <3 purchases or stale users)
- `popular` (array): Non-personalized trending products
- `offers` (array): Products with active offers (reranked by offer strength)

**Row Item Fields (camelCase):**
- `productId` (integer): Product identifier
- `name` (string): Product name (empty string if missing)
- `categoryName` (string): Product category (empty string if missing)
- `score` (float): Recommendation score
- `hasOffer` (boolean): Whether product has an active offer
- `offer` (object | null): Offer details object or null

**Offers Row Items (additional fields):**
- `baseScore` (float): Original score before offer boost
- `offerBoost` (float): Offer boost multiplier (0.0 to 0.15)

**Meta Fields (camelCase):**
- `topK` (integer): Requested number of recommendations per row
- `candidateLimit` (integer): Maximum candidates considered
- `numForYou` (integer): Number of items in for_you row
- `numPopular` (integer): Number of items in popular row
- `numOffers` (integer): Number of items in offers row
- `minHistoryForPersonalization` (integer): Threshold for personalization (default: 3)
- `staleDays` (integer): Stale user threshold in days (default: 90)
- `isColdStart` (boolean): Whether user is cold-start
- `isStale` (boolean): Whether user is stale
- `userSegment` (string): `"cold-start"`, `"stale"`, or `"warm"`
- `daysSinceLastEvent` (integer | null): Days since last purchase (null if unavailable)
- `recencyTauDays` (float): Recency weighting parameter
- `categoryAffinityBeta` (float): Category affinity boost weight
- `popularityBlendDisabled` (boolean): Always `true` (hybrid blending disabled)
- `minOffersK` (integer): Minimum offers target
- `reason` (string, optional): Only present when `for_you` is empty due to no history - value: `"no_user_history"`

### Example JSON Response (Warm User)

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
    "numForYou": 1,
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

**Defined in:** `src/application/recommendation/pos_use_case.py:629-654` (main response), `268-288` (early return for no history)

## 6) Integration Expectations from Backend

**Required:**
- `customerId` (path parameter, integer, must be > 0)

**Optional Query Parameters:**
- `topK` (integer, default: 10, must be > 0): Number of recommendations per row
- `candidateLimit` (integer, default: 500, must be > 0): Maximum candidates to consider
- `inStockOnly` (boolean, default: true): Filter to in-stock products only

**Optional Headers:**
- `Authorization` (string): Forwarded to POS Backend endpoints (not validated by this service)

**Constraints:**
- **Rate Limits:** NOT IMPLEMENTED - No rate limiting in code
- **Pagination:** NOT IMPLEMENTED - Single request returns all recommendations
- **Max topK:** NOT FOUND - No maximum limit enforced in code (only validation: must be > 0)
- **Max candidateLimit:** NOT FOUND - No maximum limit enforced in code (only validation: must be > 0)

**Backend Responsibilities:**
- Extract `customerId` from authenticated user context (DO NOT trust frontend)
- Call this service server-to-server (not exposed to frontend)
- Normalize response format (snake_case → camelCase) before sending to frontend

## 7) Error Handling

### Error Response Format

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
or
```json
{
  "detail": "Internal error"
}
```

**Common Status Codes:**
- `400`: Invalid input (customerId <= 0, topK <= 0, or candidateLimit <= 0)
- `500`: Internal error (no candidates available or other processing failure)

**Defined in:** `src/presentation/api/routes/pos_recommend.py:28-33, 46-47`

**Note:** Error responses use FastAPI's default format (`{"detail": "message"}`). No custom error DTO found.

## 8) Quick Smoke Tests

**Prerequisites:**
- Recommendation service running: `python -m scripts.main_api`
- POS Backend running at `http://localhost:8081` (or set `POS_BASE_URL`)

### Test 1: Basic Request (Warm User)
```bash
curl -X GET "http://127.0.0.1:8000/recommendations/pos/customers/123?topK=10" \
  -H "Authorization: Bearer YOUR_TOKEN"
```

**Expected:** `200 OK` with `status: "success"`, non-empty `rows.for_you` if user has >= 3 purchases

### Test 2: With Query Parameters
```bash
curl -X GET "http://127.0.0.1:8000/recommendations/pos/customers/123?topK=5&candidateLimit=200&inStockOnly=true" \
  -H "Authorization: Bearer YOUR_TOKEN"
```

**Expected:** `200 OK` with `topK: 5` in meta, up to 5 items per row

### Test 3: Cold-Start User (No History)
```bash
curl -X GET "http://127.0.0.1:8000/recommendations/pos/customers/999?topK=10" \
  -H "Authorization: Bearer YOUR_TOKEN"
```

**Expected:** `200 OK` with `rows.for_you: []`, `meta.reason: "no_user_history"`, `meta.isColdStart: true`

### Test 4: Invalid customerId (Error Case)
```bash
curl -X GET "http://127.0.0.1:8000/recommendations/pos/customers/0?topK=10"
```

**Expected:** `400 Bad Request` with `{"detail": "customerId must be positive"}`

### Test 5: Invalid topK (Error Case)
```bash
curl -X GET "http://127.0.0.1:8000/recommendations/pos/customers/123?topK=-1"
```

**Expected:** `400 Bad Request` with `{"detail": "topK must be positive"}`

### Test 6: Without Authorization Header
```bash
curl -X GET "http://127.0.0.1:8000/recommendations/pos/customers/123?topK=10"
```

**Expected:** `200 OK` (service accepts requests without auth header, but POS Backend endpoints may fail if they require auth)

**Note:** These tests assume POS Backend endpoints are accessible. If POS Backend is unavailable, the service may return empty rows or errors depending on which POS endpoint fails.
