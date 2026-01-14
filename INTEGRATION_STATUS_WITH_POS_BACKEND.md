# Integration Status with POS Backend

## 1) Overview

This Recommendation Service provides personalized product recommendations to POS Backend. It returns three rows: `for_you` (personalized), `popular` (trending), and `offers` (products with active offers). The service uses a deep learning model and falls back to trending products for cold-start or stale users.

**Evidence:** `src/application/recommendation/pos_use_case.py:227-247`

## 2) How to Run Locally

**Command:**
```bash
python -m scripts.main_api
```

**Host/Port:**
- Host: `127.0.0.1`
- Port: `8000`
- Base URL: `http://127.0.0.1:8000`

**Evidence:** `scripts/main_api.py:7`

## 3) Environment Variables

| Variable | Default | Usage | Evidence |
|----------|---------|-------|----------|
| `POS_BASE_URL` | `http://localhost:8081` | Base URL for POS Backend endpoints | `src/config/settings.py:4` |
| `MIN_HISTORY_FOR_PERSONALIZATION` | `3` | Minimum purchases for personalization | `src/ml/config.py:34` |
| `STALE_DAYS` | `90` | Days since last purchase to mark stale | `src/ml/config.py:37` |
| `MIN_OFFERS_K` | `5` | Minimum offers in offers row | `src/ml/config.py:40` |
| `RECENCY_TAU_DAYS` | `45.0` | Recency weighting parameter | `src/application/recommendation/pos_use_case.py:649` |
| `CATEGORY_AFFINITY_BETA` | `0.10` | Category affinity boost weight | `src/application/recommendation/pos_use_case.py:650` |

**Note:** Other env vars exist in `src/ml/config.py` but are not directly used by the API endpoint.

## 4) Security & Auth

**Enforced by this service:**
- NOT FOUND - No authentication, JWT validation, or API key checks in route code

**Forwarded to POS Backend:**
- `Authorization` header (if present) is forwarded to all POS Backend calls
- No validation of the header value by this service

**Evidence:**
- Header reading: `src/presentation/api/routes/pos_recommend.py:36`
- Header forwarding: `src/infrastructure/pos_client.py:12-17`

**Security Note:** This service only validates `customerId > 0`. POS Backend MUST derive `customerId` from authenticated user context.

## 5) Public API Endpoints Exposed to POS Backend

| Method | Path | Query/Body | Response | Evidence |
|--------|------|------------|----------|----------|
| GET | `/recommendations/pos/customers/{customerId}` | Query: `topK` (int, default: 10), `candidateLimit` (int, default: 500), `inStockOnly` (bool, default: true)<br>Path: `customerId` (int, required, must be > 0) | JSON: `{status, user_id, rows: {for_you, popular, offers}, meta}` | `src/presentation/api/routes/pos_recommend.py:6-51` |

**Router prefix:** `/recommendations/pos` (defined in `src/presentation/api/routes/pos_recommend.py:4`)

**App registration:** `src/presentation/api/app.py:5`

## 6) Data Contract

### Top-Level Fields (snake_case)
- `status` (string): `"success"` or `"error"`
- `user_id` (integer): Customer ID
- `rows` (object): Three recommendation rows
- `meta` (object): Metadata

**Evidence:** `src/application/recommendation/pos_use_case.py:629-654`

### Row Names (snake_case)
- `for_you` (array): Personalized recommendations
- `popular` (array): Trending products
- `offers` (array): Products with active offers

**Evidence:** `src/application/recommendation/pos_use_case.py:632-635`

### Row Item Fields (camelCase)
- `productId` (integer)
- `name` (string)
- `categoryName` (string)
- `score` (float)
- `hasOffer` (boolean)
- `offer` (object | null)

**Offers row items also include:**
- `baseScore` (float)
- `offerBoost` (float)

**Evidence:** `src/application/recommendation/pos_use_case.py:205-225` (normalization), `440-447` (for_you items), `500-509` (offers items)

### Meta Fields (camelCase)
- `topK`, `candidateLimit`, `numForYou`, `numPopular`, `numOffers`
- `minHistoryForPersonalization`, `staleDays`, `isColdStart`, `isStale`
- `userSegment`, `daysSinceLastEvent`, `recencyTauDays`, `categoryAffinityBeta`
- `popularityBlendDisabled`, `minOffersK`

**Evidence:** `src/application/recommendation/pos_use_case.py:637-653`

### Mixed Casing
**Top-level and row names:** snake_case (`user_id`, `for_you`, `popular`, `offers`)  
**Item fields and meta fields:** camelCase (`productId`, `categoryName`, `topK`, `numForYou`)

## 7) Dependencies on POS Backend

This service calls the following POS Backend endpoints:

| Method | Path | Headers Forwarded | Evidence |
|--------|------|-------------------|----------|
| GET | `/api/reco/users/{customerId}/history` | `Authorization` (if provided) | `src/infrastructure/pos_client.py:19-44` |
| GET | `/api/reco/products/candidates` | `Authorization` (if provided) | `src/infrastructure/pos_client.py:46-71` |
| GET | `/api/reco/trending` | `Authorization` (if provided) | `src/infrastructure/pos_client.py:73-98` |
| POST | `/api/reco/offers/active-by-products` | `Authorization` (if provided), `Content-Type: application/json` | `src/infrastructure/pos_client.py:100-124` |
| GET | `/api/reco/offers/active-products` | `Authorization` (if provided) | `src/infrastructure/pos_client.py:126-151` |

**Base URL:** From `POS_BASE_URL` env var (default: `http://localhost:8081`)  
**Evidence:** `src/config/settings.py:4`, `src/infrastructure/pos_client.py:3,9`

**Timeout:** 10 seconds per request  
**Evidence:** `src/infrastructure/pos_client.py:8`

## 8) Error Handling

### Error Response Format
FastAPI default format: `{"detail": "message"}`

### Status Codes & Messages

**400 Bad Request:**
- `"customerId must be positive"` - when `customerId <= 0`
- `"topK must be positive"` - when `topK <= 0`
- `"candidateLimit must be positive"` - when `candidateLimit <= 0`

**500 Internal Server Error:**
- `"No candidate products available"` - when `fetch_candidates()` returns empty list
- `"Internal error"` - when `result.status == "error"` (fallback message)

**Evidence:**
- Validation errors: `src/presentation/api/routes/pos_recommend.py:28-33`
- Internal errors: `src/presentation/api/routes/pos_recommend.py:46-47`
- Error response structure: `src/application/recommendation/pos_use_case.py:291-296`

## 9) Smoke Tests

### Test 1: Basic Request
```bash
curl -X GET "http://127.0.0.1:8000/recommendations/pos/customers/123?topK=10"
```

### Test 2: With All Query Parameters
```bash
curl -X GET "http://127.0.0.1:8000/recommendations/pos/customers/123?topK=5&candidateLimit=200&inStockOnly=true"
```

### Test 3: With Authorization Header
```bash
curl -X GET "http://127.0.0.1:8000/recommendations/pos/customers/123?topK=10" \
  -H "Authorization: Bearer YOUR_TOKEN"
```

### Test 4: Invalid customerId (Error)
```bash
curl -X GET "http://127.0.0.1:8000/recommendations/pos/customers/0?topK=10"
```
**Expected:** `400 Bad Request` with `{"detail": "customerId must be positive"}`

### Test 5: Invalid topK (Error)
```bash
curl -X GET "http://127.0.0.1:8000/recommendations/pos/customers/123?topK=-1"
```
**Expected:** `400 Bad Request` with `{"detail": "topK must be positive"}`

**Note:** Tests assume POS Backend is running at `http://localhost:8081` (or `POS_BASE_URL`).

## 10) Proof Appendix

### Files Used
- `src/presentation/api/routes/pos_recommend.py`
- `src/presentation/api/app.py`
- `src/application/recommendation/pos_use_case.py`
- `src/infrastructure/pos_client.py`
- `src/config/settings.py`
- `scripts/main_api.py`
- `src/ml/config.py`

### Code Excerpts

#### Route Path Definition
```python
# src/presentation/api/routes/pos_recommend.py:4-6
router = APIRouter(prefix="/recommendations/pos", tags=["pos-recommendations"])

@router.get("/customers/{customerId}")
```

#### Response Keys Casing (snake_case top-level, camelCase fields)
```python
# src/application/recommendation/pos_use_case.py:629-635
return {
    "status": "success",
    "user_id": customer_id,  # snake_case
    "rows": {
        "for_you": for_you,  # snake_case
        "popular": popular[:top_k],
        "offers": offers_row
    },
    "meta": {
        "topK": top_k,  # camelCase
        "candidateLimit": candidate_limit,  # camelCase
```

#### Authorization Header Forwarding
```python
# src/presentation/api/routes/pos_recommend.py:35-36
# Read Authorization header if present
auth_header = request.headers.get("Authorization")
```

```python
# src/infrastructure/pos_client.py:12-17
def _get_headers(self, auth_header: str | None = None) -> Dict[str, str]:
    """Build request headers with optional Authorization header."""
    headers = {}
    if auth_header:
        headers["Authorization"] = auth_header
    return headers
```

#### Environment Variable Usage for POS_BASE_URL
```python
# src/config/settings.py:4
POS_BASE_URL = os.getenv("POS_BASE_URL", "http://localhost:8081")
```

```python
# src/infrastructure/pos_client.py:3,9
from src.config.settings import POS_BASE_URL

def __init__(self, base_url: Optional[str] = None, timeout: int = 10):
    self.base_url = base_url or POS_BASE_URL
```

#### Error Handling Format
```python
# src/presentation/api/routes/pos_recommend.py:28-29
if customerId <= 0:
    raise HTTPException(status_code=400, detail="customerId must be positive")
```
