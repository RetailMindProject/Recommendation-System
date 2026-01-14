# Backend Quick Integration Guide - Recommendation System

## Flow
```
Frontend → POS Backend → Recommendation Service → POS Backend → Frontend
```

---

## 1. POS Backend Must Expose (Recommendation Service Calls These)

### Required Endpoints:

**1. GET `/api/reco/users/{customerId}/history`**
- **Query:** `?limit=20`
- **Response:** `[{productId: int, eventTime: string}]`
- **Auth:** Forward `Authorization` header if provided
- **Timeout:** 10 seconds per call

**2. GET `/api/reco/products/candidates`**
- **Query:** `?limit=500&inStockOnly=true`
- **Response:** `[{productId: int, name: string, categoryName: string, currentPrice: number, totalQty: int, ...}]`
- **Auth:** Forward `Authorization` header if provided
- **Timeout:** 10 seconds per call

**3. GET `/api/reco/trending`**
- **Query:** `?days=30&limit=20`
- **Response:** `[{productId: int, name: string, categoryName: string, score: number}]`
- **Auth:** Forward `Authorization` header if provided
- **Timeout:** 10 seconds per call

**4. POST `/api/reco/offers/active-by-products`**
- **Body:** `[productId1, productId2, ...]` (array of integers)
- **Headers:** `Content-Type: application/json`
- **Response:** `[{productId: int, offer: {discountPercent?: number, offerStrength?: number, ...}}]`
- **Auth:** Forward `Authorization` header if provided
- **Timeout:** 10 seconds per call

**Error Handling:** Return empty array `[]` on error (service handles gracefully.

---

## 2. POS Backend Must Call (Recommendation Service)

### Endpoint:
**GET `{RECOMMENDATION_SERVICE_URL}/recommendations/pos/customers/{customerId}`**

**Query Params:**
- `topK=10` (default, must be > 0)
- `candidateLimit=500` (default, must be > 0)
- `inStockOnly=true` (default)

**Headers:**
- `Authorization: Bearer <token>` (forward from frontend request)

**Response (Raw from Recommendation Service):**
```json
{
  "status": "success",
  "user_id": 123,
  "rows": {
    "for_you": [{productId, name, categoryName, score, hasOffer, offer}],
    "popular": [{productId, name, categoryName, score, hasOffer, offer}],
    "offers": [{productId, name, categoryName, score, baseScore, offerBoost, hasOffer, offer}]
  },
  "meta": {topK, candidateLimit, numForYou, numPopular, numOffers, isColdStart, isStale, userSegment, ...}
}
```

**Note:** Response uses **mixed naming** (snake_case for top-level/rows, camelCase for fields). Backend MUST normalize to camelCase before sending to frontend.

---

## 3. Configuration

**POS Backend Environment Variable:**
- `RECOMMENDATION_SERVICE_URL` (e.g., `http://localhost:8000` or production URL)

**Recommendation Service Environment Variable:**
- `POS_BASE_URL` (default: `http://localhost:8081`) - Must point to your POS Backend

---

## 4. Integration Steps

### Step 1: Create Gateway Endpoint in POS Backend

**Endpoint:** `GET /api/recommendations/customers/me` (or `/api/recommendations/{customerId}`)

**Implementation:**
1. Extract `customerId` from authenticated user context (DO NOT trust frontend)
2. Forward `Authorization` header from frontend request
3. Call: `GET {RECOMMENDATION_SERVICE_URL}/recommendations/pos/customers/{customerId}?topK=10`
4. **Normalize response** (convert snake_case to camelCase):
   - `user_id` → `userId`
   - `for_you` → `forYou`
   - Keep `popular` and `offers` as-is (already camelCase-friendly)
   - Keep all item fields as-is (already camelCase)
5. Return normalized response to frontend

**Example Normalization:**
```python
# Raw response from Recommendation Service
raw_response = {
    "status": "success",
    "user_id": 123,
    "rows": {
        "for_you": [...],
        "popular": [...],
        "offers": [...]
    },
    "meta": {...}
}

# Normalized for frontend
normalized = {
    "status": raw_response["status"],
    "userId": raw_response["user_id"],  # snake_case → camelCase
    "rows": {
        "forYou": raw_response["rows"]["for_you"],  # snake_case → camelCase
        "popular": raw_response["rows"]["popular"],
        "offers": raw_response["rows"]["offers"]
    },
    "meta": raw_response["meta"]  # Already camelCase
}
```

### Step 2: Implement 4 POS Endpoints Above

- Recommendation service will call these sequentially
- Each call has 10-second timeout
- Return empty array `[]` on error (service handles gracefully)
- All endpoints must accept and forward `Authorization` header

### Step 3: Error Handling

- **If recommendation service returns 500:** Return fallback (trending products) or error to frontend
- **If recommendation service times out (>30s):** Return fallback or error
- **If any POS endpoint fails:** Return empty array `[]` (service will handle gracefully)

### Step 4: Security

- **MUST:** Derive `customerId` from authenticated user context
- **MUST:** Do NOT allow frontend to supply/override `customerId`
- **MUST:** Call recommendation service server-to-server (not exposed to frontend)
- **MUST:** Forward `Authorization` header to recommendation service

---

## 5. Quick Test

```bash
# 1. Start Recommendation Service
python -m scripts.main_api  # Runs on http://localhost:8000

# 2. Test from POS Backend (or curl)
curl -X GET "http://localhost:8000/recommendations/pos/customers/123?topK=10" \
  -H "Authorization: Bearer YOUR_TOKEN"

# 3. Verify POS endpoints are accessible
curl "http://localhost:8081/api/reco/users/123/history?limit=20" \
  -H "Authorization: Bearer YOUR_TOKEN"

curl "http://localhost:8081/api/reco/products/candidates?limit=500&inStockOnly=true" \
  -H "Authorization: Bearer YOUR_TOKEN"

curl "http://localhost:8081/api/reco/trending?days=30&limit=20" \
  -H "Authorization: Bearer YOUR_TOKEN"

curl -X POST "http://localhost:8081/api/reco/offers/active-by-products" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -d "[456, 789]"
```

---

## 6. Response Field Mapping (Critical)

**Recommendation Service Response Uses Mixed Naming:**
- Top-level: `snake_case` (`user_id`, `rows`, `meta`)
- Row names: `snake_case` (`for_you`, `popular`, `offers`)
- Item fields: `camelCase` (`productId`, `categoryName`, `hasOffer`)
- Meta fields: `camelCase` (`topK`, `numForYou`, etc.)

**Backend MUST Normalize:**
- `user_id` → `userId`
- `for_you` → `forYou`
- Keep everything else as-is

**Frontend Expects (from Frontend Integration Guide):**
```json
{
  "status": "success",
  "userId": 123,
  "rows": {
    "forYou": [...],
    "popular": [...],
    "offers": [...]
  },
  "meta": {...}
}
```

---

## 7. Performance Notes

- **Request Timeout:** Set to 30-60 seconds (service makes 4 sequential POS calls, each with 10s timeout)
- **Rate Limiting:** Implement in POS Backend (recommendation service has none)
  - Per customer: 60 req/min recommended
  - Per IP: 300 req/min recommended

---

## 8. Files Reference

- **Recommendation Endpoint:** `src/presentation/api/routes/pos_recommend.py:6`
- **POS Client (outbound calls):** `src/infrastructure/pos_client.py`
- **Business Logic:** `src/application/recommendation/pos_use_case.py`
- **Full Integration Guide:** `docs/BACKEND_INTEGRATION_GUIDE_FOR_RECOMMENDATION.md`

---

## Summary Checklist

- [ ] Expose 4 POS endpoints (history, candidates, trending, offers)
- [ ] Create gateway endpoint `/api/recommendations/customers/me`
- [ ] Extract `customerId` from auth context (never trust frontend)
- [ ] Forward `Authorization` header to recommendation service
- [ ] Normalize response (snake_case → camelCase) before sending to frontend
- [ ] Handle errors gracefully (fallback to trending or error response)
- [ ] Set timeouts appropriately (30-60s for gateway, 10s for POS endpoints)
- [ ] Implement rate limiting
- [ ] Test all endpoints with curl/Postman

---

**That's it!** Your POS Backend needs to:
1. Expose 4 endpoints (history, candidates, trending, offers)
2. Call 1 endpoint (recommendations)
3. Normalize response format (snake_case → camelCase)
4. Map response to frontend format
