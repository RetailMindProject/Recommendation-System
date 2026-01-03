from fastapi import APIRouter, HTTPException, Request
from src.application.recommendation.pos_use_case import get_pos_recommendations

router = APIRouter(prefix="/recommendations/pos", tags=["pos-recommendations"])

@router.get("/customers/{customerId}")
async def get_pos_recommendations_endpoint(
    customerId: int,
    request: Request,
    topK: int = 10,
    candidateLimit: int = 500,
    inStockOnly: bool = True
):
    """
    Get recommendations for a customer using POS backend.
    
    Args:
        customerId: Customer ID
        topK: Number of recommendations to return (default: 10)
        candidateLimit: Maximum number of candidates to consider (default: 500)
        inStockOnly: Whether to fetch only in-stock products (default: true)
        request: FastAPI request object for accessing headers
        
    Returns:
        JSON response with recommendations.
    """
    # Input validation
    if customerId <= 0:
        raise HTTPException(status_code=400, detail="customerId must be positive")
    if topK <= 0:
        raise HTTPException(status_code=400, detail="topK must be positive")
    if candidateLimit <= 0:
        raise HTTPException(status_code=400, detail="candidateLimit must be positive")
    
    # Read Authorization header if present
    auth_header = request.headers.get("Authorization")
    
    result = get_pos_recommendations(
        customer_id=customerId,
        top_k=topK,
        candidate_limit=candidateLimit,
        in_stock_only=inStockOnly,
        auth_header=auth_header
    )
    
    if result.get("status") == "error":
        raise HTTPException(status_code=500, detail=result.get("message", "Internal error"))
    
    # Ensure response matches expected format (status, user_id, rows, meta)
    # Return unified response format
    return result

