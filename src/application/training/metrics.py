"""
Additional evaluation metrics: Recall@K and NDCG@K.
"""
import numpy as np
from typing import List

def recall_at_k(ranks: List[int], k: int) -> float:
    """
    Compute Recall@K: fraction of relevant items in top K.
    
    Args:
        ranks: List of ranks (1-indexed, where 1 is best)
        k: Top K to consider
        
    Returns:
        Recall@K value [0, 1]
    """
    if not ranks:
        return 0.0
    # Count how many relevant items (rank <= k)
    hits = sum(1 for rank in ranks if rank <= k)
    return hits / len(ranks)

def ndcg_at_k(ranks: List[int], k: int) -> float:
    """
    Compute NDCG@K: Normalized Discounted Cumulative Gain at K.
    
    Args:
        ranks: List of ranks (1-indexed, where 1 is best)
        k: Top K to consider
        
    Returns:
        NDCG@K value [0, 1]
    """
    if not ranks:
        return 0.0
    
    # For binary relevance, DCG@K = sum(1 / log2(rank + 1)) for ranks <= k
    dcg = 0.0
    for rank in ranks:
        if rank <= k:
            dcg += 1.0 / np.log2(rank + 1)
    
    # Ideal DCG: all relevant items at positions 1, 2, ..., min(k, num_relevant)
    num_relevant = len(ranks)
    ideal_dcg = sum(1.0 / np.log2(i + 2) for i in range(min(k, num_relevant)))
    
    if ideal_dcg == 0:
        return 0.0
    
    return dcg / ideal_dcg

