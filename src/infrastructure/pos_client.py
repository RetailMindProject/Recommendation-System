import requests
from typing import List, Dict, Any, Optional
from src.config.settings import POS_BASE_URL

class POSClient:
    """Client for POS backend endpoints."""
    
    def __init__(self, base_url: Optional[str] = None, timeout: int = 10):
        self.base_url = base_url or POS_BASE_URL
        self.timeout = timeout
    
    def _get_headers(self, auth_header: str | None = None) -> Dict[str, str]:
        """Build request headers with optional Authorization header."""
        headers = {}
        if auth_header:
            headers["Authorization"] = auth_header
        return headers
    
    def fetch_user_history(self, customer_id: int, limit: int = 20, auth_header: str | None = None) -> List[Dict[str, Any]]:
        """
        Fetch user purchase history from POS.
        
        Args:
            customer_id: Customer ID
            limit: Maximum number of history items to return
            auth_header: Optional Authorization header value to forward to POS backend
            
        Returns:
            List of dicts with keys: productId, eventTime
            Returns empty list on failure.
        """
        try:
            url = f"{self.base_url}/api/reco/users/{customer_id}/history"
            params = {"limit": limit}
            headers = self._get_headers(auth_header)
            response = requests.get(url, params=params, headers=headers, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            if isinstance(data, list):
                return data
            return []
        except (requests.RequestException, ValueError, KeyError) as e:
            # Log error in production (not implemented here)
            return []
    
    def fetch_candidates(self, limit: int = 500, in_stock_only: bool = True, auth_header: str | None = None) -> List[Dict[str, Any]]:
        """
        Fetch candidate products from POS.
        
        Args:
            limit: Maximum number of products to return
            in_stock_only: Whether to return only in-stock products
            auth_header: Optional Authorization header value to forward to POS backend
            
        Returns:
            List of dicts with keys: productId, sku, name, categoryName, type, currentPrice, totalQty
            Returns empty list on failure.
        """
        try:
            url = f"{self.base_url}/api/reco/products/candidates"
            params = {"limit": limit, "inStockOnly": str(in_stock_only).lower()}
            headers = self._get_headers(auth_header)
            response = requests.get(url, params=params, headers=headers, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            if isinstance(data, list):
                return data
            return []
        except (requests.RequestException, ValueError, KeyError) as e:
            # Log error in production (not implemented here)
            return []
    
    def fetch_trending(self, days: int = 30, limit: int = 20, auth_header: str | None = None) -> List[Dict[str, Any]]:
        """
        Fetch trending products from POS.
        
        Args:
            days: Number of days to look back for trending calculation
            limit: Maximum number of trending products to return
            auth_header: Optional Authorization header value to forward to POS backend
            
        Returns:
            List of dicts with keys: productId, name, categoryName, score
            Returns empty list on failure.
        """
        try:
            url = f"{self.base_url}/api/reco/trending"
            params = {"days": days, "limit": limit}
            headers = self._get_headers(auth_header)
            response = requests.get(url, params=params, headers=headers, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            if isinstance(data, list):
                return data
            return []
        except (requests.RequestException, ValueError, KeyError) as e:
            # Log error in production (not implemented here)
            return []
    
    def fetch_active_offers_by_products(self, product_ids: List[int], auth_header: str | None = None) -> List[Dict[str, Any]]:
        """
        Fetch active offers for specific products from POS.
        
        Args:
            product_ids: List of product IDs to check for offers
            auth_header: Optional Authorization header value to forward to POS backend
            
        Returns:
            List of dicts with product and offer information
            Returns empty list on failure.
        """
        try:
            url = f"{self.base_url}/api/reco/offers/active-by-products"
            headers = self._get_headers(auth_header)
            headers["Content-Type"] = "application/json"
            response = requests.post(url, json=product_ids, headers=headers, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            if isinstance(data, list):
                return data
            return []
        except (requests.RequestException, ValueError, KeyError) as e:
            # Log error in production (not implemented here)
            return []
    
    def fetch_active_offers_products(self, limit: int = 100, offset: int = 0, auth_header: str | None = None) -> List[Dict[str, Any]]:
        """
        Fetch products with active offers from POS.
        
        Args:
            limit: Maximum number of products to return
            offset: Pagination offset
            auth_header: Optional Authorization header value to forward to POS backend
            
        Returns:
            List of dicts with product and offer information
            Returns empty list on failure.
        """
        try:
            url = f"{self.base_url}/api/reco/offers/active-products"
            params = {"limit": limit, "offset": offset}
            headers = self._get_headers(auth_header)
            response = requests.get(url, params=params, headers=headers, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            if isinstance(data, list):
                return data
            return []
        except (requests.RequestException, ValueError, KeyError) as e:
            # Log error in production (not implemented here)
            return []

