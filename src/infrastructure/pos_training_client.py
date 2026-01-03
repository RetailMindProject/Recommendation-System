import requests
from typing import List, Dict, Any
from src.config.settings import POS_BASE_URL

class POSTrainingClient:
    """Client for POS training data endpoints with pagination support."""
    
    def __init__(self, base_url: str = None, timeout: int = 30):
        self.base_url = base_url or POS_BASE_URL
        self.timeout = timeout
    
    def _get_headers(self, auth_header: str | None = None) -> Dict[str, str]:
        """Build request headers with optional Authorization header."""
        headers = {}
        if auth_header:
            headers["Authorization"] = auth_header
        return headers
    
    def _format_error(self, status_code: int, url: str, content_type: str | None, response_text: str) -> str:
        """Format error message with response details."""
        preview = response_text[:300] if response_text else "(empty response)"
        content_type_str = content_type or "unknown"
        return f"HTTP {status_code} from {url} (Content-Type: {content_type_str}): {preview}"
    
    def fetch_all_purchase_events(self, auth_header: str | None = None, max_events: int | None = None) -> List[Dict[str, Any]]:
        """
        Fetch purchase events from POS with pagination.
        
        Args:
            auth_header: Optional Authorization header value to forward to POS backend
            max_events: Optional maximum number of events to fetch (stops early if reached)
        
        Returns:
            List of dicts with keys: userId, productId, eventTime
        """
        all_events = []
        offset = 0
        limit = 1000  # Fetch in batches
        headers = self._get_headers(auth_header)
        max_iterations = 10000  # Safety limit: prevent infinite loops
        iteration = 0
        previous_count = 0
        
        while True:
            iteration += 1
            if iteration > max_iterations:
                raise RuntimeError(
                    f"Infinite loop detected in fetch_all_purchase_events: "
                    f"reached {max_iterations} iterations. "
                    f"Total events fetched: {len(all_events)}. "
                    f"Last offset: {offset}. "
                    f"POS backend may not be handling pagination correctly."
                )
            
            try:
                url = f"{self.base_url}/api/reco/training/purchase-events"
                params = {"limit": limit, "offset": offset}
                response = requests.get(url, params=params, headers=headers, timeout=self.timeout)
                
                status_code = response.status_code
                content_type = response.headers.get("Content-Type")
                
                # Handle 204 No Content
                if status_code == 204:
                    break
                
                # Handle non-200 status codes
                if status_code != 200:
                    raise RuntimeError(self._format_error(status_code, url, content_type, response.text))
                
                # Parse JSON
                try:
                    data = response.json()
                except (ValueError, requests.exceptions.JSONDecodeError) as e:
                    raise RuntimeError(self._format_error(status_code, url, content_type, response.text))
                
                if not isinstance(data, list):
                    raise ValueError(f"Expected list, got {type(data)}")
                
                if not data:  # No more data
                    break
                
                # Check if we're getting duplicate data (same count as before)
                # This happens if the API ignores offset parameter
                current_count = len(all_events)
                if current_count == previous_count and len(data) > 0:
                    # We got data but count didn't increase - likely duplicates or API issue
                    # Check if first item is duplicate
                    if all_events and data and len(data) > 0:
                        first_new_item = data[0]
                        # Check if this item already exists in all_events
                        if any(
                            e.get("userId") == first_new_item.get("userId") and
                            e.get("productId") == first_new_item.get("productId") and
                            e.get("eventTime") == first_new_item.get("eventTime")
                            for e in all_events[-limit:]  # Check last batch
                        ):
                            # Duplicate detected - break to prevent infinite loop
                            print(f"Warning: Duplicate data detected at offset {offset}. Stopping pagination.")
                            break
                
                previous_count = len(all_events)
                
                # Apply max_events limit if specified
                if max_events is not None:
                    remaining = max_events - len(all_events)
                    if remaining <= 0:
                        break
                    data = data[:remaining]
                
                all_events.extend(data)
                
                # Check if we've reached max_events
                if max_events is not None and len(all_events) >= max_events:
                    break
                
                offset += limit
                
                # If we got fewer than limit, we've reached the end
                if len(data) < limit:
                    break
                    
            except RuntimeError:
                raise
            except requests.RequestException as e:
                raise RuntimeError(f"Failed to fetch purchase events from POS: {e}")
            except (ValueError, KeyError) as e:
                raise RuntimeError(f"Invalid response format from purchase-events endpoint: {e}")
        
        return all_events
    
    def fetch_all_product_catalog(self, auth_header: str | None = None) -> List[Dict[str, Any]]:
        """
        Fetch all products from catalog with pagination.
        
        Args:
            auth_header: Optional Authorization header value to forward to POS backend
        
        Returns:
            List of dicts with keys: productId, name, categoryName, currentPrice, totalQty
        """
        all_products = []
        offset = 0
        limit = 1000  # Fetch in batches
        headers = self._get_headers(auth_header)
        max_iterations = 10000  # Safety limit: prevent infinite loops
        iteration = 0
        previous_count = 0
        
        while True:
            iteration += 1
            if iteration > max_iterations:
                raise RuntimeError(
                    f"Infinite loop detected in fetch_all_product_catalog: "
                    f"reached {max_iterations} iterations. "
                    f"Total products fetched: {len(all_products)}. "
                    f"Last offset: {offset}. "
                    f"POS backend may not be handling pagination correctly."
                )
            
            try:
                url = f"{self.base_url}/api/reco/training/product-catalog"
                params = {"limit": limit, "offset": offset}
                response = requests.get(url, params=params, headers=headers, timeout=self.timeout)
                
                status_code = response.status_code
                content_type = response.headers.get("Content-Type")
                
                # Handle 204 No Content
                if status_code == 204:
                    break
                
                # Handle non-200 status codes
                if status_code != 200:
                    raise RuntimeError(self._format_error(status_code, url, content_type, response.text))
                
                # Parse JSON
                try:
                    data = response.json()
                except (ValueError, requests.exceptions.JSONDecodeError) as e:
                    raise RuntimeError(self._format_error(status_code, url, content_type, response.text))
                
                if not isinstance(data, list):
                    raise ValueError(f"Expected list, got {type(data)}")
                
                if not data:  # No more data
                    break
                
                # Check if we're getting duplicate data (same count as before)
                current_count = len(all_products)
                if current_count == previous_count and len(data) > 0:
                    # Check if first item is duplicate
                    if all_products and data and len(data) > 0:
                        first_new_item = data[0]
                        if any(
                            p.get("productId") == first_new_item.get("productId")
                            for p in all_products[-limit:]  # Check last batch
                        ):
                            # Duplicate detected - break to prevent infinite loop
                            print(f"Warning: Duplicate data detected at offset {offset}. Stopping pagination.")
                            break
                
                previous_count = len(all_products)
                
                all_products.extend(data)
                offset += limit
                
                # If we got fewer than limit, we've reached the end
                if len(data) < limit:
                    break
                    
            except RuntimeError:
                raise
            except requests.RequestException as e:
                raise RuntimeError(f"Failed to fetch product catalog from POS: {e}")
            except (ValueError, KeyError) as e:
                raise RuntimeError(f"Invalid response format from product-catalog endpoint: {e}")
        
        return all_products
    
    def fetch_all_customers(self, auth_header: str | None = None) -> List[Dict[str, Any]]:
        """
        Fetch all customers with pagination.
        
        Args:
            auth_header: Optional Authorization header value to forward to POS backend
        
        Returns:
            List of dicts with keys: userId, gender (may be null)
        """
        all_customers = []
        offset = 0
        limit = 1000  # Fetch in batches
        headers = self._get_headers(auth_header)
        max_iterations = 10000  # Safety limit: prevent infinite loops
        iteration = 0
        previous_count = 0
        
        while True:
            iteration += 1
            if iteration > max_iterations:
                raise RuntimeError(
                    f"Infinite loop detected in fetch_all_customers: "
                    f"reached {max_iterations} iterations. "
                    f"Total customers fetched: {len(all_customers)}. "
                    f"Last offset: {offset}. "
                    f"POS backend may not be handling pagination correctly."
                )
            
            try:
                url = f"{self.base_url}/api/reco/training/customers"
                params = {"limit": limit, "offset": offset}
                response = requests.get(url, params=params, headers=headers, timeout=self.timeout)
                
                status_code = response.status_code
                content_type = response.headers.get("Content-Type")
                
                # Handle 204 No Content
                if status_code == 204:
                    break
                
                # Handle non-200 status codes
                if status_code != 200:
                    raise RuntimeError(self._format_error(status_code, url, content_type, response.text))
                
                # Parse JSON
                try:
                    data = response.json()
                except (ValueError, requests.exceptions.JSONDecodeError) as e:
                    raise RuntimeError(self._format_error(status_code, url, content_type, response.text))
                
                if not isinstance(data, list):
                    raise ValueError(f"Expected list, got {type(data)}")
                
                if not data:  # No more data
                    break
                
                # Check if we're getting duplicate data (same count as before)
                current_count = len(all_customers)
                if current_count == previous_count and len(data) > 0:
                    # Check if first item is duplicate
                    if all_customers and data and len(data) > 0:
                        first_new_item = data[0]
                        if any(
                            c.get("userId") == first_new_item.get("userId")
                            for c in all_customers[-limit:]  # Check last batch
                        ):
                            # Duplicate detected - break to prevent infinite loop
                            print(f"Warning: Duplicate data detected at offset {offset}. Stopping pagination.")
                            break
                
                previous_count = len(all_customers)
                
                all_customers.extend(data)
                offset += limit
                
                # If we got fewer than limit, we've reached the end
                if len(data) < limit:
                    break
                    
            except RuntimeError:
                raise
            except requests.RequestException as e:
                raise RuntimeError(f"Failed to fetch customers from POS: {e}")
            except (ValueError, KeyError) as e:
                raise RuntimeError(f"Invalid response format from customers endpoint: {e}")
        
        return all_customers

