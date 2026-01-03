"""
Debug script to diagnose constant score bug.
Run with: python debug_scoring.py
"""
import os
import sys
sys.path.insert(0, '.')

# Enable debug logging
os.environ["DEBUG_SCORING"] = "true"

import logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# This will trigger debug logs when recommend_for_user is called
# You need to call it through the API or use case

print("Debug logging enabled. Set DEBUG_SCORING=true and make an API request.")
print("Or import and call recommend_for_user directly with proper api_data setup.")

