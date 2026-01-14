import nest_asyncio, uvicorn
import logging
from src.presentation.api.app import app

nest_asyncio.apply()

# Configure logging to show WARNING and ERROR messages
logging.basicConfig(
    level=logging.INFO,  # Show INFO, WARNING, ERROR
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
