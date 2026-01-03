from threading import RLock

api_data = {
    "behaviors": [],
    "products": {},
    "users": {},
}

api_lock = RLock()
