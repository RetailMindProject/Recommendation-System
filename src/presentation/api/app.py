from fastapi import FastAPI
from .routes.pos_recommend import router as pos_reco_router

app = FastAPI(title="Reco API")
app.include_router(pos_reco_router)
