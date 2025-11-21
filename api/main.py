from fastapi import FastAPI
from loguru import logger
from api.routers import router

# Ajouter un fichier de logs
logger.add("logs/api.log", rotation="1 MB")

# Instance FastAPI
app = FastAPI(
    title="OPCO Loan Prediction API",
    description="API for predicting loan amounts using the trained model",
    version="1.0.0"
)

# On inclut les routes définies dans routers.py
app.include_router(router)

# Root path
@app.get("/")
def root():
    return {"message": "OPCO ML API is running"}
