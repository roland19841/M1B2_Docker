from fastapi import APIRouter, HTTPException
from loguru import logger
import joblib
import numpy as np
import pandas as pd
from .schemas import PredictionInput, PredictionOutput

router = APIRouter()

# ============================
# 1. Load preprocessor + model
# ============================
try:
    logger.info("🔄 Loading preprocessor & model...")
    preprocessor = joblib.load("models/preprocessor.pkl")
    model = joblib.load("models/model_NEW.pkl")
    logger.info("✅ Model and preprocessor successfully loaded")
except Exception as e:
    logger.error(f"❌ Failed to load model or preprocessor: {e}")
    raise e


# ============================
# 2. HEALTH CHECK
# ============================
@router.get("/health")
def health():
    logger.info("Health check called")
    return {"status": "ok", "message": "API is running"}


# ============================
# 3. PREDICT ENDPOINT
# ============================
@router.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    logger.info(f"🎯 Prediction request received: {input_data}")

    try:
        # Convert input into DataFrame
        df = pd.DataFrame([input_data.dict(by_alias=True)])

        logger.info(f"📦 Input DataFrame for preprocessing:\n{df}")

        # Apply preprocessing
        X = preprocessor.transform(df)

        # Predict
        pred = model.predict(X)[0]
        pred_float = float(pred)

        logger.info(f"✅ Prediction computed: {pred_float}")

        return PredictionOutput(montant_pret=pred_float)

    except Exception as e:
        logger.error(f"❌ Error during prediction: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================
# 4. RETRAIN ENDPOINT (Stub)
# ============================
@router.post("/retrain")
def retrain():
    logger.warning("⚠️ Retrain requested (not implemented yet)")
    return {
        "status": "not_implemented",
        "message": "Retraining endpoint will be implemented later."
    }
