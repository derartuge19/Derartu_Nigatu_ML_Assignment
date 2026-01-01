from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel
import joblib
import numpy as np
import os
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="ML Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models at startup
MODELS_PATH = os.path.join(os.path.dirname(__file__), "..", "models")

# Initialize variables
lr_model = None
dt_model = None
scaler = None

try:
    # Check if models directory exists
    if not os.path.exists(MODELS_PATH):
        print(f"[ERROR] Models directory not found at: {MODELS_PATH}")
    else:
        print(f"[INFO] Loading models from: {MODELS_PATH}")
        # List files in models directory
        print(f"[DEBUG] Files in models directory: {os.listdir(MODELS_PATH)}")
        
        # Load models with full path
        lr_model = joblib.load(os.path.join(MODELS_PATH, "logistic_regression.joblib"))
        dt_model = joblib.load(os.path.join(MODELS_PATH, "decision_tree.joblib"))
        scaler = joblib.load(os.path.join(MODELS_PATH, "scaler.joblib"))
        
        print("[SUCCESS] All models and scaler loaded successfully")
except Exception as e:
    print(f"[ERROR] Failed to load models: {str(e)}")
    print(f"[DEBUG] Current working directory: {os.getcwd()}")
    print(f"[DEBUG] Models path: {MODELS_PATH}")
    print(f"[DEBUG] Directory exists: {os.path.exists(MODELS_PATH)}")

class PredictionInput(BaseModel):
    features: list[float]
    model_type: str  # "logistic" or "decision_tree"

@app.post("/predict")
async def predict(input_data: PredictionInput):
    # Check if models are loaded
    if lr_model is None or dt_model is None or scaler is None:
        raise HTTPException(
            status_code=500,
            detail="Models not loaded. Please check the server logs for errors during startup."
        )
    
    if input_data.model_type not in ["logistic", "decision_tree"]:
        raise HTTPException(status_code=400, detail="Invalid model type. Use 'logistic' or 'decision_tree'")
    
    if not input_data.features:
        raise HTTPException(status_code=400, detail="No features provided")
    
    try:
        # Preprocess features
        features = np.array(input_data.features).reshape(1, -1)
        
        # Scale features
        try:
            features_scaled = scaler.transform(features)
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Error scaling features: {str(e)}"
            )
        
        # Select model
        model = lr_model if input_data.model_type == "logistic" else dt_model
        
        # Make prediction
        try:
            prediction = int(model.predict(features_scaled)[0])
            probability = model.predict_proba(features_scaled).tolist()[0]
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Error making prediction: {str(e)}"
            )
        
        return {
            "prediction": prediction,
            "probabilities": probability,
            "model_used": input_data.model_type,
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.options("/predict")
async def predict_preflight():
    return Response(status_code=204)

@app.get("/health")
def health_check():
    return {"status": "healthy"}
