from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse, JSONResponse
from typing import List, Dict
from backend.models.schemas import PredictionRequest, PredictionResponse, FeaturesResponse
from backend.services.model_service import ModelService
from backend.core.config import settings
import os

router = APIRouter()
model_service = ModelService()

@router.get("/features", response_model=FeaturesResponse)
async def get_features():
    """Get the list of features used by the model"""
    try:
        features = model_service.get_features()
        threshold = model_service.get_threshold()
        return FeaturesResponse(features=features, threshold=threshold)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving features: {str(e)}"
        )

@router.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Predict accident severity"""
    try:
        prediction = model_service.predict(request.features)
        return prediction
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction error: {str(e)}"
        )

@router.post("/train")
async def train_model():
    """Train the model (admin endpoint)"""
    try:
        result = model_service.train_model()
        return {"message": "Model trained successfully", "result": result}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Training error: {str(e)}"
        )

@router.get("/model/info")
async def get_model_info():
    """Get information about the current model"""
    try:
        info = model_service.get_model_info()
        return info
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving model info: {str(e)}"
        )
