from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class PredictionRequest(BaseModel):
    features: Dict[str, Any] = Field(..., description="Feature values for prediction")
    
    class Config:
        json_schema_extra = {
            "example": {
                "features": {
                    "luminosity": 1,
                    "weather_condition": 1,
                    "collision_type": 2,
                    "traffic_regime": 1
                }
            }
        }

class PredictionResponse(BaseModel):
    prediction: int = Field(..., description="Predicted severity (0: not severe, 1: severe)")
    probability: float = Field(..., description="Probability of severe accident")
    severity_label: str = Field(..., description="Human-readable severity label")
    
    class Config:
        json_schema_extra = {
            "example": {
                "prediction": 1,
                "probability": 0.75,
                "severity_label": "Severe"
            }
        }

class FeaturesResponse(BaseModel):
    features: List[str] = Field(..., description="List of feature names")
    threshold: float = Field(..., description="Classification threshold")
    
    class Config:
        json_schema_extra = {
            "example": {
                "features": ["luminosity", "weather_condition", "collision_type"],
                "threshold": 0.67
            }
        }

class ModelInfo(BaseModel):
    model_type: str
    features_count: int
    threshold: float
    is_trained: bool
    model_path: Optional[str] = None
