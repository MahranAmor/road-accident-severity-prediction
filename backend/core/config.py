from pydantic_settings import BaseSettings
from typing import List
import os

class Settings(BaseSettings):
    # API Configuration
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    ENV: str = "development"
    
    # CORS
    ALLOWED_ORIGINS: List[str] = ["*"]
    
    # Paths
    MODEL_PATH: str = "./models/xgb_model.joblib"
    DATA_PATH: str = "./data/dataset_final_processed.csv"
    
    # Model Configuration
    THRESHOLD: float = 0.67
    
    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "json"
    
    class Config:
        env_file = ".env"
        case_sensitive = True

    def get_absolute_path(self, relative_path: str) -> str:
        """Convert relative path to absolute path from project root"""
        if os.path.isabs(relative_path):
            return relative_path
        
        # Get project root (3 levels up from config.py: backend/core/config.py -> root)
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(current_dir))
        return os.path.join(project_root, relative_path)

settings = Settings()
