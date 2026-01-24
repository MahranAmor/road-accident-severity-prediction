# Data preparation utilities
from typing import Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from backend.core.logger import setup_logger

logger = setup_logger(__name__)

def load_and_prepare_data(data_path: str) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load and prepare data for model training
    
    Args:
        data_path: Path to the CSV file
        
    Returns:
        Tuple of (X, y) - features and target
    """
    try:
        df = pd.read_csv(data_path)
        
        # Identify target
        if 'grave' in df.columns:
            y = df['grave']
            X = df.drop(columns=['grave'])
        elif 'grav' in df.columns:
            y = df['grav']
            X = df.drop(columns=['grav'])
        else:
            raise ValueError("No target column found (grave or grav)")
        
        logger.info(f"Loaded data with shape {X.shape}")
        return X, y
        
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise

def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42):
    """Split data into train and test sets"""
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
