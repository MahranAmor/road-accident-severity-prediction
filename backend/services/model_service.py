import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from xgboost import XGBClassifier
from joblib import load, dump
from typing import Dict, List, Optional, Any
import os
from backend.core.config import settings
from backend.core.logger import setup_logger
from backend.models.schemas import PredictionResponse, ModelInfo

logger = setup_logger(__name__)

class ModelService:
    def __init__(self):
        self.model: Optional[XGBClassifier] = None
        self.selected_features: List[str] = []
        self.imputer: Optional[SimpleImputer] = None
        self.threshold: float = settings.THRESHOLD
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize model by loading saved model or training from data"""
        loaded = self._load_saved_model()
        if not loaded:
            logger.info("Saved model not found, training from CSV...")
            self._train_model_from_csv()
    
    def _load_saved_model(self) -> bool:
        """Load model from saved file"""
        try:
            model_path = settings.get_absolute_path(settings.MODEL_PATH)
            if os.path.exists(model_path):
                payload = load(model_path)
                self.model = payload.get('model')
                self.selected_features = payload.get('features', [])
                self.imputer = payload.get('imputer')
                self.threshold = payload.get('threshold', self.threshold)
                logger.info(f"Model loaded from {model_path}")
                return True
        except Exception as e:
            logger.error(f"Failed to load saved model: {e}")
        return False
    
    def _train_model_from_csv(self) -> bool:
        """Train model from CSV data"""
        try:
            data_path = settings.get_absolute_path(settings.DATA_PATH)
            
            if not os.path.exists(data_path):
                logger.error(f"Data file not found at {data_path}")
                return False
            
            logger.info(f"Loading data from {data_path}")
            df = pd.read_csv(data_path)
            
            # Drop old target column if exists
            if 'grav' in df.columns:
                df = df.drop(columns=['grav'])
            
            if 'grave' not in df.columns:
                raise RuntimeError("Dataset must contain 'grave' target column")
            
            y = df['grave'].copy()
            X = df.drop(columns=['grave'])
            
            # Convert non-numeric columns
            non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
            dropped = []
            for col in non_numeric:
                conv = pd.to_numeric(
                    X[col].astype(str).str.replace(r'[()\\s]', '', regex=True).str.replace(',', '.', regex=False),
                    errors='coerce'
                )
                if conv.notna().mean() >= 0.8:
                    X[col] = conv
                else:
                    dropped.append(col)
            
            if dropped:
                X = X.drop(columns=dropped, errors='ignore')
            
            # Drop all-NaN columns
            all_nan = [c for c in X.columns if X[c].isna().all()]
            if all_nan:
                X = X.drop(columns=all_nan, errors='ignore')
            
            # Select numeric features
            numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
            if len(numeric_cols) == 0:
                raise RuntimeError('No numeric features available for modeling')
            
            X_num = X[numeric_cols].copy()
            
            # Feature selection
            preferred = ['agg', 'col', 'nb_usagers', 'nb_vehicules', 'v1', 'plan', 'situ', 'vma']
            self.selected_features = [c for c in preferred if c in X_num.columns]
            
            if len(self.selected_features) < 1:
                k = min(8, X_num.shape[1])
                selector = SelectKBest(score_func=f_classif, k=k)
                selector.fit(X_num, y)
                mask = selector.get_support()
                self.selected_features = list(X_num.columns[mask])
            
            # Imputation
            self.imputer = SimpleImputer(strategy='median')
            X_sel = X_num.loc[:, self.selected_features]
            X_sel_imp = pd.DataFrame(
                self.imputer.fit_transform(X_sel),
                columns=self.selected_features
            )
            
            # Calculate class weights
            neg = int((y == 0).sum())
            pos = int((y == 1).sum())
            ratio = max(1, int(round(neg / pos)))
            
            # Train model
            params = {
                'colsample_bytree': 1.0,
                'learning_rate': 0.1,
                'max_depth': 5,
                'n_estimators': 200,
                'subsample': 1.0,
                'scale_pos_weight': ratio,
                'use_label_encoder': False,
                'eval_metric': 'logloss',
                'random_state': 42,
                'n_jobs': -1,
                'verbosity': 0
            }
            
            self.model = XGBClassifier(**params)
            self.model.fit(X_sel_imp, y)
            
            logger.info(f'Model trained successfully. Features: {self.selected_features}')
            
            # Save model
            self._save_model()
            
            return True
            
        except Exception as e:
            logger.error(f"Error training model: {e}")
            return False
    
    def _save_model(self):
        """Save trained model to file"""
        try:
            model_path = settings.get_absolute_path(settings.MODEL_PATH)
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            
            payload = {
                'model': self.model,
                'features': self.selected_features,
                'imputer': self.imputer,
                'threshold': self.threshold
            }
            
            dump(payload, model_path)
            logger.info(f"Model saved to {model_path}")
        except Exception as e:
            logger.error(f"Error saving model: {e}")
    
    def predict(self, features: Dict[str, Any]) -> PredictionResponse:
        """Make prediction using the model"""
        if self.model is None:
            raise RuntimeError("Model not available")
        
        try:
            # Extract feature values in correct order
            values = [float(features.get(fe)) for fe in self.selected_features]
            
            # Check for missing values
            if any(v is None or (isinstance(v, float) and np.isnan(v)) for v in values):
                raise ValueError(f"Missing feature values. Required: {self.selected_features}")
            
            # Prepare data
            arr = np.array(values).reshape(1, -1)
            arr_imp = self.imputer.transform(arr)
            
            # Predict
            proba = self.model.predict_proba(arr_imp)[0, 1]
            prediction = int(proba >= self.threshold)
            severity_label = "Severe" if prediction == 1 else "Not Severe"
            
            return PredictionResponse(
                prediction=prediction,
                probability=float(proba),
                severity_label=severity_label
            )
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            raise
    
    def get_features(self) -> List[str]:
        """Get list of selected features"""
        return self.selected_features
    
    def get_threshold(self) -> float:
        """Get classification threshold"""
        return self.threshold
    
    def train_model(self) -> Dict[str, Any]:
        """Retrain the model"""
        success = self._train_model_from_csv()
        return {
            "success": success,
            "features": self.selected_features,
            "threshold": self.threshold
        }
    
    def get_model_info(self) -> ModelInfo:
        """Get information about the current model"""
        return ModelInfo(
            model_type="XGBClassifier",
            features_count=len(self.selected_features),
            threshold=self.threshold,
            is_trained=self.model is not None,
            model_path=settings.MODEL_PATH if self.model is not None else None
        )
