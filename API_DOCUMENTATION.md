# API Endpoints

## Base URL
```
http://localhost:8000/api/v1
```

## Endpoints

### Health Check
```
GET /health
```
**Response:**
```json
{
  "status": "healthy",
  "version": "1.0.0"
}
```

### Get Model Features
```
GET /api/v1/features
```
**Response:**
```json
{
  "features": ["agg", "col", "nb_usagers", "nb_vehicules", "v1", "plan", "situ", "vma"],
  "threshold": 0.67
}
```

### Predict Accident Severity
```
POST /api/v1/predict
```
**Request Body:**
```json
{
  "features": {
    "agg": 2,
    "col": 1,
    "nb_usagers": 2,
    "nb_vehicules": 1,
    "v1": 50,
    "plan": 1,
    "situ": 1,
    "vma": 50
  }
}
```

**Response:**
```json
{
  "prediction": 1,
  "probability": 0.75,
  "severity_label": "Severe"
}
```

### Train Model (Admin)
```
POST /api/v1/train
```
**Response:**
```json
{
  "message": "Model trained successfully",
  "result": {
    "success": true,
    "features": ["agg", "col", ...],
    "threshold": 0.67
  }
}
```

### Get Model Info
```
GET /api/v1/model/info
```
**Response:**
```json
{
  "model_type": "XGBClassifier",
  "features_count": 8,
  "threshold": 0.67,
  "is_trained": true,
  "model_path": "./models/xgb_model.joblib"
}
```

## Error Responses

**400 Bad Request:**
```json
{
  "detail": "Missing or invalid feature values"
}
```

**500 Internal Server Error:**
```json
{
  "detail": "Model not available"
}
```
