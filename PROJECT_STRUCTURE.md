# Project Structure Guide

## Overview

This project follows a professional structure separating concerns between backend API, frontend interface, data processing, and testing.

## Directory Structure

### `/backend` - API Backend
Professional FastAPI application with clean architecture:

- **`app/`** - Application layer
  - `main.py` - FastAPI app initialization, middleware, routes
  - `api.py` - API endpoint definitions

- **`core/`** - Core configurations
  - `config.py` - Environment variables and settings management
  - `logger.py` - Logging configuration

- **`models/`** - Data models
  - `schemas.py` - Pydantic models for request/response validation

- **`services/`** - Business logic
  - `model_service.py` - ML model loading, training, prediction logic

- **`utils/`** - Utilities
  - `data_utils.py` - Data processing helpers

### `/frontend` - User Interface
Static web interface for interacting with the API:

- **`src/`** - Source files
  - `index.html` - Main HTML page
  - `app.js` - JavaScript logic for API calls
  - `styles.css` - Styling

- **`public/`** - Static assets (images, etc.)

### `/data` - Datasets
Raw and processed data files:
- Original CSV files from ONISR
- `dataset_final_processed.csv` - Cleaned data for model training

### `/models` - ML Models
Saved trained models (`.joblib` files):
- `xgb_model.joblib` - Production XGBoost model

### `/notebooks` - Jupyter Notebooks
Data exploration and model development:
- `Analyze_accident.ipynb` - Data analysis
- `Modelisation.ipynb` - Model experimentation
- `final Model.executed.ipynb` - Final model training

### `/tests` - Test Suite
Automated testing:

- **`unit/`** - Unit tests for individual components
- **`integration/`** - Integration tests for API endpoints
- `conftest.py` - Pytest configuration and fixtures

### `/scripts` - Utility Scripts
Helper scripts for various tasks:
- `save_model.py` - Model persistence utilities

### `/src` - Legacy Code
Original source code (being migrated to `/backend`):
- To be deprecated once migration is complete

## Configuration Files

- `.env.example` - Environment variable template
- `requirements.txt` - Production dependencies
- `requirements-dev.txt` - Development dependencies
- `setup.cfg` - Python tools configuration (pytest, coverage)
- `.flake8` - Linting rules
- `.gitignore` - Git exclusions
- `.dockerignore` - Docker build exclusions
- `Dockerfile` - Docker image definition
- `docker-compose.yml` - Multi-container Docker setup

## Development Workflow

1. **Setup**: Create venv, install requirements
2. **Development**: Code in `/backend`, test with pytest
3. **Testing**: Run tests before committing
4. **Documentation**: Update relevant docs
5. **Deployment**: Use Docker or direct uvicorn

## Best Practices

- Keep backend and frontend separated
- Write tests for new features
- Use environment variables for configuration
- Follow Python PEP 8 style guide
- Document API changes in API_DOCUMENTATION.md
- Keep notebooks clean and documented
