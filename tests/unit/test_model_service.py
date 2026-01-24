import pytest
from backend.services.model_service import ModelService

def test_model_service_initialization():
    """Test that ModelService initializes correctly"""
    service = ModelService()
    assert service is not None
    assert hasattr(service, 'model')
    assert hasattr(service, 'selected_features')
    assert hasattr(service, 'threshold')

def test_get_features():
    """Test getting model features"""
    service = ModelService()
    features = service.get_features()
    assert isinstance(features, list)

def test_get_threshold():
    """Test getting classification threshold"""
    service = ModelService()
    threshold = service.get_threshold()
    assert isinstance(threshold, float)
    assert 0 < threshold < 1
