import pytest
import sys
import os

# Add backend to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

@pytest.fixture(scope="session")
def test_data_path():
    """Fixture to provide test data path"""
    return os.path.join(os.path.dirname(__file__), '..', 'data', 'dataset_final_processed.csv')
