"""
Pytest configuration and shared fixtures for GenEDA / Aventra Shield test suite.
"""

import pytest
from app import create_app

@pytest.fixture
def app():
    """Creates a test Flask app instance."""
    app_instance = create_app()
    app_instance.config.update({
        "TESTING": True,
        "UPLOAD_FOLDER": "uploads"
    })
    yield app_instance

@pytest.fixture
def client(app):
    """Test client fixture."""
    return app.test_client()
