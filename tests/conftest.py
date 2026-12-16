from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from portfolio_optimizer.infrastructure.settings import AppSettings
from portfolio_optimizer.presentation.factory import create_app


@pytest.fixture
def test_settings() -> AppSettings:
    return AppSettings(
        app_name="Portfolio Optimizer Test API",
        app_version="0.1.0",
        environment="test",
        debug=False,
        log_level="WARNING",
    )


@pytest.fixture
def app(test_settings: AppSettings) -> FastAPI:
    return create_app(test_settings)


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client
