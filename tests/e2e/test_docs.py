from fastapi.testclient import TestClient


def test_root_serves_tieout_frontend_html(client: TestClient) -> None:
    response = client.get("/", follow_redirects=False)

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    body = response.text
    assert "Portfolio Optimizer" in body
    assert "Optimizar" in body
    assert "sample_returns.csv" in body
    assert 'href="/docs"' in body


def test_static_frontend_assets_are_served_with_expected_content_types(
    client: TestClient,
) -> None:
    css_response = client.get("/styles.css")
    assert css_response.status_code == 200
    assert "text/css" in css_response.headers["content-type"]
    assert "--cobalt:" in css_response.text

    js_response = client.get("/app.js")
    assert js_response.status_code == 200
    assert "javascript" in js_response.headers["content-type"]
    assert "/optimize-portfolio" in js_response.text
    assert "Variant 2" not in js_response.text
    assert "0.230952" not in js_response.text

    csv_response = client.get("/sample_returns.csv")
    assert csv_response.status_code == 200
    assert "text/csv" in csv_response.headers["content-type"]
    assert "SPY US Equity" in csv_response.text


def test_docs_serves_scalar_and_not_swagger_ui(client: TestClient) -> None:
    response = client.get("/docs")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    lowered = response.text.lower()
    assert "scalar" in lowered
    assert "swagger-ui" not in lowered


def test_redoc_is_disabled(client: TestClient) -> None:
    response = client.get("/redoc")

    assert response.status_code == 404


def test_openapi_json_exposes_api_routes_and_hides_frontend_and_docs(client: TestClient) -> None:
    response = client.get("/openapi.json")

    assert response.status_code == 200
    schema = response.json()
    assert "openapi" in schema
    assert "paths" in schema
    assert "/health" in schema["paths"]
    assert "/optimize-portfolio" in schema["paths"]
    assert "/" not in schema["paths"]
    assert "/docs" not in schema["paths"]
