import pytest
pytest.importorskip("fastapi", reason="Optional API tests require requirements-api.txt", exc_type=ModuleNotFoundError)
pytest.importorskip("httpx", reason="Optional API tests require httpx", exc_type=ModuleNotFoundError)
from fastapi.testclient import TestClient

from api import app
from predict import predict

client = TestClient(app)


def test_prediction():
    message = "URGENT claim your free cash prize now"
    response = client.post("/predict", json={"message": message})
    assert response.status_code == 200
    assert response.json() == predict(message)


@pytest.mark.parametrize("body", [{}, {"message": "  "}, {"message": 123},
                                  {"message": None}, {"message": "x" * 4097}])
def test_invalid_body(body):
    assert client.post("/predict", json=body).status_code == 422

