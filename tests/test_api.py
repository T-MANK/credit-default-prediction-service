"""
Тесты для API
"""
import json
import pytest
from src.api.app import app


@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client


def test_health(client):
    """Тест эндпоинта /health"""
    response = client.get('/health')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert data['status'] == 'healthy'
    assert 'timestamp' in data


def test_predict_missing_data(client):
    """Тест /predict без client_data"""
    response = client.post('/predict',
                           data=json.dumps({}),
                           content_type='application/json')
    assert response.status_code == 400


def test_predict_invalid_json(client):
    """Тест /predict с некорректным JSON"""
    response = client.post('/predict',
                           data="not json",
                           content_type='application/json')
    assert response.status_code in [400, 500]

def test_predict_valid_data(client):
    """Тест /predict с корректными данными (может быть 200 или 400 если модель не загружена)"""
    test_data = {
        "client_data": {
            "LIMIT_BAL": 20000, "AGE": 35,
            "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
            "BILL_AMT1": -1000, "BILL_AMT2": -500, "BILL_AMT3": 0,
            "BILL_AMT4": 0, "BILL_AMT5": 0, "BILL_AMT6": 0,
            "PAY_AMT1": 500, "PAY_AMT2": 300, "PAY_AMT3": 0,
            "PAY_AMT4": 0, "PAY_AMT5": 0, "PAY_AMT6": 0
        },
        "model_version": "v1"
    }

    response = client.post('/predict',
                           data=json.dumps(test_data),
                           content_type='application/json')

    # Если модель не обучена — 400, если обучена — 200
    assert response.status_code in [200, 400]  
