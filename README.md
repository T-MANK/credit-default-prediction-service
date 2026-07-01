# Credit Default Prediction Service

Сервис машинного обучения для прогнозирования дефолта по кредитным картам с контейнеризацией и A/B-тестированием.

##  Описание проекта

REST API на Flask, предсказывающий вероятность дефолта клиента в следующем месяце. Проект охватывает полный цикл внедрения ML-модели в production-like среду: от обучения модели до контейнеризации и плана A/B-тестирования.

**Датасет:** [Default of Credit Card Clients Dataset (UCI)](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients)

**Домен:** Финансы / кредитный скоринг

##  Стек технологий

- **Язык:** Python 3.11+
- **API:** Flask
- **Модели:** GradientBoostingClassifier (v1), RandomForestClassifier (v2)
- **Контейнеризация:** Docker, Docker Compose
- **Логирование:** Структурированный JSON
- **Тестирование:** pytest

##  Метрики моделей

| Метрика | v1 (GradientBoosting) | v2 (RandomForest) |
|---------|----------------------|-------------------|
| F1-score | 0.47 | 0.40 |
| Precision | 0.66 | 0.67 |
| Recall | 0.36 | 0.29 |

**Для A/B-тестирования:** v1 — контрольная группа, v2 — тестовая группа. Подробнее в [AB_TESTING.md](AB_TESTING.md).

##  Быстрый старт

### 1. Клонирование репозитория
```bash
git clone https://github.com/T-MANK/credit-default-prediction-service.git
cd credit-default-prediction-service
2. Виртуальное окружение
bash
python -m venv venv

# Windows:
venv\Scripts\activate

3. Установка зависимостей
bash
pip install -r requirements.txt

4. Загрузка данных
Скачайте датасет default of credit card clients.xls и поместите в папку data/.

Конвертация в CSV:

bash
python -c "import pandas as pd; df = pd.read_excel('data/default of credit card clients.xls', header=1); df.to_csv('data/credit_default_data.csv', index=False)"
5. Обучение моделей
bash
python -c "
import sys; sys.path.append('.')
from src.data.preprocess import load_and_preprocess_data
from src.models.train_model import train_model_v1, train_model_v2, save_model
import joblib

X_train, X_test, y_train, y_test, feature_names, scaler = load_and_preprocess_data('data/credit_default_data.csv')

model_v1, _ = train_model_v1(X_train, X_test, y_train, y_test)
save_model(model_v1, 'models/credit_default_model.pkl')

model_v2, _ = train_model_v2(X_train, X_test, y_train, y_test)
save_model(model_v2, 'models/credit_default_model_v2.pkl')

joblib.dump(scaler, 'models/scaler.pkl')
print('Модели обучены и сохранены!')
"
6. Запуск сервиса
bash
python src/api/app.py
Сервис доступен на http://localhost:5000.

 API
GET /health


Проверка работоспособности сервиса.

bash
curl http://localhost:5000/health
Ответ (200):

json
{
    "status": "healthy",
    "timestamp": "2026-07-01T12:00:00.000000+00:00",
    "models_loaded": ["v1", "v2"],
    "service_version": "1.0.0"
}
POST /predict
Предсказание вероятности дефолта.

Формат запроса:

json
{
    "client_data": {
        "LIMIT_BAL": 20000,
        "AGE": 35,
        "PAY_0": 0, "PAY_2": 0, "PAY_3": 0,
        "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
        "BILL_AMT1": -1000, "BILL_AMT2": -500,
        "BILL_AMT3": 0, "BILL_AMT4": 0,
        "BILL_AMT5": 0, "BILL_AMT6": 0,
        "PAY_AMT1": 500, "PAY_AMT2": 300,
        "PAY_AMT3": 0, "PAY_AMT4": 0,
        "PAY_AMT5": 0, "PAY_AMT6": 0
    },
    "model_version": "v1"
}
Пример curl:

bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"client_data":{"LIMIT_BAL":20000,"AGE":35,"PAY_0":0,"PAY_2":0,"PAY_3":0,"PAY_4":0,"PAY_5":0,"PAY_6":0,"BILL_AMT1":-1000,"BILL_AMT2":-500,"BILL_AMT3":0,"BILL_AMT4":0,"BILL_AMT5":0,"BILL_AMT6":0,"PAY_AMT1":500,"PAY_AMT2":300,"PAY_AMT3":0,"PAY_AMT4":0,"PAY_AMT5":0,"PAY_AMT6":0},"model_version":"v1"}'
Ответ (200):

json
{
    "prediction": 0,
    "probability": 0.3658,
    "risk_level": "low",
    "model_version": "v1",
    "request_id": "20260701152306648948",
    "timestamp": "2026-07-01T15:23:06.649961+00:00"
}
Поля ответа:

Поле	Тип	Описание
prediction	int	1 — дефолт, 0 — не дефолт
probability	float	Вероятность дефолта (0..1)
risk_level	string	high если > 0.5, иначе low
model_version	string	Версия модели (v1/v2)
request_id	string	Уникальный ID запроса


     Docker
Сборка образа
bash
docker build -t credit-default-predictor:v1.0 .
Запуск контейнера
bash
docker run -p 5000:5000 credit-default-predictor:v1.0
Docker Compose
bash
docker-compose up -d
Docker Hub
bash
docker tag credit-default-predictor:v1.0 your-username/credit-default-predictor:v1.0
docker push your-username/credit-default-predictor:v1.0


     Тестирование
bash
python -m pytest tests/test_api.py -v
Результат: 4 теста, 4 passed

   
    Структура проекта
text
credit-default-prediction-service/
├── src/
│   ├── api/
│   │   ├── __init__.py
│   │   └── app.py                  # Flask-приложение
│   ├── models/
│   │   ├── __init__.py
│   │   └── train_model.py           # Обучение моделей
│   └── data/
│       ├── __init__.py
│       └── preprocess.py            # Предобработка данных
├── notebooks/
│   └── train_model.ipynb            # Jupyter ноутбук
├── models/                          # Сохранённые .pkl модели
├── tests/
│   ├── __init__.py
│   └── test_api.py                  # Unit-тесты API
├── config/
│   └── nginx.conf                   # Конфигурация Nginx
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── README.md
├── AB_TESTING.md                    # План A/B-тестирования
├── ARCHITECTURE.md                  # Архитектурные решения
└── .gitignore


     Архитектура (подробнее в ARCHITECTURE.md)
Выбор: Монолитная архитектура
Обоснование: Один ML-сервис, один разработчик, быстрый прототип

Концепты MLOps:

DVC — версионирование данных и моделей

MLflow — tracking экспериментов

RabbitMQ — асинхронные batch-предсказания

ELK-стек — сбор и анализ логов

Бизнес-метрики:

Expected Loss = Σ(P(default) × EAD × LGD)

RAROC = (Revenue - Loss - Costs) / Capital



     A/B-тестирование (подробнее в AB_TESTING.md)
Контроль (A): Модель v1 — GradientBoostingClassifier

Тест (B): Модель v2 — RandomForestClassifier

Разделение: 50/50, 2 недели

Основная метрика: F1-score (Z-test, α=0.05)