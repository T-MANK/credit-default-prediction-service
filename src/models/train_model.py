"""
Обучение и сохранение модели
"""
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
import joblib
import json
import os
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def train_model_v1(X_train, X_test, y_train, y_test):
    logger.info("Обучение GradientBoostingClassifier (v1)...")
    model = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = {
        'model': 'GradientBoostingClassifier', 'version': 'v1',
        'f1_score': round(f1_score(y_test, y_pred), 4),
        'precision': round(precision_score(y_test, y_pred), 4),
        'recall': round(recall_score(y_test, y_pred), 4),
        'timestamp': datetime.now().isoformat()
    }
    logger.info(f"v1: F1={metrics['f1_score']}, Precision={metrics['precision']}, Recall={metrics['recall']}")
    return model, metrics


def train_model_v2(X_train, X_test, y_train, y_test):
    logger.info("Обучение RandomForestClassifier (v2)...")
    model = RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_split=5, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = {
        'model': 'RandomForestClassifier', 'version': 'v2',
        'f1_score': round(f1_score(y_test, y_pred), 4),
        'precision': round(precision_score(y_test, y_pred), 4),
        'recall': round(recall_score(y_test, y_pred), 4),
        'timestamp': datetime.now().isoformat()
    }
    logger.info(f"v2: F1={metrics['f1_score']}, Precision={metrics['precision']}, Recall={metrics['recall']}")
    return model, metrics


def save_model(model, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    logger.info(f"Модель сохранена в {filepath}")


def save_metrics(metrics, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    logger.info(f"Метрики сохранены в {filepath}")