"""
Загрузка и предобработка данных кредитного скоринга
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_and_preprocess_data(filepath):
    """
    Загрузка данных, one-hot encoding, разделение на train/test, стандартизация

    Args:
        filepath: путь к CSV-файлу с данными

    Returns:
        X_train_scaled, X_test_scaled, y_train, y_test, feature_names, scaler
    """
    logger.info(f"Загрузка данных из {filepath}")

    # Загрузка
    df = pd.read_csv(filepath)

    # Переименование целевой переменной
    df = df.rename(columns={'default.payment.next.month': 'default'})

    # One-hot encoding для категориальных признаков
    categorical_cols = ['SEX', 'EDUCATION', 'MARRIAGE']
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    # Разделение на признаки и целевую переменную
    feature_names = [col for col in df_encoded.columns if col != 'default']
    X = df_encoded[feature_names]
    y = df_encoded['default']

    # Разделение на train/test (80/20, стратифицированно)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Стандартизация
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    logger.info(f"Данные обработаны. Train: {X_train_scaled.shape}, Test: {X_test_scaled.shape}")

    return X_train_scaled, X_test_scaled, y_train, y_test, feature_names, scaler