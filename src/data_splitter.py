from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split
from utils.logger import logger


def split_data(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    X = df["comment"]
    y = df["label"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y)
    
    logger(f"Dataset splitted with test size: {X_train.shape[0]} and train size: {X_test.shape[0]}", "INFO")
    return X_train, X_test, y_train, y_test
