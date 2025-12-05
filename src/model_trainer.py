from typing import Type, Dict, Any, List, Union
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from config.config import Config
from utils.logger import logger


class ModelTrainer:
    def __init__(self) -> None:
        self.pipeline = None


    def initialize_pipeline(self, feature_extractor_class: Type, model_class: Type) -> None:
        feature_extractor_instance = feature_extractor_class()
        model_instance = model_class()
        self.pipeline = Pipeline([
            ("transformer", feature_extractor_instance),
            ("classifier", model_instance),
        ])
        
        logger("Pipeline initialized", 'INFO')


    def train_model(self, 
                    X_train: Union[pd.Series, List[str], np.ndarray], 
                    y_train: Union[pd.Series, List[str], np.ndarray], 
                    feature_extraction_params: Union[Dict[str, List[Any]], List[Dict[str, List[Any]]]],
                    model_params: Union[Dict[str, List[Any]], List[Dict[str, List[Any]]]]) -> GridSearchCV:        
        if not isinstance(feature_extraction_params, list):
            feature_extraction_params = [feature_extraction_params]

        if not isinstance(model_params, list):
            model_params = [model_params]

        param_grid = []
        for fep in feature_extraction_params:
            for mp in model_params:
                param_grid.append({**fep, **mp})
        
        grid_result = GridSearchCV(
            estimator=self.pipeline,
            param_grid=param_grid,
            **Config.GRIDSEARCHCV_PARAMS
        )
        grid_result.fit(X_train, y_train)
        
        logger(f"Model trained with scoring: {Config.GRIDSEARCHCV_PARAMS['scoring']}", 'INFO')
        return grid_result
