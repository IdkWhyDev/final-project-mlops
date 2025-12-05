import mlflow
from src.data_loader import DataLoader
from src.data_cleaner import DataCleaner
from src.data_splitter import split_data
from src.model_trainer import ModelTrainer
from src.model_evaluator import ModelEvaluator
from config.config import Config
from utils.logger import logger


class Main:
    def __init__(self):
        pass
        
    def run_operation(self):
        logger(f"Starting operation with experiment name: {Config.MLFLOW_EXPERIMENT_NAME}.", 'INFO')
        mlflow.set_tracking_uri(Config.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(Config.MLFLOW_EXPERIMENT_NAME)

        logger("Starting data preparation.", "INFO")
        raw_df = DataLoader.load_data(Config.RAW_COMBINED_JSON_DATASET_PATH)

        cleaned_df = DataCleaner.clean_dataset(raw_df)

        X_train, X_test, y_train, y_test = split_data(cleaned_df)
        logger("Data prepatrion completed.", "INFO")
        
        for feature_extractor_name, feature_extractor_class in Config.FEATURE_EXTRACTORS.items():
            for model_name, model_class in Config.MODELS.items():
                logger(f"Starting model training and evaluation with run name: run - {feature_extractor_name} - {model_name}", "INFO")
                with mlflow.start_run(run_name=f"run - {feature_extractor_name} - {model_name}"):
                    trainer = ModelTrainer()
                    trainer.initialize_pipeline(feature_extractor_class, model_class)

                    grid_result = trainer.train_model(X_train, y_train, Config.FEATURE_EXTRACTOR_PARAMS[feature_extractor_name], Config.MODEL_PARAMS[model_name])
                    
                    evaluator = ModelEvaluator(grid_result)
                    best_model = evaluator.get_best_model()
                    best_params = evaluator.get_best_params()
                    best_score = evaluator.get_best_score()
                    classification_report = evaluator.get_classification_report(X_test, y_test)
                    feature_importance = evaluator.get_feature_importance()
                    confusion_matrix = evaluator.get_confusion_matrix(X_test, y_test)
                    roc_curve = evaluator.get_roc_curve(X_test, y_test)

                    mlflow.sklearn.log_model(best_model, 
                                             name = f"model - {feature_extractor_name} - {model_name}", 
                                             registered_model_name=f"regmodel - {feature_extractor_name} - {model_name}")
                    mlflow.log_params(best_params)
                    mlflow.log_metric("best_score", best_score)
                    mlflow.log_metrics(classification_report)
                    mlflow.log_image(feature_importance, "feature_importance.png")
                    mlflow.log_image(confusion_matrix, "confusion_matrix.png")
                    mlflow.log_image(roc_curve, "roc_curve.png")
                logger("Model training and evaluation completed.", "INFO")

        logger("Operation completed.", "INFO", separator=True)


if __name__ == "__main__":
    main = Main()
    main.run_operation()
