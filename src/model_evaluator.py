import io
from typing import Dict, Any, List, Union
from sklearn.base import BaseEstimator
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from utils.logger import logger


class ModelEvaluator:
    def __init__(self, grid_result: GridSearchCV) -> None:
        self.grid_result = grid_result

    
    def get_best_model(self) -> BaseEstimator:
        return self.grid_result.best_estimator_
    

    def get_best_params(self) -> Dict[str, Any]:
        best_params = self.grid_result.best_params_
        
        logger(f"Model evaluated with best params: {best_params}", 'INFO')
        return best_params


    def get_best_score(self) -> float:
        best_score = self.grid_result.best_score_
        
        logger(f"Model evaluated with best (scoring) score: {best_score:.3f}", 'INFO')
        return best_score


    def get_classification_report(self, 
                                  X_test: Union[pd.Series, List[str], np.ndarray], 
                                  y_test: Union[pd.Series, List[str], np.ndarray]) -> Dict[str, Any]:
        y_pred = self.grid_result.predict(X_test)

        c_report = classification_report(y_test, y_pred, output_dict=True)
        
        logger(f"Model evaluated with avg precision: {c_report['macro avg']['precision']:.3f}, avg recall: {c_report['macro avg']['recall']:.3f}, avg f1: {c_report['macro avg']['f1-score']:.3f}, accuracy: {c_report['accuracy']:.3f}", "INFO")
        return {
            "precision_macro": c_report["macro avg"]["precision"],
            "recall_macro": c_report["macro avg"]["recall"],
            "f1_macro": c_report["macro avg"]["f1-score"],
            "accuracy": c_report["accuracy"]
        }
        
        
    def get_feature_importance(self, top_n: int = 20) -> Image.Image:
        transformer = self.grid_result.best_estimator_.named_steps["transformer"]
        classifier = self.grid_result.best_estimator_.named_steps["classifier"]

        feature_names = transformer.get_feature_names_out()

        if hasattr(classifier, "coef_"):
            importance = classifier.coef_[0]

        elif hasattr(classifier, "feature_importances_"):
            importance = classifier.feature_importances_

        elif hasattr(classifier, "feature_log_prob_"):
            importance = classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]

        else:
            return Image.new("RGB", (600, 400), "white")

        indices = np.argsort(importance)[::-1]
        top_features = [(feature_names[i], importance[i]) for i in indices[:top_n]]
        
        fig, ax = plt.subplots(figsize=(8, 6))
        feats = [f for f, _ in top_features]
        vals = [v for _, v in top_features]
        ax.barh(feats[::-1], vals[::-1])
        ax.set_title(f"Top {top_n} Feature Importances")
        ax.set_xlabel("Importance")
        ax.set_ylabel("Feature")
        # ax.legend(loc="lower right")

        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", bbox_inches="tight")
        buffer.seek(0)
        plt.close(fig)

        logger("Feature importance generated.", "INFO")
        return Image.open(buffer)
        
    
    def get_confusion_matrix(self, 
                              X_test: Union[pd.Series, List[str], np.ndarray], 
                              y_test: Union[pd.Series, List[str], np.ndarray]) -> Image.Image:
        y_pred = self.grid_result.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)

        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_title("Confusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        # ax.legend(loc="lower right")

        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", bbox_inches="tight")
        buffer.seek(0)
        plt.close(fig)

        logger("Confusion matrix generated.", "INFO")
        return Image.open(buffer)
    
    
    def get_roc_curve(self, 
                      X_test: Union[pd.Series, List[str], np.ndarray], 
                      y_test: Union[pd.Series, List[str], np.ndarray]) -> Image.Image:
        if hasattr(self.grid_result, "predict_proba"):
            y_proba = self.grid_result.predict_proba(X_test)[:, 1]
            
        elif hasattr(self.grid_result, "decision_function"):
            y_proba = self.grid_result.decision_function(X_test)
        
        else:
            return Image.new("RGB", (600, 400), "white")

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_score = auc(fpr, tpr)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(fpr, tpr, linewidth=2, label=f"AUC = {auc_score:.3f}")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax.set_title("ROC Curve")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        # ax.legend(loc="lower right")

        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", bbox_inches="tight")
        buffer.seek(0)
        plt.close(fig)

        logger("ROC curve generated.", "INFO")
        return Image.open(buffer)
