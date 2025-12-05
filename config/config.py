from pathlib import Path
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier


load_dotenv()


class Config:
    BASE_DIR = Path(__file__).parent.parent
    CONFIG_DIR = BASE_DIR / "config"
    DATA_DIR = BASE_DIR / "data"
    ARTIFACT_DIR = BASE_DIR / "artifacts"

    LOGS_PATH = ARTIFACT_DIR / "log.log"
    RAW_CSV_DATASET_PATH = [
        DATA_DIR / "raw/data_komentar_dengan_prediksi.csv",
        DATA_DIR / "raw/youtube_chat_jogja_clean.csv",
    ]
    RAW_JSON_DATASET_PATH = DATA_DIR / "raw/scrapped_youtube_comments.json"
    RAW_COMBINED_JSON_DATASET_PATH = DATA_DIR / "combined/youtube_comments.json"

    FEATURE_EXTRACTORS = {
        'tfidf_vectorizer': TfidfVectorizer
    }

    MODELS = {
        'logistic_regression': LogisticRegression,
        'random_forest_classifier': RandomForestClassifier,
        'gradient_boosting_classifier': GradientBoostingClassifier,
        'adaboost_classifier': AdaBoostClassifier,
        'linear_svc': LinearSVC,
        'multinomial_nb': MultinomialNB,
        'knn_classifier': KNeighborsClassifier
    }
    
    FEATURE_EXTRACTOR_PARAMS = {
        "tfidf_vectorizer": {
            "transformer__encoding": ["utf-8"],
            "transformer__lowercase": [True],
            "transformer__max_features": [3000, 5000, 10000],
            "transformer__ngram_range": [(1,1), (1,2), (1,3)],
        }
    }

    MODEL_PARAMS = {
        "logistic_regression": [
            {
                "classifier__C": [0.01, 0.1, 1, 10, 100],
                "classifier__solver": ["liblinear", "saga"],
                "classifier__penalty": ["l1", "l2"],
                "classifier__class_weight": ["balanced"],
                "classifier__max_iter": [10000],
            },
            {
                "classifier__C": [0.01, 0.1, 1, 10, 100],
                "classifier__solver": ["saga"],
                "classifier__penalty": ["elasticnet"],
                "classifier__l1_ratio": [0.0, 0.5, 1.0],
                "classifier__class_weight": ["balanced"],
                "classifier__max_iter": [10000],
            },
        ],
        "random_forest_classifier": {
            "classifier__n_estimators": [50, 100, 200, 300],
            "classifier__max_depth": [None, 10, 20, 50],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4],
            "classifier__class_weight": ["balanced"]
        },
        "gradient_boosting_classifier": {
            "classifier__n_estimators": [50, 100, 200, 300],
            "classifier__learning_rate": [0.01, 0.1, 0.2],
            "classifier__max_depth": [3, 5, 10],
            "classifier__subsample": [0.5, 0.8, 1.0],
        },
        "adaboost_classifier": {
            "classifier__n_estimators": [50, 100, 200, 300],
            "classifier__learning_rate": [0.01, 0.1, 1.0],
        },
        "linear_svc": {
            "classifier__C": [0.01, 0.1, 1, 10, 100],
            "classifier__loss": ["hinge", "squared_hinge"],
            "classifier__class_weight": ["balanced"],
            "classifier__max_iter": [10000],
        },
        "multinomial_nb": {
            "classifier__alpha": [0.1, 0.5, 1.0, 3.0],
        },
        "knn_classifier": {
            "classifier__n_neighbors": [3, 5, 7, 9],
            "classifier__weights": ["uniform", "distance"],
            "classifier__metric": ["euclidean", "manhattan", "minkowski"],
        },
    }

    GRIDSEARCHCV_PARAMS = {
        "scoring": "accuracy",
        "cv": StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        "n_jobs": -1,
        "verbose": 2
    }

    MLFLOW_TRACKING_URI = "http://localhost:5000"
    MLFLOW_EXPERIMENT_NAME = "youtube_comments_remover"