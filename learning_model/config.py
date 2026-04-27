# config.py — central configuration for the NLI classifier

import os

# Paths
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH   = os.path.join(BASE_DIR, "..", "dataset_creation", "legal_nli_dataset.csv")
MODEL_DIR      = os.path.join(BASE_DIR, "saved_model")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
ENCODER_PATH   = os.path.join(MODEL_DIR, "label_encoder.pkl")

# Model paths (support multiple models)
MODEL_PATHS = {
    "logistic_regression": os.path.join(MODEL_DIR, "logistic_regression.pkl"),
    "random_forest": os.path.join(MODEL_DIR, "random_forest.pkl"),
    "xgboost": os.path.join(MODEL_DIR, "xgboost.pkl"),
}
# Default model
MODEL_PATH = MODEL_PATHS["xgboost"]

# Feature settings
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # sentence-transformers model
USE_EMBEDDINGS  = True                  # True = sentence embeddings, False = TF-IDF

# Training settings
TEST_SIZE       = 0.2
RANDOM_STATE    = 42
MAX_ITER        = 1000

# Model hyperparameters
LOGISTIC_REGRESSION_PARAMS = {
    "max_iter": MAX_ITER,
    "random_state": RANDOM_STATE,
    "class_weight": "balanced",
    "solver": "lbfgs",
    "C": 1.0,
}

RANDOM_FOREST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 20,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "random_state": RANDOM_STATE,
    "class_weight": "balanced",
    "n_jobs": -1,
}

XGBOOST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 10,
    "learning_rate": 0.1,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "eval_metric": "mlogloss",
}
