# train.py — train and save NLI classifiers (Logistic Regression, Random Forest, XGBoost)

import os
import sys
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import xgboost as xgb

from config import (
    MODEL_PATHS, MODEL_DIR, RANDOM_STATE,
    LOGISTIC_REGRESSION_PARAMS, RANDOM_FOREST_PARAMS, XGBOOST_PARAMS
)
from data import load_dataset, encode_labels, split_data
from features import extract_features


def get_model(model_type: str):
    """Return the appropriate model based on type."""
    if model_type == "logistic_regression":
        return LogisticRegression(**LOGISTIC_REGRESSION_PARAMS)
    elif model_type == "random_forest":
        return RandomForestClassifier(**RANDOM_FOREST_PARAMS)
    elif model_type == "xgboost":
        return xgb.XGBClassifier(**XGBOOST_PARAMS)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def train(model_type: str = "logistic_regression"):
    """Train and save a classifier."""
    print(f"\n{'='*60}")
    print(f"Training {model_type.replace('_', ' ').title()}")
    print(f"{'='*60}\n")

    # 1. Load data
    df = load_dataset()
    y, le = encode_labels(df, save=True)
    df_train, df_test, y_train, y_test = split_data(df, y)

    print(f"[TRAIN] Train size: {len(df_train)} | Test size: {len(df_test)}\n")

    # 2. Extract features (fit=True so vectorizer/scaler is fitted on train set)
    print("[TRAIN] Extracting training features...")
    X_train = extract_features(df_train, fit=True)

    print("[TRAIN] Extracting test features...")
    X_test = extract_features(df_test, fit=False)

    # 3. Train model
    print(f"\n[TRAIN] Training {model_type.replace('_', ' ').title()}...")
    clf = get_model(model_type)
    clf.fit(X_train, y_train)

    # 4. Evaluate
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n[EVAL] Accuracy: {accuracy:.2%}")
    print("\n[EVAL] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # 5. Save model
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = MODEL_PATHS[model_type]
    joblib.dump(clf, model_path)
    print(f"[TRAIN] Model saved to: {model_path}\n")
    
    return accuracy


def train_all():
    """Train all three models and compare performance."""
    results = {}
    
    for model_type in ["logistic_regression", "random_forest", "xgboost"]:
        try:
            accuracy = train(model_type)
            results[model_type] = accuracy
        except Exception as e:
            print(f"[ERROR] Failed to train {model_type}: {e}\n")
            results[model_type] = None
    
    # Summary
    print(f"\n{'='*60}")
    print("TRAINING SUMMARY")
    print(f"{'='*60}\n")
    
    for model_type, accuracy in results.items():
        if accuracy is not None:
            print(f"{model_type.replace('_', ' ').title():25s}: {accuracy:.2%}")
        else:
            print(f"{model_type.replace('_', ' ').title():25s}: FAILED")
    
    # Best model
    valid_results = {k: v for k, v in results.items() if v is not None}
    if valid_results:
        best_model = max(valid_results, key=valid_results.get)
        print(f"\n🏆 Best Model: {best_model.replace('_', ' ').title()} ({valid_results[best_model]:.2%})")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        model_type = sys.argv[1].lower()
        if model_type == "all":
            train_all()
        elif model_type in MODEL_PATHS:
            train(model_type)
        else:
            print(f"Unknown model: {model_type}")
            print(f"Available: {', '.join(MODEL_PATHS.keys())}, all")
    else:
        print("Usage: python train.py [model_type]")
        print(f"Available models: {', '.join(MODEL_PATHS.keys())}, all")
        print("\nTraining all models by default...\n")
        train_all()
