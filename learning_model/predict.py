# predict.py — inference interface for the trained NLI classifier

import joblib
import pandas as pd
import numpy as np
import os

from config import MODEL_PATHS, ENCODER_PATH
from features import extract_features


def load_model(model_type: str = "logistic_regression"):
    """Load a specific model by type."""
    if model_type not in MODEL_PATHS:
        raise ValueError(f"Unknown model type: {model_type}. Available: {list(MODEL_PATHS.keys())}")
    
    model_path = MODEL_PATHS[model_type]
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}. Train it first with: python train.py {model_type}")
    
    clf = joblib.load(model_path)
    le  = joblib.load(ENCODER_PATH)
    return clf, le


def predict(sentence1: str, sentence2: str, model_type: str = "logistic_regression") -> dict:
    """
    Predict the NLI label for a single sentence pair.
    Returns a dict with 'label' and 'probabilities'.
    """
    clf, le = load_model(model_type)
    df = pd.DataFrame([{"sentence1": sentence1, "sentence2": sentence2}])
    X  = extract_features(df, fit=False)

    label_idx   = clf.predict(X)[0]
    proba       = clf.predict_proba(X)[0]
    label       = le.inverse_transform([label_idx])[0]

    return {
        "label": label,
        "probabilities": {cls: round(float(p), 4) for cls, p in zip(le.classes_, proba)},
        "model_type": model_type,
    }


def predict_batch(pairs: list[tuple[str, str]], model_type: str = "logistic_regression") -> list[dict]:
    """Predict labels for a list of (sentence1, sentence2) tuples."""
    clf, le = load_model(model_type)
    df = pd.DataFrame(pairs, columns=["sentence1", "sentence2"])
    X  = extract_features(df, fit=False)

    labels = le.inverse_transform(clf.predict(X))
    probas = clf.predict_proba(X)

    return [
        {
            "sentence1": pairs[i][0],
            "sentence2": pairs[i][1],
            "label": labels[i],
            "probabilities": {cls: round(float(p), 4) for cls, p in zip(le.classes_, probas[i])},
            "model_type": model_type,
        }
        for i in range(len(pairs))
    ]


# ── Quick CLI test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    
    model_type = sys.argv[1] if len(sys.argv) > 1 else "logistic_regression"
    print(f"Using model: {model_type}\n")
    
    s1 = input("Sentence 1: ").strip()
    s2 = input("Sentence 2: ").strip()
    result = predict(s1, s2, model_type)
    print(f"\nModel       : {result['model_type']}")
    print(f"Label       : {result['label']}")
    print(f"Probabilities: {result['probabilities']}")
