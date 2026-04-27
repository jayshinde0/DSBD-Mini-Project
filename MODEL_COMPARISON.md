# Model Comparison

## Performance Summary

| Model | Accuracy | Training Time | Prediction Speed |
|-------|----------|---------------|------------------|
| Logistic Regression | 65.0% | Fast | Very Fast |
| **XGBoost** | **73.81%** ✓ | Medium | Fast |
| Random Forest | Not trained yet | Medium | Medium |

## XGBoost - Current Model

### Overall Performance
- **Accuracy**: 73.81%
- **Improvement over Logistic Regression**: +8.81%

### Per-Class Performance

| Label | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Contradiction | 81% | 77% | 79% | 56 |
| Entailment | 73% | 68% | 70% | 56 |
| Neutral | 68% | 77% | 72% | 56 |

### Strengths
- Best at detecting **contradictions** (81% precision)
- Good balance across all three classes
- Handles non-linear feature relationships
- Robust to overfitting with proper regularization

### Hyperparameters
```python
{
    "n_estimators": 200,
    "max_depth": 10,
    "learning_rate": 0.1,
    "random_state": 42,
    "n_jobs": -1,
    "eval_metric": "mlogloss"
}
```

## Logistic Regression - Previous Model

### Overall Performance
- **Accuracy**: 65.0%

### Per-Class Performance

| Label | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Contradiction | 74% | 77% | 75% | 56 |
| Entailment | 56% | 55% | 56% | 56 |
| Neutral | 65% | 64% | 65% | 56 |

### Strengths
- Very fast training and prediction
- Simple and interpretable
- Low memory footprint

### Weaknesses
- Struggles with **entailment** detection (56% precision)
- Assumes linear relationships
- Lower overall accuracy

## Training All Models

To train and compare all models:

```bash
cd learning_model
python train.py all
```

This will train Logistic Regression, Random Forest, and XGBoost, then show a comparison.

## Switching Models

To use a different model in the app:

1. Edit `learning_model/config.py`:
```python
MODEL_PATH = MODEL_PATHS["xgboost"]  # or "logistic_regression" or "random_forest"
```

2. Restart the Flask app

## Future Improvements

1. **Fine-tune BERT**: Use a pre-trained legal BERT model for even better accuracy
2. **Ensemble**: Combine predictions from multiple models
3. **More data**: Expand training dataset beyond 840 samples
4. **Hyperparameter tuning**: Use GridSearchCV to optimize XGBoost parameters
5. **Cross-validation**: Use k-fold CV for more robust evaluation
