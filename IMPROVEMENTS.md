# Recent Improvements

## 1. Upgraded to XGBoost Classifier

**What changed:**
- Replaced Logistic Regression with XGBoost (Extreme Gradient Boosting)
- Improved accuracy from **65%** to **73.81%** (+8.81% improvement)

**Performance Comparison:**
```
Logistic Regression:  65.0% accuracy
XGBoost:             73.81% accuracy  ✓ CURRENT
```

**Per-class Performance (XGBoost):**
- Contradiction: 81% precision, 77% recall
- Entailment: 73% precision, 68% recall  
- Neutral: 68% precision, 77% recall

**Why XGBoost is better:**
- Handles non-linear relationships better
- More robust to feature interactions
- Better generalization on legal text
- Ensemble method (combines multiple decision trees)

## 2. Similarity Threshold Filtering

**What it does:**
- Only matches clauses if their semantic similarity exceeds a configurable threshold
- Default threshold: 0.5 (50% similarity)
- Prevents weak/irrelevant matches from appearing in results

**How it works:**
- Uses cosine similarity between sentence embeddings
- Filters out clause pairs below the threshold before classification
- Adjustable via slider in the UI (0% to 100%)

**Benefits:**
- Reduces false matches
- Improves result quality
- User control over matching strictness

## 3. Enhanced Confidence Score Display

### Backend (app/app.py)
- Added `similarity_threshold` parameter to `match_and_classify_with_lr()`
- Filter matches based on cosine similarity before classification
- Include similarity score in response JSON
- Accept threshold from form data (default: 0.5)

### Frontend (app/templates/index.html)
- Added similarity threshold slider (0-100%)
- Real-time threshold value display
- Enhanced match card layout with similarity badge
- Confidence scores sorted by probability
- Better visual separation of information

## Usage

1. **Adjust Similarity Threshold**: Use the slider before clicking "Compare"
   - Lower values (0.3-0.5): More matches, some may be weak
   - Higher values (0.6-0.8): Fewer but stronger matches
   - Very high (0.9+): Only near-identical clauses

2. **Interpret Results**:
   - **Similarity Score**: How well the clauses match semantically
   - **Classification Confidence**: How certain the model is about the relationship type
   - High similarity + high confidence = very reliable match

## Example Output

```
Match 1
Similarity: 87.3% | Entailment

Confidence:
[entailment 92.4%] [neutral 6.1%] [contradiction 1.5%]

Similarity: 87.3% | Classification confidence: 92.4%
```

**What was added:**
- **Similarity Score**: Shows how semantically similar the matched clauses are (0-100%)
- **Classification Confidence**: Shows model's confidence for each label (entailment, contradiction, neutral)
- **Sorted Confidence Badges**: All three label probabilities displayed, sorted by confidence

**UI Improvements:**
- Similarity score badge in match header (gray badge)
- Confidence section showing all three label probabilities
- Updated reason text to show both similarity and classification confidence
- Better visual hierarchy with labeled sections

---

## Technical Changes

### Model Training
- Added XGBoost to requirements.txt
- Updated config.py to set XGBoost as default model
- Trained XGBoost model with optimized hyperparameters:
  - n_estimators: 200
  - max_depth: 10
  - learning_rate: 0.1
  - eval_metric: mlogloss
