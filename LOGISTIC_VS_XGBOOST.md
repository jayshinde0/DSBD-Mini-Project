
# Logistic Regression vs XGBoost: Complete Comparison

## Quick Summary

| Aspect | Logistic Regression | XGBoost |
|--------|-------------------|---------|
| **Type** | Linear Model | Ensemble (Tree-based) |
| **Complexity** | Simple | Complex |
| **Speed** | Very Fast | Fast |
| **Accuracy** | 65% (in our project) | 73.81% (in our project) |
| **Interpretability** | High | Medium |
| **Overfitting Risk** | Low | Medium (with tuning) |

---

## 1. What Are They?

### Logistic Regression
A **linear model** that draws straight lines (or hyperplanes) to separate classes.

**Analogy**: Like drawing a straight line on a graph to separate two groups of points.

```
Example: Separating cats from dogs
Feature 1: Weight →
Feature 2: Height ↑

Cats:  ●●●●●
       ●●●●●  |  ←── Straight line boundary
              |
Dogs:         |  ■■■■■
              |  ■■■■■
```

### XGBoost (Extreme Gradient Boosting)
An **ensemble of decision trees** that combines many simple models to make complex decisions.

**Analogy**: Like asking 200 experts (trees) and combining their opinions.

```
Example: Separating cats from dogs
Tree 1: If weight > 10kg → Dog (60% sure)
Tree 2: If height > 30cm → Dog (55% sure)
Tree 3: If weight > 10kg AND fluffy → Cat (70% sure)
...
Tree 200: Combines all above

Final: Dog (85% confidence)
```

---

## 2. How They Work

### Logistic Regression

**Step 1**: Calculate a weighted sum
```
score = w1×feature1 + w2×feature2 + ... + bias
```

**Step 2**: Apply sigmoid function
```
probability = 1 / (1 + e^(-score))
```

**Step 3**: Classify
```
if probability > 0.5 → Class 1
else → Class 0
```

**Example with our legal clauses**:
```python
# Features from clause pair
similarity = 0.85
word_overlap = 0.60
length_diff = 0.20

# Logistic Regression
score = (2.3 × 0.85) + (1.5 × 0.60) + (-0.8 × 0.20) + 0.5
      = 1.955 + 0.9 - 0.16 + 0.5
      = 3.195

probability = 1 / (1 + e^(-3.195)) = 0.96

Result: Entailment (96% confidence)
```

### XGBoost

**Step 1**: Build first tree
```
Tree 1: If similarity > 0.7 → Entailment (weak prediction)
```

**Step 2**: Find errors and build next tree to fix them
```
Tree 2: If word_overlap > 0.5 → Entailment (corrects Tree 1 errors)
```

**Step 3**: Repeat 200 times
```
Tree 3, Tree 4, ... Tree 200
```

**Step 4**: Combine all trees
```
Final prediction = 0.1×Tree1 + 0.1×Tree2 + ... + 0.1×Tree200
```

**Example with our legal clauses**:
```python
# Same features
similarity = 0.85
word_overlap = 0.60
length_diff = 0.20

# XGBoost (200 trees)
Tree 1:   similarity > 0.7 → +0.3 (Entailment)
Tree 2:   word_overlap > 0.5 → +0.2 (Entailment)
Tree 3:   length_diff < 0.3 → +0.15 (Entailment)
...
Tree 200: Combined features → +0.05 (Entailment)

Final score = sum of all trees = 0.92

Result: Entailment (92% confidence)
```

---

## 3. Key Differences

### A. Model Structure

**Logistic Regression**:
```
Input → [Linear Combination] → [Sigmoid] → Output
        (one step)
```

**XGBoost**:
```
Input → [Tree 1] → [Tree 2] → ... → [Tree 200] → [Combine] → Output
        (many steps, each correcting previous errors)
```

### B. Decision Boundaries

**Logistic Regression**: Can only draw **straight lines**
```
Feature Space:
  ●●●●●
  ●●●●●  |  ←── Straight boundary
         |
  ■■■■■  |
  ■■■■■  |
```

**XGBoost**: Can draw **complex, curved boundaries**
```
Feature Space:
  ●●●●●
  ●●●  ╱╲  ←── Curved boundary
      ╱  ╲
  ■■■╱    ╲■■
  ■■■      ■■
```

### C. Feature Interactions

**Logistic Regression**: Treats features **independently**
```python
# Each feature contributes separately
score = w1×f1 + w2×f2 + w3×f3

# Cannot capture: "If f1 is high AND f2 is low, then..."
```

**XGBoost**: Captures **feature interactions** automatically
```python
# Can learn complex patterns
Tree: If (similarity > 0.7 AND word_overlap < 0.3):
        → Contradiction
      Else if (similarity > 0.7 AND word_overlap > 0.6):
        → Entailment
```

---

## 4. Performance Comparison (Our Project)

### Accuracy

| Model | Overall | Contradiction | Entailment | Neutral |
|-------|---------|---------------|------------|---------|
| **Logistic Regression** | 65% | 74% | 56% ⚠️ | 65% |
| **XGBoost** | 73.81% ✓ | 81% ✓ | 73% ✓ | 68% |

**Key Insight**: XGBoost is much better at detecting **entailment** (+17%)

### Speed

| Model | Training | Prediction |
|-------|----------|------------|
| **Logistic Regression** | 5 seconds | 0.1 seconds |
| **XGBoost** | 15 seconds | 0.2 seconds |

Both are fast enough for real-time use.

### Memory

| Model | Model Size | RAM Usage |
|-------|-----------|-----------|
| **Logistic Regression** | 37 KB | Low |
| **XGBoost** | 150 KB | Medium |

---

## 5. Strengths & Weaknesses

### Logistic Regression

**Strengths** ✅:
- Very simple and interpretable
- Fast training and prediction
- Works well with linearly separable data
- Low risk of overfitting
- Requires less data

**Weaknesses** ❌:
- Cannot capture complex patterns
- Assumes linear relationships
- Poor with feature interactions
- Lower accuracy on complex tasks

**Best For**:
- Simple classification tasks
- When interpretability is critical
- Limited training data
- Baseline model

### XGBoost

**Strengths** ✅:
- High accuracy
- Handles complex patterns
- Captures feature interactions
- Robust to outliers
- Works with missing data

**Weaknesses** ❌:
- More complex (harder to interpret)
- Slower training
- Risk of overfitting (needs tuning)
- Requires more data
- More hyperparameters to tune

**Best For**:
- Complex classification tasks
- When accuracy is priority
- Sufficient training data
- Production systems

---

## 6. Real-World Example

### Scenario: Classifying Legal Clauses

**Clause A**: "The tenant shall pay rent on the first day of each month."
**Clause B**: "Rent is due monthly on the 1st."

**Features**:
- Similarity: 0.78
- Word overlap: 0.45
- Length difference: 0.35

### Logistic Regression Decision:
```
score = (2.3 × 0.78) + (1.5 × 0.45) + (-0.8 × 0.35)
      = 1.794 + 0.675 - 0.28
      = 2.189

probability = 1 / (1 + e^(-2.189)) = 0.90

Decision: Entailment (90% confidence)
Reasoning: High similarity score dominates
```

### XGBoost Decision:
```
Tree 1:  similarity > 0.7 → +0.25 (Entailment)
Tree 2:  word_overlap < 0.5 → -0.10 (Not strong entailment)
Tree 3:  "rent" in both → +0.20 (Entailment)
Tree 4:  "pay" vs "due" → +0.15 (Similar meaning)
...
Tree 200: Combined context → +0.05

Final score = 0.92

Decision: Entailment (92% confidence)
Reasoning: Considers multiple factors including semantic similarity
```

**Result**: Both agree, but XGBoost considers more nuanced factors.

---

## 7. When to Use Each

### Use Logistic Regression When:
- ✅ You need a simple, interpretable model
- ✅ You have limited training data (< 1000 samples)
- ✅ Speed is critical
- ✅ You want to understand feature importance easily
- ✅ The problem is relatively simple

### Use XGBoost When:
- ✅ You need maximum accuracy
- ✅ You have sufficient training data (> 1000 samples)
- ✅ The problem is complex
- ✅ You can afford slightly longer training time
- ✅ You're building a production system

---

## 8. Mathematical Formulas

### Logistic Regression

**Linear combination**:
```
z = w₁x₁ + w₂x₂ + ... + wₙxₙ + b
```

**Sigmoid function**:
```
σ(z) = 1 / (1 + e⁻ᶻ)
```

**Loss function (Cross-Entropy)**:
```
L = -[y log(ŷ) + (1-y) log(1-ŷ)]
```

### XGBoost

**Objective function**:
```
Obj = Σ L(yᵢ, ŷᵢ) + Σ Ω(fₖ)
      ↑                ↑
   Loss          Regularization
```

**Tree complexity**:
```
Ω(f) = γT + ½λ Σ wⱼ²
       ↑      ↑
   #leaves  leaf weights
```

**Gradient boosting**:
```
ŷ⁽ᵗ⁾ = ŷ⁽ᵗ⁻¹⁾ + η·fₜ(x)
       ↑         ↑
   Previous   New tree
   prediction
```

---

## 9. Visualization

### Decision Boundary Comparison

**Logistic Regression** (Linear):
```
     |
  ●  |  ■
  ●  |  ■
  ●  |  ■
─────┼─────
  ●  |  ■
  ●  |  ■
     |
```

**XGBoost** (Non-linear):
```
     ╱╲
  ● ╱  ╲ ■
  ●╱    ╲■
  ╱      ╲
─╱────────╲─
╱  ●    ■  ╲
           ╲■
```

---

## 10. Summary Table

| Feature | Logistic Regression | XGBoost |
|---------|-------------------|---------|
| **Algorithm Type** | Linear | Ensemble (Trees) |
| **Complexity** | Low | High |
| **Training Speed** | Very Fast | Fast |
| **Prediction Speed** | Very Fast | Fast |
| **Accuracy (Our Project)** | 65% | 73.81% |
| **Interpretability** | High | Medium |
| **Handles Non-linearity** | No | Yes |
| **Feature Interactions** | No | Yes |
| **Overfitting Risk** | Low | Medium |
| **Memory Usage** | Low | Medium |
| **Best Use Case** | Simple problems | Complex problems |

---

## Conclusion

**For our Legal Clause Comparator**:
- **XGBoost is better** because legal text relationships are complex and non-linear
- The 8.81% accuracy improvement (65% → 73.81%) is significant
- XGBoost better captures semantic nuances in legal language
- The slight increase in complexity is worth the accuracy gain

**Recommendation**: Use **XGBoost** for production, keep Logistic Regression as a fast baseline.
