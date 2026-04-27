# Ollama Performance Optimization

## Problem: Why Was Ollama So Slow?

### Original Implementation (SLOW ❌)
The old approach sent **ALL clauses** to Ollama in one massive prompt:

```
Document A: 10 clauses
Document B: 10 clauses
Total combinations: 10 × 10 = 100 possible pairs

Ollama had to:
1. Read and understand all 20 clauses
2. Find matching pairs from 100 combinations
3. Classify each matched pair
4. Generate JSON response

Result: 60-120 seconds for just 10 clauses!
```

**Why so slow?**
- Large context window (all clauses at once)
- Complex reasoning (matching + classification)
- Single massive LLM call
- Exponential complexity with more clauses

## Solution: Optimized Implementation (FAST ✅)

### New Approach: Hybrid Model
Combines the speed of embeddings with the intelligence of Ollama:

```
Step 1: Fast Matching (Embeddings)
- Use sentence-transformers to find similar clauses
- Compute cosine similarity matrix
- Filter by threshold (default: 50%)
- Time: ~2-3 seconds

Step 2: Smart Classification (Ollama)
- Only classify matched pairs (not all combinations)
- One Ollama call per matched pair
- Smaller, focused prompts
- Time: ~3-5 seconds per pair

Total: Much faster!
```

## Performance Comparison

### Example: 10 clauses in each document

| Method | Matching | Classification | Total Time |
|--------|----------|----------------|------------|
| **Old Ollama** | Ollama (slow) | Ollama (slow) | 60-120s ❌ |
| **New Ollama** | Embeddings (fast) | Ollama (focused) | 10-20s ✅ |
| **XGBoost** | Embeddings (fast) | XGBoost (instant) | 2-3s ⚡ |

### Speed Improvement
- **6-10x faster** than old Ollama implementation
- Still slower than XGBoost, but much more intelligent

## How It Works Now

### 1. Embedding-Based Matching (Fast)
```python
# Use sentence-transformers (same as XGBoost)
model = SentenceTransformer("all-MiniLM-L6-v2")
emb_a = model.encode(clauses_a)
emb_b = model.encode(clauses_b)

# Find best matches using cosine similarity
sim_matrix = emb_a @ emb_b.T
best_matches = sim_matrix.argmax(axis=1)

# Filter by threshold
matched_pairs = [(a, b) for a, b in pairs if similarity > 0.5]
```

### 2. Ollama Classification (Focused)
```python
# Classify each matched pair individually
for clause_a, clause_b in matched_pairs:
    prompt = f"""Classify the relationship:
    Clause A: {clause_a}
    Clause B: {clause_b}
    
    Label: entailment|contradiction|neutral
    Reason: one sentence"""
    
    result = ollama(prompt, model="mistral")
```

## Benefits of New Approach

### ✅ Faster
- 6-10x speed improvement
- Scales better with more clauses
- Parallel processing possible (future enhancement)

### ✅ More Reliable
- Smaller prompts = better JSON parsing
- Focused classification = more accurate
- Fallback handling for errors

### ✅ Better User Experience
- Reasonable wait times (10-20s vs 60-120s)
- Progress can be tracked (per-pair)
- Similarity scores included

### ✅ Flexible
- Can adjust similarity threshold
- Can switch between models easily
- Can add parallel processing later

## When to Use Each Model

### Use XGBoost (2-3s) ⚡
- Quick comparisons
- Batch processing
- Consistent results needed
- Speed is priority

### Use Optimized Ollama (10-20s) 🚀
- Need natural language explanations
- Complex legal reasoning required
- Nuanced understanding needed
- Accuracy > Speed

### Don't Use Old Ollama (60-120s) ❌
- Deprecated
- Too slow
- Kept for reference only

## Technical Details

### Complexity Analysis

**Old Ollama:**
- Time: O(n × m) where n, m = number of clauses
- Single LLM call with massive context
- 10 clauses: ~100 combinations to consider

**New Ollama:**
- Matching: O(n × m) but fast (embeddings)
- Classification: O(k) where k = matched pairs
- 10 clauses: ~10 matched pairs to classify

**XGBoost:**
- Matching: O(n × m) embeddings
- Classification: O(k) but instant
- 10 clauses: ~10 predictions in milliseconds

### Memory Usage

| Method | Memory | Notes |
|--------|--------|-------|
| Old Ollama | High | Large context window |
| New Ollama | Medium | Smaller prompts |
| XGBoost | Low | No LLM needed |

## Future Optimizations

### 1. Parallel Processing
Process multiple pairs simultaneously:
```python
import asyncio

async def classify_pair(clause_a, clause_b):
    return await ollama_async(prompt)

results = await asyncio.gather(*[
    classify_pair(a, b) for a, b in pairs
])
```
**Expected improvement**: 2-3x faster

### 2. Caching
Cache Ollama responses for identical pairs:
```python
cache = {}
key = hash((clause_a, clause_b))
if key in cache:
    return cache[key]
```
**Expected improvement**: Instant for repeated comparisons

### 3. Smaller Models
Use faster Ollama models:
- `phi` (1.3B params) - 3x faster
- `tinyllama` (1.1B params) - 5x faster
**Trade-off**: Lower accuracy

### 4. Batch Classification
Send multiple pairs in one Ollama call:
```python
prompt = f"""Classify these 5 pairs:
1. A: {a1} | B: {b1}
2. A: {a2} | B: {b2}
...
"""
```
**Expected improvement**: 2x faster

## Configuration

### Adjust Similarity Threshold
Lower threshold = more matches = slower:
```python
# In UI: Adjust slider
# Default: 0.5 (50%)
# Recommended: 0.4-0.6
```

### Switch Models
Faster models available:
```bash
ollama pull phi          # Smaller, faster
ollama pull tinyllama    # Smallest, fastest
```

Update in UI dropdown to use them.

## Monitoring Performance

Check Flask logs for timing:
```
[FEATURES] Loading embedding model: 2.1s
[OLLAMA] Classifying pair 1/10: 3.2s
[OLLAMA] Classifying pair 2/10: 2.8s
...
Total time: 15.3s
```

## Summary

✅ **Optimized Ollama is now 6-10x faster**
✅ **Uses hybrid approach: embeddings + focused LLM calls**
✅ **Still slower than XGBoost but much more intelligent**
✅ **Reasonable wait times (10-20s vs 60-120s)**

**Recommendation**: Use XGBoost for speed, Optimized Ollama for intelligence!
