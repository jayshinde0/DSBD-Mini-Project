# Ollama Integration Guide

## Overview

The Legal Clause Comparator now supports both **Machine Learning models** (XGBoost, Logistic Regression) and **Large Language Models** via Ollama (Mistral, Llama 3.1).

## What is Ollama?

Ollama is a tool that lets you run large language models locally on your machine. It's like having ChatGPT running on your own computer.

## Current Configuration

- **Default Model**: Mistral 7B
- **Available Models**: 
  - Mistral 7B (configured)
  - Llama 3.1 (configured)
  - Qwen 2.5 Coder 7B (installed)

## How to Use

### 1. Start Ollama (if not running)

```bash
ollama serve
```

This starts the Ollama server on `http://localhost:11434`

### 2. Select Model in UI

1. Open http://127.0.0.1:5000
2. In the **Classification Model** dropdown, you'll see:
   - **Machine Learning Models** (fast, offline)
     - XGBoost (73.81% accuracy) ⭐ Default
     - Logistic Regression (65% accuracy)
     - Random Forest (not trained)
   - **LLM Models (Ollama)** (slower, more intelligent)
     - Mistral 7B (via Ollama)
     - Llama 3.1 (via Ollama)

3. Choose your preferred model
4. Upload your clause files and compare

## Model Comparison

| Model | Speed | Accuracy | Use Case |
|-------|-------|----------|----------|
| **XGBoost** | Very Fast | 73.81% | Quick comparisons, batch processing |
| **Logistic Regression** | Very Fast | 65% | Simple comparisons |
| **Mistral 7B** | Slow | High | Complex legal reasoning, nuanced analysis |
| **Llama 3.1** | Slow | High | Alternative LLM option |

## When to Use Each Model

### Use XGBoost (ML) when:
- ✅ You need fast results
- ✅ Processing many document pairs
- ✅ Clauses are straightforward
- ✅ You want consistent, predictable results

### Use Mistral/Llama (Ollama) when:
- ✅ You need deep understanding of legal nuances
- ✅ Clauses are complex or ambiguous
- ✅ You want natural language explanations
- ✅ Speed is not critical

## Installing Additional Ollama Models

To add more models:

```bash
# List available models
ollama list

# Pull a new model (e.g., llama3.1)
ollama pull llama3.1

# Pull Mistral
ollama pull mistral

# Pull other models
ollama pull codellama
ollama pull phi
```

## Configuration

### Change Default Ollama Model

Edit `app/app.py`:

```python
MODEL = "mistral"  # Change to "llama3.1", "codellama", etc.
```

### Add New Models to UI

Edit `app/templates/index.html`:

```html
<optgroup label="LLM Models (Ollama)">
  <option value="mistral">Mistral 7B (via Ollama)</option>
  <option value="llama3.1">Llama 3.1 (via Ollama)</option>
  <option value="codellama">Code Llama (via Ollama)</option>  <!-- Add this -->
</optgroup>
```

## Troubleshooting

### Error: "Cannot connect to Ollama"

**Solution**: Start Ollama server
```bash
ollama serve
```

### Error: "Model not found"

**Solution**: Pull the model first
```bash
ollama pull mistral
```

### Ollama is slow

**Reasons**:
- LLMs are computationally intensive
- First run downloads the model
- CPU inference is slower than GPU

**Solutions**:
- Use GPU if available (Ollama auto-detects)
- Use smaller models (e.g., phi instead of llama3.1)
- Stick with ML models (XGBoost) for speed

## Performance Tips

1. **First comparison is slow**: Ollama loads the model into memory on first use
2. **Subsequent comparisons are faster**: Model stays in memory
3. **Use ML models for batch processing**: Much faster for multiple comparisons
4. **Use Ollama for complex cases**: Better understanding of legal nuances

## Technical Details

### How It Works

1. **ML Mode** (XGBoost):
   - Uses sentence embeddings to find similar clauses
   - Filters by similarity threshold
   - Classifies with trained XGBoost model
   - Fast and consistent

2. **Ollama Mode** (Mistral/Llama):
   - Sends clauses to local Ollama server
   - LLM analyzes and matches clauses
   - LLM classifies relationships
   - Provides natural language explanations
   - Slower but more intelligent

### API Endpoints

- **Ollama API**: `http://localhost:11434/api/generate`
- **Flask App**: `http://127.0.0.1:5000`

## Example Usage

### Quick Comparison (XGBoost)
1. Select "XGBoost (73.81% accuracy) ⭐"
2. Upload clauses_A.txt and clauses_B.txt
3. Click Compare
4. Results in ~2-3 seconds

### Deep Analysis (Mistral)
1. Select "Mistral 7B (via Ollama)"
2. Upload clauses_A.txt and clauses_B.txt
3. Click Compare
4. Results in ~30-60 seconds (first time)
5. Get detailed explanations

## Status

✅ Ollama installed (v0.21.2)
✅ Mistral 7B available
✅ Llama 3.1 available
✅ Flask app configured
✅ UI updated with model selector
✅ Ready to use!

**App URL**: http://127.0.0.1:5000
