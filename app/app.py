"""
app.py — Flask app to compare legal clauses across two PDF documents
using local Ollama (Mistral or llama3.1) or trained ML models (XGBoost, etc.)
"""

import json
import re
import sys
import tempfile
import os

import pdfplumber
import requests
from flask import Flask, jsonify, render_template, request
from pypdf import PdfReader

# Make learning_model importable
_LM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "learning_model")
sys.path.insert(0, os.path.abspath(_LM_DIR))

app = Flask(__name__)

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "mistral"  # Changed to Mistral
MAX_TEXT_CHARS = 6000


# ── Helpers ───────────────────────────────────────────────────────────────────

def extract_text(path: str) -> str:
    text = ""
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    text += t + "\n"
    except Exception:
        pass

    if not text.strip():
        try:
            reader = PdfReader(path)
            for page in reader.pages:
                t = page.extract_text()
                if t:
                    text += t + "\n"
        except Exception as e:
            print(f"[WARN] pypdf failed: {e}")

    return text


def ollama(prompt: str, model: str = None) -> str:
    """Call Ollama API with specified model."""
    if model is None:
        model = MODEL
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=180,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        raise RuntimeError("Cannot connect to Ollama. Make sure it is running: `ollama serve`")
    except requests.exceptions.Timeout:
        raise RuntimeError("Ollama request timed out.")


def extract_clauses(text: str, doc_label: str, model: str = None) -> list[str]:
    truncated = text[:MAX_TEXT_CHARS]
    prompt = f"""You are a legal document analyst.
Extract all distinct legal clauses from the document below.
Each clause should be a self-contained statement or provision.
Return ONLY a JSON array of strings — no explanation, no extra text.

Document ({doc_label}):
\"\"\"
{truncated}
\"\"\"

JSON array of clauses:"""

    raw = ollama(prompt, model)
    try:
        start = raw.index("[")
        end = raw.rindex("]") + 1
        clauses = json.loads(raw[start:end])
        return [c.strip() for c in clauses if isinstance(c, str) and len(c.strip()) >= 10]
    except (ValueError, json.JSONDecodeError):
        lines = re.split(r"\n+", raw)
        return [re.sub(r"^\s*[\d\-\*\.\)]+\s*", "", l).strip() for l in lines if len(l.strip()) >= 10]


def match_and_classify_with_ollama(clauses_a: list[str], clauses_b: list[str], similarity_threshold: float = 0.5, model: str = None) -> list[dict]:
    """
    Optimized Ollama mode:
    1. Use embeddings to find best matches (fast)
    2. Only classify matched pairs with Ollama (much faster than processing all clauses)
    """
    from sentence_transformers import SentenceTransformer
    import numpy as np

    # Step 1: Find matches using embeddings (same as ML mode)
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    emb_a = embedding_model.encode(clauses_a, normalize_embeddings=True)
    emb_b = embedding_model.encode(clauses_b, normalize_embeddings=True)

    sim_matrix = emb_a @ emb_b.T
    best_b_indices = sim_matrix.argmax(axis=1)
    best_similarities = sim_matrix.max(axis=1)

    # Filter by similarity threshold
    pairs = []
    similarities = []
    for i in range(len(clauses_a)):
        if best_similarities[i] >= similarity_threshold:
            pairs.append((clauses_a[i], clauses_b[best_b_indices[i]]))
            similarities.append(best_similarities[i])

    if not pairs:
        return []

    # Step 2: Classify each pair with Ollama (one at a time for better control)
    matches = []
    for idx, (clause_a, clause_b) in enumerate(pairs):
        prompt = f"""You are a legal NLI expert. Classify the relationship between these two clauses:

Clause A: {clause_a}
Clause B: {clause_b}

Classify as ONE of: entailment, contradiction, neutral

Rules:
- entailment: B logically follows from A or is consistent with A
- contradiction: B directly contradicts or conflicts with A  
- neutral: related topic but neither entails nor contradicts

Respond with ONLY a JSON object (no extra text):
{{"label": "entailment|contradiction|neutral", "reason": "one sentence explanation"}}"""

        try:
            raw = ollama(prompt, model)
            # Extract JSON
            start = raw.find("{")
            end = raw.rfind("}") + 1
            if start >= 0 and end > start:
                result = json.loads(raw[start:end])
                label = result.get("label", "neutral").lower().strip()
                if label not in ("entailment", "contradiction", "neutral"):
                    label = "neutral"
                
                matches.append({
                    "topic": label.capitalize(),
                    "clause_a": clause_a,
                    "clause_b": clause_b,
                    "label": label,
                    "reason": result.get("reason", f"Classified by {model or 'Ollama'}"),
                    "similarity": float(similarities[idx]),
                })
        except Exception as e:
            # Fallback to neutral if Ollama fails
            matches.append({
                "topic": "Neutral",
                "clause_a": clause_a,
                "clause_b": clause_b,
                "label": "neutral",
                "reason": f"Classification failed: {str(e)}",
                "similarity": float(similarities[idx]),
            })

    # Sort by label
    order = {"contradiction": 0, "entailment": 1, "neutral": 2}
    matches.sort(key=lambda m: order.get(m["label"], 3))
    return matches


def match_clauses(clauses_a: list[str], clauses_b: list[str], model: str = None) -> list[dict]:
    """Legacy Ollama mode: find matching pairs AND classify in one LLM call (SLOW)."""
    list_a = "\n".join(f"{i+1}. {c}" for i, c in enumerate(clauses_a))
    list_b = "\n".join(f"{i+1}. {c}" for i, c in enumerate(clauses_b))

    prompt = f"""You are a legal document comparison expert with NLI (Natural Language Inference) knowledge.
Below are clauses extracted from two legal documents.

1. Find pairs of clauses (one from Document A, one from Document B) that address the same topic, section, or legal concept.
2. For each matched pair, classify the relationship as one of:
   - "entailment"    : clause_b logically follows from / is consistent with clause_a
   - "contradiction" : clause_b directly contradicts or conflicts with clause_a
   - "neutral"       : both address the same topic but neither entails nor contradicts the other

Return ONLY a JSON array of objects with this exact structure (no extra text):
[
  {{
    "topic": "<short topic name>",
    "clause_a": "<full clause text from Document A>",
    "clause_b": "<full clause text from Document B>",
    "label": "entailment" | "contradiction" | "neutral",
    "reason": "<one sentence explaining the classification>"
  }}
]

Document A clauses:
{list_a}

Document B clauses:
{list_b}

JSON array of matched pairs:"""

    raw = ollama(prompt, model)
    try:
        start = raw.index("[")
        end = raw.rindex("]") + 1
        matches = json.loads(raw[start:end])
        valid = []
        for m in matches:
            if isinstance(m, dict) and "clause_a" in m and "clause_b" in m:
                m["label"] = m.get("label", "neutral").lower().strip()
                if m["label"] not in ("entailment", "contradiction", "neutral"):
                    m["label"] = "neutral"
                valid.append(m)
        return valid
    except (ValueError, json.JSONDecodeError):
        return []


def match_and_classify_with_lr(clauses_a: list[str], clauses_b: list[str], similarity_threshold: float = 0.5, model_type: str = "xgboost") -> list[dict]:
    """
    ML mode — no Ollama at all.
    1. Use sentence embeddings to find the best-matching clause from B for each clause in A
       (cosine similarity, top-1 match per clause).
    2. Filter matches by similarity threshold (default: 0.5).
    3. Run predict_batch only on those matched pairs.
    4. Sort by label: contradiction → entailment → neutral.
    """
    from predict import predict_batch
    from sentence_transformers import SentenceTransformer
    import numpy as np

    model = SentenceTransformer("all-MiniLM-L6-v2")
    emb_a = model.encode(clauses_a, normalize_embeddings=True)
    emb_b = model.encode(clauses_b, normalize_embeddings=True)

    # cosine similarity matrix (already normalised, so dot product = cosine)
    sim_matrix = emb_a @ emb_b.T  # shape: (len_a, len_b)

    # For each clause in A, pick the single most similar clause in B
    best_b_indices = sim_matrix.argmax(axis=1)
    best_similarities = sim_matrix.max(axis=1)

    # Filter by similarity threshold
    pairs = []
    similarities = []
    for i in range(len(clauses_a)):
        if best_similarities[i] >= similarity_threshold:
            pairs.append((clauses_a[i], clauses_b[best_b_indices[i]]))
            similarities.append(best_similarities[i])

    if not pairs:
        return []

    results = predict_batch(pairs, model_type)

    matches = []
    for idx, r in enumerate(results):
        label = r["label"]
        proba = r.get("probabilities", {})
        confidence = proba.get(label, 0)
        similarity = similarities[idx]
        matches.append({
            "topic": label.capitalize(),
            "clause_a": r["sentence1"],
            "clause_b": r["sentence2"],
            "label": label,
            "reason": f"Similarity: {similarity:.1%} | Classification confidence: {confidence:.1%}",
            "probabilities": proba,
            "similarity": float(similarity),
            "model_type": model_type,
        })

    order = {"contradiction": 0, "entailment": 1, "neutral": 2}
    matches.sort(key=lambda m: order.get(m["label"], 3))
    return matches


def clauses_from_text_file(file) -> list[str]:
    """Read a .txt file where each non-empty line is one clause."""
    content = file.read().decode("utf-8", errors="ignore")
    clauses = [l.strip() for l in content.splitlines() if len(l.strip()) >= 10]
    return clauses


def build_response(file_a, file_b, clauses_a, clauses_b, classifier: str = "ollama", similarity_threshold: float = 0.5, model_type: str = "xgboost", ollama_model: str = None):
    if classifier == "lr":
        matches = match_and_classify_with_lr(clauses_a, clauses_b, similarity_threshold, model_type)
    else:
        # Use optimized Ollama mode (embeddings + Ollama classification)
        matches = match_and_classify_with_ollama(clauses_a, clauses_b, similarity_threshold, ollama_model)

    label_counts = {"entailment": 0, "contradiction": 0, "neutral": 0}
    for m in matches:
        label_counts[m.get("label", "neutral")] += 1
    return jsonify({
        "doc_a_name": file_a.filename,
        "doc_b_name": file_b.filename,
        "clauses_a_count": len(clauses_a),
        "clauses_b_count": len(clauses_b),
        "matches": matches,
        "label_counts": label_counts,
        "classifier": classifier,
        "similarity_threshold": similarity_threshold,
        "model_type": model_type if classifier == "lr" else ollama_model,
    })


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/compare", methods=["POST"])
def compare():
    """PDF mode — extract clauses via LLM then classify."""
    if "doc_a" not in request.files or "doc_b" not in request.files:
        return jsonify({"error": "Both doc_a and doc_b files are required."}), 400

    file_a = request.files["doc_a"]
    file_b = request.files["doc_b"]

    if not file_a.filename.lower().endswith(".pdf") or not file_b.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files are supported in PDF mode."}), 400

    path_a = path_b = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_a, \
             tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_b:
            file_a.save(tmp_a.name)
            file_b.save(tmp_b.name)
            path_a, path_b = tmp_a.name, tmp_b.name

        text_a = extract_text(path_a)
        text_b = extract_text(path_b)

        if not text_a.strip():
            return jsonify({"error": "Could not extract text from Document A."}), 422
        if not text_b.strip():
            return jsonify({"error": "Could not extract text from Document B."}), 422

        clauses_a = extract_clauses(text_a, "Document A")
        clauses_b = extract_clauses(text_b, "Document B")

        if not clauses_a:
            return jsonify({"error": "No clauses found in Document A."}), 422
        if not clauses_b:
            return jsonify({"error": "No clauses found in Document B."}), 422

        similarity_threshold = float(request.form.get("similarity_threshold", 0.5))
        model_type = request.form.get("model_type", "xgboost")
        classifier = request.form.get("classifier", "lr")
        ollama_model = request.form.get("ollama_model", None)
        return build_response(file_a, file_b, clauses_a, clauses_b, classifier, similarity_threshold, model_type, ollama_model)

    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    except Exception as e:
        return jsonify({"error": f"Unexpected error: {str(e)}"}), 500
    finally:
        for p in [path_a, path_b]:
            if p:
                try:
                    os.unlink(p)
                except Exception:
                    pass


@app.route("/compare-text", methods=["POST"])
def compare_text():
    """Text mode — each file is a .txt with one clause per line."""
    if "doc_a" not in request.files or "doc_b" not in request.files:
        return jsonify({"error": "Both doc_a and doc_b files are required."}), 400

    file_a = request.files["doc_a"]
    file_b = request.files["doc_b"]

    if not file_a.filename.lower().endswith(".txt") or not file_b.filename.lower().endswith(".txt"):
        return jsonify({"error": "Only .txt files are supported in text mode."}), 400

    try:
        clauses_a = clauses_from_text_file(file_a)
        clauses_b = clauses_from_text_file(file_b)

        if not clauses_a:
            return jsonify({"error": "No clauses found in Document A. Make sure each line is a clause."}), 422
        if not clauses_b:
            return jsonify({"error": "No clauses found in Document B. Make sure each line is a clause."}), 422

        similarity_threshold = float(request.form.get("similarity_threshold", 0.5))
        model_type = request.form.get("model_type", "xgboost")
        classifier = request.form.get("classifier", "lr")
        ollama_model = request.form.get("ollama_model", None)
        return build_response(file_a, file_b, clauses_a, clauses_b, classifier, similarity_threshold, model_type, ollama_model)

    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    except Exception as e:
        return jsonify({"error": f"Unexpected error: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000, use_reloader=False)
