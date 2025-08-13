from flask import Flask, request, jsonify
import os
from sentence_transformers import SentenceTransformer, util

app = Flask(__name__)

# Choose a light multilingual model (fast & small, supports Kannada + English)
# Change via env var MODEL_ID if you want a different model.
MODEL_ID = os.getenv(
    "MODEL_ID",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
app.logger.info(f"Loading model: {MODEL_ID}")
model = SentenceTransformer(MODEL_ID)

@app.route("/", methods=["GET"])
def home():
    return "✅ Kannada–English Similarity API is running."

@app.route("/healthz", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/compare", methods=["POST"])
def compare():
    data = request.get_json(force=True) or {}
    text1 = data.get("text1", "").strip()
    text2 = data.get("text2", "").strip()

    if not text1 or not text2:
        return jsonify({"error": "Both 'text1' and 'text2' are required"}), 400

    # Encode & score
    emb = model.encode([text1, text2], convert_to_tensor=True, normalize_embeddings=True)
    score = util.cos_sim(emb[0], emb[1]).item()

    # (Optional) Save on server (ephemeral on Render)
    try:
        with open("comparison_result.txt", "w", encoding="utf-8") as f:
            f.write(f"Text 1: {text1}\nText 2: {text2}\nSimilarity Score: {score:.4f}\n")
    except Exception:
        pass

    return jsonify({
        "text1": text1,
        "text2": text2,
        "similarity_score": round(float(score), 4)
    })

if __name__ == "__main__":
    # Local run: python app.py
    app.run(host="0.0.0.0", port=5000)
