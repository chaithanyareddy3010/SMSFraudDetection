"""Scam SMS Shield - Flask backend."""

import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request
import joblib

from db import get_stats, save_check, save_report
from scam_sms_detector import explain, has_risk_signal, preprocess, train_model

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "scam_detector.joblib"

TOKEN_LABELS = {
    "urltoken": "<link>",
    "phonetoken": "<phone no.>",
    "moneytoken": "<money amount>",
    "numtoken": "<number>",
}

app = Flask(__name__)


def load_or_train_model():
    """Load persisted model if available, otherwise train and save it."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return train_model()


def format_red_flags(raw_flags):
    """Convert internal placeholder tokens into readable red-flag labels."""
    formatted = []
    for flag in raw_flags:
        label = flag
        for token, replacement in TOKEN_LABELS.items():
            label = label.replace(token, replacement)
        formatted.append(label)
    return formatted


def classify_verdict(prob):
    """Map scam probability to SCAM / SUSPICIOUS / SAFE verdict."""
    if prob >= 0.7:
        return "SCAM"
    if prob >= 0.4:
        return "SUSPICIOUS"
    return "SAFE"


model = load_or_train_model()


@app.route("/")
def index():
    """Serve the SMS checker page."""
    return render_template("index.html")


@app.route("/dashboard")
def dashboard():
    """Serve the analytics dashboard page."""
    return render_template("dashboard.html")


@app.route("/api/check", methods=["POST"])
def api_check():
    """Classify an SMS message, explain red flags, and persist to Supabase."""
    payload = request.get_json(silent=True) or {}
    message = (payload.get("message") or "").strip()
    if not message:
        return jsonify({"error": "Message is required."}), 400

    clean = preprocess(message)
    prob = float(model.predict_proba([clean])[0][1])
    if not has_risk_signal(message):
        prob = min(prob, 0.30)
    verdict = classify_verdict(prob)
    red_flags = format_red_flags(explain(model, clean)) if prob >= 0.4 else []

    rounded_prob = round(prob, 4)
    save_check(message, verdict, rounded_prob, red_flags)

    return jsonify(
        {
            "verdict": verdict,
            "probability": rounded_prob,
            "red_flags": red_flags,
        }
    )


@app.route("/api/report", methods=["POST"])
def api_report():
    """Save a user-reported correction for a misclassified message."""
    payload = request.get_json(silent=True) or {}
    message = (payload.get("message") or "").strip()
    predicted = str(payload.get("predicted") or "").strip().upper()
    correct_label = str(payload.get("correct_label") or "").strip().upper()

    if not message:
        return jsonify({"error": "Message is required."}), 400
    if correct_label not in ("SCAM", "SAFE"):
        return jsonify({"error": "correct_label must be SCAM or SAFE."}), 400

    save_report(message, predicted, correct_label)
    return jsonify({"status": "ok", "message": "Report saved. Thank you!"})


@app.route("/api/dashboard", methods=["GET"])
def api_dashboard():
    """Return full dashboard metrics, daily stats, top red flags, and recent checks."""
    return jsonify(get_stats())


@app.route("/api/stats", methods=["GET"])
def api_stats():
    """Return summary stats for the checker page."""
    stats = get_stats()
    return jsonify(
        {
            "total_checks": stats["total_checks"],
            "scams_found": stats["scams"],
            "top_red_flags": stats["top_red_flags"][:6],
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
