"""Flask interface for the existing speech emotion classifier."""
import os
import tempfile
import threading
from pathlib import Path

import joblib
import numpy as np
import librosa
from flask import Flask, jsonify, redirect, render_template, request, url_for
from werkzeug.exceptions import HTTPException

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE_DIR / "randomForestModel.pkl"))
SCALER_PATH = Path(os.environ.get("SCALER_PATH", BASE_DIR / "scaler.pkl"))
ALLOWED_EXTENSIONS = {"wav", "mp3"}
MAX_BYTES = 25 * 1024 * 1024
MIN_SECONDS = 1.0
# These settings and their feature order must match the existing training code.
CLIP_OFFSET = 0.6
CLIP_DURATION = 2.5

app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=MAX_BYTES + 64 * 1024)
_model_lock = threading.Lock()
_cached_artifacts = None


class UserError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def model_files_exist():
    return MODEL_PATH.is_file() and SCALER_PATH.is_file()


def get_artifacts():
    """Load trusted training artifacts once per WSGI worker, only when needed."""
    global _cached_artifacts
    if not model_files_exist():
        raise UserError("The trained model or scaler is missing on the server. Contact the site administrator.", 503)
    with _model_lock:
        if _cached_artifacts is None:
            try:
                _cached_artifacts = (joblib.load(MODEL_PATH), joblib.load(SCALER_PATH))
            except Exception as exc:
                app.logger.exception("Could not load model artifacts")
                raise UserError("The model is unavailable. Contact the site administrator.", 503) from exc
    return _cached_artifacts


def extract_features(data, sample_rate):
    """Original 162-value feature pipeline; do not change without retraining."""
    result = np.array([], dtype=np.float64)
    zcr = np.mean(librosa.feature.zero_crossing_rate(y=data).T, axis=0)
    result = np.hstack((result, zcr))
    stft = np.abs(librosa.stft(data))
    chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sample_rate).T, axis=0)
    result = np.hstack((result, chroma))
    mfcc = np.mean(librosa.feature.mfcc(y=data, sr=sample_rate).T, axis=0)
    result = np.hstack((result, mfcc))
    rms = np.mean(librosa.feature.rms(y=data).T, axis=0)
    result = np.hstack((result, rms))
    mel = np.mean(librosa.feature.melspectrogram(y=data, sr=sample_rate).T, axis=0)
    return np.hstack((result, mel))


def display_label(label):
    return str(label).replace("_", " ").title()


def predict_audio(audio_path, model, scaler):
    try:
        data, sample_rate = librosa.load(audio_path, duration=CLIP_DURATION, offset=CLIP_OFFSET)
    except Exception as exc:
        raise UserError("This recording could not be decoded. Try a valid WAV or MP3 file.") from exc

    if data.size < 0.4 * sample_rate:
        raise UserError("The recording is too short. Record at least 1 second; 3–10 seconds of clear speech works best.")
    if not np.all(np.isfinite(data)) or float(np.sqrt(np.mean(data**2))) < 0.0005:
        raise UserError("No clear audio was detected in the analyzed segment. Try recording again.")

    features = extract_features(data, sample_rate).reshape(1, -1)
    if getattr(scaler, "n_features_in_", features.shape[1]) != features.shape[1]:
        raise UserError("The scaler does not match the audio feature pipeline. Contact the site administrator.", 503)
    scaled_features = scaler.transform(features)
    if getattr(model, "n_features_in_", scaled_features.shape[1]) != scaled_features.shape[1]:
        raise UserError("The model does not match the scaler. Contact the site administrator.", 503)

    predicted_class = model.predict(scaled_features)[0]
    predicted_emotion = display_label(predicted_class)
    confidence = None
    scores = []
    if hasattr(model, "predict_proba") and hasattr(model, "classes_"):
        probabilities = np.asarray(model.predict_proba(scaled_features)[0], dtype=float)
        if probabilities.ndim == 1 and len(probabilities) == len(model.classes_) and np.all(np.isfinite(probabilities)) and np.all((probabilities >= 0) & (probabilities <= 1)):
            scores = [
                {"label": display_label(label), "score": round(float(probability) * 100, 2)}
                for label, probability in zip(model.classes_, probabilities)
            ]
            scores.sort(key=lambda entry: entry["score"], reverse=True)
            matches = np.flatnonzero(np.asarray(model.classes_) == predicted_class)
            if matches.size:
                confidence = round(float(probabilities[matches[0]]) * 100, 2)
    return {
        "prediction": predicted_emotion,
        "confidence": confidence,
        "scores": scores,
        "analyzed_seconds": round(data.size / sample_rate, 2),
        "offset_seconds": CLIP_OFFSET,
    }


def analyze_upload():
    audio_file = request.files.get("audio")
    if not audio_file or not audio_file.filename:
        raise UserError("Choose or record an audio file first.")
    extension = audio_file.filename.rsplit(".", 1)[-1].lower() if "." in audio_file.filename else ""
    if extension not in ALLOWED_EXTENSIONS:
        raise UserError("Unsupported file type. Please upload a WAV or MP3 file.")
    # Bound actual file size as well as the multipart body.
    audio_file.stream.seek(0, os.SEEK_END)
    size = audio_file.stream.tell()
    audio_file.stream.seek(0)
    if not size:
        raise UserError("The audio file is empty.")
    if size > MAX_BYTES:
        raise UserError("Maximum audio size is 25 MB.", 413)

    model, scaler = get_artifacts()
    # Unique directory outside the public static folder; always cleaned up.
    with tempfile.TemporaryDirectory(prefix="speech_audio_") as directory:
        path = Path(directory) / f"recording.{extension}"
        audio_file.save(path)
        return predict_audio(str(path), model, scaler)


def wants_json():
    return request.path.startswith("/api/") or request.accept_mimetypes.best == "application/json"


def render_result(result=None, error=None, status=200):
    if wants_json():
        if error:
            return jsonify(ok=False, error=error), status
        return jsonify(ok=True, **result), status
    return render_template("index.html", result=result, error=error, model_files_present=model_files_exist()), status


@app.get("/")
def index():
    return render_template("index.html", result=None, error=None, model_files_present=model_files_exist())


@app.get("/predict")
def predict_page():
    return redirect(url_for("index"))


@app.post("/predict")
@app.post("/api/predict", endpoint="api_predict")
def predict():
    try:
        return render_result(result=analyze_upload())
    except UserError as exc:
        return render_result(error=str(exc), status=exc.status)
    except HTTPException:
        raise
    except Exception:
        app.logger.exception("Audio analysis failed")
        return render_result(error="Analysis could not be completed. Please try another recording or contact the site administrator.", status=500)


@app.get("/api/health")
def health():
    # This reports file presence, not measured model accuracy or compatibility.
    ready = model_files_exist()
    return jsonify(status="files_present" if ready else "files_missing", model_files_present=ready), 200 if ready else 503


@app.errorhandler(413)
def too_large(_error):
    return render_result(error="Maximum audio size is 25 MB.", status=413)


@app.after_request
def headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "microphone=(self)")
    if request.method == "POST":
        response.headers["Cache-Control"] = "no-store"
    return response


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
