from pathlib import Path
import io
import wave
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

import app as service


def wav_sample(seconds=4, silence=False):
    sample_rate = 22050
    times = np.arange(int(sample_rate * seconds)) / sample_rate
    values = np.zeros(len(times)) if silence else .15 * np.sin(2 * np.pi * 440 * times)
    file = io.BytesIO()
    with wave.open(file, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes((values * 32767).astype("<i2").tobytes())
    file.seek(0)
    return file


@pytest.fixture
def client():
    service.app.config.update(TESTING=True)
    return service.app.test_client()


@pytest.fixture
def dummy_artifacts(monkeypatch):
    # Synthetic artifacts test integration only, not emotion recognition accuracy.
    rng = np.random.default_rng(7)
    training = rng.normal(size=(12, 162))
    scaler = StandardScaler().fit(training)
    model = RandomForestClassifier(n_estimators=4, random_state=7).fit(
        scaler.transform(training), ["class_a", "class_b"] * 6)
    monkeypatch.setattr(service, "get_artifacts", lambda: (model, scaler))


def send(client, audio, name="voice.wav", route="/api/predict"):
    return client.post(route, data={"audio": (audio, name)}, headers={"Accept": "application/json"})


def test_home_and_legacy_get(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"SpeechSense" in response.data
    assert b'action="/predict"' in response.data
    assert client.get("/predict").status_code == 302


def test_errors(client):
    assert client.post("/api/predict").status_code == 400
    assert send(client, io.BytesIO(b"bad"), "bad.txt").status_code == 400
    assert send(client, io.BytesIO(b""), "empty.wav").status_code == 400


def test_missing_models(client, monkeypatch, tmp_path):
    monkeypatch.setattr(service, "MODEL_PATH", tmp_path / "missing.pkl")
    monkeypatch.setattr(service, "SCALER_PATH", tmp_path / "missing2.pkl")
    assert client.get("/api/health").status_code == 503
    assert send(client, wav_sample()).status_code == 503


def test_prediction(client, dummy_artifacts):
    response = send(client, wav_sample(), route="/predict")
    assert response.status_code == 200, response.get_json()
    body = response.get_json()
    assert body["ok"] is True
    assert body["prediction"] in ("Class A", "Class B")
    assert len(body["scores"]) == 2
    assert sum(x["score"] for x in body["scores"]) == pytest.approx(100, abs=.02)
    assert body["confidence"] == next(s["score"] for s in body["scores"] if s["label"] == body["prediction"])
    assert body["analyzed_seconds"] == 2.5
    assert response.headers["Cache-Control"] == "no-store"


def test_silence_and_invalid_audio(client, dummy_artifacts):
    assert send(client, wav_sample(silence=True)).status_code == 400
    assert send(client, wav_sample(seconds=.2)).status_code == 400
    assert send(client, io.BytesIO(b"not a real audio file")).status_code == 400


def test_html_response(client, dummy_artifacts):
    response = client.post("/predict", data={"audio": (wav_sample(), "voice.wav")})
    assert response.status_code == 200
    assert b"Class scores" in response.data


def test_large_upload(client, monkeypatch):
    monkeypatch.setitem(service.app.config, "MAX_CONTENT_LENGTH", 1024)
    assert send(client, io.BytesIO(b"a" * 2048)).status_code == 413
