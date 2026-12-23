# SpeechSense — Speech Emotion Recognition

An upgraded Flask interface for the original speech emotion recognition model. Upload a WAV or MP3, or record audio with your microphone, preview it, and view the model's prediction with class probabilities when the model supports them.

## Features
- Responsive dark dashboard, drag-and-drop upload and audio player.
- Browser microphone recording (HTTPS or localhost; permission required), automatically converted to WAV.
- Predicted class, confidence for that class, and per-class probability bars.
- In-tab session history with a clear control and downloadable JSON result.
- Input validation, size limit of 25 MB, silence/short-clip checks, temporary upload deletion, and friendly errors.
- Original /predict endpoint, JSON /api/predict endpoint, and file-presence /api/health endpoint.

The scores are estimates of vocal patterns, not proof of a person's actual feelings.

## Run locally

Extract the ZIP and open the folder containing app.py.

1. Place your existing trusted training files randomForestModel.pkl and scaler.pkl alongside app.py. They are intentionally not included or committed.
2. Create a virtual environment:
   - macOS/Linux: python3 -m venv .venv && source .venv/bin/activate
   - Windows PowerShell: py -m venv .venv; .venv\Scripts\Activate.ps1
3. Install dependencies: python -m pip install -r requirements.txt
4. Run: python app.py
5. Open http://127.0.0.1:5000

## Upload to GitHub

1. Extract the ZIP.
2. Open the extracted Speech_Emotion_Recognition_Frontend directory.
3. Upload the contents of that directory, including app.py, static/, templates/, wsgi.py, requirements.txt, README.md, and .gitignore, to your chosen GitHub repository. Do not overwrite another unrelated project's files.
4. Commit the changes. Do not publish private recordings, secrets, or untrusted model files.

Alternatively, if you already cloned the correct repository, copy these updated files into it, review changes with git status and git diff, then commit and push.

## Update your existing PythonAnywhere website

You said that both trained model files are already on PythonAnywhere. Keep them and your existing working virtual environment; you do not need to put the model files on GitHub.

1. Back up your existing app.py, static/ and templates/ before updating.
2. In your PythonAnywhere Bash console, go to the **existing** repository/project directory. Pull the update if it is a clean Git-connected project (`git pull`), or upload the updated files manually. Resolve any local changes safely; do not use a destructive reset.
3. Verify that the trained model and scaler are still present in the same directory as the updated app.py. If they're elsewhere, set the environment variables MODEL_PATH and SCALER_PATH to their absolute paths in your WSGI configuration, before importing the app.
4. Keep your current working virtualenv/dependencies if possible because serialized models can be version-specific. If needed, install missing dependencies in that virtual environment (`python -m pip install -r requirements.txt`).
5. In the Web tab, confirm that your existing WSGI configuration imports your Flask app and uses the correct project path and environment. For example, replace the placeholder below with the actual directory if your WSGI file needs adjustment:

```python
import sys
# import os  # only if setting alternate artifact paths
path = "/home/YOUR_USERNAME/YOUR_PROJECT"
if path not in sys.path:
    sys.path.insert(0, path)
# os.environ["MODEL_PATH"] = "/absolute/path/randomForestModel.pkl"
# os.environ["SCALER_PATH"] = "/absolute/path/scaler.pkl"
from app import app as application
```

6. Reload your existing web app from the Web tab, then open its HTTPS URL. Check the homepage and test with your own short speech sample.
7. If analysis fails, inspect the error log from the Web tab. The /api/health endpoint reports whether both artifact files exist, not whether predictions work.

Do not change your domain or create a second web app unless that is what you want.

## Model compatibility

The original librosa feature extraction order and defaults are retained: zero crossing rate, chroma STFT, 20 MFCC values, RMS and mel spectrogram statistics (162 features), with a 0.6-second offset and 2.5-second segment. Use the precise library versions from your training notebook or existing working deployment for compatibility. The model files are not part of this project; this interface does not retrain or improve model accuracy on its own. Loading pickle/joblib files can execute code: use only trusted training artifacts. Reload the app after replacing model files because the artifacts are cached per worker.

## API example

```bash
curl -X POST https://YOUR_USERNAME.pythonanywhere.com/api/predict -F "audio=@voice.wav"
```

Returns JSON containing ok, prediction, confidence (or null), scores, analyzed_seconds, and offset_seconds. Labels come from the supplied classifier.

## Tests

```bash
python -m pip install pytest
python -m pytest -q
```

Tests use synthetic audio and mock training artifacts to verify the request flow. They do not evaluate your actual model's accuracy.
# SpeechSense
