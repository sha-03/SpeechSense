"use strict";
const $ = (id) => document.getElementById(id);
const form = $("audio-form"), fileInput = $("audio"), dropzone = $("dropzone");
const audioPlayer = $("audio-player"), maxBytes = 25 * 1024 * 1024;
let selectedFile = null, objectUrl = null, result = null, history = [];
let mode = "upload", busy = false, starting = false, processing = false, recording = false;
let stream = null, recorder = null, timer = null, started = 0;

function error(message = "") {
  $("client-error").textContent = message;
  $("client-error").hidden = !message;
}
function setMode(next) {
  if (recording || starting || processing || busy) return;
  mode = next;
  for (const name of ["upload", "record"]) {
    $(name + "-panel").hidden = name !== mode;
    $(name + "-mode").classList.toggle("active", name === mode);
    $(name + "-mode").setAttribute("aria-pressed", String(name === mode));
  }
  error();
}
function updateControls() {
  const locked = busy || starting || processing || recording;
  $("upload-mode").disabled = locked;
  $("record-mode").disabled = locked;
  fileInput.disabled = locked;
  $("remove-file").disabled = locked;
  $("record-button").disabled = busy || starting || processing;
  $("analyze-button").disabled = locked || !selectedFile;
  $("analyze-label").textContent = busy ? "Analyzing…" : "Analyze audio";
}
function formatSize(size) {
  return size < 1024 * 1024 ? `${Math.max(1, Math.round(size / 1024))} KB` : `${(size / 1024 / 1024).toFixed(1)} MB`;
}
function clearSelection() {
  selectedFile = null;
  fileInput.value = "";
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = null;
  audioPlayer.removeAttribute("src");
  audioPlayer.load();
  $("audio-preview").hidden = true;
  updateControls();
}
function selectFile(file, fromRecording = false) {
  if (!file) return;
  if (!/\.(wav|mp3)$/i.test(file.name)) {
    clearSelection();
    error("Choose a WAV or MP3 recording.");
    return;
  }
  if (!file.size || file.size > maxBytes) {
    clearSelection();
    error(file.size ? "Maximum file size is 25 MB." : "The recording is empty.");
    return;
  }
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  selectedFile = file;
  if (fromRecording) fileInput.value = "";
  objectUrl = URL.createObjectURL(file);
  audioPlayer.src = objectUrl;
  $("file-name").textContent = file.name;
  $("file-info").textContent = formatSize(file.size);
  $("audio-preview").hidden = false;
  error();
  updateControls();
}
audioPlayer.addEventListener("loadedmetadata", () => {
  if (selectedFile && Number.isFinite(audioPlayer.duration)) {
    $("file-info").textContent = `${formatSize(selectedFile.size)} · ${audioPlayer.duration.toFixed(1)} seconds`;
    if (audioPlayer.duration < 1) error("This audio is very short. Try a recording at least 1 second long.");
  }
});
audioPlayer.addEventListener("error", () => {
  if (selectedFile) error("The browser could not preview this file. Try a valid WAV or MP3 file.");
});
$("upload-mode").addEventListener("click", () => setMode("upload"));
$("record-mode").addEventListener("click", () => setMode("record"));
fileInput.addEventListener("change", () => selectFile(fileInput.files[0]));
$("remove-file").addEventListener("click", () => { clearSelection(); error(); });
["dragenter", "dragover"].forEach(event => dropzone.addEventListener(event, e => {
  e.preventDefault();
  if (!busy && !recording && !starting && !processing) dropzone.classList.add("dragging");
}));
["dragleave", "drop"].forEach(event => dropzone.addEventListener(event, e => {
  e.preventDefault(); dropzone.classList.remove("dragging");
}));
dropzone.addEventListener("drop", e => {
  if (!busy && !recording && !starting && !processing) selectFile(e.dataTransfer.files[0]);
});

// Record in the browser's preferred format and convert to a PCM WAV before upload.
function encodeWav(buffer) {
  const length = buffer.length;
  const array = new ArrayBuffer(44 + length * 2);
  const view = new DataView(array);
  const write = (offset, text) => { for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i)); };
  write(0, "RIFF"); view.setUint32(4, 36 + length * 2, true); write(8, "WAVE");
  write(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true);
  view.setUint16(22, 1, true); view.setUint32(24, buffer.sampleRate, true);
  view.setUint32(28, buffer.sampleRate * 2, true); view.setUint16(32, 2, true);
  view.setUint16(34, 16, true); write(36, "data"); view.setUint32(40, length * 2, true);
  const channels = Array.from({length: buffer.numberOfChannels}, (_, i) => buffer.getChannelData(i));
  for (let i = 0; i < length; i++) {
    const sample = Math.min(1, Math.max(-1, channels.reduce((sum, channel) => sum + channel[i], 0) / channels.length));
    view.setInt16(44 + i * 2, sample < 0 ? sample * 32768 : sample * 32767, true);
  }
  return new File([array], "microphone-recording.wav", {type:"audio/wav"});
}
function stopTracks() {
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
}
function stopRecording() {
  if (recorder && recorder.state === "recording") recorder.stop();
  clearInterval(timer);
  recording = false;
  processing = true;
  $("record-indicator").classList.remove("recording");
  $("record-button").textContent = "Preparing audio…";
  updateControls();
}
async function startRecording() {
  if (starting || processing || busy) return;
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder || !(window.AudioContext || window.webkitAudioContext)) {
    error("Microphone recording is not supported here. Open the site over HTTPS in a compatible browser, or upload a WAV/MP3.");
    return;
  }
  starting = true; updateControls(); error();
  try {
    stream = await navigator.mediaDevices.getUserMedia({audio: true});
    const chunks = [];
    const current = new MediaRecorder(stream);
    recorder = current;
    current.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
    current.onerror = () => {
      clearInterval(timer); stopTracks(); recording = false; processing = false;
      $("record-indicator").classList.remove("recording");
      $("record-button").textContent = "Start recording"; error("Recording failed. Try again or upload a file."); updateControls();
    };
    current.onstop = async () => {
      let context;
      try {
        stopTracks(); processing = true; recording = false; clearInterval(timer); updateControls();
        if (!chunks.length) throw new Error("No audio");
        const blob = new Blob(chunks, {type: current.mimeType || chunks[0].type});
        const AudioContext = window.AudioContext || window.webkitAudioContext;
        context = new AudioContext();
        const decoded = await context.decodeAudioData(await blob.arrayBuffer());
        if (decoded.duration < 1) { error("Record at least 1 second of speech."); return; }
        selectFile(encodeWav(decoded), true);
        $("record-prompt").textContent = "Recording ready. Preview or analyze it.";
      } catch (_) {
        error("Could not prepare this recording. Try again or upload a WAV or MP3 file.");
      } finally {
        if (context) await context.close().catch(() => {});
        stopTracks(); processing = false; recording = false; recorder = null;
        $("record-indicator").classList.remove("recording");
        $("record-button").textContent = "Record again";
        updateControls();
      }
    };
    current.start();
    clearSelection();
    recording = true;
    started = Date.now();
    $("record-indicator").classList.add("recording");
    $("record-clock").textContent = "00:00";
    $("record-prompt").textContent = "Recording in progress…";
    $("record-button").textContent = "Stop recording";
    timer = setInterval(() => {
      const seconds = Math.min(30, Math.floor((Date.now() - started) / 1000));
      $("record-clock").textContent = "00:" + String(seconds).padStart(2, "0");
      if (seconds >= 30) stopRecording();
    }, 200);
  } catch (_) {
    stopTracks(); error("Microphone access was unavailable or denied. You can still upload an audio file.");
  } finally {
    starting = false; updateControls();
  }
}
$("record-button").addEventListener("click", () => recording ? stopRecording() : startRecording());
window.addEventListener("pagehide", () => { clearInterval(timer); stopTracks(); if (objectUrl) URL.revokeObjectURL(objectUrl); });

// Keep result history in this tab only; no cookies, localStorage or server-side history.
function state(name) {
  $("empty-state").hidden = name !== "empty";
  $("loading-state").hidden = name !== "loading";
  $("result-content").hidden = name !== "result";
  $("result-error").hidden = name !== "error";
}
function textNode(tag, value) { const el = document.createElement(tag); el.textContent = value; return el; }
function renderHistory() {
  $("history-body").replaceChildren();
  for (const item of history) {
    const tr = document.createElement("tr");
    tr.append(textNode("td", item.time), textNode("td", item.prediction), textNode("td", item.confidence == null ? "—" : item.confidence + "%"));
    $("history-body").append(tr);
  }
  $("history-empty").hidden = history.length > 0;
  $("history-table-wrap").hidden = !history.length;
  $("clear-history").disabled = !history.length;
}
function showResult(data) {
  result = data;
  $("prediction").textContent = data.prediction;
  $("confidence").textContent = data.confidence == null ? "—" : data.confidence + "%";
  $("segment").textContent = data.analyzed_seconds + " s";
  const scores = $("scores"); scores.replaceChildren();
  for (const item of data.scores || []) {
    const row = document.createElement("div"); row.className = "score-row";
    const label = document.createElement("div"); label.append(textNode("span", item.label), textNode("strong", item.score + "%"));
    const bar = document.createElement("progress"); bar.max = 100; bar.value = item.score; bar.setAttribute("aria-label", item.label + " model score");
    row.append(label, bar); scores.append(row);
  }
  if (!scores.children.length) { const p = textNode("p", "This model does not provide class probabilities."); p.className = "muted"; scores.append(p); }
  history.unshift({time: new Date().toLocaleTimeString([], {hour:"2-digit", minute:"2-digit"}), prediction:data.prediction, confidence:data.confidence});
  history = history.slice(0, 20);
  renderHistory(); state("result");
}
form.addEventListener("submit", async e => {
  e.preventDefault();
  if (busy || recording || starting || processing) return;
  if (!selectedFile) { error("Choose or record an audio file first."); return; }
  if (Number.isFinite(audioPlayer.duration) && audioPlayer.duration < 1) { error("Record at least 1 second of speech."); return; }
  busy = true; error(); state("loading"); updateControls();
  const fd = new FormData(); fd.append("audio", selectedFile, selectedFile.name);
  try {
    const response = await fetch(form.action, {method:"POST", body:fd, headers:{Accept:"application/json"}});
    const data = await response.json().catch(() => ({error:"The server returned an unexpected response."}));
    if (!response.ok || !data.ok) throw new Error(data.error || "Analysis failed.");
    showResult(data);
  } catch (err) {
    $("result-error").textContent = err.message === "Failed to fetch" ? "Unable to reach the server. Check your internet connection." : err.message;
    state("error"); result = null;
  } finally { busy = false; updateControls(); }
});
$("clear-history").addEventListener("click", () => { history = []; renderHistory(); });
$("download-result").addEventListener("click", () => {
  if (!result) return;
  const payload = {...result, note:"Model estimate of vocal patterns; not a measure of actual feelings."};
  const url = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], {type:"application/json"}));
  const a = document.createElement("a"); a.href = url; a.download = "speechsense-result.json"; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
const initial = JSON.parse($("initial-result").textContent);
if (initial) showResult(initial);
renderHistory();
updateControls();
// JS can submit a microphone or drag-and-drop recording even when the file picker is empty.
fileInput.required = false;
