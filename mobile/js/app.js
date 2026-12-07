// The phone screen: camera in, spoken ends out. Everything runs on the device.
import * as ort from "../ort/ort.all.min.mjs";
import { DominoReader, corners } from "./reader.js";
import { Tracker, NAMES } from "./tracker.js";

const params = new URLSearchParams(location.search);
const lang = params.get("lang") === "en" ? "en" : "pt";
const debug = params.has("debug");
const testVideo = params.get("video");            // a video file instead of the camera, for testing
const MAX_SIDE = 1920;
const WARMUP = 3;                                 // frames ignored when measuring speed

const UI = {
  pt: {
    start: "Tocar para começar", loading: "Preparando…", ready: "Câmera ligada. Mostre a mesa.",
    looking: "Procurando as peças", empty: "Mesa vazia", hold: "Lendo…", repeat: "Toque para repetir",
    noCamera: "Não consegui abrir a câmera. Permita o uso da câmera e toque de novo.",
    failed: "Algo deu errado. Toque para tentar de novo.", voice: "pt-BR",
    stopped: "A câmera parou. Toque para ligar de novo.",
  },
  en: {
    start: "Tap to start", loading: "Getting ready…", ready: "Camera on. Show the table.",
    looking: "Looking for the tiles", empty: "Empty table", hold: "Reading…", repeat: "Tap to repeat",
    noCamera: "I could not open the camera. Allow camera access and tap again.",
    failed: "Something went wrong. Tap to try again.", voice: "en-US",
    stopped: "The camera stopped. Tap to turn it on again.",
  },
}[lang];

const $ = (id) => document.getElementById(id);
const view = $("view"), tap = $("tap"), endsEl = $("ends"), wordsEl = $("words"), statusEl = $("status"), debugEl = $("debug");
const boxes = $("boxes"), grab = document.createElement("canvas");
const grabCtx = grab.getContext("2d", { willReadFrequently: true });
document.documentElement.lang = lang === "pt" ? "pt-BR" : "en";
wordsEl.textContent = UI.start;
tap.setAttribute("aria-label", UI.start);

// ---- speech

let voice = null;
function pickVoice() {
  const all = speechSynthesis.getVoices();
  const want = UI.voice.toLowerCase();
  voice = all.find((v) => v.lang.replace("_", "-").toLowerCase() === want) ||
          all.find((v) => v.lang.toLowerCase().startsWith(want.slice(0, 2))) || null;
}
if ("speechSynthesis" in window) {
  pickVoice();
  speechSynthesis.addEventListener?.("voiceschanged", pickVoice);
}
const spoken = [];   // kept for tests and the debug view
function say(text) {
  spoken.push(text);
  window.__spoken = spoken;
  if (!("speechSynthesis" in window)) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = UI.voice;
  if (voice) u.voice = voice;
  u.rate = 1.0;
  speechSynthesis.speak(u);
}

// ---- screen

function show(ends) {
  if (ends) {
    endsEl.textContent = `${ends[0]} · ${ends[1]}`;
    wordsEl.textContent = `${NAMES[lang][ends[0]]} · ${NAMES[lang][ends[1]]}`;
  } else {
    endsEl.textContent = "";
    wordsEl.textContent = "";
  }
}

function drawBoxes(frame, result) {
  boxes.width = frame.width;
  boxes.height = frame.height;
  const g = boxes.getContext("2d");
  g.clearRect(0, 0, boxes.width, boxes.height);
  g.lineWidth = Math.max(2, frame.width / 400);
  g.strokeStyle = result.reading.valid ? "#00e676" : "#ff9100";
  for (const t of result.obs) {
    const c = corners(t);
    g.beginPath();
    c.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)));
    g.closePath();
    g.stroke();
  }
  g.strokeStyle = "#ff1744";
  for (const [x, y] of result.reading.endPoints) {
    g.beginPath();
    g.arc(x, y, frame.width / 45, 0, 2 * Math.PI);
    g.stroke();
  }
}

// ---- models and camera

let reader = null, tracker = null, running = false, starting = false, wakeLock = null;

async function loadModels() {
  ort.env.wasm.wasmPaths = new URL("../ort/", import.meta.url).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
  const want = params.get("backend");   // "wasm" or "webgpu" to force one
  const backends = want ? [want] : ("gpu" in navigator ? ["webgpu", "wasm"] : ["wasm"]);
  let tiles = null, used = null;
  for (const b of backends) {
    try {
      tiles = await ort.InferenceSession.create("models/tiles.onnx", { executionProviders: [b] });
      used = b;
      break;
    } catch (e) {
      console.warn("backend failed:", b, e);
    }
  }
  if (!tiles) throw new Error("no backend could load the detector");
  const halves = await ort.InferenceSession.create("models/halves.onnx", { executionProviders: ["wasm"] });
  window.__backend = used;
  return new DominoReader(ort, tiles, halves);
}

async function openCamera() {
  if (testVideo) {
    view.src = testVideo;
    view.loop = false;
  } else {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 } },
    });
    stream.getVideoTracks().forEach((t) => t.addEventListener("ended", cameraStopped));
    view.srcObject = stream;
  }
  await view.play();
}

async function keepAwake() {
  try {
    wakeLock = await navigator.wakeLock?.request("screen");
  } catch { /* not available: the screen may dim */ }
}
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && running) keepAwake();
});

function grabFrame() {
  const vw = view.videoWidth, vh = view.videoHeight;
  if (!vw || !vh) return null;
  const s = Math.min(1, MAX_SIDE / Math.max(vw, vh));
  grab.width = Math.round(vw * s);
  grab.height = Math.round(vh * s);
  grabCtx.drawImage(view, 0, 0, grab.width, grab.height);
  return grabCtx.getImageData(0, 0, grab.width, grab.height);
}

const STALL_MS = 4000;   // no new picture for this long means the camera has stopped
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// The camera can stop without warning (a phone call, another app, the screen
// locking). A player who cannot see the screen must be told, and a tap must not
// repeat an old reading as if it were current.
function cameraStopped() {
  if (!running) return;
  running = false;
  view.srcObject?.getTracks().forEach((t) => t.stop());
  view.srcObject = null;
  show(null);
  wordsEl.textContent = UI.stopped;
  statusEl.textContent = "";
  tap.setAttribute("aria-label", UI.start);
  say(UI.stopped);
}

async function loop() {
  let avg = null, frames = 0, lastTime = -1, lastNew = performance.now();
  while (running) {
    const t0 = performance.now();
    if (testVideo && view.ended) {
      running = false;
      break;
    }
    const fresh = view.readyState >= 2 && view.currentTime !== lastTime;
    if (fresh) {
      lastTime = view.currentTime;
      lastNew = t0;
    } else if (t0 - lastNew > STALL_MS) {
      cameraStopped();
      break;
    }
    const frame = fresh ? grabFrame() : null;
    if (!frame) {
      await sleep(100);
      continue;
    }
    let result;
    try {
      result = await reader.read(frame);
    } catch (e) {
      console.error(e);
      await new Promise((r) => setTimeout(r, 300));
      continue;
    }
    const text = tracker.update(result.reading);
    if (text) say(text);
    show(tracker.accepted ? tracker.accepted.ends : null);
    const r = result.reading;
    statusEl.textContent = r.values.length === 0 ? UI.empty : r.valid ? UI.repeat : tracker.accepted ? UI.hold : UI.looking;
    if (debug) drawBoxes(frame, result);

    // wait for the next camera picture, but never forever: the callback does not fire if the camera stops
    await Promise.race([
      new Promise((res) => (view.requestVideoFrameCallback ? view.requestVideoFrameCallback(res) : setTimeout(res, 0))),
      sleep(500),
    ]);
    // The waits are defined in seconds; convert with the speed this device actually
    // reaches. The first frames include model start-up, so they are not counted.
    frames += 1;
    let fps = 8;
    if (frames > WARMUP) {
      const dt = performance.now() - t0;
      avg = avg === null ? dt : avg * 0.9 + dt * 0.1;
      fps = 1000 / avg;
      tracker.setRates(Math.max(2, Math.round(fps * 0.4)), Math.max(4, Math.round(fps * 2.5)), Math.max(8, Math.round(fps * 5)));
    }
    window.__stats = { fps, frames, backend: window.__backend, last: r.valid ? r.ends : r.problems };
    if (debug) debugEl.textContent = `${window.__backend}  ${fps.toFixed(1)} fps  ${frame.width}x${frame.height}\n${r.valid ? "ok " + r.ends : r.problems.join("\n")}`;
  }
}

async function start() {
  if (starting) return;
  starting = true;
  say(UI.loading);              // the first speech must happen inside the tap, or iOS stays silent
  wordsEl.textContent = UI.loading;
  try {
    if (!reader) reader = await loadModels();
    // waits sized for about 8 pictures a second until the real speed is measured
    tracker = new Tracker({ steadyFrames: 3, resyncFrames: 20, unsureFrames: 40, lang });
    try {
      await openCamera();
    } catch (e) {
      console.error(e);
      wordsEl.textContent = UI.noCamera;
      say(UI.noCamera);
      return;
    }
    await keepAwake();
    running = true;
    tap.setAttribute("aria-label", UI.repeat);
    wordsEl.textContent = "";
    say(UI.ready);
    loop();
  } catch (e) {
    console.error(e);
    wordsEl.textContent = UI.failed;
    say(UI.failed);
  } finally {
    starting = false;
  }
}

tap.addEventListener("click", () => {
  if (!running) start();
  else say(tracker.repeat());
});

if ("serviceWorker" in navigator && !params.has("nosw")) {
  // Offline use needs this. Browsers refuse it on a page whose certificate they do not trust.
  navigator.serviceWorker.register("sw.js").catch((e) => {
    console.warn("offline copy not installed:", e);
    window.__offline = false;
  });
}
