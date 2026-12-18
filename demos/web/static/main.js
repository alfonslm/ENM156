import { connect } from "./server.js";
import { setupListening } from "./listen.js";
import { setupMixer } from "./mixer.js";
import { setupModels } from "./models.js";
import { setupCharts } from "./charts.js";
import { setupThemeSwitch } from "./theme.js";
import { mic, unsupportedReason, openMic, listMics, processingSettings, setOutput } from "./mic.js";

const $ = (id) => document.getElementById(id);

function showError(text) {
  $("mic-error").textContent = text;
  $("mic-error").hidden = !text;
}

function errorText(err) {
  if (err.name === "NotAllowedError") {
    return "Microphone access was denied. Allow it in the browser's address bar, then try again.";
  }
  if (err.name === "OverconstrainedError") return "That microphone is no longer connected.";
  if (err.name === "NotFoundError") return "No microphone was found.";
  if (err.name === "NotReadableError") return "The microphone is in use by another program or can't be read.";
  return `Could not open the microphone: ${err.message}`;
}

async function fillMicList() {
  const select = $("mic-select");
  // Once the track has ended nothing is selected, so choosing that microphone again fires "change".
  // While the microphone is off after a take (no track), the choice stays.
  const live = mic.track?.readyState === "live";
  const current = !mic.track ? select.value : live ? mic.track.getSettings().deviceId : "";
  const options = (await listMics()).map(
    ({ deviceId, label }) => new Option(label, deviceId, false, deviceId === current),
  );
  if (!current) {
    const placeholder = new Option("Choose a microphone", "", false, true);
    placeholder.disabled = true;
    options.unshift(placeholder);
  }
  select.replaceChildren(...options);
}

const PROCESSING_NAMES = {
  echoCancellation: "echo cancellation",
  noiseSuppression: "noise suppression",
  autoGainControl: "automatic gain",
};

// Says whether the browser turned its own processing off, as asked.
function showProcessing() {
  const settings = processingSettings();
  // Only false counts as off: newer browsers may report a mode such as "all" instead of true.
  const on = Object.keys(settings).filter((k) => settings[k] !== false && settings[k] !== undefined);
  const unknown = Object.keys(settings).filter((k) => settings[k] === undefined);
  const names = (keys) => keys.map((k) => PROCESSING_NAMES[k]).join(", ");
  let text = "The browser's echo cancellation, noise suppression and automatic gain are off.";
  if (on.length) text = `The browser did not turn off its ${names(on)}, so the models hear processed sound.`;
  else if (unknown.length) text = `The browser does not say whether its ${names(unknown)} ${unknown.length > 1 ? "are" : "is"} off.`;
  $("processing").textContent = text;
  $("processing").classList.toggle("error", on.length + unknown.length > 0);
}

// The device whose track ended (unplugged), to reopen when it comes back.
let lostDeviceId = null;

// "default" and "communications" stand for whichever microphone the system picks, so
// they come back at once as another microphone: those are not reopened by themselves.
const SYSTEM_CHOICES = ["default", "communications"];

async function useMic(deviceId) {
  try {
    if (!(await openMic(deviceId))) return false; // a later choice replaced this one
    showError("");
  } catch (err) {
    if (mic.track?.readyState === "live") {
      // The previous microphone is still open: show it as chosen again.
      await fillMicList();
      showError(
        err.name === "NotAllowedError"
          ? "Access to that microphone was refused. The previous one is still in use."
          : `${errorText(err)} The previous microphone is still in use.`,
      );
    } else {
      showError(errorText(err));
    }
    return false;
  }
  const track = mic.track;
  const openedId = track.getSettings().deviceId;
  lostDeviceId = null;
  track.addEventListener("ended", () => {
    if (mic.track !== track) return; // an older microphone, no longer the chosen one
    lostDeviceId = SYSTEM_CHOICES.includes(openedId) ? null : openedId;
    showError(
      lostDeviceId
        ? "The microphone stopped. Choose it again or plug it back in."
        : "The microphone stopped. Choose a microphone.",
    );
    $("processing").textContent = "";
    fillMicList();
  });
  showProcessing();
  await fillMicList();
  return true;
}

// Level meter: the peak of each animation frame, falling back slowly.
function startMeter() {
  // One analyser per channel: an AnalyserNode down-mixes stereo to (L+R)/2, so a
  // signal on one channel only would read 6 dB low and never show clipping.
  const splitter = mic.context.createChannelSplitter(2);
  mic.input.connect(splitter);
  const analysers = [0, 1].map((channel) => {
    const analyser = mic.context.createAnalyser();
    analyser.fftSize = 2048;
    splitter.connect(analyser, channel);
    return analyser;
  });
  const samples = new Float32Array(2048);
  let shown = 0;
  let clippedAt = -Infinity; // time of the last clipped sample, to keep the meter red long enough to see

  function draw() {
    requestAnimationFrame(draw);
    if (mic.track?.readyState !== "live") {
      // Closed after a take, or unplugged: off, not a level.
      shown = 0;
      $("meter-bar").style.width = "0%";
      $("meter-db").textContent = "off";
      return;
    }
    let peak = 0;
    for (const analyser of analysers) {
      analyser.getFloatTimeDomainData(samples);
      for (const s of samples) peak = Math.max(peak, Math.abs(s));
    }
    shown = Math.max(peak, shown * 0.95);
    if (peak >= 0.99) clippedAt = performance.now();
    const db = 20 * Math.log10(shown);
    const percent = Math.max(0, Math.min(100, ((db + 60) / 60) * 100));
    $("meter-bar").style.width = `${percent}%`;
    $("meter-bar").classList.toggle("clip", performance.now() - clippedAt < 1000);
    $("meter-db").textContent = Number.isFinite(db) ? `${db.toFixed(1)} dB` : "-∞ dB";
  }
  draw();
}

setupThemeSwitch();

for (const radio of document.querySelectorAll('input[name="output"]')) {
  radio.checked = radio.value === mic.output;
  radio.addEventListener("change", () => setOutput(radio.value));
}

const reason = unsupportedReason();
if (reason) {
  showError(reason);
  $("mic-allow").hidden = true;
} else {
  // Permission comes first, since the browser hides microphone names until then.
  $("mic-allow").addEventListener("click", async () => {
    $("mic-allow").disabled = true; // one permission request at a time
    const opened = await useMic();
    $("mic-allow").disabled = false;
    if (!opened) return;
    $("mic-allow").hidden = true;
    $("mic-controls").hidden = false;
    startMeter();
    try {
      const session = await connect(mic.context.sampleRate);
      session.addEventListener("error", ({ data }) => data.to === null && showError(data.message));
      await setupListening(session, () => useMic($("mic-select").value));
      setupMixer(session);
      setupModels(session);
      setupCharts(session);
    } catch (err) {
      showError(`The demo could not start: ${err.message}`);
    }
  });
  $("mic-select").addEventListener("change", (e) => useMic(e.target.value));
  navigator.mediaDevices.addEventListener("devicechange", async () => {
    if (!mic.context) return; // before permission
    if (lostDeviceId && (await listMics()).some((m) => m.deviceId === lostDeviceId)) {
      useMic(lostDeviceId); // the unplugged microphone is back
      return;
    }
    fillMicList(); // also while the microphone is off after a take
  });
}
