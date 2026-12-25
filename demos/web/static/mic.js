// The chosen microphone and the AudioContext, shared with the rest of the page.
//
// Other modules connect to `mic.input`, a GainNode that stays the same when the
// microphone changes, and listen for "change" events on `mic.events`. An event's
// `detail` says what changed: "microphone" or "output" (headphones or speakers).

const PROCESSING = ["echoCancellation", "noiseSuppression", "autoGainControl"];

export const mic = {
  context: null, // AudioContext, created on the first user click
  input: null, // GainNode carrying the chosen microphone
  stream: null, // MediaStream of the chosen microphone
  track: null, // its audio track
  output: "speakers", // "headphones" or "speakers"
  events: new EventTarget(),
};

let source = null;

// Why the microphone can't be used here, or null if it can.
export function unsupportedReason() {
  if (!window.isSecureContext) {
    return "The browser only allows the microphone on https or on localhost. Open the page as http://localhost.";
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    return "This browser has no microphone access (getUserMedia).";
  }
  return null;
}

let latest = 0; // number of the last openMic call

// Opens a microphone, by device id or the browser's default, and makes it the chosen one.
// Resolves to false, and drops its stream, if a later call replaced this one meanwhile.
export async function openMic(deviceId) {
  const request = ++latest;
  const audio = Object.fromEntries(PROCESSING.map((name) => [name, false]));
  if (deviceId) audio.deviceId = { exact: deviceId };
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio });
  } catch (err) {
    if (request !== latest) return false;
    throw err;
  }

  let newSource;
  try {
    if (!mic.context) {
      mic.context = new AudioContext();
      mic.input = mic.context.createGain();
    }
    await mic.context.resume();
    if (request !== latest) {
      stream.getTracks().forEach((t) => t.stop());
      return false;
    }
    newSource = mic.context.createMediaStreamSource(stream);
  } catch (err) {
    // The previous microphone stays chosen, and the new one is released.
    stream.getTracks().forEach((t) => t.stop());
    throw err;
  }

  source?.disconnect();
  mic.stream?.getTracks().forEach((t) => t.stop());
  mic.stream = stream;
  mic.track = stream.getAudioTracks()[0];
  source = newSource;
  source.connect(mic.input);
  mic.events.dispatchEvent(new CustomEvent("change", { detail: "microphone" }));
  return true;
}

// Stops the microphone. mic.input stays, silent until openMic().
export function closeMic() {
  source?.disconnect();
  source = null;
  mic.stream?.getTracks().forEach((t) => t.stop());
  mic.stream = mic.track = null;
  mic.events.dispatchEvent(new CustomEvent("change", { detail: "microphone" }));
}

// Audio inputs, as {deviceId, label}. Labels are only known after permission.
export async function listMics() {
  const devices = await navigator.mediaDevices.enumerateDevices();
  return devices
    .filter((d) => d.kind === "audioinput")
    .map((d, i) => ({ deviceId: d.deviceId, label: d.label || `Microphone ${i + 1}` }));
}

// For each kind of processing: true (on), false (off) or undefined (not reported).
export function processingSettings() {
  const settings = mic.track?.getSettings() ?? {};
  return Object.fromEntries(PROCESSING.map((name) => [name, settings[name]]));
}

export function setOutput(output) {
  mic.output = output;
  mic.events.dispatchEvent(new CustomEvent("change", { detail: "output" }));
}
