// The noise mixer: a slider per source, the settings in the page's link, and the SNR.

import { listening, take } from "./listen.js";
import { mic } from "./mic.js";
import { SOURCES, dbfs, mixDbfs, parseLink, setSources } from "./mixlink.js";

const VOICE_GATE = -50; // dBFS: quieter microphone blocks count as silence
const VOICE_BLOCKS = 50; // how many voiced blocks the voice level is the mean of

export const mixer = new EventTarget(); // "change" when the mix changes
let levels = {};
let seed = "0";
let addNoise = true;
let session;
let voicePowers = [];
let takeEnergy = { voice: 0, noise: 0 }; // the take's voice and noise streams, summed squares
let preview = null; // the noise playing on its own
let previewRequest = 0;
let previewTimer;
let sendTimer;
const SEND_DELAY = 150; // ms: a dragged slider updates the link and the server once it pauses, not at every step

// Settings like "fan=20&rain=40&seed=8f3a": the sources that are on, in SOURCES order, then the seed.
export function mixLink() {
  const on = Object.keys(levels).filter((name) => levels[name] > 0);
  return [...on.map((name) => `${name}=${levels[name]}`), `seed=${seed}`].join("&");
}

const randomSeed = () => crypto.getRandomValues(new Uint32Array(1))[0].toString(16);

export function setupMixer(serverSession) {
  session = serverSession;
  if (session.sources) setSources(session.sources);
  levels = Object.fromEntries(Object.keys(SOURCES).map((name) => [name, 0]));
  const sliders = document.getElementById("sliders");
  for (const [name, highest] of Object.entries(SOURCES)) {
    const label = document.createElement("label");
    label.innerHTML = `<span>${name}</span><input type="range" min="0" max="${highest}" step="1"><output></output>`;
    label.querySelector("input").addEventListener("input", (e) => {
      levels[name] = Number(e.target.value);
      changed();
    });
    sliders.append(label);
  }
  document.getElementById("random-mix").addEventListener("click", randomMix);
  session.addEventListener("error", ({ data }) => {
    if (data.to === "noise" || data.to === "preview") showNoiseError(data.message);
  });
  document.getElementById("add-noise").addEventListener("change", (e) => setAddNoise(e.target.checked));
  listening.addEventListener("micblock", ({ data }) => measureVoice(data));

  const previewBox = document.getElementById("preview");
  previewBox.addEventListener("change", updatePreview);
  mixer.addEventListener("change", () => {
    clearTimeout(previewTimer);
    previewTimer = setTimeout(updatePreview, 200);
  });
  // The take's SNR from the voice and noise the server mixed, over the whole take so far.
  // (The session's per-block SNR is null whenever the voice is silent, so it flickers.)
  session.addEventListener("blocks", ({ data: [voice, noise] }) => {
    if (take.state !== "recording" && take.state !== "waiting") return;
    for (const x of voice) takeEnergy.voice += x * x;
    for (const x of noise) takeEnergy.noise += x * x;
    showSnr();
  });
  listening.addEventListener("state", () => {
    const recording = take.state === "recording";
    if (recording) takeEnergy = { voice: 0, noise: 0 };
    showSnr();
    if (recording) previewBox.checked = false;
    previewBox.disabled = recording;
    updatePreview();
  });

  const fromLink = parseLink(location.hash);
  Object.assign(levels, fromLink.levels);
  seed = location.hash ? fromLink.seed : randomSeed();
  setAddNoise(document.getElementById("add-noise").checked);
  document.getElementById("noise").hidden = false;
}

// Without noise there is no clean voice to compare with, so the voice, the
// noise and the SNR are hidden.
function setAddNoise(on) {
  addNoise = on;
  document.getElementById("mix").hidden = !on;
  for (const radio of document.querySelectorAll('input[name="stream"]')) {
    if (radio.value !== "voice" && radio.value !== "noise") continue;
    radio.parentElement.hidden = !on;
    if (!on && radio.checked) document.querySelector('input[name="stream"][value="noisy"]').click();
  }
  changed();
}

// One to three sources at random levels, and a new seed.
function randomMix() {
  const names = Object.keys(SOURCES).sort(() => Math.random() - 0.5);
  const count = 1 + Math.floor(Math.random() * 3);
  for (const name of Object.keys(levels)) levels[name] = 0;
  for (const name of names.slice(0, count)) {
    levels[name] = Math.round(SOURCES[name] * (0.4 + 0.6 * Math.random()));
  }
  seed = randomSeed();
  changed();
}

function showNoiseError(text) {
  document.getElementById("noise-error").textContent = text;
  document.getElementById("noise-error").hidden = !text;
}

function changed() {
  showNoiseError("");
  for (const label of document.querySelectorAll("#sliders label")) {
    const name = label.querySelector("span").textContent;
    label.querySelector("input").value = levels[name];
    label.querySelector("output").textContent = levels[name] ? `${dbfs(levels[name]).toFixed(1)} dBFS` : "off";
  }
  document.getElementById("seed").textContent = `seed ${seed}`;
  // Chrome ignores replaceState after 200 calls in 10 s, and each noise message
  // restarts the sources on the server, so a drag sends only where it pauses.
  clearTimeout(sendTimer);
  sendTimer = setTimeout(() => {
    history.replaceState(null, "", `#${mixLink()}`);
    session.setNoise(addNoise ? mixLink() : "");
  }, SEND_DELAY);
  if (take.state === "recording") take.mixChanged = true;
  showSnr();
  mixer.dispatchEvent(new Event("change"));
}

// The voice level is the mean power of the last voiced microphone blocks.
function measureVoice(block) {
  const power = block.reduce((sum, s) => sum + s * s, 0) / block.length;
  if (10 * Math.log10(power) < VOICE_GATE) return;
  voicePowers = [...voicePowers.slice(1 - VOICE_BLOCKS), power];
  showSnr();
}

// Before a take: an estimate from the sliders and the microphone. During a take
// and after it: the voice and noise the server mixed, over the take.
function showSnr() {
  const noise = mixDbfs(levels);
  const sessionSnr = takeEnergy.voice && takeEnergy.noise ? 10 * Math.log10(takeEnergy.voice / takeEnergy.noise) : null;
  let text = Number.isFinite(noise) ? `Noise ${noise.toFixed(1)} dBFS.` : "No noise source is on.";
  if (take.state !== "idle" && Number.isFinite(sessionSnr)) {
    text += take.state === "recording" ? ` SNR ${sessionSnr.toFixed(1)} dB.` : ` The take's SNR: ${sessionSnr.toFixed(1)} dB.`;
  } else if (!voicePowers.length) {
    text += " Speak to estimate the SNR.";
  } else if (Number.isFinite(noise)) {
    const voice = 10 * Math.log10(voicePowers.reduce((a, b) => a + b, 0) / voicePowers.length);
    text += ` Voice ${voice.toFixed(1)} dBFS. SNR about ${(voice - noise).toFixed(1)} dB (estimate).`;
  }
  document.getElementById("snr").textContent = text;
}

// Plays a few seconds of the mix on a loop, fetched again when the mix changes.
async function updatePreview() {
  const request = ++previewRequest;
  preview?.stop();
  preview = null;
  if (!document.getElementById("preview").checked || !addNoise) return;
  const samples = await session.preview(mixLink());
  if (!samples || request !== previewRequest) return; // refused, or the mix changed meanwhile
  const buffer = mic.context.createBuffer(1, samples.length, session.sampleRate);
  buffer.copyToChannel(samples, 0);
  preview = new AudioBufferSourceNode(mic.context, { buffer, loop: true });
  preview.connect(mic.context.destination);
  preview.start();
}
