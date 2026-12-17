// Listening: the microphone goes to the server, the streams that come back play
// through a switch. With speakers nothing plays while recording, so the
// microphone never picks up the demo's own sound.

import { mic, closeMic } from "./mic.js";
import { STREAMS } from "./server.js";

const FADE = 0.01; // time constant of the crossfade, in seconds
const LOOP_FADE = 0.005; // the loop fades in and out over this many seconds, so its seam doesn't click
const MAX_SECONDS = 30;

export const listening = new EventTarget(); // "micblock" events carry each microphone block
// state: "idle", "recording", "waiting" (for the server's last blocks) or "looping".
// blocks: what came back for the take, one list per stream.
// mixChanged: the noise mix changed while recording.
export const take = { state: "idle", blocks: STREAMS.map(() => []), sent: 0, mixChanged: false };

let session, player, out, gains, reopenMic, recordButton;
let chosen = "noisy";

// reopenMic() opens the chosen microphone again and says whether it worked.
export async function setupListening(serverSession, reopen) {
  session = serverSession;
  reopenMic = reopen;
  const context = mic.context;
  await context.audioWorklet.addModule("worklets.js");

  const capture = new AudioWorkletNode(context, "capture", {
    channelCount: 2, // a mono microphone comes in as two equal channels
    channelCountMode: "explicit",
    processorOptions: { blockSize: session.blockSize },
  });
  capture.port.onmessage = ({ data }) => {
    listening.dispatchEvent(new MessageEvent("micblock", { data }));
    if (take.state !== "recording") return;
    session.send(data);
    take.sent += data.length;
    showTime();
    if (take.sent >= MAX_SECONDS * context.sampleRate) stop();
  };
  mic.input.connect(capture).connect(context.destination); // its output is silent; the connection keeps it running

  player = new AudioWorkletNode(context, "player", {
    numberOfInputs: 0,
    numberOfOutputs: STREAMS.length,
    outputChannelCount: STREAMS.map(() => 1),
  });
  out = context.createGain();
  out.connect(context.destination);
  gains = STREAMS.map((name, i) => {
    const gain = context.createGain();
    gain.gain.value = name === chosen ? 1 : 0;
    player.connect(gain, i).connect(out);
    return gain;
  });
  session.addEventListener("blocks", ({ data }) => {
    data.forEach((block, i) => take.blocks[i].push(block));
    player.port.postMessage({ blocks: data });
  });
  mic.events.addEventListener("change", applyOutputRule);
  applyOutputRule();

  for (const radio of document.querySelectorAll('input[name="stream"]')) {
    radio.checked = radio.value === chosen;
    radio.addEventListener("change", () => choose(radio.value));
  }
  // A refused start or block shows by Record; a refused start ends the take.
  // The start's error stays: the blocks after it would only hide why.
  session.addEventListener("error", ({ data }) => {
    if (data.to !== "start" && data.to !== "block") return;
    if (data.to === "block" && session.refused) return;
    showRecordError(data.message);
    if (data.to === "start" && take.state === "recording") stop();
  });
  recordButton = document.getElementById("record");
  recordButton.addEventListener("click", () => (take.state === "recording" ? stop() : record()));
  document.getElementById("listen").hidden = false;
}

// Switches what is heard, with a short crossfade so it doesn't click.
export function choose(name) {
  chosen = name;
  const now = mic.context.currentTime;
  STREAMS.forEach((s, i) => gains[i].gain.setTargetAtTime(s === name ? 1 : 0, now, FADE));
}

function applyOutputRule() {
  const silent = take.state === "recording" && mic.output === "speakers";
  out.gain.setTargetAtTime(silent ? 0 : 1, mic.context.currentTime, FADE);
}

function setState(state) {
  take.state = state;
  applyOutputRule();
  recordButton.textContent = state === "recording" ? "Stop" : "Record";
  recordButton.disabled = state === "waiting";
  let status = "";
  if (state === "waiting") status = "Waiting for the models to catch up…";
  if (state === "looping") status = "Playing the take on a loop.";
  if (state === "idle" && take.note) status = take.note;
  if (state === "looping" && take.mixChanged) status += " The noise mix changed during the take.";
  document.getElementById("take-status").textContent = status;
  listening.dispatchEvent(new Event("state"));
}

function showRecordError(text) {
  document.getElementById("record-error").textContent = text;
  document.getElementById("record-error").hidden = !text;
}

function showTime() {
  const seconds = Math.floor(take.sent / mic.context.sampleRate);
  document.getElementById("take-time").textContent = `${seconds} s of ${MAX_SECONDS} s`;
}

async function record() {
  const { a, b } = session.chosen ?? {};
  if (!a || !b) {
    showRecordError("Choose models A and B first: no checkpoint that can run live is chosen.");
    return;
  }
  if (!mic.track && !(await reopenMic())) return;
  player.port.postMessage({ clear: true });
  showRecordError("");
  take.blocks = STREAMS.map(() => []);
  take.sent = 0;
  take.mixChanged = false;
  take.note = "";
  showTime();
  setState("recording");
  session.start();
}

// Ends the take: the microphone goes off, and once the server has sent the
// take's last blocks, the take plays on a loop.
async function stop() {
  setState("waiting");
  closeMic();
  const finished = await session.finish();
  const loop = take.blocks.map(joinBlocks);
  if (session.refused || !loop[0].length) {
    // Nothing to play: a refused start (its error shows by Record) or no block back.
    player.port.postMessage({ clear: true });
    take.note = session.refused ? "" : "Nothing came back from the server for this take.";
    setState("idle");
    return;
  }
  if (!finished) showRecordError("The server stopped answering: the take plays as far as it came back.");
  loop.forEach(fadeEnds);
  // Fade out what plays live, switch to the loop, and fade back in, so the switch doesn't click.
  out.gain.setTargetAtTime(0, mic.context.currentTime, FADE);
  await new Promise((resolve) => setTimeout(resolve, 5 * FADE * 1000));
  player.port.postMessage({ loop }, loop.map((a) => a.buffer));
  setState("looping");
}

// A short fade in at the start and out at the end, so the loop's seam doesn't click.
function fadeEnds(samples) {
  const n = Math.min(Math.round(LOOP_FADE * mic.context.sampleRate), Math.floor(samples.length / 2));
  for (let i = 0; i < n; i++) {
    samples[i] *= i / n;
    samples[samples.length - 1 - i] *= i / n;
  }
}

function joinBlocks(blocks) {
  const joined = new Float32Array(blocks.reduce((n, b) => n + b.length, 0));
  let at = 0;
  for (const block of blocks) {
    joined.set(block, at);
    at += block.length;
  }
  return joined;
}
