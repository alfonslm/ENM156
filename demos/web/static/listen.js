// Listening: the microphone goes to the server, the streams that come back play
// through a switch. With speakers nothing plays while recording, so the
// microphone never picks up the demo's own sound.

import { mic, closeMic } from "./mic.js";
import { STREAMS } from "./server.js";

const FADE = 0.01; // time constant of the crossfade, in seconds
const MAX_SECONDS = 30;

export const listening = new EventTarget(); // "micblock" events carry each microphone block
// state: "idle", "recording", "waiting" (for the server's last blocks) or
// "ready" (the take is in the player, which plays only when asked).
// blocks: what came back for the take, one list per stream.
// mixChanged: the noise mix changed while recording.
export const take = { state: "idle", blocks: STREAMS.map(() => []), sent: 0, mixChanged: false };

let session, player, out, gains, reopenMic, recordButton, takeLength;
let seeking = false; // the seek bar is being dragged: positions from the player don't move it
let wantPlaying = false; // what Play/Pause last asked for; the player's reports lag behind it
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
  player.port.onmessage = ({ data }) => showPosition(data);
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
  setupPlayer();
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
  // With speakers nothing plays on its own: not while recording, nor what the
  // server still sends after Stop. Only the player, when asked.
  const silent = mic.output === "speakers" && (take.state === "recording" || take.state === "waiting");
  out.gain.setTargetAtTime(silent ? 0 : 1, mic.context.currentTime, FADE);
}

function setState(state) {
  take.state = state;
  applyOutputRule();
  recordButton.textContent = state === "recording" ? "Stop" : "Record";
  recordButton.disabled = state === "waiting";
  let status = "";
  if (state === "waiting") status = "Waiting for the models to catch up…";
  if (state === "ready") status = "The take is ready. Press Play to hear it.";
  if (state === "idle" && take.note) status = take.note;
  if (state === "ready" && take.mixChanged) status += " The noise mix changed during the take.";
  document.getElementById("take-status").textContent = status;
  document.getElementById("player").hidden = state !== "ready";
  listening.dispatchEvent(new Event("state"));
}

function showRecordError(text) {
  document.getElementById("record-error").textContent = text;
  document.getElementById("record-error").hidden = !text;
}

function showTime() {
  const seconds = (take.sent / mic.context.sampleRate).toFixed(1); // as the player shows it
  document.getElementById("take-time").textContent = `${seconds} s of ${MAX_SECONDS} s`;
}

async function record() {
  const { a, b } = session.chosen ?? {};
  if (!a || !b) {
    showRecordError("Choose models A and B first: no checkpoint that can run live is chosen.");
    return;
  }
  if (!mic.track && !(await reopenMic())) return;
  if (take.state === "ready") {
    // The take may be playing: fade it out before the player lets it go, so it doesn't click.
    recordButton.disabled = true;
    out.gain.setTargetAtTime(0, mic.context.currentTime, FADE);
    await new Promise((resolve) => setTimeout(resolve, 5 * FADE * 1000));
  }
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
// take's last blocks, the take goes into the player, paused at its start.
async function stop() {
  setState("waiting");
  closeMic();
  const finished = await session.finish();
  const streams = take.blocks.map(joinBlocks);
  if (session.refused || !streams[0].length) {
    // Nothing to play: a refused start (its error shows by Record) or no block back.
    player.port.postMessage({ clear: true });
    take.note = session.refused ? "" : "Nothing came back from the server for this take.";
    setState("idle");
    return;
  }
  if (!finished) showRecordError("The server stopped answering: the take holds as much as came back.");
  // Fade out what still plays live before the player takes the take, so it doesn't click.
  out.gain.setTargetAtTime(0, mic.context.currentTime, FADE);
  await new Promise((resolve) => setTimeout(resolve, 5 * FADE * 1000));
  takeLength = streams[0].length;
  const seek = document.getElementById("seek");
  seek.max = takeLength;
  seek.value = 0;
  wantPlaying = false;
  take.position = 0; // not the last take's, until the player's first report
  take.seconds = takeLength / mic.context.sampleRate;
  player.port.postMessage({ take: streams }, streams.map((a) => a.buffer));
  setState("ready");
}

// Play/Pause, back to the start, and a bar to jump to any point of the take.
function setupPlayer() {
  const seek = document.getElementById("seek");
  document.getElementById("play").addEventListener("click", () => {
    wantPlaying = !wantPlaying;
    player.port.postMessage(wantPlaying ? { play: true } : { pause: true });
    showPlayButton();
  });
  document.getElementById("rewind").addEventListener("click", () => player.port.postMessage({ seek: 0 }));
  seek.addEventListener("input", () => {
    seeking = true;
    player.port.postMessage({ seek: Number(seek.value) });
    showTimeAt(Number(seek.value));
  });
  seek.addEventListener("change", () => (seeking = false));
}

function showPlayButton() {
  document.getElementById("play").textContent = wantPlaying ? "Pause" : "Play";
}

function showPosition({ at, playing }) {
  if (take.state !== "ready") return;
  if (!playing && at >= takeLength) wantPlaying = false; // played to the end
  showPlayButton();
  if (!seeking) document.getElementById("seek").value = at;
  showTimeAt(seeking ? Number(document.getElementById("seek").value) : at);
}

// Also tells the charts where the player is: take.position and take.seconds, in seconds.
function showTimeAt(at) {
  const rate = mic.context.sampleRate;
  take.position = at / rate;
  take.seconds = takeLength / rate;
  listening.dispatchEvent(new Event("position"));
  document.getElementById("position").textContent = `${(at / rate).toFixed(1)} s of ${(takeLength / rate).toFixed(1)} s`;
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
