// Talks to the demo server (#116, messages in demos/web/README.md). Only this
// module knows the message format.
//
// Without the server (any other web server, or ?stand-in in the address) a
// stand-in runs in the page instead: every stream is the microphone block as
// it came in, the noise preview is white noise at the mix's level, and the
// stats are made up (session.standIn says so).

import { linkProblem, mixDbfs, parseLink } from "./mixlink.js";

export const STREAMS = ["voice", "noise", "noisy", "a", "b"];
const SERVER_STREAMS = { voice: "voice", noise: "noise", noisy: "noisy", A: "a", B: "b" };
const CONNECT_SECONDS = 3;
const DEFAULT_RATE = 16000; // config.toml's data.sample_rate: load_checkpoint keeps it for a checkpoint that stores none
const DEFAULT_HOP = 128; // config.toml's stft.hop, likewise
const STALL_SECONDS = 10; // finish() gives up when nothing has come back for this long

// A checkpoint the server offers, as the page shows it:
//   { name: "runs/snn/best.pt", type: "snn", hidden: [256, 256], sampleRate: 16000,
//     scores: { PESQ: 2.31, STOI: 0.89 }, live: null }
// name is its path, starting with its --models folder. type is the
// checkpoint's model.type, hidden its layer sizes. scores holds #110's test
// scores, or null. live says why it can't run live, or is null.
function pageModel({ name, config, test, live }) {
  const type = config.model?.type ?? "?";
  const sampleRate = config.data?.sample_rate ?? null;
  const hidden =
    type === "snn" ? config.snn?.hidden
    : type === "tcn" ? (config.tcn?.dilations ?? []).map(() => config.tcn.channels)
    : config.model?.hidden;
  // No checkpoint in runs/ stores its rate: the server then runs it at config.toml's.
  const frameSeconds = (config.stft?.hop ?? DEFAULT_HOP) / (sampleRate ?? DEFAULT_RATE);
  return { name, type, hidden: hidden ?? [], sampleRate, frameSeconds, scores: test, live };
}

// The stats of a block, as the page uses them. #114's session computes every
// number; the page only adds them up over time.
//   { snr: 12.3,                     dB, or null without noise
//     models: { a: ModelStats, b: ModelStats } }
// ModelStats:
//   { frameSeconds: 0.016,           how long one frame is
//     realtime: 0.12,                the share of real time the block needed, or null
//     frames: [{ pj: 2.1e6,          the frame's energy estimate (CostMeter.cost()'s pj)
//                parts: { first_layer, spikes, neuron_updates, stft },  pJ that add up to pj, or null
//                spikes: [12, 3],    spikes per layer, or null if not an SNN
//                spiked: [[3, 17], [8]] }] }  per layer, the neurons that spiked, or null
// From #114's stats: { snr, models: [{ frames, pj: [...], parts: [...], spikes: [[...]] | null,
// spiked: [[[...]]] | null, load }] }, in the order of start(); parts and spiked are #132's.
// models: the take's checkpoints, as { a, b }, for their frame length.
function pageStats(stats, models) {
  const model = (raw, info) => ({
    frameSeconds: info?.frameSeconds ?? DEFAULT_HOP / DEFAULT_RATE,
    realtime: raw.load,
    frames: raw.pj.map((pj, i) => ({
      pj,
      parts: raw.parts?.[i] ?? null,
      spikes: raw.spikes?.[i] ?? null,
      spiked: raw.spiked?.[i] ?? null,
    })),
  });
  return { snr: stats.snr, models: { a: model(stats.models[0], models.a), b: model(stats.models[1], models.b) } };
}

const STAND_IN_MODELS = [
  { name: "stand-in/snn.pt", type: "snn", hidden: [256, 256], sampleRate: 16000, frameSeconds: 0.016, scores: null, live: null },
  { name: "stand-in/mlp.pt", type: "mlp", hidden: [512, 512], sampleRate: 16000, frameSeconds: 0.016, scores: null, live: null },
];

// Made-up stats in the page's shape, for the stand-in.
// `start` is the block's first sample in the take, so the frames add up to the take's length.
function standInStats(block, start, sampleRate, model) {
  const rms = Math.sqrt(block.reduce((sum, x) => sum + x * x, 0) / block.length);
  const frameSamples = model.frameSeconds * sampleRate;
  const frames = Math.floor((start + block.length) / frameSamples) - Math.floor(start / frameSamples);
  const snn = model.type === "snn";
  return {
    frameSeconds: model.frameSeconds,
    realtime: 0.05 + 0.05 * Math.random(),
    frames: Array.from({ length: frames }, () => {
      const spiked = snn ? model.hidden.map((n) => [...Array(n).keys()].filter(() => Math.random() < 0.02 + rms)) : null;
      const spikes = spiked?.map((layer) => layer.length) ?? null;
      const parts = snn
        ? // spikes: each spike's additions, plus the bias and skip additions of every step, so not 0 in silence
          { first_layer: 2.0e6, spikes: spikes.reduce((a, b) => a + b, 0) * 900 + 4.6e4, neuron_updates: 1.6e5, stft: 2.3e4 }
        : // a conventional model: all of its multiply-accumulates
          { first_layer: 6.4e6, spikes: 0, neuron_updates: 0, stft: 2.3e4 };
      return { pj: Object.values(parts).reduce((a, b) => a + b, 0), parts, spikes, spiked };
    }),
  };
}

// What both kinds of session share. Events: "stats" (as above), then "blocks"
// (one Float32Array per stream, in STREAMS order), and "error" ({ to, message }:
// what failed, as in #116's error message, and why).
class BaseSession extends EventTarget {
  constructor(sampleRate) {
    super();
    this.sampleRate = sampleRate;
    this.blockSize = 2048;
    this.pending = 0; // blocks sent that haven't come back
    this.refused = false; // the server refused this take's start: its blocks aren't sent
    this.link = "";
    this.previews = []; // resolve functions of the previews asked for, oldest first
  }

  // Which checkpoints run as models A and B, by name, from the next start().
  chooseModels(a, b) {
    this.chosen = { a, b };
  }

  // The chosen checkpoints, as { a, b }.
  chosenModels() {
    const find = (name) => this.models.find((m) => m.name === name) ?? this.models[0];
    return { a: find(this.chosen?.a), b: find(this.chosen?.b) };
  }

  // A take keeps the checkpoints it started with, even if the pickers change during it.
  beginTake() {
    this.takeModels = this.chosenModels();
  }

  receive(blocks, stats) {
    this.pending = Math.max(0, this.pending - 1);
    this.dispatchEvent(new MessageEvent("stats", { data: stats }));
    this.dispatchEvent(new MessageEvent("blocks", { data: blocks }));
    if (this.pending === 0) this.dispatchEvent(new Event("idle"));
  }

  // An error as #116 sends it: { to, index, message }. A refused block counts
  // as come back; a refused preview resolves with null.
  error({ to, message }) {
    if (to === "preview") this.previews.shift()?.(null);
    if (to === "block") {
      this.pending = Math.max(0, this.pending - 1);
      if (this.pending === 0) this.dispatchEvent(new Event("idle"));
    }
    this.dispatchEvent(new MessageEvent("error", { data: { to, message } }));
  }

  // Resolves to true once every block sent has come back, or to false when
  // nothing has come back for STALL_SECONDS: the blocks still out are given up.
  finish() {
    if (this.pending === 0) return Promise.resolve(true);
    return new Promise((resolve) => {
      let timer;
      const done = (finished) => {
        clearTimeout(timer);
        this.removeEventListener("blocks", wait);
        this.removeEventListener("idle", idle);
        if (!finished) {
          this.pending = 0;
          this.gaveUp = true; // blocks that still come back belong to no take
        }
        resolve(finished);
      };
      const wait = () => {
        clearTimeout(timer);
        timer = setTimeout(() => done(false), STALL_SECONDS * 1000);
      };
      const idle = () => done(true);
      this.addEventListener("blocks", wait);
      this.addEventListener("idle", idle);
      wait();
    });
  }
}

class StandInSession extends BaseSession {
  constructor(sampleRate) {
    super(sampleRate);
    this.standIn = true;
    this.models = STAND_IN_MODELS;
    this.sources = null; // mixlink.js's own list
  }

  // Refuses a link as the server would, with an error of the same shape.
  start() {
    this.beginTake();
    this.takeSamples = 0; // the take's samples sent so far
    const problem = linkProblem(this.link);
    this.refused = Boolean(problem);
    if (problem) this.error({ to: "start", message: problem });
  }

  // Noise settings as in the link, or "" for none.
  setNoise(link) {
    this.link = link;
    const problem = linkProblem(link);
    if (problem) this.error({ to: "noise", message: problem });
  }

  send(block) {
    if (this.refused) return;
    this.pending++;
    const { a, b } = this.takeModels;
    const start = this.takeSamples;
    this.takeSamples += block.length;
    const stats = { snr: null, models: { a: standInStats(block, start, this.sampleRate, a), b: standInStats(block, start, this.sampleRate, b) } };
    setTimeout(() => this.receive(STREAMS.map(() => block), stats), 0);
  }

  // A few seconds of the noise mix on its own, at this.sampleRate, or null.
  async preview(link) {
    const problem = linkProblem(link) ?? (link ? null : "an empty noise link has nothing to preview");
    if (problem) {
      this.error({ to: "preview", message: problem });
      return null;
    }
    const samples = new Float32Array(4 * this.sampleRate);
    const scale = Math.sqrt(3) * 10 ** (mixDbfs(parseLink(link).levels) / 20); // uniform noise in [-1, 1] has an RMS of 1/sqrt(3)
    for (let i = 0; i < samples.length; i++) samples[i] = (2 * Math.random() - 1) * scale;
    return samples;
  }
}

class ServerSession extends BaseSession {
  constructor(sampleRate, socket, hello) {
    super(sampleRate);
    this.standIn = false;
    this.started = false; // the server confirmed the take's start
    this.waiting = null; // blocks of a take whose start the server hasn't answered yet, or null
    this.socket = socket;
    this.models = hello.models.map(pageModel);
    this.sources = Object.fromEntries(Object.entries(hello.sources).map(([name, [, highest]]) => [name, highest]));
    this.header = null; // the text message that the next binary one belongs to
    socket.onmessage = ({ data }) => (typeof data === "string" ? this.text(readJson(data)) : this.binary(data));
    socket.onclose = () => this.closed();
  }

  json(message) {
    this.socket.send(JSON.stringify(message));
  }

  // A new session on the server, with the chosen models and the current noise.
  // Blocks wait until the server says it started: if it refuses, the previous
  // session would still be there to run them, under the new models' names.
  start() {
    this.started = this.refused = this.gaveUp = false;
    this.beginTake();
    this.waiting = [];
    this.startLink = this.link;
    this.json({ type: "start", models: [this.chosen?.a, this.chosen?.b], sample_rate: this.sampleRate, noise: this.link });
  }

  setNoise(link) {
    this.link = link;
    if (this.started) this.json({ type: "noise", noise: link });
  }

  send(block) {
    if (this.refused) return;
    this.pending++;
    if (this.waiting) this.waiting.push(block);
    else this.socket.send(block);
  }

  // The server's answer to start: send the blocks that waited for it.
  confirmStart() {
    this.started = true;
    if (this.link !== this.startLink) this.json({ type: "noise", noise: this.link }); // changed meanwhile
    this.waiting?.forEach((block) => this.socket.send(block));
    this.waiting = null;
  }

  // The server refused the start: the take's blocks are dropped, not sent.
  refuseStart() {
    this.refused = true;
    this.waiting = null;
    this.pending = 0;
    this.dispatchEvent(new Event("idle"));
  }

  // A few seconds of the mix, or null if the server refused.
  preview(link) {
    this.json({ type: "preview", noise: link, sample_rate: this.sampleRate, seconds: 4 });
    return new Promise((resolve) => this.previews.push(resolve));
  }

  text(message) {
    if (message.type === "started") this.confirmStart();
    if (message.type === "error" && message.to === "start") this.refuseStart();
    if (message.type === "error") this.error(message);
    if (message.type === "block" || message.type === "preview") this.header = message;
  }

  // Nothing more will come: the take stops waiting and the previews give up.
  closed() {
    this.previews.splice(0).forEach((resolve) => resolve(null));
    this.waiting = null;
    this.pending = 0;
    this.dispatchEvent(new Event("idle"));
    this.dispatchEvent(new MessageEvent("error", { data: { to: null, message: "The connection to the server closed. Reload the page." } }));
  }

  binary(data) {
    const header = this.header;
    this.header = null;
    const samples = new Float32Array(data);
    if (header?.type === "preview") {
      this.previews.shift()?.(samples);
    } else if (header?.type === "block" && !this.waiting && !this.gaveUp) {
      // (blocks from before this take's start was confirmed, or given up on, are dropped)
      // Without added noise there is no voice or noise stream: silence stands in.
      const n = header.samples;
      const byName = Object.fromEntries(
        header.streams.map((name, i) => [SERVER_STREAMS[name], samples.slice(i * n, (i + 1) * n)]),
      );
      this.receive(STREAMS.map((name) => byName[name] ?? new Float32Array(n)), pageStats(header.stats, this.takeModels));
    }
  }
}

// A text message from the server. One it can't read (a test score saved as NaN
// is written as NaN, which isn't JSON) becomes an error that names the problem.
function readJson(text) {
  try {
    return JSON.parse(text);
  } catch (err) {
    return { type: "error", to: null, message: `The server sent a message the page can't read (${err.message}).` };
  }
}

// The server's session, or the stand-in when there's no server to connect to.
export async function connect(sampleRate) {
  if (new URLSearchParams(location.search).has("stand-in")) return new StandInSession(sampleRate);
  const url = new URL("ws", location.href);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  const opened = await new Promise((resolve) => {
    const socket = new WebSocket(url);
    socket.binaryType = "arraybuffer";
    const timer = setTimeout(() => socket.close(), CONNECT_SECONDS * 1000);
    socket.onmessage = ({ data }) => {
      clearTimeout(timer);
      resolve({ socket, hello: readJson(data) });
    };
    socket.onerror = socket.onclose = () => {
      clearTimeout(timer);
      resolve(null);
    };
  });
  if (opened?.hello.type === "error") {
    opened.socket.close();
    throw new Error(opened.hello.message);
  }
  if (opened?.hello.type !== "hello") return new StandInSession(sampleRate);
  opened.socket.onerror = null;
  return new ServerSession(sampleRate, opened.socket, opened.hello);
}
