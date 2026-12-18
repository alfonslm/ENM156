// Scrolling spectrograms of the noisy sound and of both models' output, from
// the blocks the page already plays.

import { STREAMS } from "./server.js";
import { rgb, colour, theme } from "./theme.js";
import { listening, take } from "./listen.js";

const SIZE = 1024; // FFT length; a column every SIZE / 2 samples
const TOP_HZ = 8000; // the models' band at 16 kHz
const FLOOR_DB = -100; // colour range, dB relative to a full-scale sine
const CEIL_DB = -20;
const SHOWN = ["noisy", "a", "b"];
const LOUD = { noisy: "fg", a: "model-a", b: "model-b" }; // the colour of each spectrogram's loud end

// In-place radix-2 FFT; the length is a power of 2.
const twiddles = new Map(); // length -> [cos, sin] of the angles it needs

function fft(re, im) {
  const n = re.length;
  if (!twiddles.has(n)) {
    const angles = Array.from({ length: n / 2 }, (_, k) => (-2 * Math.PI * k) / n);
    twiddles.set(n, [Float64Array.from(angles, Math.cos), Float64Array.from(angles, Math.sin)]);
  }
  const [cos, sin] = twiddles.get(n);
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const step = n / len; // the angle 2πk/len is the table's angle k * step
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < len / 2; k++) {
        const wr = cos[k * step];
        const wi = sin[k * step];
        const a = i + k;
        const b = a + len / 2;
        const xr = re[b] * wr - im[b] * wi;
        const xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
      }
    }
  }
}

const hann = Float32Array.from({ length: SIZE }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / SIZE));

// Keeps the last canvas-width columns, so it can redraw in new colours.
class Spectrogram {
  constructor(canvas, sampleRate, loud) {
    this.canvas = canvas;
    this.loud = loud;
    this.context = canvas.getContext("2d");
    this.bins = Math.min(SIZE / 2, Math.floor((TOP_HZ / sampleRate) * SIZE));
    this.pending = new Float32Array(0);
    this.clear();
  }

  clear() {
    this.pending = new Float32Array(0); // the last take's leftover samples
    this.columns = []; // per column, a level from 0 to 1 per pixel row
    this.draw();
  }

  push(samples) {
    const joined = new Float32Array(this.pending.length + samples.length);
    joined.set(this.pending);
    joined.set(samples, this.pending.length);
    let at = 0;
    for (; at + SIZE <= joined.length; at += SIZE / 2) this.column(joined.subarray(at, at + SIZE));
    this.pending = joined.slice(at);
    this.draw();
  }

  column(samples) {
    const re = Float32Array.from(samples, (x, i) => x * hann[i]);
    const im = new Float32Array(SIZE);
    fft(re, im);
    const { height } = this.canvas;
    const levels = new Float32Array(height);
    for (let y = 0; y < height; y++) {
      const bin = Math.floor(((height - 1 - y) / height) * this.bins);
      const db = 10 * Math.log10((re[bin] ** 2 + im[bin] ** 2) / (SIZE / 4) ** 2 + 1e-20);
      levels[y] = Math.max(0, Math.min(1, (db - FLOOR_DB) / (CEIL_DB - FLOOR_DB)));
    }
    this.columns.push(levels); // all of the take's, so it can be shown whole after it ends
  }

  // One hue: the background for quiet, this spectrogram's colour for loud.
  // While recording the last canvas-width columns, after a take the whole take,
  // with a line where the player is.
  draw() {
    const { width, height } = this.canvas;
    const [quiet, loud] = [rgb("bg"), rgb(this.loud)];
    const pixels = this.context.createImageData(width, height);
    const n = this.columns.length;
    const whole = take.state === "ready" && n > 0;
    const left = width - Math.min(n, width);
    const columnAt = (x) => (whole ? Math.floor((x * n) / width) : x < left ? -1 : n - width + x);
    for (let x = 0; x < width; x++) {
      const column = this.columns[columnAt(x)];
      for (let y = 0; y < height; y++) {
        const v = column ? column[y] : 0;
        const at = 4 * (y * width + x);
        for (let k = 0; k < 3; k++) pixels.data[at + k] = quiet[k] + (loud[k] - quiet[k]) * v;
        pixels.data[at + 3] = 255;
      }
    }
    this.context.putImageData(pixels, 0, 0);
    if (whole && take.seconds) {
      this.context.fillStyle = colour("fg");
      this.context.fillRect(Math.round((take.position / take.seconds) * (width - 1)), 0, 1, height);
    }
  }
}

export function setupSpectrograms(session, onReset) {
  const spectrograms = SHOWN.map((name) => new Spectrogram(document.getElementById(`spec-${name}`), session.sampleRate, LOUD[name]));
  session.addEventListener("blocks", ({ data }) => {
    SHOWN.forEach((name, i) => spectrograms[i].push(data[STREAMS.indexOf(name)]));
  });
  onReset(() => spectrograms.forEach((s) => s.clear()));
  theme.addEventListener("change", () => spectrograms.forEach((s) => s.draw()));
  for (const event of ["state", "position"]) listening.addEventListener(event, () => spectrograms.forEach((s) => s.draw()));
  listening.addEventListener("state", () => {
    document.getElementById("spec-span").textContent = take.state === "ready" ? "the whole take" : "the last 6 s";
  });
}
