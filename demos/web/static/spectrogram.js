// Scrolling spectrograms of the noisy sound and of both models' output, from
// the blocks the page already plays.

import { STREAMS } from "./server.js";

const SIZE = 1024; // FFT length; a column every SIZE / 2 samples
const TOP_HZ = 8000; // the models' band at 16 kHz
const FLOOR_DB = -100; // colour range, dB relative to a full-scale sine
const CEIL_DB = -20;
const SHOWN = ["noisy", "a", "b"];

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

// One hue, light to dark: white for silence, dark blue for loud.
function colour(v) {
  return [255 - 244 * v, 255 - 197 * v, 255 - 138 * v];
}

class Spectrogram {
  constructor(canvas, sampleRate) {
    this.canvas = canvas;
    this.context = canvas.getContext("2d");
    this.bins = Math.min(SIZE / 2, Math.floor((TOP_HZ / sampleRate) * SIZE));
    this.pending = new Float32Array(0);
    this.clear();
  }

  clear() {
    this.pending = new Float32Array(0); // the last take's leftover samples
    this.context.fillStyle = "#fff";
    this.context.fillRect(0, 0, this.canvas.width, this.canvas.height);
  }

  push(samples) {
    const joined = new Float32Array(this.pending.length + samples.length);
    joined.set(this.pending);
    joined.set(samples, this.pending.length);
    let at = 0;
    for (; at + SIZE <= joined.length; at += SIZE / 2) this.column(joined.subarray(at, at + SIZE));
    this.pending = joined.slice(at);
  }

  column(samples) {
    const re = Float32Array.from(samples, (x, i) => x * hann[i]);
    const im = new Float32Array(SIZE);
    fft(re, im);
    const { width, height } = this.canvas;
    this.context.drawImage(this.canvas, -1, 0);
    const pixels = this.context.createImageData(1, height);
    for (let y = 0; y < height; y++) {
      const bin = Math.floor(((height - 1 - y) / height) * this.bins);
      const db = 10 * Math.log10((re[bin] ** 2 + im[bin] ** 2) / (SIZE / 4) ** 2 + 1e-20);
      const v = Math.max(0, Math.min(1, (db - FLOOR_DB) / (CEIL_DB - FLOOR_DB)));
      pixels.data.set([...colour(v), 255], 4 * y);
    }
    this.context.putImageData(pixels, width - 1, 0);
  }
}

export function setupSpectrograms(session, onReset) {
  const spectrograms = SHOWN.map((name) => new Spectrogram(document.getElementById(`spec-${name}`), session.sampleRate));
  session.addEventListener("blocks", ({ data }) => {
    SHOWN.forEach((name, i) => spectrograms[i].push(data[STREAMS.indexOf(name)]));
  });
  onReset(() => spectrograms.forEach((s) => s.clear()));
}
