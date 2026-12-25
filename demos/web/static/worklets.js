// Audio worklets: they run on the browser's audio thread.

// Cuts the microphone into mono blocks of `blockSize` samples and posts each
// to the page. Stereo with sound on one channel only (an audio interface with
// the microphone on input 1) gives that channel as it is, not halved by
// averaging; otherwise the channels are averaged.
class Capture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.size = options.processorOptions.blockSize;
    this.block = new Float32Array(this.size);
    this.filled = 0;
    this.power = [0, 0]; // each channel's power, smoothed over about a quarter second
  }

  mono([left, right]) {
    if (!right) return left;
    [left, right].forEach((channel, c) => {
      const power = channel.reduce((sum, x) => sum + x * x, 0) / channel.length;
      this.power[c] = 0.99 * this.power[c] + 0.01 * power;
    });
    const [l, r] = this.power;
    if (r < l / 100) return left; // the right channel is 20 dB quieter: only the left one has sound
    if (l < r / 100) return right;
    return left.map((x, i) => (x + right[i]) / 2);
  }

  process(inputs) {
    if (!inputs[0].length) return true;
    for (const sample of this.mono(inputs[0])) {
      this.block[this.filled++] = sample;
      if (this.filled === this.size) {
        this.port.postMessage(this.block, [this.block.buffer]);
        this.block = new Float32Array(this.size); // the posted block's buffer is detached
        this.filled = 0;
      }
    }
    return true;
  }
}

// Plays several streams in step, one output each: blocks as they come, or a
// whole take, paused until "play". Messages: {blocks} and {take}, each with one
// Float32Array per stream, {play}, {pause}, {seek} (a sample index) and {clear}.
// For a take it posts {at, playing} as it goes.
//
// Live, when blocks run out, it fades out from the last sample and waits for
// two before it plays again, so a late block doesn't cut in twice. It then
// starts from the newest two, so the sound doesn't stay behind by the time it
// waited, and fades in. A take fades in on play and out before a pause or a
// jump, so neither clicks.
const RAMP = 128; // samples to fade in or out over, about 3 ms
const REPORT = 2048; // samples between position reports, about 40 ms
class Player extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.at = 0;
    this.take = null;
    this.playing = false;
    this.pending = null; // {pause} or {seek} to do once faded out
    this.starved = true;
    this.last = []; // each stream's last sample played, to fade out from when blocks run out
    this.level = 0; // 0 to 1: how far faded in
    this.port.onmessage = ({ data }) => this.message(data);
  }

  message(data) {
    if (data.blocks) this.queue.push(data.blocks);
    if (data.take || data.clear) {
      this.queue = [];
      this.at = 0;
      this.take = data.take ?? null;
      this.playing = false;
      this.pending = null;
      this.starved = true;
      this.level = 0;
      this.last = [];
      this.report();
    }
    if (!this.take) return;
    const length = this.take[0].length;
    if (data.play && this.playing && this.pending?.pause) {
      this.pending = this.pending.seek === undefined ? null : { seek: this.pending.seek }; // Play while fading out to pause
    } else if (data.play && !this.playing) {
      if (this.at >= length) this.at = 0; // played to the end: start again
      this.playing = true;
      this.pending = null;
      this.level = 0;
    }
    if (data.pause && this.playing) this.pending = { ...this.pending, pause: true };
    if ("seek" in data) {
      const at = Math.max(0, Math.min(length, data.seek));
      if (this.playing) this.pending = { ...this.pending, seek: at };
      else this.at = at;
    }
    this.report();
  }

  report() {
    this.port.postMessage({ at: this.at, playing: this.playing });
  }

  // Fills the rest of the outputs from index i with each stream's last sample, fading out.
  fadeOut(outputs, i) {
    for (; i < outputs[0][0].length; i++) {
      this.level = Math.max(0, this.level - 1 / RAMP);
      outputs.forEach((output, s) => (output[0][i] = (this.last[s] ?? 0) * this.level));
    }
  }

  playTake(outputs) {
    const length = this.take[0].length;
    for (let i = 0; i < outputs[0][0].length && this.playing; i++) {
      // Fade out before a pause or a jump, and within the take's last RAMP samples; fade in otherwise.
      const target = this.pending ? 0 : Math.min(1, (length - this.at) / RAMP);
      this.level += Math.max(-1 / RAMP, Math.min(1 / RAMP, target - this.level));
      if (this.pending && this.level <= 0) {
        if (this.pending.seek !== undefined) this.at = this.pending.seek;
        if (this.pending.pause) this.playing = false;
        this.pending = null;
        this.report();
        continue;
      }
      outputs.forEach((output, s) => (output[0][i] = this.take[s][this.at] * this.level));
      this.at++;
      if (this.at % REPORT === 0) this.report();
      if (this.at >= length) {
        this.playing = false; // the end: it stops, it doesn't loop
        this.report();
      }
    }
  }

  process(_, outputs) {
    if (this.take) {
      if (this.playing) this.playTake(outputs);
      return true;
    }
    if (this.starved) {
      if (this.queue.length < 2) {
        this.fadeOut(outputs, 0);
        return true;
      }
      if (this.queue.length > 2) {
        this.queue.splice(0, this.queue.length - 2); // what waited is late now: play the newest
        this.at = 0;
      }
      this.starved = false;
    }
    for (let i = 0; i < outputs[0][0].length; i++) {
      const streams = this.queue[0];
      if (!streams) {
        this.starved = true;
        this.fadeOut(outputs, i);
        break;
      }
      this.level = Math.min(1, this.level + 1 / RAMP);
      outputs.forEach((output, s) => {
        this.last[s] = streams[s][this.at];
        output[0][i] = this.last[s] * this.level;
      });
      this.at++;
      if (this.at === streams[0].length) {
        this.at = 0;
        this.queue.shift();
      }
    }
    return true;
  }
}

registerProcessor("capture", Capture);
registerProcessor("player", Player);
