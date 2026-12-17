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

// Plays several streams in step, one output each: blocks as they come,
// or a whole take on a loop. Messages: {blocks}, {loop}, {clear}, where
// blocks and loop hold one Float32Array per stream. When blocks run out, it
// fades out from the last sample, and waits for two before it plays again, so
// a late block doesn't cut in twice. It then starts from the newest two, so the
// sound doesn't stay behind by the time it waited, and fades in.
const RAMP = 128; // samples to fade in or out over, about 3 ms
class Player extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.at = 0;
    this.loop = null;
    this.starved = true;
    this.last = []; // each stream's last sample played, to fade out from when blocks run out
    this.level = 0; // 0 to 1: how far faded in
    this.port.onmessage = ({ data }) => {
      if (data.blocks) this.queue.push(data.blocks);
      if (data.loop || data.clear) {
        this.queue = [];
        this.at = 0;
        this.loop = data.loop ?? null;
        this.starved = !this.loop;
        this.level = data.loop ? 1 : 0; // the loop fades in and out by itself
        this.last = [];
      }
    };
  }

  // Fills the rest of the outputs from index i with each stream's last sample, fading out.
  fadeOut(outputs, i) {
    for (; i < outputs[0][0].length; i++) {
      this.level = Math.max(0, this.level - 1 / RAMP);
      outputs.forEach((output, s) => (output[0][i] = (this.last[s] ?? 0) * this.level));
    }
  }

  process(_, outputs) {
    if (!this.loop && this.starved) {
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
      const streams = this.loop ?? this.queue[0];
      if (!streams) {
        this.starved = true;
        this.fadeOut(outputs, i);
        break;
      }
      if (!this.loop) this.level = Math.min(1, this.level + 1 / RAMP);
      outputs.forEach((output, s) => {
        this.last[s] = streams[s][this.at];
        output[0][i] = this.last[s] * this.level;
      });
      this.at++;
      if (this.at === streams[0].length) {
        this.at = 0;
        if (!this.loop) this.queue.shift();
      }
    }
    return true;
  }
}

registerProcessor("capture", Capture);
registerProcessor("player", Player);
