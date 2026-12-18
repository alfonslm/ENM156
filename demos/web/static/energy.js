// Energy: each model's power and energy so far, their ratio, a power chart,
// and what the energy goes to. Every number is the session's, added up.

import { listening, take } from "./listen.js";
import { colour, theme } from "./theme.js";

const SLOTS = ["a", "b"];
const PARTS = {
  first_layer: "Multiply-accumulates (in an SNN, only its first layer)",
  spikes: "Spikes, plus bias and skip additions every step",
  neuron_updates: "Neuron updates",
  stft: "STFT and features",
};
const CHART_SECONDS = 20;

const $ = (id) => document.getElementById(id);
const round = (x) => Number(x.toPrecision(3)).toLocaleString("en");

let models, points;

function reset() {
  models = Object.fromEntries(
    SLOTS.map((slot) => [slot, { pj: 0, parts: {}, seconds: 0, recent: [], realtime: null }]),
  );
  points = []; // [seconds into the take, µW of A, µW of B]
  show();
}

function add(stats) {
  for (const slot of SLOTS) {
    const model = models[slot];
    const { frames, frameSeconds, realtime } = stats.models[slot];
    for (const frame of frames) {
      model.pj += frame.pj;
      for (const [part, pj] of Object.entries(frame.parts ?? {})) model.parts[part] = (model.parts[part] ?? 0) + pj;
      model.recent.push([frame.pj, frameSeconds]);
    }
    model.seconds += frames.length * frameSeconds;
    if (realtime !== null) model.realtime = realtime;
    let seconds = model.recent.reduce((sum, [, s]) => sum + s, 0);
    while (seconds > 1) seconds -= model.recent.shift()[1];
  }
  points.push([models.a.seconds, power(models.a), power(models.b)]); // all of the take's
  show();
}

// µW over the last second.
function power(model) {
  const pj = model.recent.reduce((sum, [p]) => sum + p, 0);
  const seconds = model.recent.reduce((sum, [, s]) => sum + s, 0);
  return seconds ? (pj / seconds) * 1e-6 : 0;
}

function show() {
  const done = take.state === "ready";
  for (const slot of SLOTS) {
    const model = models[slot];
    const realtime = model.realtime === null ? "" : `, needs ${Math.round(model.realtime * 100)} % of real time`;
    $(`energy-${slot}`).textContent = done
      ? `${round(model.pj * 1e-6)} µJ in the take`
      : `${round(power(model))} µW now, ${round(model.pj * 1e-6)} µJ so far${realtime}`;
  }
  const [a, b] = [models.a.pj, models.b.pj];
  $("energy-ratio").textContent = a && b
    ? `Model ${a > b ? "A" : "B"} uses ${(Math.max(a, b) / Math.min(a, b)).toFixed(1)} times the energy of model ${a > b ? "B" : "A"}.`
    : "";
  showParts();
  drawPower();
}

function showParts() {
  $("parts").replaceChildren(
    ...Object.entries(PARTS).map(([part, label]) => {
      const row = document.createElement("tr");
      row.append(Object.assign(document.createElement("th"), { textContent: label }));
      for (const slot of SLOTS) {
        const { pj, parts } = models[slot];
        const share = pj ? (parts[part] ?? 0) / pj : 0;
        const cell = document.createElement("td");
        if (pj && !Object.keys(parts).length) {
          cell.textContent = "not given";
          row.append(cell);
          continue;
        }
        cell.innerHTML = `<span class="bar model-${slot}" style="width:${share * 6}rem"></span>`;
        cell.append(`${round((parts[part] ?? 0) * 1e-6)} µJ, ${Math.round(share * 100)} %`);
        row.append(cell);
      }
      return row;
    }),
  );
}

// Both models' power on one axis in µW: over the last CHART_SECONDS while
// recording, over the whole take after it, with a line where the player is.
function drawPower() {
  const canvas = $("power-chart");
  const g = canvas.getContext("2d");
  const { width, height } = canvas;
  const [left, right, top, bottom] = [72, 24, 8, 20];
  g.clearRect(0, 0, width, height);
  const whole = take.state === "ready" && models.a.seconds > 0;
  const span = whole ? models.a.seconds : CHART_SECONDS;
  const end = whole ? span : Math.max(CHART_SECONDS, models.a.seconds);
  const shown = points.filter(([t]) => t >= end - span);
  const highest = Math.max(1, ...shown.flatMap(([, a, b]) => [a, b])) * 1.1;
  const x = (t) => left + ((t - (end - span)) / span) * (width - left - right);
  const y = (uw) => top + (1 - uw / highest) * (height - top - bottom);

  g.font = "12px system-ui, sans-serif";
  g.fillStyle = colour("muted");
  g.strokeStyle = colour("grid");
  g.lineWidth = 1;
  for (let i = 0; i <= 3; i++) {
    const uw = (highest / 3) * i;
    g.beginPath();
    g.moveTo(left, Math.round(y(uw)) + 0.5); // on a pixel centre, so the line is 1 px and crisp
    g.lineTo(width - right, Math.round(y(uw)) + 0.5);
    g.stroke();
    g.fillText(`${round(uw)} µW`, 4, y(uw) + 4);
  }
  const length = take.seconds ?? span; // the take's own length, as the player shows it
  g.fillText(whole ? `the whole take, ${length.toFixed(1)} s` : `the last ${CHART_SECONDS} s`, left, height - 4);

  SLOTS.forEach((slot, s) => {
    if (!shown.length) return;
    g.strokeStyle = colour(`model-${slot}`);
    g.lineWidth = 2;
    g.beginPath();
    shown.forEach(([t, ...uw], i) => (i ? g.lineTo(x(t), y(uw[s])) : g.moveTo(x(t), y(uw[s]))));
    g.stroke();
    const [t, ...uw] = shown[shown.length - 1];
    const label = slot.toUpperCase();
    // Cleared behind, so the page background shows and no grid line crosses the label.
    g.clearRect(x(t) + 2, y(uw[s]) - 8, g.measureText(label).width + 4, 15);
    g.fillStyle = colour("fg");
    g.fillText(label, x(t) + 4, y(uw[s]) + 4);
  });
  if (whole && take.seconds) {
    const px = Math.round(x((take.position / take.seconds) * span)) + 0.5;
    g.strokeStyle = colour("fg");
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(px, top);
    g.lineTo(px, height - bottom);
    g.stroke();
  }
}

export function setupEnergy(session, onReset) {
  reset();
  session.addEventListener("stats", ({ data }) => add(data));
  onReset(reset);
  theme.addEventListener("change", show);
  listening.addEventListener("position", drawPower);
  return show; // to call when the take ends
}
